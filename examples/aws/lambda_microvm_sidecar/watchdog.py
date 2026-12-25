"""The sandbox watchdog: end the one command that would take the whole sandbox down.

It runs where commands run: in the Kubernetes-mode executor (the agent container's
PID 1) and in the Lambda-mode supervisor. It reads the sandbox's memory and counts
its processes five times a second, since a command can allocate hundreds of MiB, or
fork a thousand processes, in one. When memory in use is above a share of the limit
(90% by default) or there are more processes than the limit (2,048 by default),
it SIGKILLs every process of the command that uses the most memory (for processes,
the command with the most) and, once the memory is freed, checks again. The sandbox and every other
command keep running, and the ended command's result carries ``ended_by``. It never
signals the supervisor, the executor or the agent namespace's init, and never ends
a command for CPU, which throttling and timeouts bound.

Memory is read from every source this sandbox exposes, and the one closest to its
limit counts:

- cgroup v2 (``memory.max``, ``memory.current`` less ``inactive_file``), as runc and
  gVisor with cgroup v2 expose for the container;
- cgroup v1 (``memory.limit_in_bytes``, ``memory.usage_in_bytes`` less
  ``total_inactive_file``);
- ``/proc/meminfo`` (``MemTotal`` less ``MemAvailable``), which in a Lambda MicroVM
  is the VM and under gVisor is the sandbox, its in-memory root filesystem included.
  It is left out when its total exceeds a cgroup's limit, as under runc, where it
  is the node's.

Reclaimable page cache is left out, as the kubelet's working set leaves it out. When
no source gives a limit, the memory watchdog is off and says so; the process limit
still applies when ``/proc`` can be read.

Processes count as the kernel's process limit counts them, threads included, against
the configured limit or, when lower, the cgroup's ``pids.max`` less a margin.

A process belongs to the command whose session it is in (every command starts one,
recorded when it is spawned, so a command whose own process exits at once still owns
what it left running) or whose process it descends from, and keeps that command until
it exits, so a descendant reparented to an init, one that started a session of its
own, or a daemon that outlives its command is still ended with it. A command's memory
counts shared pages in proportion (PSS), or once for each process under gVisor, which
doesn't say which are shared; it is never reported as more than the sandbox uses.
Its tasks include unreaped zombies. A command is ended only when it
holds a real share of what is over the limit; when no one command does but several
together do, the largest are ended until what they hold covers it. Otherwise the
watchdog reports the breach and ends nothing. Processes are signalled through a pidfd, or after checking
their start time, so a recycled PID is never signalled.
"""

from __future__ import annotations

import contextlib
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .supervisor import _stat_fields

if TYPE_CHECKING:
    from .supervisor import ProcessHandle, _CommandRecord

WATCHDOG_ENV = "CAYU_SANDBOX_WATCHDOG"
MEMORY_PERCENT_ENV = "CAYU_SANDBOX_WATCHDOG_MEMORY_PERCENT"
MAX_PROCESSES_ENV = "CAYU_SANDBOX_WATCHDOG_MAX_PROCESSES"
INTERVAL_ENV = "CAYU_SANDBOX_WATCHDOG_INTERVAL_SECONDS"
DEFAULT_MEMORY_PERCENT = 90.0
DEFAULT_MAX_PROCESSES = 2048
DEFAULT_INTERVAL_SECONDS = 0.2
# Every process is read this often, and whenever memory or the process count is over
# its limit; in between, only /proc's entries are counted.
_PROCESS_SCAN_SECONDS = 1.0
MEMORY_WATCHDOG = "memory_watchdog"
PROCESS_WATCHDOG = "process_watchdog"
_MIB = 1024 * 1024
# cgroup v1 reports no limit as a page-rounded maximum of a signed 64-bit counter.
_CGROUP_V1_UNLIMITED = 1 << 60
_PF_KTHREAD = 0x00200000
# Ending a command re-reads its processes and kills them until none is left, so a
# fork bomb's children forked between passes are ended too, within this bound.
_END_SECONDS = 5.0
_END_PASS_SECONDS = 0.02
# After ending commands for memory, wait this long at most for the memory to be freed
# before choosing again, so one breach is not ended twice; the task count is still read.
_SETTLE_SECONDS = 2.0
# A command is ended only when it holds at least what is over the limit and at least this
# share of what is in use: memory or processes no command holds (files in an in-memory
# root filesystem or a tmpfs, say) are never a reason to end one.
_MINIMUM_SHARE = 0.1
# The task limit stays below the cgroup's own pids.max by an eighth of it, and at least by
# the tasks the sidecar itself runs plus this many, so the watchdog acts while the sidecar
# can still start threads.
_SIDECAR_THREAD_HEADROOM = 16
_PAGE_BYTES = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


@dataclass(frozen=True)
class WatchdogLimits:
    """When the watchdog ends a command: memory above ``memory_percent`` of the limit,
    read every ``interval_s``, or more than ``max_processes`` processes."""

    memory_percent: float = DEFAULT_MEMORY_PERCENT
    max_processes: int = DEFAULT_MAX_PROCESSES
    interval_s: float = DEFAULT_INTERVAL_SECONDS

    def __post_init__(self) -> None:
        if not 0 < self.memory_percent <= 100:
            raise ValueError(f"{MEMORY_PERCENT_ENV} must be above 0 and at most 100")
        if self.max_processes < 1:
            raise ValueError(f"{MAX_PROCESSES_ENV} must be a positive integer")
        if not 0.05 <= self.interval_s <= _PROCESS_SCAN_SECONDS:
            raise ValueError(f"{INTERVAL_ENV} must be from 0.05 to 1 seconds")

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] = os.environ) -> WatchdogLimits | None:
        """The configured limits, or None when ``CAYU_SANDBOX_WATCHDOG=off``.

        A malformed value raises ``ValueError``, so a mistyped limit stops the
        process at start instead of running with a limit nobody chose.
        """
        switch = environ.get(WATCHDOG_ENV, "on")
        if switch not in ("on", "off"):
            raise ValueError(f"{WATCHDOG_ENV} must be on or off")
        if switch == "off":
            return None
        return cls(
            memory_percent=_number(environ, MEMORY_PERCENT_ENV, DEFAULT_MEMORY_PERCENT),
            max_processes=_integer(environ, MAX_PROCESSES_ENV, DEFAULT_MAX_PROCESSES),
            interval_s=_number(environ, INTERVAL_ENV, DEFAULT_INTERVAL_SECONDS),
        )


def _number(environ: Mapping[str, str], name: str, default: float) -> float:
    raw = environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number") from None


def _integer(environ: Mapping[str, str], name: str, default: int) -> int:
    raw = environ.get(name)
    if raw is None:
        return default
    if not raw.isdigit():
        raise ValueError(f"{name} must be a positive integer")
    return int(raw)


@dataclass(frozen=True)
class MemoryUsage:
    used: int
    limit: int
    source: str

    @property
    def fraction(self) -> float:
        return self.used / self.limit


class _CgroupV2:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.source = f"cgroup v2 {directory}"

    def read(self) -> MemoryUsage | None:
        limit = _limit(_read_first(self.directory / "memory.max"))
        current = _read_int(self.directory / "memory.current")
        if limit is None or current is None:
            return None
        inactive = _stat_value(self.directory / "memory.stat", "inactive_file")
        return MemoryUsage(max(0, current - inactive), limit, self.source)


class _CgroupV1:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.source = f"cgroup v1 {directory}"

    def read(self) -> MemoryUsage | None:
        limit = _read_int(self.directory / "memory.limit_in_bytes")
        usage = _read_int(self.directory / "memory.usage_in_bytes")
        if limit is None or usage is None or not 0 < limit < _CGROUP_V1_UNLIMITED:
            return None
        inactive = _stat_value(self.directory / "memory.stat", "total_inactive_file")
        return MemoryUsage(max(0, usage - inactive), limit, self.source)


class _MemInfo:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.source = str(path)

    def read(self) -> MemoryUsage | None:
        try:
            lines = self.path.read_text(encoding="ascii", errors="replace").splitlines()
        except OSError:
            return None
        values: dict[str, int] = {}
        for line in lines:
            name, _, rest = line.partition(":")
            fields = rest.split()
            if name in ("MemTotal", "MemAvailable") and fields and fields[0].isdigit():
                values[name] = int(fields[0]) * 1024
                if len(values) == 2:
                    break
        total, available = values.get("MemTotal"), values.get("MemAvailable")
        if not total or available is None:
            return None
        return MemoryUsage(max(0, total - available), total, self.source)


_MemorySource = _CgroupV2 | _CgroupV1 | _MemInfo


def memory_sources(
    *, proc_root: str = "/proc", cgroup_root: str = "/sys/fs/cgroup"
) -> list[_MemorySource]:
    """Every source that gives this sandbox's memory and its limit now.

    A cgroup is checked from this process's own up to the mount's root, and the
    one with the lowest limit is kept: a container's limit may sit on a parent.
    ``/proc/meminfo`` is kept only when no cgroup has a limit or its total is
    within the lowest one: a larger total is the host's (a runc container's
    meminfo is the node's), and the node being busy is no reason to end a command.
    """
    sources: list[_MemorySource] = []
    limits: list[int] = []
    v2: list[_CgroupV2] = []
    v1: list[_CgroupV1] = []
    root = Path(cgroup_root)
    for hierarchy, controllers, path in _own_cgroups(proc_root):
        if hierarchy == "0" and not controllers:
            v2.extend(_CgroupV2(directory) for directory in _ancestry(root, path))
        elif "memory" in controllers.split(","):
            v1.extend(_CgroupV1(directory) for directory in _ancestry(root / "memory", path))
    for candidates in (v2, v1):
        readable = [
            (usage.limit, source) for source in candidates if (usage := source.read()) is not None
        ]
        if readable:
            limit, source = min(readable, key=lambda item: item[0])
            sources.append(source)
            limits.append(limit)
    meminfo = _MemInfo(Path(proc_root, "meminfo"))
    usage = meminfo.read()
    if usage is not None and (not limits or usage.limit <= min(limits)):
        sources.append(meminfo)
    return sources


def read_memory(sources: Iterable[_MemorySource]) -> MemoryUsage | None:
    """The reading closest to its limit, or None when no source answers."""
    readings = [usage for source in sources if (usage := source.read()) is not None]
    return max(readings, key=lambda usage: usage.fraction, default=None)


def _own_cgroups(proc_root: str) -> list[tuple[str, str, str]]:
    try:
        lines = Path(proc_root, "self", "cgroup").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    entries = []
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) == 3:
            entries.append((parts[0], parts[1], parts[2]))
    return entries


def _ancestry(root: Path, path: str) -> list[Path]:
    """``root/path`` and each parent up to ``root``; in a cgroup namespace ``path`` is "/"."""
    directories = []
    relative = Path(path.lstrip("/"))
    while True:
        directory = root / relative
        if directory.is_dir():
            directories.append(directory)
        if relative == Path("."):
            return directories
        relative = relative.parent


def _read_first(path: Path) -> str | None:
    try:
        return path.read_text(encoding="ascii").split()[0]
    except (OSError, IndexError):
        return None


def _read_int(path: Path) -> int | None:
    value = _read_first(path)
    return int(value) if value is not None and value.isdigit() else None


def _limit(value: str | None) -> int | None:
    # "max" is no limit.
    return int(value) if value is not None and value.isdigit() and int(value) > 0 else None


def _stat_value(path: Path, key: str) -> int:
    try:
        lines = path.read_text(encoding="ascii").splitlines()
    except OSError:
        return 0
    for line in lines:
        name, _, value = line.partition(" ")
        if name == key and value.strip().isdigit():
            return int(value)
    return 0


def _proc_entries(proc_root: str) -> int:
    try:
        return sum(1 for entry in os.listdir(proc_root) if entry.isdigit())
    except OSError:
        return 0


@dataclass(frozen=True)
class PidsLimit:
    """The cgroup's process limit and the file that counts its tasks now."""

    limit: int
    current: Path

    def tasks(self) -> int | None:
        return _read_int(self.current)


def pids_limit(
    *, proc_root: str = "/proc", cgroup_root: str = "/sys/fs/cgroup"
) -> PidsLimit | None:
    """The lowest ``pids.max`` over this process's cgroup and its parents, if any."""
    root = Path(cgroup_root)
    found: list[PidsLimit] = []
    for hierarchy, controllers, path in _own_cgroups(proc_root):
        if hierarchy == "0" and not controllers:
            directories = _ancestry(root, path)
        elif "pids" in controllers.split(","):
            directories = _ancestry(root / "pids", path)
        else:
            continue
        for directory in directories:
            limit = _limit(_read_first(directory / "pids.max"))
            if limit is not None and (directory / "pids.current").is_file():
                found.append(PidsLimit(limit, directory / "pids.current"))
    return min(found, key=lambda item: item.limit, default=None)


@dataclass(frozen=True)
class _Process:
    pid: int
    ppid: int
    session: int
    start: str
    rss_bytes: int
    threads: int
    zombie: bool

    @property
    def key(self) -> tuple[int, str]:
        return self.pid, self.start


def process_table(proc_root: str = "/proc") -> dict[int, _Process]:
    """Every user process this process can see, zombies included: they hold PIDs."""
    table: dict[int, _Process] = {}
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return table
    for entry in entries:
        if not entry.isdigit():
            continue
        process = _read_process(proc_root, int(entry))
        if process is not None:
            table[process.pid] = process
    return table


def _read_process(proc_root: str, pid: int) -> _Process | None:
    fields = _stat_fields(pid, proc_root=proc_root)
    # Parent, session, flags, threads, start time and resident pages; others may be negative.
    if (
        fields is None
        or len(fields) < 22
        or not all(fields[index].isdigit() for index in (1, 3, 6, 17, 19, 21))
    ):
        return None
    # Kernel threads aren't the sandbox's, and a dead process is gone. A zombie still holds
    # its PID until its parent, or once that is ended an init, reaps it.
    if int(fields[6]) & _PF_KTHREAD or fields[0] == "X":
        return None
    return _Process(
        pid=pid,
        ppid=int(fields[1]),
        session=int(fields[3]),
        start=fields[19],
        rss_bytes=int(fields[21]) * _PAGE_BYTES,
        threads=max(1, int(fields[17])),
        zombie=fields[0] == "Z",
    )


def memory_held(pid: int, *, proc_root: str = "/proc") -> int | None:
    """The memory ``pid`` holds, counting pages it shares with others in proportion.

    RSS counts a shared or copy-on-write page once in every process that maps it, so
    forked workers look several times larger than they are. PSS from ``smaps_rollup``
    (Linux 4.14) divides each page among the processes sharing it; where that is
    missing, resident less shared pages from ``statm`` leaves the shared pages out
    instead. gVisor has no ``smaps_rollup`` and always gives 0 shared pages in
    ``statm``, so there this is RSS. None when neither can be read.
    """
    try:
        rollup = Path(proc_root, str(pid), "smaps_rollup").read_text(encoding="ascii")
    except OSError:
        rollup = None
    if rollup is not None:
        for line in rollup.splitlines():
            name, _, rest = line.partition(":")
            fields = rest.split()
            if name == "Pss" and fields and fields[0].isdigit():
                return int(fields[0]) * 1024
    try:
        fields = Path(proc_root, str(pid), "statm").read_text(encoding="ascii").split()
    except OSError:
        return None
    if len(fields) < 3 or not (fields[1].isdigit() and fields[2].isdigit()):
        return None
    return max(0, int(fields[1]) - int(fields[2])) * _PAGE_BYTES


@dataclass(frozen=True)
class _Spawned:
    record: _CommandRecord
    process: ProcessHandle
    start: str


class SpawnedCommands:
    """Each command as it is spawned, with the session its process leads.

    A command starts a session of its own, so every process it starts is in that
    session unless it leaves it. Recording the session at spawn, not when the watchdog
    next looks, means a command whose own process exits at once (``cmd & cmd &``, or a
    shell fork bomb) still owns everything it left running.
    """

    def __init__(self, *, proc_root: str = "/proc") -> None:
        self._proc_root = proc_root
        self._lock = threading.Lock()
        self._new: list[_Spawned] = []

    def add(self, record: _CommandRecord, process: ProcessHandle) -> None:
        """Record a command just spawned; its process has not been waited for yet."""
        leader = _read_process(self._proc_root, getattr(process, "pid", -1))
        if leader is not None:
            with self._lock:
                self._new.append(_Spawned(record, process, leader.start))

    def take(self) -> list[_Spawned]:
        with self._lock:
            new, self._new = self._new, []
        return new


def signal_process(pid: int, start: str, *, proc_root: str = "/proc") -> None:
    """SIGKILL ``pid`` only while it is still the process that started at ``start``.

    A pidfd pins the process, so the start time checked after opening it is that
    process's. Without pidfds (macOS, older kernels), or when sending through one fails
    otherwise (``ENOSYS`` or ``EINVAL`` under some sandbox kernels), the start time is
    checked again just before ``kill``, which leaves only the moment between the two
    for the PID to be recycled.
    """
    try:
        descriptor: int | None = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    except (AttributeError, OSError):
        descriptor = None
    try:
        if not _started_at(proc_root, pid, start):
            return
        if descriptor is not None:
            try:
                signal.pidfd_send_signal(descriptor, signal.SIGKILL)
                return
            except (ProcessLookupError, PermissionError):
                return
            except OSError:
                if not _started_at(proc_root, pid, start):
                    return
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _started_at(proc_root: str, pid: int, start: str) -> bool:
    process = _read_process(proc_root, pid)
    return process is not None and process.start == start


@dataclass
class _Usage:
    record: _CommandRecord
    running: bool
    rss_bytes: int = 0
    # Memory counting shared pages in proportion, read only when memory is over its limit.
    memory_bytes: int = 0
    tasks: int = 0
    # Live processes, which can be signalled; zombies count only toward ``tasks``.
    members: list[tuple[int, str]] = field(default_factory=list)


@dataclass(frozen=True)
class _Breach:
    """One limit exceeded: what ``amount`` measures per command, and how much to end."""

    kind: str
    used: int
    limit: int
    required: float
    amount: Callable[[_Usage], int]
    verb: str
    situation: str
    unit: Callable[[int], str]


class Watchdog:
    """Watch the sandbox and end the command that would take it down; see the module.

    ``spawned`` reports each command as it is spawned. ``memory`` are the sources memory
    is read from and ``pids`` the cgroup's process limit (``for_this_sandbox`` finds both). ``protected`` names processes besides this
    one and PID 1 that are never signalled or counted to a command, such as the
    executor's agent-namespace holder and init. ``kill`` signals one process by PID
    and start time.
    """

    def __init__(
        self,
        limits: WatchdogLimits,
        spawned: SpawnedCommands,
        *,
        memory: Iterable[_MemorySource] = (),
        pids: PidsLimit | None = None,
        protected: Callable[[], Iterable[int]] = tuple,
        proc_root: str = "/proc",
        kill: Callable[[int, str], None] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.limits = limits
        self._spawned = spawned
        self._protected_extra = protected
        self._proc_root = proc_root
        self._kill = kill or (lambda pid, start: signal_process(pid, start, proc_root=proc_root))
        self._log = log or _log
        self._memory = list(memory)
        self._pids = pids
        # Each process seen in a command's tree, by PID and start time, until it exits.
        self._owners: dict[tuple[int, str], _CommandRecord] = {}
        # Each command, by the session its process leads, until that process has exited
        # and no process is left in the session.
        self._commands: dict[int, _Spawned] = {}
        self._scanned_at = float("-inf")
        # When memory no command holds enough of was last weighed: reading what each holds
        # is costly, so a lasting breach of that kind is weighed again once a second.
        self._weighed_at = float("-inf")
        # The breaches no command could be ended for, each reported once while it lasts.
        self._unowned: set[str] = set()
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None
        readings = [usage for source in self._memory if (usage := source.read()) is not None]
        if readings:
            read = "; ".join(
                f"{usage.source}: {_mib(usage.used)} of {_mib(usage.limit)} MiB"
                for usage in readings
            )
            self._log(
                f"memory watchdog on, ends a command above {limits.memory_percent:g}% ({read})"
            )
        else:
            self._log("memory watchdog off: no memory limit could be read")
        self.max_tasks: int | None = None
        if not _proc_entries(proc_root):
            self._log("process watchdog off: no processes could be read")
            return
        self.max_tasks = limits.max_processes
        if pids is not None:
            baseline = sum(process.threads for process in process_table(proc_root).values())
            room = pids.limit - max(pids.limit // 8, baseline + _SIDECAR_THREAD_HEADROOM)
            if room <= baseline:
                self.max_tasks = None
                self._log(
                    f"process watchdog off: the cgroup's limit of {pids.limit} tasks leaves no"
                    f" room beyond the {baseline} this sandbox runs before any command"
                )
                return
            self.max_tasks = min(self.max_tasks, room)
        self._log(f"process watchdog on: ends a command above {self.max_tasks} tasks")

    @classmethod
    def for_this_sandbox(
        cls,
        limits: WatchdogLimits,
        spawned: SpawnedCommands,
        *,
        protected: Callable[[], Iterable[int]] = tuple,
    ) -> Watchdog:
        """A watchdog over the memory and process limits this process's cgroups expose."""
        return cls(limits, spawned, memory=memory_sources(), pids=pids_limit(), protected=protected)

    def start(self) -> Watchdog:
        self._thread = threading.Thread(target=self._watch, name="cayu-watchdog", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stopped.set()
        if self._thread is not None:
            self._thread.join(timeout=_END_SECONDS + _SETTLE_SECONDS + self.limits.interval_s)

    def _watch(self) -> None:
        while not self._stopped.wait(self.limits.interval_s):
            try:
                self.check()
            except Exception as exc:  # A failed check must not end the watchdog.
                self._log(f"watchdog check failed: {type(exc).__name__}: {exc}")

    def check(self) -> list[dict[str, Any]]:
        """One check: end the commands one breach calls for, and return their ``ended_by``."""
        scanned: tuple[list[_Usage], int] | None = None
        memory = read_memory(self._memory)
        threshold = None if memory is None else memory.limit * self.limits.memory_percent / 100
        over_memory = memory is not None and threshold is not None and memory.used > threshold
        now = time.monotonic()
        if (
            memory is not None
            and threshold is not None
            and over_memory
            and (MEMORY_WATCHDOG not in self._unowned or now - self._weighed_at >= 1)
        ):
            self._weighed_at = now
            scanned = self._scan()
            required = max(memory.used - threshold, memory.used * _MINIMUM_SHARE)
            # RSS is an upper bound of what each holds; only when it could cover the breach
            # is the proportional figure read. Below it, RSS shows how far short it falls.
            weigh = sum(item.rss_bytes for item in scanned[0]) >= required
            for item in scanned[0]:
                item.memory_bytes = self._memory_held(item) if weigh else item.rss_bytes
            ended = self._breach(
                scanned[0],
                _Breach(
                    kind=MEMORY_WATCHDOG,
                    used=_mib(memory.used),
                    limit=_mib(memory.limit),
                    required=required,
                    amount=lambda item: item.memory_bytes,
                    verb="used",
                    situation=(
                        f"using {_mib(memory.used)} MiB of its {_mib(memory.limit)} MiB"
                        " memory limit"
                    ),
                    # No command holds more than the sandbox uses: a larger sum counted pages its
                    # processes share once for each, as gVisor's figures do. It still ranks the
                    # commands, so the largest is ended.
                    unit=lambda amount: f"{_mib(min(amount, memory.used))} MiB",
                ),
            )
            if ended:
                self._settle(threshold)
                return ended
        elif not over_memory:
            self._unowned.discard(MEMORY_WATCHDOG)
        # A memory breach that ended nothing still leaves the task limit to check.
        if (
            scanned is None
            and not self._over_tasks()
            and time.monotonic() - self._scanned_at < _PROCESS_SCAN_SECONDS
        ):
            return []
        usage, tasks = self._scan() if scanned is None else scanned
        if self.max_tasks is None or tasks <= self.max_tasks:
            self._unowned.discard(PROCESS_WATCHDOG)
            return []
        return self._breach(
            usage,
            _Breach(
                kind=PROCESS_WATCHDOG,
                used=tasks,
                limit=self.max_tasks,
                required=max(tasks - self.max_tasks, tasks * _MINIMUM_SHARE),
                amount=lambda item: item.tasks,
                verb="started",
                situation=(
                    f"running {tasks} processes and threads, above its limit of {self.max_tasks}"
                ),
                unit=str,
            ),
        )

    def _over_tasks(self) -> bool:
        """Whether a cheap count says the task limit may be exceeded.

        ``pids.current`` counts threads; without it /proc's entries count processes
        only, and the full read, at least once a second, counts the threads.
        """
        if self.max_tasks is None:
            return False
        tasks = None if self._pids is None else self._pids.tasks()
        return (_proc_entries(self._proc_root) if tasks is None else tasks) > self.max_tasks

    def _scan(self) -> tuple[list[_Usage], int]:
        """What each command holds, and the tasks running in all, zombies included."""
        self._scanned_at = time.monotonic()
        table = process_table(self._proc_root)
        attributed, running = self._attribute(table, self._protected())
        usage: dict[int, _Usage] = {}
        for pid, record in attributed.items():
            process = table[pid]
            entry = usage.setdefault(
                id(record), _Usage(record=record, running=id(record) in running)
            )
            entry.rss_bytes += process.rss_bytes
            entry.tasks += process.threads
            if not process.zombie:
                entry.members.append(process.key)
        return list(usage.values()), sum(process.threads for process in table.values())

    def _memory_held(self, usage: _Usage) -> int:
        """What a command's live processes hold, shared pages counted in proportion."""
        held = 0
        for pid, _start in usage.members:
            amount = memory_held(pid, proc_root=self._proc_root)
            if amount is None:
                # Neither smaps_rollup nor statm: RSS, which may count shared pages twice.
                return usage.rss_bytes
            held += amount
        return held

    def _breach(self, usage: list[_Usage], breach: _Breach) -> list[dict[str, Any]]:
        """End the command holding the most, if it holds what ``breach`` requires; else
        the largest few whose holdings together do; else report the breach and end none."""
        largest = sorted(
            (item for item in usage if breach.amount(item) > 0), key=breach.amount, reverse=True
        )
        chosen: list[_Usage] = []
        held = 0
        for item in largest:
            chosen.append(item)
            held += breach.amount(item)
            if held >= breach.required:
                break
        if held < breach.required:
            most = breach.unit(breach.amount(largest[0])) if largest else "nothing"
            self._unowned_breach(
                breach.kind,
                f"the sandbox is {breach.situation}, but no command holds a share of it worth"
                f" ending (the most any holds is {most})",
            )
            return []
        ended = []
        for item in chosen:
            amount = breach.unit(breach.amount(item))
            share = (
                f"which {breach.verb} the most ({amount}), was ended"
                if len(chosen) == 1
                else f"which {breach.verb} {amount}, was ended with {len(chosen) - 1} other"
                f" command{'s' if len(chosen) > 2 else ''}"
            )
            ended_by = {
                "kind": breach.kind,
                "reason": (
                    f"the sandbox was {breach.situation}, so this command, {share}"
                    " to keep the sandbox running"
                ),
                "used": breach.used,
                "limit": breach.limit,
            }
            ended.append(self._end(item, ended_by))
        return ended

    def _unowned_breach(self, kind: str, message: str) -> None:
        """Report, once while it lasts, a breach no command can be ended for."""
        if kind not in self._unowned:
            self._unowned.add(kind)
            self._log(f"{kind}: {message}")

    def _protected(self) -> set[int]:
        return {os.getpid(), 1, *self._protected_extra()}

    def _attribute(
        self, table: dict[int, _Process], protected: set[int]
    ) -> tuple[dict[int, _CommandRecord], set[int]]:
        """Each process's command, for processes that belong to one, and the identities
        of the commands whose own process still runs.

        Every process in a command's session is the command's, recorded when it was
        spawned, so it doesn't matter how soon the command's own process exits. A process
        also keeps the command it was first counted to until it exits, so one that left
        the session (a daemon) is still the command's.
        """
        for spawned in self._spawned.take():
            self._commands[getattr(spawned.process, "pid", -1)] = spawned
        running = {
            id(spawned.record)
            for spawned in self._commands.values()
            if spawned.process.poll() is None
        }
        live = {process.key for process in table.values()}
        self._owners = {key: record for key, record in self._owners.items() if key in live}
        in_use = {process.session for process in table.values()}
        for session, spawned in list(self._commands.items()):
            leader = table.get(session)
            # The kernel keeps a session's ID from being reused while anything is in it; a
            # new leader with that ID is another session.
            replaced = (
                leader is not None and leader.session == session and leader.start != spawned.start
            )
            finished = id(spawned.record) not in running and session not in in_use
            if replaced or finished or session in protected:
                del self._commands[session]
        owners: dict[int, _CommandRecord | None] = {}

        def owner(pid: int) -> _CommandRecord | None:
            # Iterative, so a deep tree cannot exhaust the interpreter's stack.
            chain: list[int] = []
            current: int | None = pid
            found: _CommandRecord | None = None
            while current is not None and current not in owners:
                process = table.get(current)
                if process is None or current in protected:
                    break
                chain.append(current)
                found = self._owners.get(process.key)
                if found is None and process.session in self._commands:
                    found = self._commands[process.session].record
                if found is not None:
                    break
                current = process.ppid
            else:
                if current is not None:
                    found = owners[current]
            for member in chain:
                owners[member] = found
            return found

        for pid in table:
            owner(pid)
        attributed = {pid: record for pid, record in owners.items() if record is not None}
        for pid, record in attributed.items():
            self._owners[table[pid].key] = record
        return attributed, running

    def _end(self, chosen: _Usage, ended_by: dict[str, Any]) -> dict[str, Any]:
        """SIGKILL every process of ``chosen``'s command until none is left.

        A running command's ``ended_by`` is recorded just before the first signal, so its
        result, which is read only once it exits, always carries it. A command that
        already finished keeps its result; its leftover processes are ended all the same.
        """
        record = chosen.record
        self._unowned.discard(ended_by["kind"])
        if chosen.running:
            record.ended_by = ended_by
            self._log(f"ending command {record.command_id}: {ended_by['reason']}")
        else:
            self._log(f"ending what command {record.command_id} left running: {ended_by['reason']}")
        protected = self._protected()
        deadline = time.monotonic() + _END_SECONDS
        members = chosen.members
        while members:
            if record.namespace_init is not None and record.namespace_init[0] not in protected:
                self._signal(*record.namespace_init)
            for pid, start in members:
                self._signal(pid, start)
            if time.monotonic() >= deadline:
                self._log(
                    f"command {record.command_id} still had processes after {_END_SECONDS:g}s"
                )
                break
            time.sleep(_END_PASS_SECONDS)
            table = process_table(self._proc_root)
            attributed, _running = self._attribute(table, protected)
            members = [
                table[pid].key
                for pid, owner in attributed.items()
                if owner is record and not table[pid].zombie
            ]
        return ended_by

    def _signal(self, pid: int, start: str) -> None:
        """Signal one process; a failure is logged, and the others are still signalled."""
        try:
            self._kill(pid, start)
        except OSError as exc:
            self._log(f"could not signal process {pid}: {exc}")

    def _settle(self, threshold: float) -> None:
        """Wait, a bounded time, for ended commands' memory to be freed.

        It stops early when the task count is over its limit, so a fork bomb started
        meanwhile is handled by the next check instead of waiting out the settling.
        """
        deadline = time.monotonic() + _SETTLE_SECONDS
        while time.monotonic() < deadline:
            memory = read_memory(self._memory)
            if memory is None or memory.used <= threshold or self._over_tasks():
                return
            time.sleep(_END_PASS_SECONDS)


def _mib(value: float) -> int:
    return int(value) // _MIB


def _log(message: str) -> None:
    print(f"cayu watchdog: {message}", file=sys.stderr, flush=True)
