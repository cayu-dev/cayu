"""The sidecar's sandbox watchdog: what it reads, which command it ends, and what it reports.

Reading and choosing run against a fake ``/proc`` and cgroup tree everywhere. Ending
real commands, in the Lambda-mode supervisor and through the Kubernetes-mode
executor, needs Linux's ``/proc``; those tests skip elsewhere.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from examples.aws.lambda_microvm_sidecar import executor as executor_module
from examples.aws.lambda_microvm_sidecar import watchdog as watchdog_module
from examples.aws.lambda_microvm_sidecar.remote_processes import RemoteProcesses
from examples.aws.lambda_microvm_sidecar.supervisor import (
    CommandSupervisor,
    LocalProcesses,
    _CommandRecord,
)
from examples.aws.lambda_microvm_sidecar.watchdog import (
    MEMORY_WATCHDOG,
    PROCESS_WATCHDOG,
    MemoryUsage,
    PidsLimit,
    SpawnedCommands,
    Watchdog,
    WatchdogLimits,
    memory_held,
    memory_sources,
    pids_limit,
    process_table,
    read_memory,
    signal_process,
)
from tests.runners.sidecar_executor_harness import InProcessExecutor

_MIB = 1024 * 1024
_linux_proc = pytest.mark.skipif(sys.platform != "linux", reason="the watchdog reads Linux /proc")


class _Memory:
    """A memory source whose reading a test sets."""

    def __init__(self, used_mib: int = 0, limit_mib: int = 1000) -> None:
        self.used = used_mib * _MIB
        self.limit = limit_mib * _MIB
        self.source = "test"

    def read(self) -> MemoryUsage:
        return MemoryUsage(self.used, self.limit, self.source)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")


def _stat(
    pid: int,
    ppid: int,
    session: int,
    *,
    rss_pages: int = 0,
    flags: int = 0,
    threads: int = 1,
    start: int | None = None,
) -> str:
    # Fields 3 to 24 of /proc/PID/stat; tty_nr and tpgid may be negative.
    fields: list[object] = ["S", ppid, session, session, 0, -1, flags, *[0] * 10, threads, 0]
    fields += [1000 + pid if start is None else start, 0, rss_pages]
    return f"{pid} (name with ) and space) " + " ".join(str(value) for value in fields) + "\n"


class _FakeProc:
    """A fake ``/proc`` whose processes the watchdog's ``kill`` removes."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.killed: list[int] = []

    def add(
        self,
        pid: int,
        ppid: int,
        session: int,
        *,
        rss_mib: int = 0,
        flags: int = 0,
        threads: int = 1,
        start: int | None = None,
        state: str = "S",
        pss_mib: int | None = None,
    ) -> None:
        pages = rss_mib * _MIB // os.sysconf("SC_PAGE_SIZE")
        stat = _stat(pid, ppid, session, rss_pages=pages, flags=flags, threads=threads, start=start)
        _write(self.root / str(pid) / "stat", stat.replace(") S ", f") {state} ", 1))
        if pss_mib is not None:
            _write(
                self.root / str(pid) / "smaps_rollup",
                f"Rss: {rss_mib * 1024} kB\nPss: {pss_mib * 1024} kB\n",
            )

    def remove(self, pid: int) -> None:
        for entry in (self.root / str(pid)).iterdir():
            entry.unlink()
        (self.root / str(pid)).rmdir()

    def kill(self, pid: int, start: str) -> None:
        current = process_table(str(self.root)).get(pid)
        if current is not None and current.start == start:
            self.killed.append(pid)
            self.remove(pid)


@dataclass
class _Process:
    pid: int
    returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode


def _command(command_id: str, pid: int) -> tuple[_CommandRecord, _Process]:
    return _CommandRecord(command_id=command_id, payload_fingerprint=None), _Process(pid)


def _spawned(proc: _FakeProc, commands: list[tuple[_CommandRecord, _Process]]) -> SpawnedCommands:
    spawned = SpawnedCommands(proc_root=str(proc.root))
    for record, process in commands:
        spawned.add(record, process)
    return spawned


def _watchdog(
    proc: _FakeProc,
    commands: list[tuple[_CommandRecord, _Process]],
    memory: _Memory,
    **limits: Any,
) -> tuple[Watchdog, list[str]]:
    messages: list[str] = []
    watchdog = Watchdog(
        WatchdogLimits(**limits),
        _spawned(proc, commands),
        memory=[memory],  # type: ignore[list-item]
        proc_root=str(proc.root),
        kill=proc.kill,
        log=messages.append,
    )
    return watchdog, messages


def test_limits_come_from_the_environment_with_safe_defaults() -> None:
    assert WatchdogLimits.from_environment({}) == WatchdogLimits(90.0, 2048, 0.2)
    assert WatchdogLimits.from_environment(
        {
            "CAYU_SANDBOX_WATCHDOG_MEMORY_PERCENT": "85.5",
            "CAYU_SANDBOX_WATCHDOG_MAX_PROCESSES": "512",
            "CAYU_SANDBOX_WATCHDOG_INTERVAL_SECONDS": "0.5",
        }
    ) == WatchdogLimits(85.5, 512, 0.5)
    assert WatchdogLimits.from_environment({"CAYU_SANDBOX_WATCHDOG": "off"}) is None
    for name, value in (
        ("CAYU_SANDBOX_WATCHDOG", "no"),
        ("CAYU_SANDBOX_WATCHDOG_MEMORY_PERCENT", "0"),
        ("CAYU_SANDBOX_WATCHDOG_MEMORY_PERCENT", "101"),
        ("CAYU_SANDBOX_WATCHDOG_MEMORY_PERCENT", "ninety"),
        ("CAYU_SANDBOX_WATCHDOG_MAX_PROCESSES", "0"),
        ("CAYU_SANDBOX_WATCHDOG_MAX_PROCESSES", "-5"),
        ("CAYU_SANDBOX_WATCHDOG_INTERVAL_SECONDS", "0"),
        ("CAYU_SANDBOX_WATCHDOG_INTERVAL_SECONDS", "2"),
    ):
        with pytest.raises(ValueError, match="CAYU_SANDBOX_WATCHDOG"):
            WatchdogLimits.from_environment({name: value})


def test_cgroup_v2_counts_the_working_set_against_the_lowest_limit(tmp_path: Path) -> None:
    proc, cgroup = tmp_path / "proc", tmp_path / "cgroup"
    _write(proc / "self" / "cgroup", "0::/pod/agent\n")
    _write(cgroup / "pod" / "memory.max", f"{4096 * _MIB}\n")
    _write(cgroup / "pod" / "memory.current", f"{3000 * _MIB}\n")
    _write(cgroup / "pod" / "agent" / "memory.max", f"{3584 * _MIB}\n")
    _write(cgroup / "pod" / "agent" / "memory.current", f"{3000 * _MIB}\n")
    _write(
        cgroup / "pod" / "agent" / "memory.stat",
        f"anon {2000 * _MIB}\ninactive_file {500 * _MIB}\nactive_file 0\n",
    )

    sources = memory_sources(proc_root=str(proc), cgroup_root=str(cgroup))

    assert read_memory(sources) == MemoryUsage(
        2500 * _MIB, 3584 * _MIB, f"cgroup v2 {cgroup / 'pod' / 'agent'}"
    )


def test_cgroup_v1_and_meminfo_are_read_and_the_closest_to_its_limit_counts(
    tmp_path: Path,
) -> None:
    proc, cgroup = tmp_path / "proc", tmp_path / "cgroup"
    _write(proc / "self" / "cgroup", "4:memory:/\n3:cpu,cpuacct:/\n")
    _write(cgroup / "memory" / "memory.limit_in_bytes", f"{2048 * _MIB}\n")
    _write(cgroup / "memory" / "memory.usage_in_bytes", f"{1200 * _MIB}\n")
    _write(cgroup / "memory" / "memory.stat", f"total_inactive_file {200 * _MIB}\n")
    # As gVisor's: within the cgroup's limit, and counting memory the cgroup doesn't.
    _write(proc / "meminfo", "MemTotal: 2097152 kB\nMemFree: 100 kB\nMemAvailable: 204800 kB\n")

    sources = memory_sources(proc_root=str(proc), cgroup_root=str(cgroup))

    assert [usage.used // _MIB for usage in (source.read() for source in sources)] == [1000, 1848]
    assert read_memory(sources) == MemoryUsage(1848 * _MIB, 2048 * _MIB, str(proc / "meminfo"))


def test_a_meminfo_larger_than_the_cgroup_limit_is_the_hosts_and_is_left_out(
    tmp_path: Path,
) -> None:
    proc, cgroup = tmp_path / "proc", tmp_path / "cgroup"
    _write(proc / "self" / "cgroup", "0::/\n")
    _write(cgroup / "memory.max", f"{512 * _MIB}\n")
    _write(cgroup / "memory.current", f"{100 * _MIB}\n")
    _write(proc / "meminfo", "MemTotal: 16777216 kB\nMemAvailable: 1048576 kB\n")

    sources = memory_sources(proc_root=str(proc), cgroup_root=str(cgroup))

    assert read_memory(sources) == MemoryUsage(100 * _MIB, 512 * _MIB, f"cgroup v2 {cgroup}")


def test_unlimited_cgroups_leave_only_meminfo(tmp_path: Path) -> None:
    proc, cgroup = tmp_path / "proc", tmp_path / "cgroup"
    _write(proc / "self" / "cgroup", "0::/\n5:memory:/\n")
    _write(cgroup / "memory.max", "max\n")
    _write(cgroup / "memory.current", "100\n")
    _write(cgroup / "memory" / "memory.limit_in_bytes", "9223372036854771712\n")
    _write(cgroup / "memory" / "memory.usage_in_bytes", "100\n")
    _write(proc / "meminfo", "MemTotal: 1048576 kB\nMemAvailable: 524288 kB\n")

    sources = memory_sources(proc_root=str(proc), cgroup_root=str(cgroup))

    assert [source.source for source in sources] == [str(proc / "meminfo")]


def test_without_a_readable_limit_the_memory_watchdog_is_off(
    tmp_path: Path,
) -> None:
    proc = _FakeProc(tmp_path / "proc")
    proc.add(10, 1, 10, rss_mib=900)
    commands = [_command("hog", 10)]
    messages: list[str] = []

    watchdog = Watchdog(
        WatchdogLimits(),
        _spawned(proc, commands),
        proc_root=str(proc.root),
        kill=proc.kill,
        log=messages.append,
    )

    assert "memory watchdog off: no memory limit could be read" in messages
    assert watchdog.check() == []
    assert proc.killed == []


def test_the_process_table_skips_kernel_threads_and_reads_negative_fields(tmp_path: Path) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(1, 0, 1)
    proc.add(2, 0, 0, flags=0x00200000)
    proc.add(7, 1, 7, rss_mib=3)
    _write(tmp_path / "self" / "stat", "not a process")
    _write(tmp_path / "8" / "stat", "8 (truncated")

    table = process_table(str(tmp_path))

    assert sorted(table) == [1, 7]
    assert (table[7].ppid, table[7].session, table[7].rss_bytes) == (1, 7, 3 * _MIB)


def test_memory_above_the_limit_ends_the_command_using_the_most(
    tmp_path: Path,
) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(1, 0, 1, rss_mib=50)  # the executor or supervisor
    proc.add(5, 1, 5, rss_mib=2000)  # not a command's: never ended
    proc.add(100, 1, 100, rss_mib=10)  # the hog's root
    proc.add(101, 100, 100, rss_mib=400)
    proc.add(102, 1, 100, rss_mib=400)  # reparented, still in the hog's session
    proc.add(200, 1, 200, rss_mib=600)  # the other command's root
    hog, other = _command("hog", 100), _command("other", 200)
    memory = _Memory(used_mib=950, limit_mib=1000)
    watchdog, messages = _watchdog(proc, [hog, other], memory)

    [ended_by] = watchdog.check()

    assert ended_by == {
        "kind": MEMORY_WATCHDOG,
        "reason": (
            "the sandbox was using 950 MiB of its 1000 MiB memory limit, so this command, "
            "which used the most (810 MiB), was ended to keep the sandbox running"
        ),
        "used": 950,
        "limit": 1000,
    }
    assert hog[0].ended_by == ended_by
    assert other[0].ended_by is None
    assert sorted(proc.killed) == [100, 101, 102]
    assert any(message.startswith("ending command hog:") for message in messages)


def test_the_largest_command_is_ended_and_never_said_to_use_more_than_the_sandbox(
    tmp_path: Path,
) -> None:
    # As under gVisor: no smaps_rollup, and a statm that gives 0 shared pages, so the memory
    # forked workers share is counted once for each. Both commands add up to more than is in use.
    proc = _FakeProc(tmp_path)
    for root, rss_mib in ((100, 250), (200, 600)):
        pages = rss_mib * _MIB // os.sysconf("SC_PAGE_SIZE")
        for pid in range(root, root + 4):
            proc.add(pid, 1 if pid == root else root, root, rss_mib=rss_mib)
            _write(tmp_path / str(pid) / "statm", f"{pages * 2} {pages} 0 0 0 0 0\n")
    memory = _Memory(used_mib=950, limit_mib=1000)
    commands = [_command("smaller", 100), _command("larger", 200)]
    watchdog, _messages = _watchdog(proc, commands, memory)

    [ended_by] = watchdog.check()

    assert "which used the most (950 MiB)" in ended_by["reason"]
    assert sorted(proc.killed) == [200, 201, 202, 203]
    assert commands[0][0].ended_by is None


def test_memory_at_or_below_the_limit_ends_nothing(
    tmp_path: Path,
) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(100, 1, 100, rss_mib=800)
    memory = _Memory(used_mib=900, limit_mib=1000)
    watchdog, _messages = _watchdog(proc, [_command("hog", 100)], memory)

    assert watchdog.check() == []
    assert proc.killed == []


def test_a_process_keeps_its_command_after_it_leaves_the_tree_and_session(
    tmp_path: Path,
) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(100, 1, 100, rss_mib=10)
    proc.add(101, 100, 100, rss_mib=10)
    proc.add(102, 101, 102, rss_mib=500)  # setsid, still under the command
    proc.add(200, 1, 200, rss_mib=300)
    hog, other = _command("hog", 100), _command("other", 200)
    memory = _Memory(used_mib=100, limit_mib=1000)
    watchdog, _messages = _watchdog(proc, [hog, other], memory)
    assert watchdog.check() == []
    # Its parent exits: the daemon is reparented to the init in a session of its own.
    proc.remove(101)
    proc.add(102, 1, 102, rss_mib=500)
    proc.killed.clear()
    memory.used = 950 * _MIB

    [ended_by] = watchdog.check()

    assert hog[0].ended_by == ended_by
    assert sorted(proc.killed) == [100, 102]


def test_too_many_processes_end_the_command_that_started_the_most(
    tmp_path: Path,
) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(1, 0, 1)
    proc.add(100, 1, 100, rss_mib=900)  # large, but one process
    proc.add(200, 1, 200, rss_mib=1)
    for pid in range(201, 210):
        proc.add(pid, 200, 200, rss_mib=1)
    big, bomb = _command("big", 100), _command("bomb", 200)
    watchdog, _messages = _watchdog(proc, [big, bomb], _Memory(), max_processes=10)

    [ended_by] = watchdog.check()

    assert ended_by["kind"] == PROCESS_WATCHDOG
    assert (ended_by["used"], ended_by["limit"]) == (12, 10)
    assert "which started the most (10)" in ended_by["reason"]
    assert bomb[0].ended_by == ended_by and big[0].ended_by is None
    assert sorted(proc.killed) == list(range(200, 210))


def test_unknown_and_the_watchdogs_own_processes_are_never_ended(
    tmp_path: Path,
) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(1, 0, 1, rss_mib=900)
    proc.add(os.getpid(), 1, os.getpid(), rss_mib=900)
    proc.add(100, 1, 100, rss_mib=900)  # spawned by nothing the watchdog was told of
    # A command whose session or parent is a protected process gains nothing from it.
    protected = _command("protected", 1)
    memory = _Memory(used_mib=990, limit_mib=1000)
    watchdog, messages = _watchdog(proc, [protected], memory)

    assert watchdog.check() == []
    assert proc.killed == []
    assert any("no command holds a share of it worth ending" in message for message in messages)


def test_an_interactive_commands_namespace_init_is_killed(
    tmp_path: Path,
) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(100, 1, 100)
    proc.add(101, 100, 100)
    proc.add(102, 101, 100, rss_mib=900)
    interactive = _command("shell", 100)
    interactive[0].process_tree = "pid_namespace"
    interactive[0].namespace_init = (101, "1101")
    watchdog, _messages = _watchdog(proc, [interactive], _Memory(used_mib=990, limit_mib=1000))

    assert len(watchdog.check()) == 1
    assert proc.killed[0] == 101
    assert sorted(proc.killed) == [100, 101, 102]


def test_memory_no_command_holds_ends_nothing_and_is_reported_once(tmp_path: Path) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(100, 1, 100, rss_mib=20)  # a small command; a tmpfs holds the rest
    small = _command("small", 100)
    memory = _Memory(used_mib=950, limit_mib=1000)
    watchdog, messages = _watchdog(proc, [small], memory)

    assert watchdog.check() == []
    assert watchdog.check() == []

    assert proc.killed == [] and small[0].ended_by is None
    reported = [message for message in messages if "worth ending" in message]
    assert len(reported) == 1
    assert "the most any holds is 20 MiB" in reported[0]


def test_a_daemon_that_outlives_its_command_is_still_its_commands(tmp_path: Path) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(100, 1, 100, rss_mib=10)
    proc.add(102, 100, 102, rss_mib=10)  # setsid and detached
    hog, process = _command("hog", 100)
    memory = _Memory(used_mib=100, limit_mib=1000)
    watchdog, messages = _watchdog(proc, [(hog, process)], memory)
    assert watchdog.check() == []
    # The command exits and is reaped; its daemon is reparented and grows.
    process.returncode = 0
    proc.remove(100)
    proc.add(102, 1, 102, rss_mib=800)
    memory.used = 950 * _MIB

    [ended_by] = watchdog.check()

    assert ended_by["kind"] == MEMORY_WATCHDOG
    assert proc.killed == [102]
    # The command's result was already read; it is left as it was.
    assert hog.ended_by is None
    assert any(message.startswith("ending what command hog left running") for message in messages)


def test_a_recycled_pid_is_never_counted_to_or_ended_with_an_old_command(tmp_path: Path) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(100, 1, 100, rss_mib=10)
    hog, process = _command("hog", 100)
    memory = _Memory(used_mib=100, limit_mib=1000)
    watchdog, _messages = _watchdog(proc, [(hog, process)], memory)
    assert watchdog.check() == []
    process.returncode = 0
    proc.remove(100)
    # Another process gets PID 100, leading a session of its own.
    proc.add(100, 1, 100, rss_mib=900, start=5000)
    memory.used = 950 * _MIB

    assert watchdog.check() == []
    assert proc.killed == []


def test_a_signal_needs_the_start_time_the_watchdog_saw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(100, 1, 100)
    signalled: list[int] = []

    def no_pidfd(_pid: int) -> int:
        raise OSError(38, "pidfd_open is not supported")

    monkeypatch.setattr(watchdog_module.os, "pidfd_open", no_pidfd, raising=False)
    monkeypatch.setattr(watchdog_module.os, "kill", lambda pid, _number: signalled.append(pid))

    signal_process(100, "999", proc_root=str(proc.root))
    assert signalled == []
    signal_process(100, "1100", proc_root=str(proc.root))
    assert signalled == [100]


def test_threads_count_toward_the_process_limit(tmp_path: Path) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(1, 0, 1)
    proc.add(100, 1, 100, threads=40)
    proc.add(200, 1, 200, threads=2)
    threaded, other = _command("threaded", 100), _command("other", 200)
    watchdog, _messages = _watchdog(proc, [threaded, other], _Memory(), max_processes=32)

    [ended_by] = watchdog.check()

    assert ended_by["kind"] == PROCESS_WATCHDOG
    assert (ended_by["used"], ended_by["limit"]) == (43, 32)
    assert proc.killed == [100] and other[0].ended_by is None


def test_the_process_limit_stays_below_the_cgroups_own(tmp_path: Path) -> None:
    proc, cgroup = tmp_path / "proc", tmp_path / "cgroup"
    _write(proc / "self" / "cgroup", "0::/pod\n")
    _write(cgroup / "pids.max", "max\n")
    _write(cgroup / "pids.current", "40\n")
    _write(cgroup / "pod" / "pids.max", "512\n")
    _write(cgroup / "pod" / "pids.current", "7\n")
    _FakeProc(proc).add(1, 0, 1, threads=5)  # the sidecar, before any command

    found = pids_limit(proc_root=str(proc), cgroup_root=str(cgroup))

    assert found is not None and (found.limit, found.tasks()) == (512, 7)

    def watchdog(limit: int, **limits: Any) -> Watchdog:
        pids = PidsLimit(limit, cgroup / "pod" / "pids.current")
        return Watchdog(
            WatchdogLimits(**limits),
            SpawnedCommands(),
            pids=pids,
            proc_root=str(proc),
            log=messages.append,
        )

    messages: list[str] = []
    # An eighth of the limit is kept free.
    assert watchdog(512).max_tasks == 448
    assert watchdog(512, max_processes=256).max_tasks == 256
    # A small limit keeps free what the sidecar runs plus room for its threads.
    assert watchdog(40).max_tasks == 40 - (5 + 16)
    # One with no room beyond the sidecar's own tasks turns the process watchdog off.
    off = watchdog(24)
    assert off.max_tasks is None
    assert "process watchdog off: the cgroup's limit of 24 tasks leaves no room" in messages[-1]
    _write(cgroup / "pod" / "pids.current", "100\n")
    assert off.check() == []


def test_extra_protected_processes_are_never_ended(tmp_path: Path) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(50, 1, 50, rss_mib=10)  # an agent namespace's init
    proc.add(100, 50, 100, rss_mib=900)
    command = _command("hog", 50)  # wrongly claims the init as its leader
    messages: list[str] = []
    watchdog = Watchdog(
        WatchdogLimits(),
        _spawned(proc, [command]),
        memory=[_Memory(used_mib=990, limit_mib=1000)],  # type: ignore[list-item]
        protected=lambda: (50,),
        proc_root=str(proc.root),
        kill=proc.kill,
        log=messages.append,
    )

    assert watchdog.check() == []
    assert proc.killed == []


def test_a_failing_check_does_not_stop_the_watchdog() -> None:
    class _Failing(_Memory):
        def read(self) -> MemoryUsage:
            raise OSError("cgroup gone")

    messages: list[str] = []
    watchdog = Watchdog(
        WatchdogLimits(interval_s=0.05),
        SpawnedCommands(),
        memory=[],
        log=messages.append,
    )
    # Memory that can no longer be read fails every check after start.
    watchdog._memory = [_Failing()]  # type: ignore[list-item]
    watchdog.start()
    deadline = time.monotonic() + 5
    while sum("watchdog check failed: OSError" in message for message in messages) < 2:
        assert time.monotonic() < deadline, messages
        time.sleep(0.02)
    assert watchdog._thread is not None and watchdog._thread.is_alive()
    watchdog.stop()
    assert not watchdog._thread.is_alive()


def test_the_executor_keeps_serving_when_no_thread_can_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served = InProcessExecutor(tmp_path)
    refused: list[bool] = []

    class _Thread(threading.Thread):
        def start(self) -> None:
            if not refused:
                refused.append(True)
                raise RuntimeError("can't start new thread")
            super().start()

    monkeypatch.setattr(executor_module, "threading", SimpleNamespace(Thread=_Thread))
    try:
        answer = served.client().call("hello")
    finally:
        served.close()

    assert refused == [True]
    assert answer["protocol_version"] == 1


def test_one_command_holding_enough_is_ended_alone(tmp_path: Path) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(100, 1, 100, rss_mib=450)
    proc.add(200, 1, 200, rss_mib=450)
    first, second = _command("first", 100), _command("second", 200)
    # 90% in use against a 50% threshold: each holds more than the 40% over it.
    watchdog, _messages = _watchdog(
        proc, [first, second], _Memory(used_mib=900, limit_mib=1000), memory_percent=50
    )

    [ended_by] = watchdog.check()

    assert "which used the most (450 MiB), was ended to keep" in ended_by["reason"]
    assert len(proc.killed) == 1


def test_many_small_commands_together_are_ended_largest_first(tmp_path: Path) -> None:
    proc = _FakeProc(tmp_path)
    commands = []
    for index in range(11):
        pid = 100 + index
        proc.add(pid, 1, pid, rss_mib=80 + index)  # each under a tenth of what is in use
        commands.append(_command(f"c{index}", pid))
    watchdog, _messages = _watchdog(proc, commands, _Memory(used_mib=950, limit_mib=1000))

    ended = watchdog.check()

    # 95 MiB must be ended: the two largest hold 90 and 89.
    assert sorted(proc.killed) == [109, 110]
    assert [record.ended_by for record, _process in commands[9:]] == list(reversed(ended))
    assert all(record.ended_by is None for record, _process in commands[:9])
    assert "which used 90 MiB, was ended with 1 other command to keep" in ended[0]["reason"]


def test_a_failing_signal_still_signals_the_rest_and_records_why(tmp_path: Path) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(100, 1, 100, rss_mib=500)
    proc.add(101, 100, 100, rss_mib=400)
    hog = _command("hog", 100)
    messages: list[str] = []
    failed: list[int] = []

    def kill(pid: int, start: str) -> None:
        if pid == 100 and not failed:
            failed.append(pid)
            raise OSError(22, "Invalid argument")
        proc.kill(pid, start)

    watchdog = Watchdog(
        WatchdogLimits(),
        _spawned(proc, [hog]),
        memory=[_Memory(used_mib=990, limit_mib=1000)],  # type: ignore[list-item]
        proc_root=str(proc.root),
        kill=kill,
        log=messages.append,
    )

    [ended_by] = watchdog.check()

    assert hog[0].ended_by == ended_by
    assert failed == [100] and sorted(proc.killed) == [100, 101]
    assert any("could not signal process 100" in message for message in messages)


def test_a_pidfd_that_cannot_signal_falls_back_to_kill_after_the_start_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(100, 1, 100)
    signalled: list[int] = []
    descriptor = os.open(os.devnull, os.O_RDONLY)

    def unsupported(_descriptor: int, _number: int) -> None:
        raise OSError(38, "Function not implemented")

    monkeypatch.setattr(
        watchdog_module.os, "pidfd_open", lambda _pid: os.dup(descriptor), raising=False
    )
    monkeypatch.setattr(watchdog_module.signal, "pidfd_send_signal", unsupported, raising=False)
    monkeypatch.setattr(watchdog_module.os, "kill", lambda pid, _number: signalled.append(pid))
    try:
        signal_process(100, "999", proc_root=str(proc.root))
        assert signalled == []
        signal_process(100, "1100", proc_root=str(proc.root))
        assert signalled == [100]
    finally:
        os.close(descriptor)


def test_a_fork_bomb_during_a_memory_settle_is_still_ended(tmp_path: Path) -> None:
    proc = _FakeProc(tmp_path / "proc")
    current = tmp_path / "pids.current"
    _write(current, "10\n")
    proc.add(1, 0, 1)
    proc.add(100, 1, 100, rss_mib=900)
    hog, bomb = _command("hog", 100), _command("bomb", 200)

    spawned = _spawned(proc, [hog])

    def kill(pid: int, start: str) -> None:
        proc.kill(pid, start)
        if pid == 100:
            # The bomb starts while the hog's memory has not been freed yet.
            proc.add(200, 1, 200)
            spawned.add(*bomb)
            for child in range(201, 300):
                proc.add(child, 200, 200)
            _write(current, "100\n")

    memory = _Memory(used_mib=990, limit_mib=1000)  # stays high: never freed in time
    watchdog = Watchdog(
        WatchdogLimits(max_processes=50),
        spawned,
        memory=[memory],  # type: ignore[list-item]
        pids=PidsLimit(4096, current),
        proc_root=str(proc.root),
        kill=kill,
        log=lambda _m: None,
    )

    started = time.monotonic()
    [ended_by] = watchdog.check()
    assert ended_by["kind"] == MEMORY_WATCHDOG
    # The settle stopped as soon as the tasks went over their limit.
    assert time.monotonic() - started < 1

    [ended_by] = watchdog.check()

    assert ended_by["kind"] == PROCESS_WATCHDOG and bomb[0].ended_by == ended_by
    assert sorted(proc.killed) == [100, *range(200, 300)]


def test_forked_workers_sharing_memory_are_weighed_by_what_they_hold(tmp_path: Path) -> None:
    proc = _FakeProc(tmp_path)
    # Eight workers forked from one parent: 100 MiB resident each, but 15 MiB their own.
    proc.add(100, 1, 100, rss_mib=100, pss_mib=15)
    for pid in range(101, 108):
        proc.add(pid, 100, 100, rss_mib=100, pss_mib=15)
    proc.add(200, 1, 200, rss_mib=300, pss_mib=300)
    workers, hog = _command("workers", 100), _command("hog", 200)
    watchdog, _messages = _watchdog(proc, [workers, hog], _Memory(used_mib=950, limit_mib=1000))

    [ended_by] = watchdog.check()

    assert hog[0].ended_by == ended_by and workers[0].ended_by is None
    assert "which used the most (300 MiB)" in ended_by["reason"]
    assert proc.killed == [200]


def test_memory_held_reads_pss_then_statm(tmp_path: Path) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(10, 1, 10, rss_mib=100, pss_mib=40)
    proc.add(11, 1, 11, rss_mib=100)
    page = os.sysconf("SC_PAGE_SIZE")
    _write(tmp_path / "11" / "statm", f"9999 {300 * _MIB // page} {100 * _MIB // page} 0 0 0 0\n")
    proc.add(12, 1, 12, rss_mib=100)

    assert memory_held(10, proc_root=str(tmp_path)) == 40 * _MIB
    assert memory_held(11, proc_root=str(tmp_path)) == 200 * _MIB
    assert memory_held(12, proc_root=str(tmp_path)) is None


def test_a_command_whose_own_process_exits_at_once_still_owns_its_session(tmp_path: Path) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(1, 0, 1)
    proc.add(100, 1, 100)
    bomb, leader = _command("bomb", 100)
    watchdog, _messages = _watchdog(proc, [(bomb, leader)], _Memory(), max_processes=20)
    # Before the watchdog first looks, the command's process starts its children and is reaped.
    for pid in range(101, 141):
        proc.add(pid, 1, 100)
    leader.returncode = 0
    proc.remove(100)

    [ended_by] = watchdog.check()

    assert ended_by["kind"] == PROCESS_WATCHDOG
    assert sorted(proc.killed) == list(range(101, 141))
    # Its result was already settled; it is left as it was.
    assert bomb.ended_by is None


def test_zombies_count_toward_their_command_and_its_parent_is_ended(tmp_path: Path) -> None:
    proc = _FakeProc(tmp_path)
    proc.add(1, 0, 1)
    proc.add(100, 1, 100)
    for pid in range(101, 301):
        proc.add(pid, 100, 100, state="Z")
    parent = _command("parent", 100)
    watchdog, _messages = _watchdog(proc, [parent], _Memory(), max_processes=100)

    [ended_by] = watchdog.check()

    assert ended_by["kind"] == PROCESS_WATCHDOG and ended_by["used"] == 202
    assert "which started the most (201)" in ended_by["reason"]
    # Only the parent is signalled; its zombies are reaped once an init adopts them.
    assert proc.killed == [100]


def _terminal(supervisor: CommandSupervisor, command_id: str, timeout_s: float = 15) -> dict:
    deadline = time.monotonic() + timeout_s
    while (result := supervisor.get(command_id))["state"] in {"accepted", "running"}:
        assert time.monotonic() < deadline, result
        time.sleep(0.01)
    return result


def _start(supervisor: CommandSupervisor, command_id: str, source: str, root: Path) -> None:
    supervisor.start(
        command_id,
        {"kind": "process", "argv": [sys.executable, "-c", source], "cwd": str(root)},
    )


# Holds 64 MiB, writes a marker once it has, then waits.
_HOG = "import sys, time; block = bytearray(64 << 20); print('held', flush=True); time.sleep(60)"
_SMALL = "import time; print('small', flush=True); time.sleep(60)"
# Forks 30 children that wait, then waits.
_FORKS = (
    "import os, time\n"
    "for _ in range(30):\n"
    "    if os.fork() == 0:\n"
    "        time.sleep(60)\n"
    "        os._exit(0)\n"
    "print('forked', flush=True)\n"
    "time.sleep(60)\n"
)


def _session(session: int) -> list[int]:
    """The live processes in a session; zombies wait for an init to reap them."""
    return [
        pid
        for pid, entry in process_table().items()
        if entry.session == session and not entry.zombie
    ]


def _sandbox_of(monkeypatch: pytest.MonkeyPatch, session: int) -> None:
    """Let the watchdog see only one session's processes, as in a sandbox running only it.

    The watchdog counts every task in its sandbox, and a command must hold a real share of
    them to be ended; on a test machine that would be every task the machine runs.
    """
    every_process = watchdog_module.process_table

    def table(proc_root: str = "/proc") -> dict[int, Any]:
        processes = every_process(proc_root).items()
        return {pid: entry for pid, entry in processes if entry.session == session}

    monkeypatch.setattr(watchdog_module, "process_table", table)


def _supervisor(root: Path) -> tuple[CommandSupervisor, SpawnedCommands]:
    spawned = SpawnedCommands()
    processes = LocalProcesses(spawned=spawned)
    return CommandSupervisor(root=root, processes=processes, cancel_timeout_s=2), spawned


def _leader(supervisor: CommandSupervisor, command_id: str) -> int:
    process = supervisor._records[command_id].process
    assert process is not None
    return process.pid  # type: ignore[attr-defined]


def _await_running(supervisor: CommandSupervisor, *command_ids: str) -> None:
    deadline = time.monotonic() + 15
    for command_id in command_ids:
        while supervisor.get(command_id)["state"] != "running":
            assert time.monotonic() < deadline
            time.sleep(0.01)


@_linux_proc
def test_the_lambda_supervisor_reports_the_command_its_watchdog_ended(tmp_path: Path) -> None:
    supervisor, spawned = _supervisor(tmp_path)
    _start(supervisor, "hog", _HOG, tmp_path)
    _start(supervisor, "small", _SMALL, tmp_path)
    _await_running(supervisor, "hog", "small")
    time.sleep(1)  # Both have allocated what they hold.
    # The hog's 64 MiB is a real share of 190 MiB in use; the small command's isn't.
    memory = _Memory(used_mib=190, limit_mib=200)
    watchdog = Watchdog(WatchdogLimits(), spawned, memory=[memory], log=lambda _m: None)

    [ended_by] = watchdog.check()

    result = _terminal(supervisor, "hog")
    assert result["exit_code"] == -signal.SIGKILL
    assert result["ended_by"] == ended_by
    assert ended_by["kind"] == MEMORY_WATCHDOG
    assert supervisor.get("small")["state"] == "running"
    supervisor.cancel("small")
    assert "ended_by" not in _terminal(supervisor, "small")


@_linux_proc
def test_the_process_watchdog_ends_every_process_of_a_forking_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    supervisor, spawned = _supervisor(tmp_path)
    _start(supervisor, "forks", _FORKS, tmp_path)
    _await_running(supervisor, "forks")
    root = _leader(supervisor, "forks")
    deadline = time.monotonic() + 15
    while len(members := _session(root)) < 31:
        assert time.monotonic() < deadline, members
        time.sleep(0.05)
    _sandbox_of(monkeypatch, root)
    # The command and its 30 children are the sandbox's 31 tasks.
    watchdog = Watchdog(WatchdogLimits(max_processes=20), spawned, log=lambda _m: None)

    [ended_by] = watchdog.check()

    result = _terminal(supervisor, "forks")
    assert ended_by["kind"] == PROCESS_WATCHDOG
    assert result["ended_by"] == ended_by
    assert _session(root) == []


@_linux_proc
def test_children_left_by_a_command_that_exited_are_ended_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    supervisor, spawned = _supervisor(tmp_path)
    supervisor.start(
        "left",
        {
            "kind": "process",
            # The shell leads the command's session and writes down its ID.
            "argv": ["/bin/sh", "-c", "echo $$ > leader; for i in $(seq 40); do sleep 60 & done"],
            "cwd": str(tmp_path),
        },
    )
    result = _terminal(supervisor, "left")
    assert result["exit_code"] == 0
    session = int((tmp_path / "leader").read_text(encoding="ascii"))
    left = _session(session)
    assert len(left) == 40
    _sandbox_of(monkeypatch, session)
    # The 40 sleeps the command left are the sandbox's tasks.
    watchdog = Watchdog(WatchdogLimits(max_processes=20), spawned, log=lambda _m: None)

    [ended_by] = watchdog.check()

    assert ended_by["kind"] == PROCESS_WATCHDOG
    deadline = time.monotonic() + 5
    while any(pid in process_table() and not process_table()[pid].zombie for pid in left):
        assert time.monotonic() < deadline
        time.sleep(0.05)


# Forks 200 children that exit at once and are never waited for, then waits.
_ZOMBIES = (
    "import os, time\n"
    "for _ in range(200):\n"
    "    if os.fork() == 0:\n"
    "        os._exit(0)\n"
    "print('forked', flush=True)\n"
    "time.sleep(60)\n"
)


@_linux_proc
def test_unreaped_children_count_and_their_parent_is_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    supervisor, spawned = _supervisor(tmp_path)
    _start(supervisor, "zombies", _ZOMBIES, tmp_path)
    _await_running(supervisor, "zombies")
    root = _leader(supervisor, "zombies")
    deadline = time.monotonic() + 15
    while sum(process.session == root for process in process_table().values()) < 201:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    _sandbox_of(monkeypatch, root)
    # The command and its 200 zombies are the sandbox's 201 tasks.
    watchdog = Watchdog(WatchdogLimits(max_processes=150), spawned, log=lambda _m: None)

    [ended_by] = watchdog.check()

    result = _terminal(supervisor, "zombies")
    assert ended_by["kind"] == PROCESS_WATCHDOG
    assert result["ended_by"] == ended_by


@_linux_proc
def test_the_executor_watchdog_reaches_the_kubernetes_supervisors_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    memory = _Memory(used_mib=100, limit_mib=200)
    monkeypatch.setattr(watchdog_module, "memory_sources", lambda **_options: [memory])
    monkeypatch.setattr(watchdog_module, "pids_limit", lambda **_options: None)
    served = InProcessExecutor(tmp_path, watchdog=WatchdogLimits(interval_s=0.05))
    try:
        supervisor = CommandSupervisor(
            root=tmp_path, processes=RemoteProcesses(served.client()), cancel_timeout_s=2
        )
        _start(supervisor, "hog", _HOG, tmp_path)
        _start(supervisor, "small", _SMALL, tmp_path)
        _await_running(supervisor, "hog", "small")
        time.sleep(1)
        memory.used = 190 * _MIB

        result = _terminal(supervisor, "hog")

        assert result["exit_code"] == -signal.SIGKILL
        assert result["ended_by"]["kind"] == MEMORY_WATCHDOG
        assert result["ended_by"]["limit"] == 200
        memory.used = 100 * _MIB
        assert supervisor.get("small")["state"] == "running"
        supervisor.cancel("small")
        assert "ended_by" not in _terminal(supervisor, "small")
    finally:
        served.close()
