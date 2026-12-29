"""A run whose CLI outlives its controller: its directory, and who may take it over."""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import shlex
import shutil
import sys
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from secrets import token_hex
from tempfile import mkdtemp
from typing import TYPE_CHECKING, Any

from cayu.budgets.base import BudgetLimit

if TYPE_CHECKING:
    from cayu.external_agents._sandbox_kept import SandboxKeepBase, SandboxRunRecord
from cayu.deadlines import ExecutionDeadline
from cayu.external_agents._cleanup import close_external_guest
from cayu.external_agents.base import ExternalAgentContext, ExternalAgentError, ExternalAgentLaunch
from cayu.sessions._process_liveness import (
    ProcessIdentity,
    current_process_identity,
    process_liveness,
)
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.store import SessionStore
from cayu.tasks.handoff import TaskParkedWait
from cayu.vaults.redaction import SecretRedactor

_KEEPER = Path(__file__).with_name("_keeper.py")


# The locks this process holds. A forked child would keep them after this process died.
_held: set[int] = set()


def _forget_claims() -> None:
    while _held:
        os.close(_held.pop())


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_claims)


class RunHeld(ValueError):
    """Another process has the run. ``holder`` is ``None`` until it has written who it is."""

    def __init__(self, holder: ProcessIdentity | None) -> None:
        self.holder = holder
        named = "" if holder is None else f" (process {holder.pid})"
        super().__init__(f"Another process still has this run{named}.")


class RunClaim:
    """The right to act on a kept run and its CLI. One process has it, for as long as it lives.

    The first controller takes it before the CLI starts, and a later one before it does
    anything at all. It is a lock on a file in the run's directory, so it ends with its
    process, however that ends. A program this process starts doesn't inherit it.
    """

    def __init__(self, directory: Path) -> None:
        """Raises ``ValueError``, having touched nothing, while another process has the run."""

        self.directory = directory
        self._path = directory / "controller"
        self._file: int | None = None
        while self._file is None:
            file = self._lock()
            # The holder before this one may have settled the run and deleted its files.
            try:
                current = os.path.samestat(os.fstat(file), os.stat(self._path))
            except FileNotFoundError:
                current = False
            if current:
                self._file = file
                _held.add(file)
            else:
                os.close(file)
        os.ftruncate(self._file, 0)
        # A process ID alone could name another process: one that got the number later, or
        # one in another container that shares this directory.
        holder = current_process_identity()
        os.pwrite(self._file, b"" if holder is None else holder.model_dump_json().encode(), 0)

    def _lock(self) -> int:
        import fcntl

        try:
            file = os.open(self._path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        except FileNotFoundError:
            raise ValueError("keep_in holds no run of this session.") from None
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = _identity(os.pread(file, 4096, 0))
            os.close(file)
            raise RunHeld(holder) from None
        except BaseException:
            os.close(file)
            raise
        return file

    def require_exclusive(self) -> None:
        """Refuse a file system that would give the same lock twice."""

        try:
            os.close(self._lock())
        except ValueError:
            return
        raise ExternalAgentError("keep_in needs a file system with working file locks.")

    @property
    def held(self) -> bool:
        return self._file is not None

    def release(self) -> None:
        if self._file is not None:
            _held.discard(self._file)
            with suppress(OSError):
                os.ftruncate(self._file, 0)
            os.close(self._file)
            self._file = None


def _identity(written: bytes) -> ProcessIdentity | None:
    try:
        return ProcessIdentity.model_validate_json(written)
    except ValueError:
        return None  # Its holder is just writing it.


# The claim that a worker holds for the handler it calls, whose run it is.
_in_hand: ContextVar[RunClaim | None] = ContextVar("kept_run_claim", default=None)


@contextmanager
def claimed(directory: Path) -> Iterator[RunClaim]:
    """The claim on a run: the one its worker holds for this call, or one of the call's own."""

    held = _in_hand.get()
    if held is not None and held.directory == directory:
        yield held
        return
    claim = RunClaim(directory)
    try:
        yield claim
    finally:
        claim.release()


@contextmanager
def in_hand(claim: RunClaim) -> Iterator[None]:
    token = _in_hand.set(claim)
    try:
        yield
    finally:
        _in_hand.reset(token)


async def ended(holder: ProcessIdentity | None) -> None:
    """Return when the process that has a run ends, or at once if that can't be watched.

    It waits for the process itself, without a thread or a timer, so a cancellation ends the
    wait at once.
    """

    if holder is None:
        # It has the lock and is just writing who it is.
        await asyncio.sleep(1)
        return
    watched = _watch(holder)
    if watched is None:
        return
    try:
        await _readable(watched)
    finally:
        os.close(watched)


def _watch(holder: ProcessIdentity) -> int | None:
    """A descriptor that becomes readable when exactly this process ends."""

    if not hasattr(os, "pidfd_open") or holder.host_boot_id != _host():
        return None  # Its number means nothing here, or this system can't watch a process.
    try:
        watched = os.pidfd_open(holder.pid)
    except OSError:
        return None
    # The number may have gone to another process before it was opened, but not after.
    if process_liveness(holder) != "alive":
        os.close(watched)
        return None
    return watched


async def _readable(descriptor: int) -> None:
    loop = asyncio.get_running_loop()
    ready = loop.create_future()
    loop.add_reader(descriptor, lambda: ready.done() or ready.set_result(None))
    try:
        await ready
    finally:
        loop.remove_reader(descriptor)


@dataclass
class KeptRun:
    """What a launcher with ``keep_in`` needs to know of the run it starts or rejoins."""

    session: Session
    budget_limits: Sequence[BudgetLimit]
    uses_gateway: Callable[[], bool]
    redactor: Callable[[], SecretRedactor]
    # For a run this process rejoins: how to reach its CLI.
    joins: Keep | None = None
    claim: RunClaim | None = None
    # Only to read what the log holds. Neither the keeper nor the CLI hears of it.
    reading: bool = False
    # What to delete once the run is settled. Empty for a run that isn't kept.
    directories: list[Path] = field(default_factory=list)
    # The launch this run was started with here, if it was.
    started_by: Keep | None = None
    # Whether nothing ends the run here but the end of its worker's process.
    process_ends: Callable[[], bool] = lambda: False
    # Whether the CLI is left to the next process. Decided once, before anything stops it.
    left: bool | None = None
    # Durable sandbox-kept run fields (used when ``keep=True`` on Docker/Runner launchers).
    session_store: SessionStore | None = None
    joins_sandbox: SandboxKeepBase | None = None
    started_by_sandbox: SandboxKeepBase | None = None
    sandbox_record: SandboxRunRecord | None = None
    is_durable_kept: bool = False

    @property
    def is_kept(self) -> bool:
        return bool(self.directories) or self.is_durable_kept

    @property
    def keeps_on_stop(self) -> bool:
        keep = self.joins or self.started_by
        if keep is not None:
            return keep.on_stop
        sandbox_keep = self.joins_sandbox or self.started_by_sandbox
        return sandbox_keep is not None and sandbox_keep.on_stop

    def leave(self) -> bool:
        """Whether the CLI goes on without this process. The first call decides it."""

        if self.left is None:
            keep = self.joins or self.started_by
            if keep is not None:
                self.left = (
                    keep.on_stop
                    and self.process_ends()
                    # Nobody can go on with a CLI that doesn't have its prompt yet.
                    and _was_prompted(keep.root / self.session.id)
                )
            else:
                sandbox_keep = self.joins_sandbox or self.started_by_sandbox
                self.left = (
                    sandbox_keep is not None
                    and sandbox_keep.on_stop
                    and self.process_ends()
                    and sandbox_keep.was_prompted
                )
        return self.left

    @asynccontextmanager
    async def rejoin(self) -> AsyncIterator[ExternalAgentLaunch]:
        """A launch that can only speak to the CLI that the run has already.

        It uses nothing of the launcher that was asked before the takeover, whose files may
        be gone: the program it names needs only the run's own directory.
        """

        if self.joins_sandbox is not None and self.sandbox_record is not None:
            async with self.joins_sandbox.rejoin_launch(
                self, self.sandbox_record, reading=self.reading
            ) as launch:
                yield launch
            return
        assert self.joins is not None
        keep = self.joins

        async def close() -> None:
            # Until its program ran, nobody spoke to the CLI, and it isn't ours to stop.
            if self.joined and not self.reading:
                await keep.close()

        executable = keep.read(self) if self.reading else keep.join(self)
        try:
            yield ExternalAgentLaunch(executable, str(Path(executable).parent), close)
        finally:
            await close_external_guest(close)

    @property
    def joined(self) -> bool:
        """Whether the program that speaks for the CLI ran for this controller."""

        if self.joins_sandbox is not None:
            return self.joins_sandbox.joined
        from cayu.external_agents import _keeper

        assert self.joins is not None
        directory = self.joins.root / self.session.id
        return (directory / _keeper.joined(self.session.run_epoch)).exists()

    @property
    def was_read(self) -> bool:
        """Whether all that the log held was passed on the last time it was read."""

        if self.joins_sandbox is not None:
            return self.joins_sandbox.was_read
        from cayu.external_agents import _keeper

        assert self.joins is not None
        directory = self.joins.root / self.session.id
        return (directory / _keeper.was_read(self.session.run_epoch)).exists()

    async def discard(self, store: SessionStore) -> None:
        if self.is_durable_kept:
            current = await store.load(self.session.id)
            if (
                current is not None
                and current.instance_id == self.session.instance_id
                and current.status in _ENDED
            ):
                sandbox_keep = self.joins_sandbox or self.started_by_sandbox
                if sandbox_keep is not None:
                    await sandbox_keep.discard_resources()
                await store.delete_kept_external_run(
                    self.session.id, instance_id=self.session.instance_id
                )
        await _delete_after_the_end(store, self.session, self.directories)

    async def release_sandbox_resources(self) -> None:
        sandbox_keep = self.joins_sandbox or self.started_by_sandbox
        if sandbox_keep is not None:
            await sandbox_keep.release_resources()

    def release(self) -> None:
        if self.claim is not None:
            self.claim.release()


class CliEnd(Enum):
    """How a kept CLI ended, by its keeper's word."""

    DEADLINE = "stopped at the deadline"
    KILLED = "killed"
    ITSELF = "ended by itself"


@dataclass
class RunLog:
    """What the log of a kept run holds."""

    # What the CLI was told first, if it was.
    prompt: str | None = None
    # Whether the CLI has reported its result, an error included.
    answered: bool = False
    ended: CliEnd | None = None


@dataclass(frozen=True)
class RunRecord:
    """The ``run.json`` of a kept run."""

    directory: Path
    nonce: str
    checks: Mapping[str, str]
    deadline: ExecutionDeadline
    budget_limits: tuple[BudgetLimit, ...]
    directories: tuple[Path, ...]

    def differences(self, settings: Mapping[str, Any], redactor: SecretRedactor) -> list[str]:
        """The names of what the run was started with and what isn't the same now."""

        now = _checks(self.nonce, settings, redactor)
        return sorted(
            name for name in {*now, *self.checks} if now.get(name) != self.checks.get(name)
        )

    def log(self) -> RunLog:
        from cayu.external_agents import _keeper

        held, partial = RunLog(), b""
        try:
            with (self.directory / "log").open("rb") as log:
                for kind, body in _keeper.frames(log):
                    if kind == _keeper.SAID and held.prompt is None:
                        said = json.loads(body)
                        if said.get("type") == "user":
                            held.prompt = said["message"]["content"]
                    elif kind == _keeper.HEARD:
                        *lines, partial = (partial + body).split(b"\n")
                        held.answered = held.answered or any(map(_keeper.is_result, lines))
                    elif kind == _keeper.END:
                        held.ended = {
                            _keeper.DEADLINE: CliEnd.DEADLINE,
                            str(_keeper.KILLED).encode(): CliEnd.KILLED,
                        }.get(body, CliEnd.ITSELF)
        except FileNotFoundError:
            pass  # Its CLI was never started.
        except _keeper.UnreadableRun as error:
            raise ValueError(str(error)) from None
        return held


def _host() -> str:
    identity = current_process_identity()
    if identity is None:
        raise ExternalAgentError("keep_in can't identify this host's boot.")
    return identity.host_boot_id


def _checks(nonce: str, settings: Mapping[str, Any], redactor: SecretRedactor) -> dict[str, str]:
    """A keyed digest of each setting, and one of all protected secrets: never a value."""

    key = nonce.encode()
    checks = {
        name: hmac.new(key, json.dumps(value, sort_keys=True).encode(), "sha256").hexdigest()
        for name, value in settings.items()
    }
    return {**checks, "secrets": redactor.keyed_digest(key)}


def read_run(keep_in: str | os.PathLike[str], session: Session) -> RunRecord:
    """The kept run of ``session``. Refuses one that this host can't answer for."""

    directory = Path(keep_in).resolve() / session.id
    try:
        run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError("keep_in holds no run of this session.") from None
    if run["instance_id"] != session.instance_id:
        raise ValueError("The kept run belongs to another session of this name.")
    if run["host"] != _host():
        raise ValueError("The run was kept on another host, boot or container.")
    return RunRecord(
        directory,
        run["nonce"],
        run["checks"],
        ExecutionDeadline.model_validate(run["deadline"]),
        tuple(BudgetLimit.model_validate(limit) for limit in run["budget_limits"]),
        tuple(Path(path) for path in run["directories"]),
    )


async def ask_keeper(
    directory: Path, command: str, epoch: int, timeout_s: float | None = None
) -> int:
    process = await asyncio.create_subprocess_exec(
        *(sys.executable, "-I", str(_KEEPER), str(directory), command, str(epoch)),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        return await asyncio.wait_for(process.wait(), timeout_s)
    except BaseException:
        if process.returncode is None:
            process.kill()
            await process.wait()
        raise


def kept_run_wait(session: Session) -> TaskParkedWait:
    """What the task of a kept run waits on while no worker has it."""

    return TaskParkedWait(kind="kept_run", wait_id=session.instance_id)


_ENDED = frozenset({SessionStatus.COMPLETED, SessionStatus.FAILED, SessionStatus.INTERRUPTED})
# What a launcher waits by default for its CLI to end, for a caller that has no launcher.
STOP_TIMEOUT_S = 10.0


async def stop_kept_run(
    record: RunRecord, epoch: int, close_timeout_s: float = STOP_TIMEOUT_S
) -> None:
    if await ask_keeper(record.directory, "stop", epoch, close_timeout_s) != 0:
        raise ExternalAgentError("The kept CLI was not confirmed stopped.")


async def discard_kept_run(store: SessionStore, session: Session, record: RunRecord) -> None:
    await stop_kept_run(record, session.run_epoch)
    await _delete_after_the_end(store, session, record.directories)


def _was_prompted(directory: Path) -> bool:
    from cayu.external_agents import _keeper

    try:
        with (directory / "log").open("rb") as log:
            return any(
                kind == _keeper.SAID and json.loads(body).get("type") == "user"
                for kind, body in _keeper.frames(log)
            )
    except FileNotFoundError:
        return False


async def _delete_after_the_end(
    store: SessionStore, session: Session, directories: Sequence[Path]
) -> None:
    """Delete a run's files, if the store says now that its session has ended.

    Without them nobody can go on with the run, or stop its CLI. So this doesn't take the
    word of a caller, who may only believe that it stored the end.
    """

    if not directories:
        return
    current = await store.load(session.id)
    if (
        current is not None
        and current.instance_id == session.instance_id
        and current.status in _ENDED
    ):
        await _delete(directories)


async def _delete(directories: Sequence[Path]) -> None:
    for directory in directories:
        await asyncio.to_thread(shutil.rmtree, directory, ignore_errors=True)


class Keep:
    """One launch with ``keep_in``."""

    def __init__(
        self, keep_in: str | os.PathLike[str], close_timeout_s: float, on_stop: bool = False
    ) -> None:
        self.on_stop = on_stop
        keep_in = Path(keep_in)
        keep_in.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.root = keep_in.resolve(strict=True)
        found = self.root.stat()
        if found.st_uid != os.geteuid() or found.st_mode & 0o022:
            raise ExternalAgentError(
                "keep_in must be a directory that only the current user can write."
            )
        self.close_timeout_s = close_timeout_s
        self.cli: dict[str, Any] = {}
        self.state: Path | None = None
        self.started: Path | None = None
        self.epoch = 0
        self.kept: KeptRun | None = None

    @contextmanager
    def state_directory(self) -> Iterator[str]:
        """Files the CLI needs as long as it runs."""

        self.state = Path(mkdtemp(prefix="state-", dir=self.root))
        try:
            yield str(self.state)
        finally:
            # A run that began owns them: whoever settles it deletes them.
            if self.kept is None:
                shutil.rmtree(self.state, ignore_errors=True)

    def begin(self, context: ExternalAgentContext, settings: Mapping[str, Any]) -> str:
        """Record the run, and return the program that starts its CLI."""

        kept = context.kept
        if kept is None:
            raise ExternalAgentError("keep_in needs a run started by run_external_agent.")
        if kept.uses_gateway():
            # They end with this process, and so would the CLI's model or tools.
            raise ExternalAgentError("keep_in doesn't support ExternalAgentGateway grants.")
        from cayu.external_agents import _keeper

        session, expires_at = kept.session, context.execution_deadline.expires_at
        assert expires_at is not None
        directory = self.root / session.id
        directory.mkdir(mode=0o700)
        kept.directories = [directory, *([] if self.state is None else [self.state])]
        kept.started_by = self
        kept.claim = RunClaim(directory)
        kept.claim.require_exclusive()
        nonce = token_hex(32)
        run = {
            **self.cli,
            "protocol": _keeper.PROTOCOL,
            "nonce": nonce,
            "host": _host(),
            "instance_id": session.instance_id,
            "created_at": time.time(),
            "expires_at": expires_at.timestamp(),
            "deadline": context.execution_deadline.model_dump(mode="json"),
            "budget_limits": [limit.model_dump(mode="json") for limit in kept.budget_limits],
            "checks": _checks(nonce, settings, kept.redactor()),
            "directories": [str(path) for path in kept.directories],
        }
        written = directory / "run.new"
        written.write_text(json.dumps(run), encoding="utf-8")
        written.replace(directory / "run.json")
        return self._stand_in(kept, "start")

    def join(self, kept: KeptRun) -> str:
        """The program that speaks for the CLI the run has. It can't start one."""

        return self._stand_in(kept, "join")

    def read(self, kept: KeptRun) -> str:
        """The program that says once more what the log holds, and ends."""

        from cayu.external_agents import _keeper

        directory = self.root / kept.session.id
        (directory / _keeper.was_read(kept.session.run_epoch)).unlink(missing_ok=True)
        return self._stand_in(kept, "read")

    def _stand_in(self, kept: KeptRun, command_name: str) -> str:
        directory = self.root / kept.session.id
        self.kept, self.started, self.epoch = kept, directory, kept.session.run_epoch
        command = [sys.executable, "-I", str(_KEEPER), str(directory)]
        command += [command_name, str(self.epoch)]
        stand_in = directory / f"cli-{self.epoch}"
        stand_in.write_text(f'#!/bin/sh\nexec {shlex.join(command)} "$@"\n', encoding="utf-8")
        stand_in.chmod(0o700)
        return str(stand_in)

    async def close(self) -> None:
        if self.started is None or not self.started.exists():
            return
        if self.kept is not None and self.kept.leave():
            return  # The program that spoke for the CLI has ended, and the keeper has the CLI.
        from cayu.external_agents import _keeper

        ended = await ask_keeper(self.started, "stop", self.epoch, self.close_timeout_s)
        if ended == _keeper.DISPLACED:
            # A later controller has the CLI now, and its files.
            assert self.kept is not None
            self.kept.directories.clear()
        elif ended != 0:
            raise RuntimeError("The kept CLI was not confirmed stopped.")


def keep_for(
    keep_in: str | os.PathLike[str] | None, close_timeout_s: float, on_stop: bool
) -> Keep | None:
    if keep_in is None:
        if on_stop:
            raise ValueError("keep_on_stop needs keep_in.")
        return None
    return Keep(keep_in, close_timeout_s, on_stop)
