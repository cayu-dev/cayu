"""One writer for a workspace that sessions edit in place, across processes.

``NativeBinding(exclusive_writes=True)`` asks for it. The first tool call that may write claims
the folder for the session's turn, in the store that the claims of synced workspaces are in.

Such a claim is over once nothing can still write for it. A synced workspace is settled by
Cayu's own copy-back, but here any process that a command left behind writes to the folder
itself. So each command runs under a supervisor that ends whatever it started, and a file
beside Cayu's state says of every command that it starts and that it has stopped. The claim
names that file. If the worker is dead and every start has its end, nobody writes any more. If
one has none, nobody can tell, and a person frees the claim.

Sessions of one task share the workspace: each has a claim, a file and commands of its own, and
their claims don't stand in each other's way. A fork is a task of its own.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from cayu.environments.bindings import NativeBinding
from cayu.runners._supervised_command import CommandNotes, command_notes
from cayu.runners.local import LocalRunner
from cayu.runtime._isolated_tool_process import _complete_process_tree_supervision_available
from cayu.sessions._process_liveness import current_process_identity, process_liveness
from cayu.sessions._workspace_claims import CommandNotesFile, WorkspaceClaim
from cayu.sessions.fork_overlays import _is_fork
from cayu.workspaces.local import LocalWorkspace

if TYPE_CHECKING:
    from cayu._workspace_mutation import WorkspaceMutationProcessFence
    from cayu.runtime._runtime_records import RegisteredEnvironment
    from cayu.sessions.records import Session
    from cayu.sessions.store import SessionStore

logger = logging.getLogger(__name__)

_NOTE = re.compile(rb"([+-])([0-9]+)\n")


class WorkspaceWritesRefused(RuntimeError):
    """The workspace must have one writer, and that can't be had for this call."""


@dataclass(eq=False)
class NativeHold:
    """What this process has of one claim: its file, and whether its turn goes on."""

    store: SessionStore
    claim: WorkspaceClaim
    descriptor: int
    fence: WorkspaceMutationProcessFence
    active: bool = True
    _started: int = field(default=0)

    def note_start(self) -> str:
        if not self.active:
            # Left over from a call that was given up. Its claim may be somebody else's by now.
            raise WorkspaceWritesRefused("The turn that had this workspace has ended.")
        self._started += 1
        line = b"+%d\n" % self._started
        if os.write(self.descriptor, line) != len(line):
            raise OSError("The start of a command could not be noted, so it doesn't start.")
        return f"-{self._started}"

    def is_over(self) -> bool:
        # A cancelled write can still go on in a thread of this process.
        return (
            not self.active
            and not self.fence.has_uncertain_mutations()
            and _all_stopped(self.descriptor)
        )


# By claim, for every application of this process: they can share a store.
_holds: dict[str, NativeHold] = {}


def _all_stopped(descriptor: int) -> bool:
    """Whether every command that is noted there as started is noted as stopped too."""

    noted = os.pread(descriptor, os.fstat(descriptor).st_size, 0)
    running, read = set[bytes](), 0
    for note in _NOTE.finditer(noted):
        if note.start() != read:
            return False
        read = note.end()
        if note[1] == b"+":
            running.add(note[2])
        else:
            running.discard(note[2])
    # A line that was cut off could have been any.
    return read == len(noted) and not running


def _folder() -> Path:
    root = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    if not root.is_absolute():
        raise WorkspaceWritesRefused("XDG_STATE_HOME must be an absolute path.")
    folder = root / "cayu" / "workspace-writes"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    status = folder.lstat()
    if not folder.is_dir() or status.st_uid != os.geteuid() or status.st_mode & 0o077:
        raise WorkspaceWritesRefused(
            f"The folder {str(folder)!r} must belong to this user, and nobody else may open it."
        )
    return folder


def _new_notes(claim_id: str) -> tuple[int, CommandNotesFile]:
    path = _folder() / claim_id
    descriptor = os.open(
        path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600
    )
    return descriptor, CommandNotesFile(path=str(path), inode=str(os.fstat(descriptor).st_ino))


def _lost_worker_stopped(notes: CommandNotesFile) -> bool:
    try:
        descriptor = os.open(notes.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return False
    try:
        # Another file in its place would say nothing about these commands.
        return str(os.fstat(descriptor).st_ino) == notes.inode and _all_stopped(descriptor)
    except OSError:
        return False
    finally:
        os.close(descriptor)


async def native_claim_is_over(claim: WorkspaceClaim) -> bool:
    """Whether nothing can still write for ``claim``. Without proof, it isn't over."""

    if claim.notes is None:  # pragma: no cover - only called for a native claim
        return False
    if claim.process is not None and claim.process == current_process_identity():
        # Its file is made first and its hold kept until its release is stored.
        hold = _holds.get(claim.claim_id)
        return hold is None or await asyncio.to_thread(hold.is_over)
    if process_liveness(claim.process) != "dead":
        return False
    return await asyncio.to_thread(_lost_worker_stopped, claim.notes)


def forget_notes(claim: WorkspaceClaim) -> None:
    """Remove the file of a claim that is gone from the store."""

    hold = _holds.pop(claim.claim_id, None)
    if hold is not None:
        hold.active = False
        # Freed by hand, a command may still note its end there.
        if _all_stopped(hold.descriptor):
            os.close(hold.descriptor)
    if claim.notes is not None:
        with contextlib.suppress(OSError):
            if str(os.lstat(claim.notes.path).st_ino) == claim.notes.inode:
                os.unlink(claim.notes.path)


def wants_exclusive_writes(registered_environment: RegisteredEnvironment | None) -> bool:
    if registered_environment is None:
        return False
    binding = registered_environment.environment.binding
    return isinstance(binding, NativeBinding) and binding.exclusive_writes


def holds_of(store: SessionStore, session_id: str) -> tuple[NativeHold, ...]:
    return tuple(
        hold
        for hold in _holds.values()
        if hold.store is store and hold.claim.session_id == session_id
    )


def active_hold(store: SessionStore, session_id: str, environment_name: str) -> NativeHold | None:
    return next(
        (
            hold
            for hold in holds_of(store, session_id)
            if hold.active and hold.claim.environment_name == environment_name
        ),
        None,
    )


async def sharing_group(store: SessionStore, session: Session) -> str:
    """The session at the top of the task that ``session`` belongs to, or of its fork."""

    top = session
    while top.parent_session_id is not None and not _is_fork(top):
        parent = await store.load(top.parent_session_id)
        if parent is None:
            return top.parent_session_id
        top = parent
    return top.id


async def open_hold(
    store: SessionStore, session: Session, registered_environment: RegisteredEnvironment
) -> tuple[NativeHold, LocalWorkspace, Path | None]:
    """A hold for the workspace and the folder that commands start in, not claimed yet."""

    environment = registered_environment.environment
    workspace, runner = environment.workspace, environment.runner
    assert isinstance(environment.binding, NativeBinding)
    try:
        # Its bind asked too, unless a subclass has a bind of its own.
        environment.binding._require_exclusive_writes_possible(workspace, runner)
    except ValueError as error:
        raise WorkspaceWritesRefused(str(error)) from None
    assert isinstance(workspace, LocalWorkspace)
    assert runner is None or isinstance(runner, LocalRunner)
    process = current_process_identity()
    if process is None or not await asyncio.to_thread(_complete_process_tree_supervision_available):
        raise WorkspaceWritesRefused(
            "NativeBinding(exclusive_writes=True) needs Linux with a readable /proc, where Cayu "
            "can tell that the processes of a command have ended."
        )
    group = await sharing_group(store, session)
    claim_id = uuid.uuid4().hex
    try:
        descriptor, notes = await asyncio.to_thread(_new_notes, claim_id)
    except OSError as error:
        raise WorkspaceWritesRefused(
            f"Cayu can't keep its notes on the workspace's commands ({type(error).__name__})."
        ) from error
    claim = WorkspaceClaim(
        claim_id=claim_id,
        session_id=session.id,
        session_instance_id=session.instance_id,
        run_epoch=session.run_epoch,
        environment_name=registered_environment.spec.name,
        process=process,
        places=(),
        group=group,
        notes=notes,
    )
    hold = NativeHold(store, claim, descriptor, registered_environment.workspace_mutation_fence)
    return hold, workspace, None if runner is None else Path(runner.root)


def keep(hold: NativeHold, claim: WorkspaceClaim) -> None:
    hold.claim = claim
    _holds[claim.claim_id] = hold


@contextlib.contextmanager
def noting_commands(
    store: SessionStore, session: Session, registered_environment: RegisteredEnvironment | None
) -> Iterator[None]:
    """Run the local commands of one call so that their end is noted for the session's claim."""

    if not wants_exclusive_writes(registered_environment):
        yield
        return
    assert registered_environment is not None
    hold = active_hold(store, session.id, registered_environment.spec.name)
    if hold is None or registered_environment.environment.runner is None:
        yield
        return
    token = command_notes.set(CommandNotes(hold.descriptor, hold.note_start))
    try:
        yield
    finally:
        command_notes.reset(token)
