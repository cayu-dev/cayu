"""Decisions carried out in tasks that only Cayu drives, and the proof that a shutdown cut one.

A cancelled task doesn't say who cancelled it, so a run counts as stopped by its caller
unless the shutdown itself says otherwise. It can say so only of a task that no caller holds:
the one behind a server's stream, which outlives its request, and the one that finishes a
stored decision. A stream's task is cut only while a decision is under way in it; any other
run, and what follows the decision, is left to the end of the event loop.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from contextvars import ContextVar, copy_context
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.sessions.records import Session

# A session's id, its incarnation and its run epoch.
_Run = tuple[str, str, int]


class _SessionDrive:
    def __init__(self, app: CayuApp, whole: bool) -> None:
        self.app = app
        self.whole = whole
        self.session_id: str | None = None  # Of the decision.
        self.deciding = False
        self.task: asyncio.Task[Any] | None = None
        self.run: _Run | None = None  # The last one admitted in the task.
        self.cut_off = False  # The shutdown cancelled the task.
        self.stopped_by_another = False

    def observe(self) -> None:
        """Notice a cancellation that isn't the shutdown's: it wins, whichever came first."""

        if self.task is not None and self.task.cancelling() > self.cut_off:
            self.stopped_by_another = True


_DRIVE: ContextVar[_SessionDrive | None] = ContextVar("cayu_session_drive", default=None)
# They outlive the request or the loop that started them.
_DRIVES: set[_SessionDrive] = set()


def drive_session(
    app: CayuApp,
    work: Coroutine[Any, Any, None],
    *,
    whole: bool = False,
    name: str | None = None,
) -> asyncio.Task[None]:
    """Run ``work``, a run of a session, in a task that no caller can stop.

    ``whole``: the shutdown ends all of it, and not only a decision under way.
    """

    drive = _SessionDrive(app, whole)
    context = copy_context()
    context.run(_DRIVE.set, drive)
    drive.task = task = asyncio.create_task(work, name=name, context=context)
    _DRIVES.add(drive)
    task.add_done_callback(lambda _task: _DRIVES.discard(drive))
    return task


def decision_under_way(session_id: str) -> None:
    """The task carries out a decision of the session, from before its claim on."""

    drive = _DRIVE.get()
    # A run that was admitted here before may ask for a decision of another session.
    if drive is not None and drive.run is None:
        drive.session_id = session_id
        drive.deciding = True


def decision_settled(session_id: str) -> None:
    """The decision's round is closed: what follows is a run like any other."""

    drive = _DRIVE.get()
    if drive is not None and drive.session_id == session_id:
        drive.deciding = False


def note_driven_run(
    session_id: str, run_identity: tuple[str, int], task: asyncio.Task[Any] | None
) -> None:
    """Remember which run the drive's own task was just admitted to.

    A claim under way when the shutdown cancels the task still comes to its end, so the
    run it admits is known only after the cut, which ends that run too.
    """

    drive = _DRIVE.get()
    if drive is not None and drive.task is task and drive.session_id == session_id:
        drive.run = (session_id, *run_identity)


def observe_drive_cancellation() -> None:
    """Call it before the task takes back a cancellation to deliver it again."""

    drive = _DRIVE.get()
    if drive is not None:
        drive.observe()


async def cut_off_drives(app: CayuApp) -> None:
    """End the decisions still under way once the application's shutdown has waited enough.

    The loop's end would cancel these tasks too, and wait for them as this does, but nobody
    could tell its cancellation from a caller's.
    """

    cut = []
    for drive in tuple(_DRIVES):
        task = drive.task
        if drive.app is not app or task is None or task.done():
            continue
        if not (drive.deciding or drive.whole):
            continue
        drive.observe()
        if not drive.stopped_by_another:
            drive.cut_off = True
            task.cancel()
            cut.append(task)
    if cut:
        await asyncio.wait(cut)


def cut_off_by_shutdown(session: Session) -> bool:
    """Whether the shutdown, and nobody else, ended this very run."""

    drive = _DRIVE.get()
    this_run = (session.id, session.instance_id, session.run_epoch)
    if drive is None or not drive.cut_off or drive.run != this_run:
        return False
    drive.observe()
    return not drive.stopped_by_another
