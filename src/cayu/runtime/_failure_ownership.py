"""Tell a failure that its owner is still publishing from one that its owner lost.

A session moves to ``failed`` before its failure's other writes, so that status
without the rest of them holds for both. Only the owner's presence tells them apart.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from cayu.runtime._copy_back_claim import owes_copy_back
from cayu.runtime._environment_lifecycle import (
    _PROCESS_ENVIRONMENT_LIFECYCLES,
    EnvironmentLifecycle,
    process_retains_environment_cleanup,
)
from cayu.runtime._session_control import process_has_active_session
from cayu.runtime._session_execution_presence import process_owner_id
from cayu.sessions._ending_run import LeavesEndingRuns
from cayu.sessions.execution import SessionExecutionState
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.store import SessionStore

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.sessions.recovery import (
        IncompleteSessionRecoveryRequest,
        IncompleteSessionRecoveryResult,
    )

# The session whose run the caller says is lost, and whether Cayu itself is that caller.
_SAID_LOST: ContextVar[str | None] = ContextVar("cayu_run_said_lost", default=None)
_UNATTENDED: ContextVar[bool] = ContextVar("cayu_unattended_recovery", default=False)


@contextmanager
def recovering_now(session_id: str, inactive_for_seconds: int | None) -> Iterator[None]:
    """A recovery without an inactivity bound says that ``session_id``'s run is lost.

    That word is the one exception to leaving an ending run alone. It counts for this
    session only, and not when Cayu asks by itself.
    """

    said = inactive_for_seconds is None and not _UNATTENDED.get()
    token = _SAID_LOST.set(session_id if said else None)
    try:
        yield
    finally:
        _SAID_LOST.reset(token)


async def recover_unattended(
    app: CayuApp, request: IncompleteSessionRecoveryRequest
) -> IncompleteSessionRecoveryResult:
    """``recover_incomplete_session`` for Cayu's own use, where nobody said the run is lost.

    A run that ended meanwhile and is still finishing is skipped, as an active one is.
    """

    token = _UNATTENDED.set(True)
    try:
        return await app.recover_incomplete_session(request)
    finally:
        _UNATTENDED.reset(token)


def leaves_ending_runs_to_their_owner(
    session_id: str, *, environment_lifecycle: EnvironmentLifecycle | None = None
) -> LeavesEndingRuns | None:
    """What a write that takes ``session_id`` leaves alone, for ``leaving_ending_runs``.

    An owner in this process is live only while an application here still runs the session
    or owns its environment cleanup, a copy-back that failed and is tried again included,
    also between two tries: presence outlasts a run that ended unreleased.
    ``environment_lifecycle`` is the asking application's own, which it coordinates itself. The control stream that asks doesn't
    count either, so call it there: in a task of its own the answer is to leave the run
    alone. ``None`` when the caller says that the run is lost (``recovering_now``).
    """

    if _SAID_LOST.get() == session_id:
        return None
    if _process_holds_run(session_id, environment_lifecycle):
        return LeavesEndingRuns()
    return LeavesEndingRuns(finished_owner_id=process_owner_id())


def _process_holds_run(session_id: str, asking: EnvironmentLifecycle | None) -> bool:
    """Whether an application here runs the session or still owes its cleanup or files."""

    others = [
        lifecycle for lifecycle in tuple(_PROCESS_ENVIRONMENT_LIFECYCLES) if lifecycle is not asking
    ]
    return (
        process_has_active_session(session_id, exclude_current_control_task=True)
        or process_retains_environment_cleanup(session_id, excluding=asking)
        or owes_copy_back(others, session_id)
    )


async def live_owner(session_store: SessionStore, session: Session) -> SessionExecutionState | None:
    """The live owner that the store records for ``session``'s run, if it records any."""

    if not session_store.supports_session_execution:
        return None
    owner = await session_store._inspect_session_execution_owner(session.id)
    live = owner.state == "executing" and owner.run_epoch == session.run_epoch
    return owner if live else None


async def live_run_holds(
    session_store: SessionStore, session: Session, *, environment_lifecycle: EnvironmentLifecycle
) -> bool:
    """Whether the run of ``session``'s epoch has a live owner that hasn't let go of it.

    An owner in this process counts while an application here runs the session or still owes
    its environment cleanup, as in ``leaves_ending_runs_to_their_owner``.
    """

    owner = await live_owner(session_store, session)
    return owner is not None and (
        owner.owner_id != process_owner_id()
        or _process_holds_run(session.id, environment_lifecycle)
    )


@dataclass(frozen=True, slots=True)
class LiveFailureOwner:
    """The owner to leave a failure to; without a lease it only cleans up here."""

    lease_expires_at: datetime | None


async def live_failure_owner(
    session_store: SessionStore,
    session: Session,
    *,
    environment_lifecycle: EnvironmentLifecycle,
    exclude_current_control_task: bool = False,
) -> LiveFailureOwner | None:
    """Return the owner that is still publishing the failure of ``session``, if any.

    Another process's owner is live while its lease lasts. An owner in this process
    is live only while an application here still runs the session, since presence
    outlasts a run that ended unreleased. Environment cleanup that another
    application here is still running, for its run or its own recovery, is active work
    too. ``environment_lifecycle`` is the asking application's own, which it
    coordinates itself, and ``exclude_current_control_task`` leaves out the control
    stream that asks.
    """

    if session.status is not SessionStatus.FAILED:
        return None
    owner = await live_owner(session_store, session)
    if owner is None:
        return None
    if process_retains_environment_cleanup(session.id, excluding=environment_lifecycle):
        return LiveFailureOwner(lease_expires_at=None)
    if owner.owner_id == process_owner_id() and not process_has_active_session(
        session.id, exclude_current_control_task=exclude_current_control_task
    ):
        return None
    if owner.lease_expires_at is None:
        raise RuntimeError("Executing session presence lacks its lease expiry.")
    return LiveFailureOwner(lease_expires_at=owner.lease_expires_at)
