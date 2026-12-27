"""Tell a failure that its owner is still publishing from one that its owner lost.

A session moves to ``failed`` before its failure's other writes, so that status
without the rest of them holds for both. Only the owner's presence tells them apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from cayu.runtime._environment_lifecycle import (
    EnvironmentLifecycle,
    process_retains_environment_cleanup,
)
from cayu.runtime._session_control import process_has_active_session
from cayu.runtime._session_execution_presence import process_owner_id
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.store import SessionStore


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

    if session.status is not SessionStatus.FAILED or not session_store.supports_session_execution:
        return None
    owner = await session_store._inspect_session_execution_owner(session.id)
    if owner.state != "executing" or owner.run_epoch != session.run_epoch:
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
