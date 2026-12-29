"""Continuation admission for an execution whose durable owner has expired."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from cayu.events import Event
from cayu.runtime._interruption_coordinator import _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
)
from cayu.sessions._invocation_lifecycle import require_released_invocation_command_authority
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.records import Session, SessionStatus, SessionStatusConflict
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryRequest,
    IncompleteSessionRecoveryResult,
    SessionExecutionInProgress,
)
from cayu.sessions.store import SessionStore
from cayu.tasks.records import Task, TaskStatus

# Why a takeover interrupted the session of a lost owner, until its continuation settles it.
ABANDONED_EXECUTION_RECOVERED = "continuation_recovered_abandoned_execution"

ORPHAN_RECONCILED_FIELD = "orphan_reconciled"


def takeover_interrupts(checkpoint: dict[str, Any] | None) -> bool:
    """Whether the stop a checkpoint still holds is one a takeover began."""

    pending = (checkpoint or {}).get(_PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY)
    return type(pending) is dict and pending.get("reason") == ABANDONED_EXECUTION_RECOVERED


@dataclass(frozen=True)
class _ExpiredAttachedTaskAuthority:
    """Private proof that the worker validated its native expired claim.

    Retain the scanned lease as well as the generation: a heartbeat can move
    the deadline without changing the generation. The enclosing scope binds
    the session incarnation and epoch; settlement still checks the store fence.
    """

    task_id: str
    worker_id: str
    claim_generation: int
    lease_expires_at: datetime
    status_reason: str | None

    @classmethod
    def from_claim(cls, task: Task, session: Session) -> _ExpiredAttachedTaskAuthority:
        if (
            type(task) is not Task
            or task.status is not TaskStatus.RUNNING
            or task.worker_id is None
            or type(task.claim_generation) is not int
            or task.claim_generation < 1
            or task.lease_expires_at is None
            or task.status_reason not in {None, "cancellation_requested"}
            or task.session_id != session.id
            or task.session_instance_id != session.instance_id
        ):
            raise SessionRunFenced("Expired task recovery lost its exact attached claim.")
        return cls(
            task.id,
            task.worker_id,
            task.claim_generation,
            task.lease_expires_at,
            task.status_reason,
        )


@dataclass(frozen=True)
class AbandonedExecution:
    session_id: str
    session_instance_id: str
    run_epoch: int
    status: SessionStatus
    # Whether the continuation that follows the takeover replays elected calls.
    replays_tool_calls: bool = False
    # Whether a takeover that died too began the stop of an ``INTERRUPTING`` session.
    finishes_takeover: bool = False
    retain_recovery_run_epoch: Callable[[int], None] | None = None
    expired_attached_task: _ExpiredAttachedTaskAuthority | None = None
    # Whether this is the reconciliation of an orphan, which nobody asked to stop.
    reconciles_orphan: bool = False
    # Whether only the files of a turn that has ended are saved. Nothing is taken over.
    saves_owed_files: bool = False

    def require_matches(self, session: Session) -> None:
        if (session.id, session.instance_id, session.run_epoch) != (
            self.session_id,
            self.session_instance_id,
            self.run_epoch,
        ):
            raise SessionExecutionInProgress(session.id, session.status)


_ABANDONED_EXECUTION: ContextVar[AbandonedExecution | None] = ContextVar(
    "cayu_abandoned_execution", default=None
)


@contextmanager
def _abandoned_execution(
    session: Session,
    *,
    replays_tool_calls: bool = False,
    finishes_takeover: bool = False,
    retain_recovery_run_epoch: Callable[[int], None] | None = None,
    expired_attached_task: Task | None = None,
    reconciles_orphan: bool = False,
) -> Iterator[None]:
    # Only the private task-worker entrance passes its store-resolved claim.
    # Request metadata and identical durable session values cannot mint it.
    task_authority = (
        None
        if expired_attached_task is None
        else _ExpiredAttachedTaskAuthority.from_claim(expired_attached_task, session)
    )
    token = _ABANDONED_EXECUTION.set(
        AbandonedExecution(
            session.id,
            session.instance_id,
            session.run_epoch,
            session.status,
            replays_tool_calls,
            finishes_takeover,
            retain_recovery_run_epoch,
            task_authority,
            reconciles_orphan,
        )
    )
    try:
        yield
    finally:
        _ABANDONED_EXECUTION.reset(token)


@contextmanager
def saving_owed_files(session: Session, retain_run_epoch: Callable[[int], None]) -> Iterator[None]:
    """Bind a recovery to the ended run whose files it saves, and learn the epoch it claims."""

    token = _ABANDONED_EXECUTION.set(
        AbandonedExecution(
            session.id,
            session.instance_id,
            session.run_epoch,
            session.status,
            retain_recovery_run_epoch=retain_run_epoch,
            saves_owed_files=True,
        )
    )
    try:
        yield
    finally:
        _ABANDONED_EXECUTION.reset(token)


@contextmanager
def _without_abandoned_execution() -> Iterator[None]:
    """Drop takeover authority when an independently owned terminal phase begins."""
    token = _ABANDONED_EXECUTION.set(None)
    try:
        yield
    finally:
        _ABANDONED_EXECUTION.reset(token)


def abandoned_execution_takeover(session: Session) -> bool:
    """Whether recovering ``session`` is part of a continuation's takeover of it."""

    current = _ABANDONED_EXECUTION.get()
    return (
        current is not None
        and not current.saves_owed_files
        and (session.id, session.instance_id) == (current.session_id, current.session_instance_id)
    )


def reconciles_orphan(session: Session) -> bool:
    """Whether recovering ``session`` is the reconciliation of an orphan."""

    current = _ABANDONED_EXECUTION.get()
    return (
        current is not None and current.reconciles_orphan and abandoned_execution_takeover(session)
    )


def orphan_reconciliation_mark(session: Session) -> dict[str, Any]:
    """What only the reconciliation of an orphan adds to the interruption it writes.

    A recovery's ``reason`` and ``metadata`` are its caller's words and prove nothing.
    """

    return {ORPHAN_RECONCILED_FIELD: True} if reconciles_orphan(session) else {}


def abandoned_attached_task_takeover(session: Session) -> bool:
    """Whether this exact run has the worker's private expired-claim authority.

    Native reservation checks the original epoch; its admitted context advances
    it once. This scope never survives serialization or authenticates raw public
    requests, and later task settlement still performs its own exact native CAS.
    """
    current = _ABANDONED_EXECUTION.get()
    return (
        current is not None
        and current.expired_attached_task is not None
        and abandoned_execution_takeover(session)
        and session.run_epoch in {current.run_epoch, current.run_epoch + 1}
    )


def recovered_task_matches(session: Session, task: Task) -> bool:
    """Recheck the scanned task after the recovery claim advanced the session epoch."""
    current = _ABANDONED_EXECUTION.get()
    return (
        current is not None
        and session.run_epoch == current.run_epoch + 1
        and abandoned_attached_task_takeover(session)
        and current.expired_attached_task == _ExpiredAttachedTaskAuthority.from_claim(task, session)
    )


def expired_attached_task_matches(session: Session, task: Task) -> bool:
    """Check the worker's store-expiry evidence before reserving the original session run."""
    current = _ABANDONED_EXECUTION.get()
    if current is None or current.expired_attached_task is None:
        return False
    current.require_matches(session)
    return current.expired_attached_task == _ExpiredAttachedTaskAuthority.from_claim(task, session)


def abandoned_running_execution(session: Session) -> bool:
    """Whether recovering ``session`` takes over its dead running execution to replay.

    Only the session incarnation that was taken over qualifies; its epoch was
    checked when the recovery reserved it, and that recovery has since fenced it.
    An execution that was already being interrupted when its owner died is not one,
    unless an earlier takeover began that interruption, and neither is a takeover by a continuation that can't replay tool calls (an
    answer, approval or provider-operation resolution): it closes the round instead.
    """

    current = _ABANDONED_EXECUTION.get()
    return (
        current is not None
        and (session.id, session.instance_id) == (current.session_id, current.session_instance_id)
        and (current.status is SessionStatus.RUNNING or current.finishes_takeover)
        and current.replays_tool_calls
    )


def require_abandoned_execution_matches(session: Session) -> None:
    """Check the inspected incarnation/epoch inside the store's recovery reservation.

    A different process cannot replace an execution owner within an epoch. The native reservation
    also rejects live owners under the same lock/transaction, so a changed epoch
    or a successor awaiting its first heartbeat cannot be mistaken for this owner.
    """
    expected = _ABANDONED_EXECUTION.get()
    if expected is not None:
        expected.require_matches(session)


def retain_abandoned_execution_recovery(session: Session) -> None:
    """Retain the native claim's epoch before its recovery work is dispatched."""

    expected = _ABANDONED_EXECUTION.get()
    if expected is None or session.id != expected.session_id:
        return
    if (
        session.instance_id != expected.session_instance_id
        or session.run_epoch != expected.run_epoch + 1
    ):
        raise SessionStatusConflict("Abandoned recovery claimed a different session run.")
    if expected.retain_recovery_run_epoch is not None:
        expected.retain_recovery_run_epoch(session.run_epoch)


async def require_recovered_run(
    store: SessionStore, session: Session, recovery_run_epoch: int | None
) -> Session:
    """Reload ``session`` and refuse it unless its last run is the recovery's own.

    A fresh read alone cannot identify our recovery: another continuation may already have
    completed, or the public id may have been reused.
    """

    current = await store.load(session.id)
    if current is None or current.instance_id != session.instance_id:
        raise SessionStatusConflict("The session was replaced before this turn could resume.")
    if recovery_run_epoch is None or current.run_epoch not in {
        recovery_run_epoch,
        recovery_run_epoch + 1,
    }:
        raise SessionStatusConflict("The session run changed before this turn could resume.")
    if current.run_epoch != recovery_run_epoch:
        # Cleanup advances the epoch once more. Accept that change only
        # with the exact durable release receipt for our recovery claim.
        checkpoint = await store.load_checkpoint(session.id)
        profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
        if profile is None or profile.run_epoch != recovery_run_epoch:
            raise SessionStatusConflict("The session run changed before this turn could resume.")
        try:
            require_released_invocation_command_authority(
                current,
                checkpoint,
                session_id=session.id,
                session_instance_id=session.instance_id,
                active_profile=profile,
            )
        except SessionRunFenced as exc:
            raise SessionStatusConflict(
                "The session run changed before this turn could resume."
            ) from exc
    return current


async def recover_abandoned_execution(
    *,
    store: SessionStore,
    session: Session,
    locally_active: bool,
    recover: Callable[
        [IncompleteSessionRecoveryRequest], Awaitable[IncompleteSessionRecoveryResult]
    ],
    settle_model_dispatch: Callable[[Session], Awaitable[tuple[Event, ...]]] | None = None,
    replays_tool_calls: bool = False,
    retain_recovery_run_epoch: Callable[[int], None] | None = None,
) -> tuple[Event, ...]:
    if session.status not in {SessionStatus.RUNNING, SessionStatus.INTERRUPTING}:
        return ()
    if locally_active or not store.supports_session_execution:
        raise SessionExecutionInProgress(session.id, session.status)
    execution = await store._inspect_session_execution_owner(session.id)
    if execution.state != "owner_lost" or execution.run_epoch != session.run_epoch:
        raise SessionExecutionInProgress(session.id, session.status)
    recovery_run_epoch: int | None = None

    def retain_claim(run_epoch: int) -> None:
        nonlocal recovery_run_epoch
        recovery_run_epoch = run_epoch

    async def require_recovered() -> None:
        current = await require_recovered_run(store, session, recovery_run_epoch)
        if current.status in {SessionStatus.RUNNING, SessionStatus.INTERRUPTING}:
            raise SessionExecutionInProgress(session.id, current.status)
        if retain_recovery_run_epoch is not None:
            retain_recovery_run_epoch(current.run_epoch)

    with _abandoned_execution(
        session,
        replays_tool_calls=replays_tool_calls,
        finishes_takeover=session.status is SessionStatus.INTERRUPTING
        and takeover_interrupts(await store.load_checkpoint(session.id)),
        retain_recovery_run_epoch=retain_claim,
    ):
        # The lost owner may have died with a provider call in flight. Its outcome is
        # unknown, so settle it as interrupted (charging its budget reservations in full)
        # before ordinary recovery fences the run.
        settled = () if settle_model_dispatch is None else await settle_model_dispatch(session)
        if recovery_run_epoch is not None:
            # The settlement ran its own fenced recovery (a lost call from another
            # Cayu build is terminalized from its record), which already ended the run.
            await require_recovered()
            return settled
        from cayu.runtime._owed_files_first import recover_or_say_what_is_owed

        result = await recover_or_say_what_is_owed(
            store, session, recover, reason=ABANDONED_EXECUTION_RECOVERED
        )
    if result.status in {SessionStatus.RUNNING, SessionStatus.INTERRUPTING}:
        raise SessionExecutionInProgress(session.id, result.status)
    await require_recovered()
    return (*settled, *result.events)
