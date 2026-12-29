"""Shared checks for restartable event dispatch and deferred outcomes under the store's claim lock."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Never

from cayu.tasks._cancellation import (
    _deferrable_root,
    _expired_dispatched_task_cancellation,
    _explicit_cancellation_kept,
)
from cayu.tasks._claim_fence import TaskClaimFence, ensure_claim_fence
from cayu.tasks.cancellation import _task_cancellation_requested
from cayu.tasks.records import Task, TaskClaimLost, TaskStatus
from cayu.tasks.restart import fenced_by_worker_loss
from cayu.tasks.retry_budgets import (
    TaskRetryKeyState,
    TaskRetryKeyStatus,
    expire_task_retry_key,
    unscoped_task_retry_key,
)
from cayu.tasks.terminalization import (
    TaskTerminalizationConflict,
    TaskTerminalizationRequest,
    TaskTerminalKind,
)

HANDLER_TIME_LIMIT_FENCE_CODE = "task_handler_timeout"


async def dispatch_event_key(opened: Task) -> str:
    key = opened.invocation.event_retry_key
    if key is None:
        raise RuntimeError("Task execution has no event key.")
    return await unscoped_task_retry_key(key)


def require_dispatch_claim(opened: Task, current: Task) -> TaskClaimFence:
    """Match the original start, allowing a renewal of the same generation."""
    if (
        type(current) is not Task
        or current.id != opened.id
        or current.status is not TaskStatus.CLAIMED
        or not current.restartable
        or current.session_id is not None
        or current.interrupted_handoff_id is not None
        or current.schedule is not None
        or opened.worker_id is None
        or current.worker_id != opened.worker_id
        or current.claim_generation != opened.claim_generation
        or current.lease_expires_at is None
        or opened.started_at is None
        or current.started_at != opened.started_at
        or current.invocation != opened.invocation
    ):
        raise TaskClaimLost("Task execution changed before handler dispatch.")
    return TaskClaimFence(opened.worker_id, opened.claim_generation)


def checked_dispatch_event(
    fence: TaskClaimFence,
    current: Task,
    state: TaskRetryKeyState | None,
    *,
    event_now: datetime,
    lease_now: datetime,
) -> TaskRetryKeyState:
    """Decide while both records are locked. Only refusal may outlive the lease."""
    if state is None or state.retry_key != current.invocation.event_retry_key:
        raise RuntimeError("Task event association has no matching durable budget record.")
    updated = expire_task_retry_key(state, now=event_now)
    ensure_claim_fence(
        current,
        fence,
        now=lease_now,
        require_live=updated.status is TaskRetryKeyStatus.ACTIVE
        and not _task_cancellation_requested(current),
    )
    return updated


class DeferralRecoveryPending(RuntimeError):
    """The disposition committed a recovery fence instead of a terminal receipt."""


def deferred_recovery(
    task: Task, request: TaskTerminalizationRequest, *, blocked: bool, now: datetime
) -> Task | None:
    """Under the terminalization lock, retain an uncertain execution or expired timeout."""
    assert request.worker_id is not None and request.claim_generation is not None
    lease = ensure_claim_fence(
        task,
        TaskClaimFence(request.worker_id, request.claim_generation),
        now=now,
        require_live=False,
    )
    if not _deferrable_root(task):
        return None
    # A clear cancellation drain can use its ordinary owner-lost settlement.
    if not blocked and (lease > now or request.kind is TaskTerminalKind.CANCELLED):
        return None
    pending = _task_cancellation_requested(task)
    if pending and (request.kind is TaskTerminalKind.CANCELLED or not fenced_by_worker_loss(task)):
        return task
    assert request.kind is TaskTerminalKind.FAILED and request.error is not None
    error = {"code": HANDLER_TIME_LIMIT_FENCE_CODE, **request.error}
    if blocked:
        error["message"] += (
            " Verify local execution quiescence and external effects before reconciliation."
        )
    if pending:
        assert task.status_payload is not None
        return _explicit_cancellation_kept(task, task.status_payload, error, now)
    return _expired_dispatched_task_cancellation(task, updated_at=now, error=error)


class DeferralAttemptFenced(TaskTerminalizationConflict):
    """The callback stopped, but a local execution attempt still blocks retry."""

    def __init__(self, event: TaskRetryKeyState | None) -> None:
        self.event = event
        super().__init__("A local execution attempt prevents task deferral.")


def refuse_fenced_deferral(
    task: Task,
    worker_id: str,
    claim_generation: int | None,
    now: datetime,
    event: TaskRetryKeyState | None,
) -> Never:
    # Reclaim skips these attempts. The exact holder can still request
    # cancellation after lease expiry, but can never release this claim.
    if claim_generation is None:
        raise TaskClaimLost("Task deferral requires the claim generation.")
    ensure_claim_fence(
        task, TaskClaimFence(worker_id, claim_generation), now=now, require_live=False
    )
    raise DeferralAttemptFenced(None if event is None else expire_task_retry_key(event, now=now))


class DeferralEventClosed(TaskTerminalizationConflict):
    """The event closed between dispatch and the handler's return."""

    def __init__(self, state: TaskRetryKeyState) -> None:
        self.state = state
        super().__init__("A closed task event cannot be deferred.")


def deferral_delay(seconds: float) -> timedelta:
    try:
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("delay_seconds must be finite and positive.")
        # A positive delay must advance the durable timestamp by at least one tick.
        return max(timedelta.resolution, timedelta(seconds=seconds))
    except OverflowError as exc:
        raise ValueError("delay_seconds exceeds the supported duration.") from exc


def deferred_availability(
    task: Task,
    *,
    claim_generation: int | None,
    delay_seconds: float,
    now: datetime,
    event: TaskRetryKeyState | None,
) -> datetime:
    """Defer this admission without creating a successor or resetting its budget."""
    if claim_generation is None:
        raise TaskClaimLost("Task deferral requires the claim generation.")
    if (
        task.status is not TaskStatus.CLAIMED
        or not task.restartable
        or task.session_id is not None
        or task.interrupted_handoff_id is not None
        or task.schedule is not None
        or task.retry_series is not None
        or task.work_contract is not None
    ):
        raise ValueError("Deferral requires an unattached, unscheduled restartable root task.")
    if task.invocation.event_retry_key is not None:
        if event is None or event.retry_key != task.invocation.event_retry_key:
            raise RuntimeError("Task event association has no matching durable budget record.")
        # An admission cap limits new attempts. This attempt already owns its slot.
        current = expire_task_retry_key(event, now=now)
        if current.status is not TaskRetryKeyStatus.ACTIVE:
            raise DeferralEventClosed(current)
    try:
        return now + deferral_delay(delay_seconds)
    except OverflowError as exc:
        raise ValueError("Deferred availability exceeds the supported datetime range.") from exc
