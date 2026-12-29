"""Requeueing restartable queue jobs: after a quiescent shutdown, or after worker loss."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from cayu._clock import normalize_utc_datetime
from cayu._validation import MAX_DURABLE_JSON_INTEGER, require_clean_nonblank
from cayu.tasks._cancellation import _task_cancellation_terminalization_request
from cayu.tasks.cancellation import (
    _TASK_CANCELLATION_FENCE_STATUSES,
    _TASK_CANCELLATION_REQUESTED_REASON,
    _TASK_RETRY_CANCELLATION_REQUESTED_REASON,
    _task_cancellation_requested,
    _task_retry_cancellation_requested,
)
from cayu.tasks.handler_cancellation import TaskStopRequest
from cayu.tasks.records import (
    TASK_MAX_RESTARTS_LIMIT,
    Task,
    TaskClaimLost,
    TaskRestartReason,
    TaskRestartRecord,
    TaskStatus,
    _validate_task_retry_reconciliation_identity,
    copy_task,
)
from cayu.tasks.terminalization import TaskTerminalizationConflict, _LocalExecutionAttemptBlocked

if TYPE_CHECKING:
    from cayu.tasks.store import TaskStore

#: Restarts after worker loss a task may use when neither it nor the caller sets a cap. The
#: cap stops a handler that kills its worker from running forever, so only losses that may be
#: the handler's doing count (``counted_restart``). Two allow for one unrelated crash and one
#: more try before the same handler is taken for the cause.
DEFAULT_MAX_ABANDONED_RESTARTS = 2

#: Begins the evidence of a restart whose worker was asked to stop (a deploy, a pause, a node
#: going away) and was gone before it could hand the task back. Kept in the evidence id, which
#: every release reads, rather than as a new kind of record, which an older one would refuse.
PLANNED_STOP_EVIDENCE_PREFIX = "planned-stop:"

#: Begins the evidence of a cancellation because the task had used its restarts.
RESTART_LIMIT_EVIDENCE_PREFIX = "restart-limit-reached:"


def require_application_evidence_id(evidence_id: str) -> str:
    """``evidence_id``, refused when it begins as one Runtime adds and reads as its own."""

    for prefix in (PLANNED_STOP_EVIDENCE_PREFIX, RESTART_LIMIT_EVIDENCE_PREFIX):
        if evidence_id.startswith(prefix):
            raise ValueError(f"evidence_id must not begin with {prefix!r}, which Cayu adds itself.")
    return evidence_id


class TaskRestartLimitReached(Exception):
    """A restartable task already used every restart after worker loss it may have."""

    def __init__(self, task_id: str, *, restarts: int, max_restarts: int) -> None:
        super().__init__(
            f"Task {task_id} was already restarted {restarts} time(s) after worker loss, "
            f"its limit of {max_restarts}."
        )
        self.task_id = task_id
        self.restarts = restarts
        self.max_restarts = max_restarts


class AbandonedTaskRestartRequest(BaseModel):
    """Requeue the exact fenced claim of a worker the caller knows is gone.

    ``max_restarts`` applies when the task sets no ``max_restarts`` of its own.
    When the worker holding this exact claim supplies ``claim_generation``, the
    store matches that generation and does not refuse a live lease; without it,
    the original lease must have expired.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    task_id: str
    original_worker_id: str
    original_lease_expires_at: datetime
    validator_id: str
    validator_version: str
    evidence_id: str
    max_restarts: StrictInt = Field(
        default=DEFAULT_MAX_ABANDONED_RESTARTS, ge=0, le=TASK_MAX_RESTARTS_LIMIT
    )
    claim_generation: StrictInt | None = Field(
        default=None,
        ge=0,
        le=MAX_DURABLE_JSON_INTEGER,
        exclude_if=lambda value: value is None,
    )

    @field_validator(
        "task_id", "original_worker_id", "validator_id", "validator_version", "evidence_id"
    )
    @classmethod
    def validate_identity(cls, value: str, info) -> str:
        return _validate_task_retry_reconciliation_identity(value, info.field_name)

    @field_validator("original_lease_expires_at")
    @classmethod
    def normalize_lease(cls, value: datetime) -> datetime:
        return normalize_utc_datetime(value, "original_lease_expires_at")


def copy_abandoned_task_restart_request(
    request: AbandonedTaskRestartRequest,
) -> AbandonedTaskRestartRequest:
    if type(request) is not AbandonedTaskRestartRequest:
        raise TypeError("request must be an AbandonedTaskRestartRequest.")
    return AbandonedTaskRestartRequest.model_validate(request.model_dump())


def task_restart_limit(task: Task, default: int) -> int:
    """The restarts after worker loss ``task`` may use: its own cap, or ``default``."""

    return default if task.max_restarts is None else task.max_restarts


def planned_stop_evidence(evidence_id: str) -> str:
    """``evidence_id`` marked as following a stop someone asked for."""

    if evidence_id.startswith(PLANNED_STOP_EVIDENCE_PREFIX):
        return evidence_id
    return f"{PLANNED_STOP_EVIDENCE_PREFIX}{evidence_id}"


def counted_restart(record: TaskRestartRecord) -> bool:
    """Whether a restart counts toward the cap: not one after a stop someone asked for."""

    return not record.evidence_id.startswith(PLANNED_STOP_EVIDENCE_PREFIX)


def abandoned_restarts_used(task: Task) -> int:
    """How many of the restarts after worker loss it may have ``task`` has used.

    A restart whose worker was asked to stop is in ``restart_history`` too, but uses none.
    """

    return sum(1 for record in task.restart_history if counted_restart(record))


def restarts_after_stop(task: Task) -> bool:
    """Whether ``task`` runs again when the worker holding it is asked to stop.

    The worker hands it back, or, if it can't in time, whoever settles the lost claim may
    restart it: a stop uses none of the task's restarts, but a cap of 0 allows none. False for
    a task attached to a session, which can be handed back but not restarted once its claim is
    lost, and for one someone asked to cancel.
    """

    return (
        task.restartable
        and task.interrupted_handoff_id is None
        and task.session_id is None
        and (not _task_cancellation_requested(task) or fenced_by_worker_loss(task))
        and task_restart_limit(task, DEFAULT_MAX_ABANDONED_RESTARTS) > 0
    )


def abandoned_restart_allowed(task: Task, *, default: int, planned: bool) -> bool:
    """Whether ``task`` may restart after this loss of its worker.

    One after a stop someone asked for (``planned``) always may, unless the task allows no
    restart after worker loss at all (a cap of 0).
    """

    limit = task_restart_limit(task, default)
    return limit > 0 if planned else abandoned_restarts_used(task) < limit


#: Fence error codes that only the task worker or expired-claim reclamation
#: record. Any other code, such as ``cancel_task``'s ``"cancelled"``, a handler
#: time limit or an error the caller passed, means someone asked to cancel the
#: task, and that request must not be undone by a restart.
WORKER_LOSS_FENCE_CODES = frozenset(
    {
        "task_worker_lease_expired_after_dispatch",
        "task_worker_owner_cancelled",
        "task_worker_lease_authority_lost",
    }
)


def fenced_by_worker_loss(task: Task) -> bool:
    """Whether ``task``'s cancellation fence was left by worker loss, not asked for.

    While the task is still held, the fence's error is in its ``status_payload``. Once it
    is settled as cancelled, the fence's error is the task's ``error``, so the answer stays
    the same afterwards, whoever settled it.
    """

    return _worker_loss_left_fence(task.status, task.status_payload, task.error)


def _worker_loss_left_fence(
    status: TaskStatus,
    status_payload: dict[str, Any] | None,
    task_error: dict[str, Any] | None,
) -> bool:
    payload = status_payload if type(status_payload) is dict else {}
    error = payload.get("error")
    if error is None and status is TaskStatus.CANCELLED:
        error = task_error
    code = error.get("code") if type(error) is dict else None
    return type(code) is str and code in WORKER_LOSS_FENCE_CODES


def _task_stop_request(
    status: TaskStatus,
    status_reason: str | None,
    status_payload: dict[str, Any] | None,
    error: dict[str, Any] | None,
) -> TaskStopRequest | None:
    """What a task's stored state says about stopping its handler."""

    asked = status is TaskStatus.CANCELLED or (
        status in _TASK_CANCELLATION_FENCE_STATUSES
        and status_reason
        in {_TASK_CANCELLATION_REQUESTED_REASON, _TASK_RETRY_CANCELLATION_REQUESTED_REASON}
    )
    if not asked:
        return None
    if _worker_loss_left_fence(status, status_payload, error):
        return TaskStopRequest.WORKER_LOST
    return TaskStopRequest.CANCELLED


def _same_evidence(record: TaskRestartRecord, request: AbandonedTaskRestartRequest) -> bool:
    return (record.validator_id, record.validator_version, record.evidence_id) == (
        request.validator_id,
        request.validator_version,
        request.evidence_id,
    )


def _requeued_task(task: Task, *, now: datetime, restart: dict[str, object]) -> Task:
    return task.model_copy(
        update={
            "status": TaskStatus.PENDING,
            "session_id": None,
            "session_instance_id": None,
            "worker_id": None,
            "lease_expires_at": None,
            "claim_generation": task.claim_generation + 1,
            "started_at": None,
            "first_started_at": task.first_started_at or task.started_at,
            "completed_at": None,
            "result": None,
            "error": None,
            "status_reason": None,
            "status_payload": {
                "restart": {
                    "count": task.restart_count + 1,
                    "previous_session_id": task.session_id,
                    **restart,
                }
            },
            "restart_count": task.restart_count + 1,
            "updated_at": now,
        }
    )


def _restarted_task(
    task: Task,
    worker_id: str,
    lease_expires_at: datetime | None,
    *,
    claim_generation: int | None = None,
    now: datetime,
) -> Task:
    from cayu.tasks._claim_fence import fenced_claim_lease

    fenced_claim_lease(
        task,
        worker_id,
        lease_expires_at=lease_expires_at,
        claim_generation=claim_generation,
        now=now,
    )
    if not task.restartable or task.interrupted_handoff_id is not None:
        raise ValueError("Only ordinary restartable root queue jobs can be requeued.")
    if _task_cancellation_requested(task) or _task_retry_cancellation_requested(task):
        raise TaskTerminalizationConflict("An explicit cancellation must not restart a task.")
    return copy_task(_requeued_task(task, now=now, restart={}))


def _abandoned_restarted_task(
    task: Task, request: AbandonedTaskRestartRequest, *, now: datetime, blocked: bool
) -> Task:
    """Requeue a fenced task whose expired claim ``request`` names, or raise.

    Returns ``task`` itself, unchanged, when this exact restart already happened.
    """

    now = normalize_utc_datetime(now, "now")
    if task.id != request.task_id:
        raise TaskTerminalizationConflict("Abandoned task restart names a different task.")
    for record in task.restart_history:
        if not _same_evidence(record, request):
            continue
        if (record.previous_worker_id, record.previous_lease_expires_at) == (
            request.original_worker_id,
            request.original_lease_expires_at,
        ):
            return task
        raise TaskTerminalizationConflict(
            "This evidence already restarted the task after a different worker claim."
        )
    if task.retry_series is not None or task.session_id is not None:
        raise TaskTerminalizationConflict(
            "Only an ordinary task without a session can restart after worker loss."
        )
    if not task.restartable or task.interrupted_handoff_id is not None:
        raise TaskTerminalizationConflict(
            "Only a task created with restartable=True can restart after worker loss."
        )
    if (
        task.status not in {TaskStatus.CLAIMED, TaskStatus.RUNNING}
        or task.worker_id != request.original_worker_id
        or task.lease_expires_at != request.original_lease_expires_at
        or (
            request.claim_generation is not None
            and task.claim_generation != request.claim_generation
        )
    ):
        raise TaskClaimLost("The task is no longer held by the abandoned worker claim.")
    if (
        _task_cancellation_terminalization_request(task, worker_id=request.original_worker_id)
        is None
    ):
        raise TaskTerminalizationConflict(
            "Only a task fenced after its worker was lost can restart after worker loss."
        )
    if not fenced_by_worker_loss(task):
        raise TaskTerminalizationConflict(
            "The task's cancellation was requested explicitly, so it must not restart."
        )
    if request.claim_generation is None and request.original_lease_expires_at > now:
        raise TaskClaimLost("The abandoned worker's lease has not expired yet.")
    if blocked:
        # A limit error permits cancellation based on exit alone. An unknown
        # effect must keep its request until independently reconciled.
        raise _LocalExecutionAttemptBlocked("A local execution attempt prevents abandoned restart.")
    limit = task_restart_limit(task, request.max_restarts)
    used = abandoned_restarts_used(task)
    planned = request.evidence_id.startswith(PLANNED_STOP_EVIDENCE_PREFIX)
    if not abandoned_restart_allowed(task, default=request.max_restarts, planned=planned):
        raise TaskRestartLimitReached(task.id, restarts=used, max_restarts=limit)
    record = TaskRestartRecord(
        restarted_at=now,
        reason=TaskRestartReason.WORKER_LOST,
        previous_worker_id=request.original_worker_id,
        previous_lease_expires_at=request.original_lease_expires_at,
        validator_id=request.validator_id,
        validator_version=request.validator_version,
        evidence_id=request.evidence_id,
    )
    requeued = _requeued_task(
        task,
        now=now,
        restart={
            "reason": record.reason.value,
            "previous_worker_id": record.previous_worker_id,
            "previous_lease_expires_at": record.previous_lease_expires_at.isoformat(),
            "validator_id": record.validator_id,
            "validator_version": record.validator_version,
            "evidence_id": record.evidence_id,
        },
    )
    return copy_task(
        requeued.model_copy(update={"restart_history": (*task.restart_history, record)})
    )


async def requeue_restartable_task(task_store: TaskStore, task: Task, worker_id: str) -> Task:
    """Requeue a handler the caller has already stopped and fully joined.

    This does not cancel or join work for the caller. Keep renewing ownership
    during shutdown; the claim ``task`` was received under must still hold a
    live lease, and is identified by its claim generation. A handler must
    leave no detached work capable of producing further effects. Operator
    cancellation, lost leases and non-restartable tasks are refused. Use a fresh
    session ID on the next attempt; ``restart_count`` distinguishes attempts.
    The generic worker performs this shutdown sequence automatically.
    """
    if task.lease_expires_at is None:
        raise ValueError("Restarting a task requires the claim it was received under.")
    return await task_store.restart_task(task.id, worker_id, claim_generation=task.claim_generation)


async def restart_abandoned_task(
    task_store: TaskStore,
    task_id: str,
    *,
    validator_id: str,
    validator_version: str,
    evidence_id: str,
    max_restarts: int = DEFAULT_MAX_ABANDONED_RESTARTS,
) -> Task:
    """Requeue a restartable task fenced after its worker was lost; return it ``pending``.

    The restart counterpart of ``reconcile_abandoned_task_cancellation``, with
    the same preconditions: call it only once the application knows the
    original worker can no longer act. ``validator_id`` and
    ``validator_version`` name the check that made that judgement and
    ``evidence_id`` the fact it relied on. The store still refuses while the
    original lease is live.

    Only an ordinary task created with ``restartable=True`` and without an
    attached session restarts. It goes back to ``pending`` with
    ``restart_count`` one higher, a :class:`cayu.tasks.TaskRestartRecord`
    appended to ``restart_history``, and ``status_payload["restart"]`` naming
    the previous worker, the validator and the evidence, so the next handler
    can tell it is a restart. ``max_restarts`` caps restarts after worker loss
    when the task sets no ``max_restarts`` of its own (a restart whose worker had recorded that
    it was asked to stop uses none, and its record's evidence begins with ``planned-stop:``);
    past it this raises
    :class:`TaskRestartLimitReached` and changes nothing, and the caller settles
    the task another way, for example with
    ``reconcile_abandoned_task_cancellation``. Restarts from
    ``requeue_restartable_task`` after a quiescent shutdown don't count.

    Only a fence that worker loss left is restarted: if someone asked to
    cancel the task (``cancel_task``, a handler time limit, or any other
    cancellation error), the request is refused, and the task is cancelled as
    asked. Calling it again with the same evidence after it succeeded returns
    the task unchanged, whoever holds it now.
    """

    task_id = require_clean_nonblank(task_id, "task_id")
    for name, value in (
        ("validator_id", validator_id),
        ("validator_version", validator_version),
        ("evidence_id", evidence_id),
    ):
        require_clean_nonblank(value, name)
    require_application_evidence_id(evidence_id)
    current = await task_store.load_task(task_id)
    if current is None:
        raise TaskTerminalizationConflict("Abandoned task restart lost its task.")
    # Under the caller's evidence, or that evidence marked as following a recorded stop.
    names = {evidence_id, planned_stop_evidence(evidence_id)}
    if any(
        (record.validator_id, record.validator_version) == (validator_id, validator_version)
        and record.evidence_id in names
        for record in current.restart_history
    ):
        return current
    from cayu.tasks.worker_stops import forget_task_worker_stop, tasks_of_stopped_workers

    stopped = bool(await tasks_of_stopped_workers(task_store, (current,)))
    restarted = await restart_observed_abandoned_task(
        task_store,
        current,
        validator_id=validator_id,
        validator_version=validator_version,
        evidence_id=planned_stop_evidence(evidence_id) if stopped else evidence_id,
        max_restarts=max_restarts,
    )
    if stopped and left_by_restart(current, restarted):
        await forget_task_worker_stop(task_store, task_id)
    return restarted


def left_by_restart(observed: Task, restarted: Task) -> bool:
    """Whether ``restarted`` is still as the restart of ``observed``'s lost claim left it.

    A store answers a repeated restart with the task as it is now, which another worker may
    have claimed or ended since. Every claim and release advances the claim generation.
    """

    return (
        restarted.status is TaskStatus.PENDING
        and restarted.claim_generation <= observed.claim_generation + 1
    )


async def restart_observed_abandoned_task(
    task_store: TaskStore,
    observed: Task,
    *,
    validator_id: str,
    validator_version: str,
    evidence_id: str,
    max_restarts: int,
) -> Task:
    """Restart the exact fenced claim ``observed`` shows; a changed claim is refused."""

    if observed.worker_id is None or observed.lease_expires_at is None:
        raise TaskTerminalizationConflict(
            "Only a claimed task fenced after worker loss can restart after worker loss."
        )
    return await task_store.restart_abandoned_task(
        AbandonedTaskRestartRequest(
            task_id=observed.id,
            original_worker_id=observed.worker_id,
            original_lease_expires_at=observed.lease_expires_at,
            validator_id=validator_id,
            validator_version=validator_version,
            evidence_id=evidence_id,
            max_restarts=max_restarts,
        )
    )
