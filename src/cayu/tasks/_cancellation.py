"""Shared task cancellation state transitions and recovery settlement rules."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from hashlib import sha256
from typing import Any

from cayu._clock import normalize_utc_datetime
from cayu._validation import canonical_durable_json_bytes, copy_durable_json_object
from cayu.approvals.tools import ResolutionActor, copy_resolution_actor
from cayu.tasks.cancellation import (
    _TASK_CANCELLATION_REQUESTED_REASON,
    _TASK_RETRY_CANCELLATION_REQUESTED_REASON,
    TaskCancellationReconciliation,
    TaskCancellationReconciliationEvent,
    TaskCancellationReconciliationEventType,
    TaskCancellationReconciliationEvidence,
    TaskCancellationReconciliationOutcome,
    TaskCancellationReconciliationRequest,
    TaskCancellationReconciliationResult,
    TaskRetryCancellationReconciliation,
    TaskRetryCancellationReconciliationEvent,
    TaskRetryCancellationReconciliationEventType,
    TaskRetryCancellationReconciliationEvidence,
    TaskRetryCancellationReconciliationRequest,
    _task_cancellation_reconciliation_conflict,
    _task_cancellation_reconciliation_event,
    _task_cancellation_requested,
    _task_cancellation_requested_event,
    _task_retry_cancellation_reconciliation_conflict,
    _task_retry_cancellation_reconciliation_event,
    _task_retry_cancellation_requested,
)
from cayu.tasks.records import (
    Task,
    TaskClaimLost,
    TaskRetrySeriesDisposition,
    TaskStatus,
    _validate_task_retry_reconciliation_identity,
)
from cayu.tasks.retry import (
    TaskRetryAttemptDisposition,
    TaskRetrySettlementRequest,
    TaskRetrySettlementResult,
    _cancelled_task_retry_settlement,
    _settled_task_retry_attempt,
    _task_retry_cancellation_requested_event,
    _task_retry_events,
    _task_retry_runtime_idempotency_key,
)
from cayu.tasks.terminalization import (
    TaskTerminalizationConflict,
    TaskTerminalizationReceipt,
    TaskTerminalizationRequest,
    TaskTerminalKind,
    _LocalExecutionAttemptBlocked,
    prepare_task_terminalization,
)


def _task_cancellation_idempotency_key(
    task_id: str, worker_id: str, *, reclaim_generation: int | None = None
) -> str:
    """The terminalization key of a worker's durable cancellation request for a task."""

    identity = canonical_durable_json_bytes(
        {
            "schema": "cayu.task-cancellation.v1",
            **({} if reclaim_generation is None else {"reclaimed_generation": reclaim_generation}),
            "task_id": task_id,
            "worker_id": worker_id,
        },
        "task_cancellation",
    )
    prefix = "task-cancellation" if reclaim_generation is None else "task-reclaim"
    return f"{prefix}:v1:{sha256(identity).hexdigest()}"


def _accepts_cancellation_request(task: Task, *, by_worker: bool) -> bool:
    """Whether a held ordinary task still takes a cancellation request.

    One fenced only by the loss of its worker does: nobody asked for that fence, and
    without the request the task could restart. A worker can't use this to change the
    fence it is draining.
    """

    from cayu.tasks.restart import fenced_by_worker_loss

    return not _task_cancellation_requested(task) or (not by_worker and fenced_by_worker_loss(task))


def _task_cancellation_requested_task(
    task: Task,
    *,
    error: dict[str, Any] | None,
    updated_at: datetime,
    reclaim_generation: int | None = None,
) -> Task:
    """Fence an ordinary active task until its worker terminalizes cancellation."""

    if (
        task.retry_series is not None
        or task.status not in {TaskStatus.CLAIMED, TaskStatus.RUNNING}
        or task.worker_id is None
        or task.lease_expires_at is None
    ):
        raise TaskTerminalizationConflict("Task cannot drain ordinary cancellation.")
    _validate_task_retry_reconciliation_identity(task.id, "task_id")
    _validate_task_retry_reconciliation_identity(task.worker_id, "worker_id")
    if _task_cancellation_requested(task):
        payload = task.status_payload
        if type(payload) is not dict or set(payload) != {
            "terminalization_idempotency_key",
            "error",
            "event",
        }:
            raise TaskTerminalizationConflict(
                "Task cancellation request conflicts with active ownership."
            )
        key = payload["terminalization_idempotency_key"]
        event_payload = payload["event"]
        if type(key) is not str or type(event_payload) is not dict:
            raise TaskTerminalizationConflict(
                "Task cancellation request conflicts with active ownership."
            )
        event = TaskCancellationReconciliationEvent.model_validate(event_payload)
        if event != _task_cancellation_requested_event(
            task,
            cancellation_idempotency_key=key,
            occurred_at=event.occurred_at,
        ):
            raise TaskTerminalizationConflict(
                "Task cancellation request conflicts with its event identity."
            )
        return _explicit_cancellation_kept(task, payload, error, updated_at)
    cancellation_error = (
        {"code": TaskStatus.CANCELLED.value}
        if error is None
        else copy_durable_json_object(error, "error")
    )
    cancellation_idempotency_key = _task_cancellation_idempotency_key(
        task.id, task.worker_id, reclaim_generation=reclaim_generation
    )
    requested_at = normalize_utc_datetime(updated_at, "updated_at")
    requested_event = _task_cancellation_requested_event(
        task,
        cancellation_idempotency_key=cancellation_idempotency_key,
        occurred_at=requested_at,
    )
    return task.model_copy(
        update={
            "status_reason": _TASK_CANCELLATION_REQUESTED_REASON,
            "status_payload": {
                "terminalization_idempotency_key": cancellation_idempotency_key,
                "error": cancellation_error,
                "event": requested_event.model_dump(mode="json", warnings=False),
            },
            "updated_at": requested_at,
        },
        deep=True,
    )


def _deferrable_root(task: Task) -> bool:
    return (
        task.status is TaskStatus.CLAIMED
        and task.restartable
        and task.started_at is not None
        and task.session_id is None
        and task.interrupted_handoff_id is None
        and task.schedule is None
    )


def _reclaim_dispatched_task(task: Task, *, updated_at: datetime) -> Task:
    # Only reclaim can mint proof that G+1 is still draining G. A hold and
    # resume can also produce G+1 with the same worker, start time and lease.
    requested = _expired_dispatched_task_cancellation(
        task,
        updated_at=updated_at,
        error={"code": "task_worker_lease_expired_after_dispatch"},
        reclaim_generation=task.claim_generation if _deferrable_root(task) else None,
    )
    return requested.model_copy(update={"claim_generation": task.claim_generation + 1})


def _expired_dispatched_task_cancellation(
    task: Task,
    *,
    updated_at: datetime,
    error: dict[str, Any] | None,
    reclaim_generation: int | None = None,
) -> Task:
    """Retain an expired dispatched claim until positive quiescence evidence exists.

    Without an ``error`` it is a cancellation someone asked for, not a lost worker.
    """

    if task.started_at is None:
        raise TaskTerminalizationConflict(
            "A task without durable dispatch evidence cannot enter drain reconciliation."
        )
    if task.retry_series is not None:
        return _task_retry_cancellation_requested_task(
            task,
            error=error,
            updated_at=updated_at,
        )
    return _task_cancellation_requested_task(
        task,
        error=error,
        updated_at=updated_at,
        reclaim_generation=reclaim_generation,
    )


def _cancellation_drain_holds(task: Task, *, worker_id: str, claim_generation: int) -> bool:
    """Whether a drain of claim ``claim_generation`` may settle the row's cancellation.

    The row is either that claim or reclaim's fence of it: reclaiming an expired
    dispatched claim keeps its worker and lease, requests cancellation and advances
    the generation by exactly one. A new holder claims a row whose release, reclaim
    or handoff already advanced the generation, so it is at least two ahead, possibly
    under the same name. A hold can release the worker without advancing it.
    For restartable roots even the start marker can survive a hold and resume.
    Use _root_drain_holds to distinguish such a successor from reclaim.
    """

    if task.worker_id != worker_id:
        return False
    if task.claim_generation == claim_generation:
        return True
    return task.claim_generation == claim_generation + 1 and (
        _task_cancellation_requested(task) or _task_retry_cancellation_requested(task)
    )


def _task_cancellation_terminalization_request(
    task: Task,
    *,
    worker_id: str,
    claim_generation: int | None = None,
) -> TaskTerminalizationRequest | None:
    """Build the exact worker terminalization for a requested cancellation.

    With ``claim_generation`` the request is fenced by that claim instead of
    the row's lease expiry, which a concurrent renewal of the same claim moves.
    """

    if not _task_cancellation_requested(task):
        return None
    if task.worker_id != worker_id or task.lease_expires_at is None:
        raise TaskClaimLost(f"Worker {worker_id} does not own task {task.id}.")
    if claim_generation is not None and task.claim_generation != claim_generation:
        raise TaskClaimLost(
            f"Task {task.id} claim generation {claim_generation} was superseded by "
            f"{task.claim_generation}."
        )
    payload = task.status_payload
    if type(payload) is not dict or set(payload) != {
        "terminalization_idempotency_key",
        "error",
        "event",
    }:
        raise TaskTerminalizationConflict("Task cancellation request payload is invalid.")
    key = payload["terminalization_idempotency_key"]
    error = payload["error"]
    event_payload = payload["event"]
    if type(key) is not str or type(error) is not dict or type(event_payload) is not dict:
        raise TaskTerminalizationConflict("Task cancellation request payload is invalid.")
    event = TaskCancellationReconciliationEvent.model_validate(event_payload)
    if event != _task_cancellation_requested_event(
        task,
        cancellation_idempotency_key=key,
        occurred_at=event.occurred_at,
    ):
        raise TaskTerminalizationConflict(
            "Task cancellation request conflicts with its event identity."
        )
    return TaskTerminalizationRequest(
        task_id=task.id,
        worker_id=worker_id,
        lease_expires_at=task.lease_expires_at if claim_generation is None else None,
        claim_generation=claim_generation,
        handoff_id=task.interrupted_handoff_id,
        kind=TaskTerminalKind.CANCELLED,
        error=error,
        idempotency_key=key,
    )


def _validate_ordinary_task_terminalization_against_cancellation(
    task: Task,
    request: TaskTerminalizationRequest,
) -> None:
    cancellation = _task_cancellation_terminalization_request(
        task,
        worker_id=request.worker_id,
        claim_generation=request.claim_generation,
    )
    if cancellation is None:
        if request.kind is TaskTerminalKind.CANCELLED:
            raise TaskTerminalizationConflict(
                "Worker cancellation requires a durable cancellation request."
            )
        return
    if request.claim_generation is not None:
        # A generation-fenced request's lease is ignored, so it is no part of the
        # cancellation intent either.
        request = request.model_copy(update={"lease_expires_at": None})
    if cancellation != request:
        raise TaskTerminalizationConflict("Task cancellation request must win terminalization.")


_TASK_WORKER_QUIESCENCE_VALIDATOR_ID = "cayu.task-worker"


def _allows_live_claim_cancellation_reconciliation(
    task: Task,
    request: TaskCancellationReconciliationRequest,
) -> bool:
    """Whether ``request`` is the owning worker's quiescent restart-limit settlement.

    Only the live worker that lost its lease, observed its handler stop, and hit
    the task's restart cap may reconcile cancellation while its original lease is
    still active. Ordinary operator reconciliations still require an expired lease.
    """
    from cayu.tasks.restart import RESTART_LIMIT_EVIDENCE_PREFIX, fenced_by_worker_loss

    return (
        request.claim_generation is not None
        and request.evidence.validator_id == _TASK_WORKER_QUIESCENCE_VALIDATOR_ID
        and request.evidence.outcome is TaskCancellationReconciliationOutcome.QUIESCENT
        and request.evidence.evidence_id.startswith(RESTART_LIMIT_EVIDENCE_PREFIX)
        and task.restartable
        and task.session_id is None
        and task.interrupted_handoff_id is None
        and fenced_by_worker_loss(task)
    )


def _validated_owner_lost_task_cancellation(
    task: Task,
    request: TaskCancellationReconciliationRequest,
    *,
    now: datetime,
) -> tuple[
    TaskTerminalizationRequest,
    TaskCancellationReconciliationEvent,
]:
    """Fence reconciliation to the exact expired ordinary-task owner."""

    return _validated_task_cancellation(
        task,
        request,
        now=now,
        require_owner_lost=True,
    )


def _validated_task_cancellation(
    task: Task,
    request: TaskCancellationReconciliationRequest,
    *,
    now: datetime,
    require_owner_lost: bool,
) -> tuple[
    TaskTerminalizationRequest,
    TaskCancellationReconciliationEvent,
]:
    """Fence reconciliation to the exact ordinary task and optional owner loss."""

    now = normalize_utc_datetime(now, "now")
    payload = task.status_payload
    conflict: str | None = None
    if (
        task.status not in {TaskStatus.CLAIMED, TaskStatus.RUNNING}
        or task.status_reason != request.expected_status_reason
        or task.retry_series is not None
        or type(payload) is not dict
        or set(payload) != {"terminalization_idempotency_key", "error", "event"}
        or type(payload.get("terminalization_idempotency_key")) is not str
        or type(payload.get("error")) is not dict
        or type(payload.get("event")) is not dict
    ):
        conflict = "Task is not the expected cancellation-requested ordinary task."
    elif (
        task.id != request.task_id
        or task.worker_id != request.original_worker_id
        or task.interrupted_handoff_id != request.original_handoff_id
        or task.lease_expires_at != request.original_lease_expires_at
        or (
            request.claim_generation is not None
            and task.claim_generation != request.claim_generation
        )
        or payload["terminalization_idempotency_key"] != request.cancellation_idempotency_key
    ):
        conflict = "Task cancellation reconciliation identity is stale."
    elif (
        require_owner_lost
        and not _allows_live_claim_cancellation_reconciliation(task, request)
        and (task.lease_expires_at is None or task.lease_expires_at > now)
    ):
        conflict = "Task cancellation owner lease is still active."
    elif request.reconciliation_requested_at > now:
        conflict = "Task cancellation reconciliation request is from the future."
    else:
        from cayu.tasks.restart import RESTART_LIMIT_EVIDENCE_PREFIX, fenced_by_worker_loss

        if request.evidence.evidence_id.startswith(
            RESTART_LIMIT_EVIDENCE_PREFIX
        ) and not fenced_by_worker_loss(task):
            conflict = (
                "The task's cancellation was requested explicitly, so it must not be "
                "reconciled as a restart limit."
            )

    for metadata_key, expected in (
        (
            "execution_profile_fingerprint",
            request.expected_execution_profile_fingerprint,
        ),
        ("effect_fingerprint", request.expected_effect_fingerprint),
    ):
        if conflict is None and metadata_key in task.metadata:
            stored = task.metadata[metadata_key]
            if type(stored) is not str or stored != expected:
                conflict = (
                    f"Task cancellation reconciliation conflicts with the stored {metadata_key}."
                )

    if conflict is not None:
        raise _task_cancellation_reconciliation_conflict(request, conflict)

    assert task.worker_id is not None
    assert task.lease_expires_at is not None
    assert type(payload) is dict
    terminalization = _task_cancellation_terminalization_request(
        task,
        worker_id=request.original_worker_id,
    )
    if (
        terminalization is None
        or terminalization.idempotency_key != request.cancellation_idempotency_key
    ):
        raise _task_cancellation_reconciliation_conflict(
            request,
            "Task cancellation terminalization identity is stale.",
        )
    requested_event = TaskCancellationReconciliationEvent.model_validate(payload["event"])
    if requested_event.occurred_at != request.cancellation_requested_at:
        raise _task_cancellation_reconciliation_conflict(
            request,
            "Task cancellation request event identity is stale.",
        )
    return terminalization, requested_event


def _root_drain_holds(task: Task, original: Task) -> bool:
    if (
        not _deferrable_root(task)
        or task.id != original.id
        or task.worker_id != original.worker_id
        or task.started_at != original.started_at
    ):
        return False
    if task.claim_generation == original.claim_generation:
        return True
    return (
        task.claim_generation == original.claim_generation + 1
        and original.worker_id is not None
        and _task_cancellation_requested(task)
        and task.status_payload is not None
        and task.status_payload.get("terminalization_idempotency_key")
        == _task_cancellation_idempotency_key(
            original.id, original.worker_id, reclaim_generation=original.claim_generation
        )
    )


def _reconciled_task_cancellation(
    task: Task,
    request: TaskCancellationReconciliationRequest,
    *,
    request_sha256: str,
    committed_at: datetime,
    observed: Task | None,
    blocked: bool,
) -> TaskCancellationReconciliationResult:
    """Build a cancelled terminal receipt with bounded reconciliation evidence."""

    committed_at = normalize_utc_datetime(committed_at, "committed_at")
    terminalization, requested_event = _validated_owner_lost_task_cancellation(
        task,
        request,
        now=committed_at,
    )
    if observed is not None and not _root_drain_holds(task, observed):
        raise TaskTerminalizationConflict("Automatic cancellation lacks a clear, matching claim.")
    if observed is not None and blocked:
        raise _LocalExecutionAttemptBlocked("Automatic cancellation lacks a clear, matching claim.")
    durable_actor = copy_resolution_actor(request.reconciled_by)
    if durable_actor is None:  # pragma: no cover - required request invariant
        raise AssertionError("Task cancellation reconciliation lost actor provenance.")
    durable_actor = ResolutionActor(
        subject=durable_actor.subject,
        tenant=durable_actor.tenant,
        source=durable_actor.source,
        claims={},
    )
    evidence = TaskCancellationReconciliationEvidence.model_validate(
        request.evidence.model_dump(mode="python")
    )
    reconciliation = TaskCancellationReconciliation(
        request_sha256=request_sha256,
        task_id=request.task_id,
        original_worker_id=request.original_worker_id,
        original_handoff_id=request.original_handoff_id,
        original_lease_expires_at=request.original_lease_expires_at,
        cancellation_requested_at=request.cancellation_requested_at,
        cancellation_idempotency_key=request.cancellation_idempotency_key,
        reconciliation_idempotency_key=request.reconciliation_idempotency_key,
        reconciliation_requested_at=request.reconciliation_requested_at,
        reconciled_by=durable_actor,
        evidence=evidence,
        events=(
            requested_event,
            _task_cancellation_reconciliation_event(
                request,
                event_type=TaskCancellationReconciliationEventType.STARTED,
                occurred_at=request.reconciliation_requested_at,
            ),
            _task_cancellation_reconciliation_event(
                request,
                event_type=TaskCancellationReconciliationEventType.RECONCILED,
                occurred_at=committed_at,
            ),
        ),
    )
    terminal_task = task.model_copy(
        update={
            "status": TaskStatus.CANCELLED,
            "status_reason": None,
            "status_payload": {
                "cancellation_reconciliation": reconciliation.model_dump(
                    mode="json",
                    warnings=False,
                )
            },
            "result": None,
            "error": copy_durable_json_object(terminalization.error, "error"),
            "worker_id": None,
            "lease_expires_at": None,
            "interrupted_handoff_id": None,
            "started_at": task.started_at,
            "completed_at": committed_at,
            "updated_at": committed_at,
        },
        deep=True,
    )
    _, terminalization_sha256 = prepare_task_terminalization(terminalization)
    receipt = TaskTerminalizationReceipt(
        task_id=request.task_id,
        idempotency_key=request.cancellation_idempotency_key,
        worker_id=request.original_worker_id,
        kind=TaskTerminalKind.CANCELLED,
        request_sha256=terminalization_sha256,
        task=terminal_task,
        committed_at=committed_at,
    )
    return TaskCancellationReconciliationResult(
        request_sha256=request_sha256,
        task=terminal_task,
        terminalization_receipt=receipt,
        reconciliation=reconciliation,
        committed_at=committed_at,
    )


def _explicit_cancellation_kept(
    task: Task, payload: dict[str, Any], error: dict[str, Any] | None, updated_at: datetime
) -> Task:
    """Keep an explicit cancellation that arrives after a worker-loss fence.

    The fence stays, but its error becomes the explicit one, so the task can't later be
    restarted (``restart_abandoned_task``) or its attempt retried as lost
    (``retry_lost_task_attempt``); it can only be cancelled.
    """

    from cayu.tasks.restart import WORKER_LOSS_FENCE_CODES, fenced_by_worker_loss

    requested = (
        {"code": TaskRetrySeriesDisposition.CANCELLED.value}
        if error is None
        else copy_durable_json_object(error, "error")
    )
    requested_code = requested.get("code")
    if not fenced_by_worker_loss(task) or (
        type(requested_code) is str and requested_code in WORKER_LOSS_FENCE_CODES
    ):
        return task.model_copy(deep=True)
    return task.model_copy(
        update={
            "status_payload": {**payload, "error": requested},
            "updated_at": normalize_utc_datetime(updated_at, "updated_at"),
        },
        deep=True,
    )


def _task_retry_cancellation_requested_task(
    task: Task,
    *,
    error: dict[str, Any] | None,
    updated_at: datetime,
) -> Task:
    """Fence an active attempt while its worker proves dispatched work quiescent."""

    series = task.retry_series
    if (
        series is None
        or series.disposition is not TaskRetrySeriesDisposition.ACTIVE
        or task.status not in {TaskStatus.CLAIMED, TaskStatus.RUNNING}
        or task.worker_id is None
        or task.lease_expires_at is None
    ):
        raise TaskTerminalizationConflict("Task retry attempt cannot drain cancellation.")
    if _task_retry_cancellation_requested(task):
        payload = task.status_payload
        if type(payload) is dict and set(payload) == {
            "settlement_idempotency_key",
            "error",
            "event",
        }:
            return _explicit_cancellation_kept(task, payload, error, updated_at)
        # Cayu 0.3.0 persisted the same fenced cancellation intent before the
        # bounded cancellation event was added. Replaying that exact request is
        # the only supported upgrade path: preserve its original occurrence
        # time and identities, then let the public reconciliation API validate
        # and settle it normally.
        expected_key = _task_retry_runtime_idempotency_key(task, "cancellation")
        if (
            type(payload) is not dict
            or set(payload) != {"settlement_idempotency_key", "error"}
            or payload.get("settlement_idempotency_key") != expected_key
            or type(payload.get("error")) is not dict
        ):
            raise TaskTerminalizationConflict(
                "Task retry cancellation request conflicts with active ownership."
            )
        requested_event = _task_retry_cancellation_requested_event(
            task,
            occurred_at=task.updated_at,
        )
        return task.model_copy(
            update={
                "status_payload": {
                    "settlement_idempotency_key": expected_key,
                    "error": copy_durable_json_object(payload["error"], "error"),
                    "event": requested_event.model_dump(mode="json", warnings=False),
                }
            },
            deep=True,
        )
    cancellation_error = (
        {"code": TaskRetrySeriesDisposition.CANCELLED.value}
        if error is None
        else copy_durable_json_object(error, "error")
    )
    requested_event = _task_retry_cancellation_requested_event(
        task,
        occurred_at=updated_at,
    )
    return task.model_copy(
        update={
            "status_reason": _TASK_RETRY_CANCELLATION_REQUESTED_REASON,
            "status_payload": {
                "settlement_idempotency_key": _task_retry_runtime_idempotency_key(
                    task,
                    "cancellation",
                ),
                "error": cancellation_error,
                "event": requested_event.model_dump(mode="json", warnings=False),
            },
            "updated_at": normalize_utc_datetime(updated_at, "updated_at"),
        },
        deep=True,
    )


def _validated_owner_lost_task_retry_cancellation(
    task: Task,
    request: TaskRetryCancellationReconciliationRequest,
    *,
    now: datetime,
) -> tuple[dict[str, Any], TaskRetryCancellationReconciliationEvent]:
    """Fence reconciliation to the exact expired owner and cancellation marker."""

    return _validated_task_retry_cancellation(
        task,
        request,
        now=now,
        require_owner_lost=True,
    )


def _validated_task_retry_cancellation(
    task: Task,
    request: TaskRetryCancellationReconciliationRequest,
    *,
    now: datetime,
    require_owner_lost: bool,
) -> tuple[dict[str, Any], TaskRetryCancellationReconciliationEvent]:
    """Fence reconciliation to the exact task and optionally an expired owner."""

    now = normalize_utc_datetime(now, "now")
    series = task.retry_series
    payload = task.status_payload
    conflict: str | None = None
    if (
        task.status not in {TaskStatus.CLAIMED, TaskStatus.RUNNING}
        or task.status_reason != request.expected_status_reason
        or series is None
        or series.disposition is not TaskRetrySeriesDisposition.ACTIVE
        or type(payload) is not dict
        or set(payload) != {"settlement_idempotency_key", "error", "event"}
        or type(payload.get("settlement_idempotency_key")) is not str
        or type(payload.get("error")) is not dict
        or type(payload.get("event")) is not dict
    ):
        conflict = "Task is not the expected cancellation-requested retry attempt."
    elif (
        task.id != request.task_id
        or series.series_id != request.series_id
        or series.attempt != request.attempt
        or series.causal_budget_id != request.causal_budget_id
        or task.worker_id != request.original_worker_id
        or task.lease_expires_at != request.original_lease_expires_at
        or payload["settlement_idempotency_key"] != request.cancellation_idempotency_key
        or request.cancellation_idempotency_key
        != _task_retry_runtime_idempotency_key(task, "cancellation")
    ):
        conflict = "Task retry cancellation reconciliation identity is stale."
    elif require_owner_lost and (task.lease_expires_at is None or task.lease_expires_at > now):
        conflict = "Task retry cancellation owner lease is still active."
    elif request.reconciliation_requested_at > now:
        conflict = "Task retry cancellation reconciliation request is from the future."

    for metadata_key, expected in (
        (
            "execution_profile_fingerprint",
            request.expected_execution_profile_fingerprint,
        ),
        ("effect_fingerprint", request.expected_effect_fingerprint),
    ):
        if conflict is None and metadata_key in task.metadata:
            stored = task.metadata[metadata_key]
            if type(stored) is not str or stored != expected:
                conflict = (
                    "Task retry cancellation reconciliation conflicts with the "
                    f"stored {metadata_key}."
                )

    if conflict is not None:
        raise _task_retry_cancellation_reconciliation_conflict(
            request,
            conflict,
        )

    assert task.lease_expires_at is not None
    assert type(payload) is dict
    assert type(payload["error"]) is dict
    requested_event = TaskRetryCancellationReconciliationEvent.model_validate(payload["event"])
    expected_event = _task_retry_cancellation_requested_event(
        task,
        occurred_at=requested_event.occurred_at,
    )
    if (
        requested_event != expected_event
        or requested_event.occurred_at != request.cancellation_requested_at
    ):
        raise _task_retry_cancellation_reconciliation_conflict(
            request,
            "Task retry cancellation request event identity is stale.",
        )
    return (
        copy_durable_json_object(payload["error"], "error"),
        requested_event,
    )


def _lost_task_retry_attempt(
    task: Task,
    request: TaskRetryCancellationReconciliationRequest,
    *,
    error: dict[str, Any],
    committed_at: datetime,
    event_refusal: TaskRetrySeriesDisposition | None,
) -> tuple[Task, Task | None]:
    """Settle a lost attempt as a retryable failure, charging unknown usage as the rest.

    The series' own rules then decide whether it queues the next attempt: it uses up
    one attempt, and when the lost attempt's usage isn't given, it is counted as all
    the tokens and cost the series had left, so a series with either cap ends as
    exhausted rather than spending past it.
    """

    from cayu.tasks.restart import fenced_by_worker_loss

    series = task.retry_series
    assert series is not None
    if not fenced_by_worker_loss(task):
        raise _task_retry_cancellation_reconciliation_conflict(
            request,
            "Only an attempt fenced by worker loss can be retried; someone asked to cancel it.",
        )
    if task.graph_id is not None:
        raise _task_retry_cancellation_reconciliation_conflict(
            request,
            "A lost attempt of a graph member can't be retried here.",
        )
    usage_known = (
        request.lost_attempt_token_count is not None
        and request.lost_attempt_estimated_cost is not None
    )
    tokens = (
        request.lost_attempt_token_count
        if request.lost_attempt_token_count is not None
        else (series.tokens_remaining or 0)
    )
    cost = (
        request.lost_attempt_estimated_cost
        if request.lost_attempt_estimated_cost is not None
        else (series.estimated_cost_remaining or Decimal(0))
    )
    unfenced = task.model_copy(update={"status_reason": None, "status_payload": None})
    return _settled_task_retry_attempt(
        unfenced,
        TaskRetrySettlementRequest(
            task_id=task.id,
            worker_id=request.original_worker_id,
            claim_generation=task.claim_generation,
            idempotency_key=request.cancellation_idempotency_key,
            causal_budget_id=series.causal_budget_id,
            disposition=TaskRetryAttemptDisposition.RETRYABLE_FAILURE,
            error={**error, "usage_known": usage_known},
            token_count=tokens,
            estimated_cost=cost,
        ),
        now=committed_at,
        series_now=committed_at,
        event_refusal=event_refusal,
    )


def _reconciled_task_retry_cancellation(
    task: Task,
    request: TaskRetryCancellationReconciliationRequest,
    *,
    request_sha256: str,
    committed_at: datetime,
    event_refusal: TaskRetrySeriesDisposition | None = None,
) -> TaskRetrySettlementResult:
    """Build the cancelled (or, to retry, failed) receipt with bounded reconciliation evidence."""

    cancellation_error, requested_event = _validated_owner_lost_task_retry_cancellation(
        task,
        request,
        now=committed_at,
    )
    # Once the event the attempt ran for has succeeded (through another task with the
    # same event key), there is nothing to retry: the lost attempt is cancelled.
    retried = (
        request.retry_lost_attempt and event_refusal is not TaskRetrySeriesDisposition.CANCELLED
    )
    if retried:
        settled_task, successor = _lost_task_retry_attempt(
            task,
            request,
            error=cancellation_error,
            committed_at=committed_at,
            event_refusal=event_refusal,
        )
    else:
        settled_task = _cancelled_task_retry_settlement(
            task,
            error=cancellation_error,
            committed_at=committed_at,
        ).task
        successor = None
    durable_actor = copy_resolution_actor(request.reconciled_by)
    if durable_actor is None:  # pragma: no cover - required request invariant
        raise AssertionError("Task retry reconciliation lost actor provenance.")
    durable_actor = ResolutionActor(
        subject=durable_actor.subject,
        tenant=durable_actor.tenant,
        source=durable_actor.source,
        claims={},
    )
    evidence = TaskRetryCancellationReconciliationEvidence.model_validate(
        request.evidence.model_dump(mode="python")
    )
    reconciliation = TaskRetryCancellationReconciliation(
        request_sha256=request_sha256,
        task_id=request.task_id,
        series_id=request.series_id,
        attempt=request.attempt,
        causal_budget_id=request.causal_budget_id,
        original_worker_id=request.original_worker_id,
        original_lease_expires_at=request.original_lease_expires_at,
        cancellation_requested_at=request.cancellation_requested_at,
        cancellation_idempotency_key=request.cancellation_idempotency_key,
        reconciliation_idempotency_key=request.reconciliation_idempotency_key,
        reconciliation_requested_at=request.reconciliation_requested_at,
        reconciled_by=durable_actor,
        evidence=evidence,
        retried=retried,
        events=(
            requested_event,
            _task_retry_cancellation_reconciliation_event(
                request,
                event_type=TaskRetryCancellationReconciliationEventType.STARTED,
                occurred_at=request.reconciliation_requested_at,
            ),
            _task_retry_cancellation_reconciliation_event(
                request,
                event_type=TaskRetryCancellationReconciliationEventType.RECONCILED,
                occurred_at=committed_at,
            ),
        ),
    )
    status_payload = copy_durable_json_object(settled_task.status_payload, "status_payload")
    status_payload["cancellation_reconciliation"] = reconciliation.model_dump(
        mode="json",
        warnings=False,
    )
    settled = settled_task.model_copy(
        update={"status_payload": status_payload},
        deep=True,
    )
    return TaskRetrySettlementResult(
        task_id=request.task_id,
        idempotency_key=request.cancellation_idempotency_key,
        request_sha256=request_sha256,
        task=settled,
        successor=successor,
        reconciliation=reconciliation,
        events=_task_retry_events(settled, occurred_at=committed_at),
        committed_at=committed_at,
    )
