"""Bounded task terminalization retries and exact receipt reconciliation."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import TypeVar

from cayu.tasks._cancellation import (
    _task_cancellation_idempotency_key,
    _task_cancellation_terminalization_request,
)
from cayu.tasks._deferral import DeferralRecoveryPending
from cayu.tasks.cancellation import (
    TaskCancellationReconciliation,
    TaskCancellationReconciliationResult,
    _task_cancellation_requested,
)
from cayu.tasks.records import (
    _TERMINAL_TASK_STATUSES,
    Task,
    TaskClaimLost,
    TaskStatus,
)
from cayu.tasks.retry import (
    TaskRetrySettlementRequest,
    TaskRetrySettlementResult,
    _replay_task_retry_settlement,
    _validate_task_retry_settlement_receipt_identity,
    prepare_task_retry_settlement,
)
from cayu.tasks.store import TaskStore
from cayu.tasks.terminalization import (
    TaskTerminalizationConflict,
    TaskTerminalizationReceipt,
    TaskTerminalizationRequest,
    TaskTerminalizationRetryPolicy,
    TaskTerminalizationRetryResult,
    TaskTerminalizationUncertain,
    TaskTerminalKind,
    _replay_task_terminalization_receipt,
    _task_terminalization_request_matches_sha256,
    prepare_task_terminalization,
)


async def terminalize_task_with_retry(
    task_store: TaskStore,
    request: TaskTerminalizationRequest,
    *,
    policy: TaskTerminalizationRetryPolicy | None = None,
) -> TaskTerminalizationRetryResult:
    """Terminalize once, reconciling only acknowledgement-ambiguous failures."""

    return await _terminalize_task_with_retry(task_store, request, policy=policy, deferred=False)


async def _terminalize_task_with_retry(
    task_store: TaskStore,
    request: TaskTerminalizationRequest,
    *,
    policy: TaskTerminalizationRetryPolicy | None = None,
    deferred: bool,
) -> TaskTerminalizationRetryResult:
    if not isinstance(task_store, TaskStore):
        raise TypeError("task_store must be a TaskStore instance.")
    if not task_store.supports_idempotent_terminalization:
        raise ValueError("task_store must support idempotent task terminalization and receipts.")
    request, request_sha256 = prepare_task_terminalization(request)
    if policy is None:
        policy = TaskTerminalizationRetryPolicy()
    elif type(policy) is not TaskTerminalizationRetryPolicy:
        raise TypeError("policy must be a TaskTerminalizationRetryPolicy instance.")
    else:
        policy = TaskTerminalizationRetryPolicy.model_validate(policy.model_dump(mode="python"))

    clock = asyncio.get_running_loop()
    started_at = clock.time()
    applied_backoff_seconds = 0.0
    delay = min(policy.initial_backoff_seconds, policy.max_backoff_seconds)
    last_error_category = "store_error"
    for attempt in range(1, policy.max_attempts + 1):
        attempt_request = TaskTerminalizationRequest.model_validate(
            request.model_dump(mode="python")
        )
        try:
            task = await asyncio.wait_for(
                task_store._terminalize_task(attempt_request, deferred=True)
                if deferred
                else task_store.terminalize_task(attempt_request),
                timeout=policy.attempt_timeout_seconds,
            )
            if deferred and _task_cancellation_requested(task):
                raise DeferralRecoveryPending
            return TaskTerminalizationRetryResult(
                task=task,
                attempt_count=attempt,
                receipt_reconciled=False,
                elapsed_seconds=max(0.0, clock.time() - started_at),
                applied_backoff_seconds=applied_backoff_seconds,
            )
        except Exception as exc:
            if not _task_terminalization_error_is_acknowledgement_ambiguous(exc):
                raise
            last_error_category = _task_terminalization_error_category(exc)

        try:
            receipt = await asyncio.wait_for(
                task_store.load_task_terminalization_receipt(
                    request.task_id,
                    request.idempotency_key,
                ),
                timeout=policy.attempt_timeout_seconds,
            )
        except Exception as exc:
            if not _task_terminalization_error_is_acknowledgement_ambiguous(exc):
                raise
            last_error_category = _task_terminalization_error_category(exc)
            receipt = None

        if receipt is not None:
            if type(receipt) is not TaskTerminalizationReceipt:
                raise TypeError(
                    "Task terminalization receipt loads must return "
                    "TaskTerminalizationReceipt instances."
                )
            if (
                receipt.task_id != request.task_id
                or receipt.idempotency_key != request.idempotency_key
                or receipt.worker_id != request.worker_id
                or receipt.kind is not request.kind
                or not _task_terminalization_request_matches_sha256(
                    request,
                    request_sha256=request_sha256,
                    candidate_sha256=receipt.request_sha256,
                )
            ):
                raise TaskTerminalizationConflict(
                    "Task terminalization receipt conflicts with the retry request."
                )
            try:
                current_task = await asyncio.wait_for(
                    task_store.load_task(request.task_id),
                    timeout=policy.attempt_timeout_seconds,
                )
            except Exception as exc:
                if not _task_terminalization_error_is_acknowledgement_ambiguous(exc):
                    raise
                last_error_category = _task_terminalization_error_category(exc)
            else:
                if current_task is not None and type(current_task) is not Task:
                    raise TypeError("Task loads must return Task instances.")
                reread: TaskTerminalizationReceipt | None = receipt
                if current_task != receipt.task:
                    try:
                        reread = await _receipt_after_scrub(
                            receipt,
                            task_store.load_task_terminalization_receipt(
                                request.task_id, request.idempotency_key
                            ),
                            timeout=policy.attempt_timeout_seconds,
                        )
                    except _ReceiptRereadUnavailable as exc:
                        # The write committed; only this read failed, so try again.
                        last_error_category = exc.category
                        reread = None
                if reread is not None:
                    reconciled_task = _replay_task_terminalization_receipt(
                        request=request,
                        request_sha256=request_sha256,
                        receipt=reread,
                        current_task=current_task,
                    )
                    return TaskTerminalizationRetryResult(
                        task=reconciled_task,
                        attempt_count=attempt,
                        receipt_reconciled=True,
                        elapsed_seconds=max(0.0, clock.time() - started_at),
                        applied_backoff_seconds=applied_backoff_seconds,
                    )

        if attempt == policy.max_attempts:
            raise TaskTerminalizationUncertain(
                task_id=request.task_id,
                idempotency_key=request.idempotency_key,
                attempt_count=attempt,
                error_category=last_error_category,
                elapsed_seconds=max(0.0, clock.time() - started_at),
                applied_backoff_seconds=applied_backoff_seconds,
            )
        if delay > 0:
            await asyncio.sleep(delay)
            applied_backoff_seconds += delay
        delay = min(delay * policy.backoff_multiplier, policy.max_backoff_seconds)

    raise AssertionError("Task terminalization retry loop exited without an outcome.")


async def settle_task_retry_attempt_with_retry(
    task_store: TaskStore,
    request: TaskRetrySettlementRequest,
    *,
    policy: TaskTerminalizationRetryPolicy | None = None,
) -> TaskRetrySettlementResult:
    """Settle once, reconciling only acknowledgement-ambiguous store failures."""

    if not isinstance(task_store, TaskStore):
        raise TypeError("task_store must be a TaskStore instance.")
    if not task_store.supports_task_retry_series:
        raise ValueError("task_store must support atomic task retry-series settlement.")
    request, request_sha256 = prepare_task_retry_settlement(request)
    if policy is None:
        policy = TaskTerminalizationRetryPolicy()
    elif type(policy) is not TaskTerminalizationRetryPolicy:
        raise TypeError("policy must be a TaskTerminalizationRetryPolicy instance.")
    else:
        policy = TaskTerminalizationRetryPolicy.model_validate(
            policy.model_dump(mode="python", warnings=False)
        )

    loop = asyncio.get_running_loop()
    started_at = loop.time()
    applied_backoff_seconds = 0.0
    delay = min(policy.initial_backoff_seconds, policy.max_backoff_seconds)
    last_error_category = "store_error"
    for attempt in range(1, policy.max_attempts + 1):
        try:
            receipt = await asyncio.wait_for(
                task_store.settle_task_retry_attempt(
                    TaskRetrySettlementRequest.model_validate(
                        request.model_dump(mode="python", warnings=False)
                    )
                ),
                timeout=policy.attempt_timeout_seconds,
            )
            return _validate_task_retry_settlement_receipt_identity(
                receipt,
                request=request,
                request_sha256=request_sha256,
            )
        except Exception as exc:
            if not _task_terminalization_error_is_acknowledgement_ambiguous(exc):
                raise
            last_error_category = _task_terminalization_error_category(exc)

        try:
            receipt = await asyncio.wait_for(
                task_store.load_task_retry_settlement(
                    request.task_id,
                    request.idempotency_key,
                ),
                timeout=policy.attempt_timeout_seconds,
            )
        except Exception as exc:
            if not _task_terminalization_error_is_acknowledgement_ambiguous(exc):
                raise
            last_error_category = _task_terminalization_error_category(exc)
            receipt = None

        if receipt is not None:
            receipt = _validate_task_retry_settlement_receipt_identity(
                receipt,
                request=request,
                request_sha256=request_sha256,
            )
            try:
                current_task = await asyncio.wait_for(
                    task_store.load_task(request.task_id),
                    timeout=policy.attempt_timeout_seconds,
                )
            except Exception as exc:
                if not _task_terminalization_error_is_acknowledgement_ambiguous(exc):
                    raise
                last_error_category = _task_terminalization_error_category(exc)
            else:
                settled: TaskRetrySettlementResult | None = receipt
                if current_task != receipt.task:
                    try:
                        settled = _validate_task_retry_settlement_receipt_identity(
                            await _receipt_after_scrub(
                                receipt,
                                task_store.load_task_retry_settlement(
                                    request.task_id, request.idempotency_key
                                ),
                                timeout=policy.attempt_timeout_seconds,
                            ),
                            request=request,
                            request_sha256=request_sha256,
                        )
                    except _ReceiptRereadUnavailable as exc:
                        # The write committed; only this read failed, so try again.
                        last_error_category = exc.category
                        settled = None
                if settled is not None:
                    return _replay_task_retry_settlement(
                        request=request,
                        request_sha256=request_sha256,
                        receipt=settled,
                        current_task=current_task,
                    )

        if attempt == policy.max_attempts:
            raise TaskTerminalizationUncertain(
                task_id=request.task_id,
                idempotency_key=request.idempotency_key,
                attempt_count=attempt,
                error_category=last_error_category,
                elapsed_seconds=max(0.0, loop.time() - started_at),
                applied_backoff_seconds=applied_backoff_seconds,
            )
        if delay > 0:
            await asyncio.sleep(delay)
            applied_backoff_seconds += delay
        delay = min(delay * policy.backoff_multiplier, policy.max_backoff_seconds)

    raise AssertionError("Task retry settlement loop exited without an outcome.")


_R = TypeVar("_R", TaskTerminalizationReceipt, TaskRetrySettlementResult)
_T = TypeVar("_T")


class _ReceiptRereadUnavailable(Exception):
    """Reading a receipt again after a scrub failed in a way a retry may get past."""

    def __init__(self, category: str) -> None:
        super().__init__(category)
        self.category = category


async def _receipt_after_scrub(receipt: _R, reread: Awaitable[_R | None], *, timeout: float) -> _R:
    """The receipt read again, after the task, when the first read doesn't match it.

    `cayu task scrub-error` rewrites a task and its receipt copies in one transaction, so a
    receipt read before a scrub and the task read after it differ though both are settled.
    The receipt read after the task matches it again. One that's gone keeps the first read,
    whose mismatch the replay reports. A read that fails the way a retry may get past raises
    ``_ReceiptRereadUnavailable``.
    """

    try:
        fresher = await asyncio.wait_for(reread, timeout=timeout)
    except Exception as exc:
        if not _task_terminalization_error_is_acknowledgement_ambiguous(exc):
            raise
        # The first read is known not to match, so replaying it would report a conflict
        # that isn't there; the caller retries instead.
        raise _ReceiptRereadUnavailable(_task_terminalization_error_category(exc)) from exc
    if fresher is None:
        return receipt
    if type(fresher) is not type(receipt):
        raise TypeError("Receipt loads must return receipts of the type first loaded.")
    return fresher


async def _terminalize_claimed_task(
    task_store: TaskStore,
    request: TaskTerminalizationRequest,
    *,
    deferred: bool = False,
) -> Task:
    """Use receipt-safe terminalization when supported, with a legacy fallback."""

    if task_store.supports_idempotent_terminalization:
        return (await _terminalize_task_with_retry(task_store, request, deferred=deferred)).task

    request, _request_sha256 = prepare_task_terminalization(request)
    if request.kind is TaskTerminalKind.CANCELLED:
        return await task_store.cancel_task(request.task_id, request.error)

    async def apply(lease_expires_at: datetime | None) -> Task:
        if request.kind is TaskTerminalKind.COMPLETED:
            if request.result is None:  # pragma: no cover - request model invariant
                raise AssertionError("Completed task terminalization requires a result.")
            return await task_store.complete_task(
                request.task_id,
                request.result,
                worker_id=request.worker_id,
                lease_expires_at=lease_expires_at,
                claim_generation=request.claim_generation,
                handoff_id=request.handoff_id,
            )
        if request.error is None:  # pragma: no cover - request model invariant
            raise AssertionError("Failed task terminalization requires an error.")
        return await task_store.fail_task(
            request.task_id,
            request.error,
            worker_id=request.worker_id,
            lease_expires_at=lease_expires_at,
            claim_generation=request.claim_generation,
            handoff_id=request.handoff_id,
        )

    if (
        request.worker_id is None
        or request.lease_expires_at is not None
        or request.claim_generation is not None
    ):
        return await apply(request.lease_expires_at)

    current = await task_store.load_task(request.task_id)
    if (
        current is None
        or current.worker_id != request.worker_id
        or current.interrupted_handoff_id != request.handoff_id
        or current.lease_expires_at is None
    ):
        raise TaskClaimLost("Task terminalization cannot reconstruct its exact live worker lease.")
    return await apply(current.lease_expires_at)


_TerminalizeCancellation = Callable[[TaskStore, TaskTerminalizationRequest], Awaitable[Task]]


async def _terminalize_claimed_task_or_detect_peer_winner(
    task_store: TaskStore,
    request: TaskTerminalizationRequest,
    *,
    terminalize_cancellation: _TerminalizeCancellation | None = None,
    deferred: bool = False,
) -> bool:
    """Terminalize the claim, or conservatively identify a peer winner.

    ``True`` means the task is already terminal and this request's key has no
    receipt, so another terminalization won. A receipt under this request's key
    remains an explicit conflict because it may prove changed intent.
    """

    request, _request_sha256 = prepare_task_terminalization(request)
    try:
        _, settled_by_request = await _settle_claim_or_requested_cancellation(
            task_store,
            request,
            terminalize_cancellation=terminalize_cancellation,
            deferred=deferred,
        )
    except TaskTerminalizationConflict:
        if not task_store.supports_idempotent_terminalization:
            raise
        if (
            await task_store.load_task_terminalization_receipt(
                request.task_id, request.idempotency_key
            )
            is not None
        ):
            raise
        task = await task_store.load_task(request.task_id)
        if task is not None and task.status in _TERMINAL_TASK_STATUSES:
            return True
        raise
    return settled_by_request


async def _terminalize_claimed_task_or_requested_cancellation(
    task_store: TaskStore,
    request: TaskTerminalizationRequest,
) -> Task:
    """Terminalize the claim, or settle the cancellation its own owner requested.

    A durable cancellation request of the same worker and claim wins
    terminalization. When ``request`` conflicts with it, the task is settled
    through that request instead and the cancelled task is returned. Every other
    conflict propagates, and a request of another worker or claim generation
    raises ``TaskClaimLost``.
    """

    task, _ = await _settle_claim_or_requested_cancellation(task_store, request)
    return task


async def _settle_claim_or_requested_cancellation(
    task_store: TaskStore,
    request: TaskTerminalizationRequest,
    *,
    cancellation_claim_generation: int | None = None,
    terminalize_cancellation: _TerminalizeCancellation | None = None,
    deferred: bool = False,
) -> tuple[Task, bool]:
    """The terminal task, and whether the owner's cancellation request settled it.

    The cancellation is fenced by the failing request: its worker, its handoff,
    and its claim generation. A request without one (a runtime failure, which
    carries at most the lease it was dispatched with) is checked against the
    loaded row, its lease too when it carries one, and the cancellation is then
    fenced by that row's claim generation, which lease renewals keep.
    Once settled, a repeat of the same request returns the task that request's
    receipt cancelled. A worker may supply its stable generation for cancellation
    settlement separately, preserving an elected failure request's digest.
    """

    if cancellation_claim_generation is None:
        cancellation_claim_generation = request.claim_generation

    try:
        return await _terminalize_claimed_task(task_store, request, deferred=deferred), False
    except TaskTerminalizationConflict:
        if not task_store.supports_idempotent_terminalization or request.worker_id is None:
            raise
        if (
            await task_store.load_task_terminalization_receipt(
                request.task_id, request.idempotency_key
            )
            is not None
        ):
            raise
        task = await task_store.load_task(request.task_id)
        if task is None:
            raise
        if task.status is TaskStatus.CANCELLED:
            reclaimed = (
                task.restartable
                and task.schedule is None
                and task.session_id is None
                and cancellation_claim_generation is not None
                and task.claim_generation != cancellation_claim_generation
            )
            if reclaimed and task.claim_generation != cancellation_claim_generation + 1:
                raise
            key = _task_cancellation_idempotency_key(
                task.id,
                request.worker_id,
                reclaim_generation=cancellation_claim_generation if reclaimed else None,
            )
            receipt = await task_store.load_task_terminalization_receipt(task.id, key)
            if (
                receipt is None
                or receipt.kind is not TaskTerminalKind.CANCELLED
                or receipt.worker_id != request.worker_id
                or receipt.idempotency_key != key
                or receipt.task_id != task.id
                or receipt.task != task
            ):
                raise
            if reclaimed:
                reconciliation = (task.status_payload or {}).get("cancellation_reconciliation")
                if not reconciliation:
                    raise
                evidence = TaskCancellationReconciliation.model_validate(reconciliation)
                TaskCancellationReconciliationResult(
                    request_sha256=evidence.request_sha256,
                    task=task,
                    terminalization_receipt=receipt,
                    reconciliation=evidence,
                    committed_at=receipt.committed_at,
                )
            return task, True
        if task.interrupted_handoff_id != request.handoff_id or (
            # A generation-fenced request's lease is ignored: its claim's
            # heartbeat keeps renewing it.
            request.claim_generation is None
            and request.lease_expires_at is not None
            and task.lease_expires_at != request.lease_expires_at
        ):
            raise
        # The row just loaded is this worker's claim. Fence the cancellation by
        # that claim's generation, not by the lease expiry read with it: the
        # claim's own heartbeat keeps renewing the lease, and a renewal landing
        # before the write below would otherwise lose a settlement that belongs
        # to this claim. A later claim still advances the generation.
        cancellation = _task_cancellation_terminalization_request(
            task,
            worker_id=request.worker_id,
            claim_generation=(
                task.claim_generation
                if cancellation_claim_generation is None
                else cancellation_claim_generation
            ),
        )
        if cancellation is None:
            raise
        # The worker can defer shutdown for this bounded write without shielding
        # unrelated failure publications.
        write = terminalize_cancellation or _terminalize_claimed_task
        return await write(task_store, cancellation), True


def _task_terminalization_error_is_acknowledgement_ambiguous(exc: Exception) -> bool:
    if isinstance(
        exc,
        (TaskClaimLost, TaskTerminalizationConflict, TypeError, ValueError),
    ):
        return False
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    for error_type in type(exc).__mro__:
        module = error_type.__module__
        name = error_type.__name__
        if module == "sqlite3" and name == "OperationalError":
            error_name = getattr(exc, "sqlite_errorname", None)
            return isinstance(error_name, str) and (
                error_name == "SQLITE_IOERR" or error_name.startswith("SQLITE_IOERR_")
            )
        if module.startswith("psycopg") and name == "OperationalError":
            sqlstate = getattr(exc, "sqlstate", None)
            # A server shutting down or starting up ends a session with 57P01 to
            # 57P03 (PostgreSQL's admin_shutdown, crash_shutdown and
            # cannot_connect_now) rather than only closing it; which of the two
            # the client reads depends on timing.
            return sqlstate is None or (
                isinstance(sqlstate, str)
                and (sqlstate.startswith("08") or sqlstate in {"57P01", "57P02", "57P03"})
            )
    return False


async def _keep_store_loss_recognizable(operation: Callable[[], Awaitable[_T]]) -> _T:
    """Run a store call whose failure a capture boundary detaches.

    The boundary keeps ``ConnectionError`` and ``TimeoutError`` and turns other
    types into ``RuntimeError``, a driver's own connection error among them.
    One that the rule above reads as a lost connection is raised as
    ``ConnectionError`` first, so a caller can still tell it apart.
    """

    try:
        return await operation()
    except Exception as exc:
        if type(exc) in {
            ConnectionError,
            TimeoutError,
        } or not _task_terminalization_error_is_acknowledgement_ambiguous(exc):
            raise
        raise ConnectionError(f"{type(exc).__name__}: {exc}") from exc


def _task_terminalization_error_category(exc: Exception) -> str:
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, ConnectionError):
        return "connection"
    return "database_operational"
