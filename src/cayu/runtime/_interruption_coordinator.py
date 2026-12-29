from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from math import isfinite
from typing import Any, Literal
from uuid import uuid4

from cayu._task_wait import (
    await_shielded_task_outcome,
    restore_task_cancellation_requests,
)
from cayu._validation import (
    copy_durable_metadata,
    copy_durable_record,
    copy_json_value,
)
from cayu.approvals.tools import (
    ResolutionActor,
    resolution_actor_payload,
)
from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded
from cayu.events import (
    Event,
    EventType,
    event_with_runtime_payload_authority,
)
from cayu.providers._credential_boundary import (
    copy_provider_cancellation_failures,
)
from cayu.runtime._durable_tool_round import _environment_name as _environment_name
from cayu.runtime._durable_tool_round import (
    _limit_reached_tool_call_event as _limit_reached_tool_call_event,
)
from cayu.runtime._durable_tool_round import (
    _limit_reached_tool_round_results as _limit_reached_tool_round_results,
)
from cayu.runtime._durable_tool_round import _limit_value_for_payload as _limit_value_for_payload
from cayu.runtime._event_writer import (
    RuntimeEventWriter,
)
from cayu.runtime._run_limits import (
    SessionUsageTracker,
)
from cayu.runtime._session_control import (
    SessionControl,
)
from cayu.sessions._invocation_scope import _deactivate_session_run_fence
from cayu.sessions._terminal_evidence import (
    _INTERRUPTION_TYPE_LIMIT_REACHED,
    _INTERRUPTION_TYPE_OPERATOR_REQUESTED,
    _INTERRUPTION_TYPE_RUNTIME_INTERRUPTED,
    interruption_request_id_from_payload,
)
from cayu.sessions.queries import SessionOrder, SessionQuery
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.requests import InterruptSessionRequest
from cayu.sessions.store import SessionStore
from cayu.vaults.redaction import SecretRedactor

logger = logging.getLogger(__name__)

_INTERRUPTIBLE_SESSION_STATUSES = {SessionStatus.PENDING, SessionStatus.RUNNING}
_ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS = 600
_ACTIVE_INTERRUPTED_EVENT_WAIT_INTERVAL_S = 0.01
_BACKGROUND_INTERRUPTION_CONCURRENCY = 32
_BACKGROUND_INTERRUPTION_FAILURE_DETAIL_LIMIT = 100
_BACKGROUND_INTERRUPTION_LEASE_SECONDS = 30.0
_BACKGROUND_INTERRUPTION_HEARTBEAT_SECONDS = 10.0
_BACKGROUND_INTERRUPTION_HEARTBEAT_RETRY_SECONDS = 1.0
_BACKGROUND_INTERRUPTION_ERROR_MAX_BYTES = 4096
_PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY = "pending_session_interrupt"
_PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY = "pending_interruption_cascade"

_SUPPRESS_BACKGROUND_INTERRUPTION_CASCADE: ContextVar[bool] = ContextVar(
    "cayu_suppress_background_interruption_cascade", default=False
)
_BACKGROUND_INTERRUPTION_COORDINATOR_STOP: ContextVar[asyncio.Event | None] = ContextVar(
    "cayu_background_interruption_coordinator_stop", default=None
)
_BACKGROUND_CASCADE_INTERRUPTION: ContextVar[bool] = ContextVar(
    "cayu_background_cascade_interruption", default=False
)
_BACKGROUND_CASCADE_WAIT_REENTRANT: ContextVar[bool] = ContextVar(
    "cayu_background_cascade_wait_reentrant", default=False
)
_BACKGROUND_CASCADE_ALLOW_FAILED_RETRY: ContextVar[bool] = ContextVar(
    "cayu_background_cascade_allow_failed_retry", default=True
)
_BACKGROUND_CASCADE_RECLAIM_UNSTARTED_CLAIM: ContextVar[tuple[str, int, str] | None] = ContextVar(
    "cayu_background_cascade_reclaim_unstarted_claim", default=None
)


def interruption_cascade_suppressed() -> bool:
    return _SUPPRESS_BACKGROUND_INTERRUPTION_CASCADE.get()


def background_cascade_interruption_active() -> bool:
    """Whether the current interrupt is a background cascade from a parent."""

    return _BACKGROUND_CASCADE_INTERRUPTION.get()


def interruption_cascade_lease_seconds() -> float:
    return _BACKGROUND_INTERRUPTION_LEASE_SECONDS


def _runtime_interruption_cascade_event(event: Event) -> Event:
    """Attest the durable runtime identities carried by cascade evidence."""

    fields = tuple(
        field_name
        for field_name in ("attempt_id", "retry_request_id")
        if type(event.payload.get(field_name)) is str
    )
    return event_with_runtime_payload_authority(event, *fields)


@contextmanager
def suppress_interruption_cascade() -> Iterator[None]:
    token = _SUPPRESS_BACKGROUND_INTERRUPTION_CASCADE.set(True)
    try:
        yield
    finally:
        # Async-generator finalization can run in a different Context. A token
        # cannot be reset there, and that closer's suppression state must not be
        # overwritten with the creator's previous value.
        with contextlib.suppress(ValueError):
            _SUPPRESS_BACKGROUND_INTERRUPTION_CASCADE.reset(token)


@contextmanager
def _background_cascade_interruption() -> Iterator[None]:
    token = _BACKGROUND_CASCADE_INTERRUPTION.set(True)
    try:
        yield
    finally:
        with contextlib.suppress(ValueError):
            _BACKGROUND_CASCADE_INTERRUPTION.reset(token)


@contextmanager
def _background_cascade_wait_reentrant() -> Iterator[None]:
    token = _BACKGROUND_CASCADE_WAIT_REENTRANT.set(True)
    try:
        yield
    finally:
        with contextlib.suppress(ValueError):
            _BACKGROUND_CASCADE_WAIT_REENTRANT.reset(token)


def _is_background_subagent_session(session: Session) -> bool:
    subagent = session.metadata.get("subagent")
    return isinstance(subagent, dict) and subagent.get("mode") in {
        "background",
        "durable",
    }


def _is_subagent_session(session: Session) -> bool:
    subagent = session.metadata.get("subagent")
    return isinstance(subagent, dict) and subagent.get("mode") in {
        "foreground",
        "background",
        "durable",
    }


def _interruption_cascade_marker_datetime(marker: dict[str, Any], key: str) -> datetime | None:
    value = marker.get(key)
    if value is None:
        return None
    if type(value) is not str:
        raise ValueError(f"Pending interruption cascade {key} must be an ISO datetime.")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Pending interruption cascade {key} must be an ISO datetime.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"Pending interruption cascade {key} must be timezone-aware.")
    return parsed.astimezone(UTC)


def _parse_interruption_cascade_marker_fields(
    marker: Any,
) -> (
    tuple[
        str,
        int,
        bool,
        str | None,
        datetime | None,
        datetime | None,
        tuple[Any, ...],
    ]
    | None
):
    if type(marker) is not dict:
        return None
    attempt_id = marker.get("attempt_id")
    interrupt_payload = marker.get("interrupt_payload")
    generation = marker.get("generation", 0)
    if (
        type(attempt_id) is not str
        or not attempt_id.strip()
        or type(interrupt_payload) is not dict
        or type(generation) is not int
        or generation < 0
    ):
        return None
    failure_recorded = marker.get("failure_recorded", False)
    if type(failure_recorded) is not bool:
        return None
    try:
        claim_id = marker.get("claim_id")
        claim_expires_at = _interruption_cascade_marker_datetime(
            marker,
            "claim_expires_at",
        )
        if claim_id is not None:
            if (
                type(claim_id) is not str
                or not claim_id.strip()
                or claim_expires_at is None
                or generation < 1
            ):
                return None
        elif claim_expires_at is not None:
            return None
        created_at = _interruption_cascade_marker_datetime(marker, "created_at")
    except ValueError:
        return None
    fingerprint = (
        attempt_id,
        generation,
        claim_id,
        marker.get("claim_expires_at"),
        marker.get("created_at"),
        failure_recorded,
    )
    return (
        attempt_id,
        generation,
        failure_recorded,
        claim_id,
        claim_expires_at,
        created_at,
        fingerprint,
    )


def _classify_interruption_cascade_marker(
    marker: Any,
    *,
    store_now: datetime,
) -> tuple[Literal["none", "pending", "failed"], tuple[Any, ...] | None, float | None]:
    if marker is None:
        return "none", None, None
    parsed = _parse_interruption_cascade_marker_fields(marker)
    if parsed is None:
        return "failed", None, None
    _, _, failure_recorded, claim_id, claim_expires_at, created_at, fingerprint = parsed
    if claim_id is not None:
        assert claim_expires_at is not None
        remaining_s = (claim_expires_at - store_now).total_seconds()
        if remaining_s > 0:
            return "pending", fingerprint, remaining_s
        return "failed", None, None
    if failure_recorded or created_at is None:
        return "failed", None, None
    unclaimed_grace = timedelta(seconds=interruption_cascade_lease_seconds())
    remaining_s = (created_at + unclaimed_grace - store_now).total_seconds()
    if remaining_s > 0:
        return "pending", fingerprint, remaining_s
    return "failed", None, None


def _inspect_projected_interruption_cascade_marker(
    projected: dict[str, Any] | None,
) -> tuple[Literal["none", "maybe_pending", "failed"], tuple[Any, ...] | None]:
    if projected is None:
        return "none", None
    parsed = _parse_interruption_cascade_marker_fields(projected)
    if parsed is None:
        return "failed", None
    _, _, failure_recorded, claim_id, _, created_at, fingerprint = parsed
    if claim_id is None and (failure_recorded or created_at is None):
        return "failed", None
    return "maybe_pending", fingerprint


def _require_cascade_wait_deadline(deadline: ExecutionDeadline | None) -> None:
    if deadline is not None and deadline.expired:
        raise ExecutionDeadlineExceeded(deadline, "interruption_cascade")


def _copy_interruption_cascade_retry_request(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if type(value) is not dict:
        raise ValueError("Interruption cascade retry request must be an object.")
    copied = copy_json_value(value, "retry_request")
    retry_request_id = copied.get("retry_request_id")
    if type(retry_request_id) is not str or not retry_request_id.strip():
        raise ValueError("Interruption cascade retry request ID must be a non-blank string.")
    reason = copied.get("reason")
    if reason is not None and type(reason) is not str:
        raise ValueError("Interruption cascade retry reason must be a string or null.")
    metadata = copied.get("metadata", {})
    if type(metadata) is not dict:
        raise ValueError("Interruption cascade retry metadata must be an object.")
    requested_by_payload = copied.get("requested_by")
    requested_by = (
        None
        if requested_by_payload is None
        else ResolutionActor.model_validate(requested_by_payload)
    )
    return {
        "retry_request_id": retry_request_id,
        "reason": reason,
        "metadata": copy_durable_metadata(metadata, "metadata"),
        "requested_by": resolution_actor_payload(requested_by),
    }


def _interruption_cascade_retry_event_payload(
    retry_request: dict[str, Any] | None,
) -> dict[str, Any]:
    if retry_request is None:
        return {}
    return {
        "retry_request_id": retry_request["retry_request_id"],
        "retry_reason": retry_request.get("reason"),
        "retry_metadata": retry_request.get("metadata", {}),
        "retry_requested_by": retry_request.get("requested_by"),
    }


@dataclass
class _BackgroundInterruptionCascadeState:
    parent_session_id: str
    attempt_id: str
    generation: int
    claim_id: str
    claim_deadline_monotonic: float
    reason: str | None
    metadata: dict[str, Any]
    requested_by: ResolutionActor | None
    retry_request: dict[str, Any] | None = None
    outstanding: int = 0
    failure_count: int = 0
    failure_details: list[dict[str, Any]] = field(default_factory=list)
    seen_child_ids: set[str] = field(default_factory=set)
    cascade_session_ids: set[str] = field(default_factory=set)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    claim_lost: asyncio.Event = field(default_factory=asyncio.Event)


def _consume_background_interruption_store_task(task: asyncio.Task[Any]) -> None:
    """Observe a store mutation retained past the local ownership deadline."""

    with contextlib.suppress(BaseException):
        task.result()


@dataclass(frozen=True)
class _BackgroundInterruptionNode:
    state: _BackgroundInterruptionCascadeState
    session_id: str
    session: Session | None


@dataclass(frozen=True)
class _DeferredBackgroundInterruption:
    interrupt_payload: dict[str, Any]
    retry_at_monotonic: float
    drain_required: bool
    retry_request: dict[str, Any] | None = None
    allow_failed_retry: bool = True
    reclaim_unstarted_claim: tuple[str, int, str] | None = None


class BackgroundInterruptionCoordinator:
    """Owns durable background-subagent interruption cascade orchestration."""

    def __init__(
        self,
        *,
        session_store: SessionStore,
        session_control: SessionControl[SessionUsageTracker],
        event_writer: RuntimeEventWriter,
        clock: Callable[[], datetime],
        interrupt_session: Callable[[InterruptSessionRequest], AsyncIterator[Event]],
        secret_redactor: SecretRedactor | None = None,
    ) -> None:
        self._session_store = session_store
        self._session_control = session_control
        self._event_writer = event_writer
        self._clock = clock
        self._interrupt_session = interrupt_session
        self._secret_redactor = secret_redactor or SecretRedactor()
        self._tasks: set[asyncio.Task[None]] = set()
        # Store writes that outlived their claim's deadline: waited for, never
        # cancelled, so shutdown does not release stores under them.
        self._detached_store_tasks: set[asyncio.Task[Any]] = set()
        self._tasks_by_parent: dict[str, asyncio.Task[None]] = {}
        self._stop = asyncio.Event()
        self._deferred: dict[str, _DeferredBackgroundInterruption] = {}
        self._deferred_wakeup = asyncio.Event()
        self._deferred_task: asyncio.Task[None] | None = None
        self._queue: asyncio.Queue[_BackgroundInterruptionNode] = asyncio.Queue()
        self._workers: set[asyncio.Task[None]] = set()
        self._worker_stop = asyncio.Event()
        self._states: dict[str, _BackgroundInterruptionCascadeState] = {}
        self._cascade_completions: set[asyncio.Future[None]] = set()
        self._waiters: dict[str, set[asyncio.Event]] = {}
        self._draining = False
        self._sealed = False
        self._shutdown_active = False
        self._workers_stopped = asyncio.Event()

    def _notify_waiters(self, parent_session_id: str) -> None:
        waiters = self._waiters.get(parent_session_id)
        if not waiters:
            return
        for waiter in tuple(waiters):
            waiter.set()

    def _notify_all_waiters(self) -> None:
        for waiters in tuple(self._waiters.values()):
            for waiter in tuple(waiters):
                waiter.set()

    def _has_local_cascade_activity(self, parent_session_id: str) -> bool:
        return self.is_pending(parent_session_id) or parent_session_id in self._states

    def _safe_exception_message(self, error: BaseException) -> str:
        return self._secret_redactor.redact_text_bounded(
            str(error),
            max_bytes=_BACKGROUND_INTERRUPTION_ERROR_MAX_BYTES,
        )

    def is_admitted(self, parent_session_id: str) -> bool:
        task = self._tasks_by_parent.get(parent_session_id)
        return (task is not None and not task.done()) or parent_session_id in self._deferred

    def is_pending(self, parent_session_id: str) -> bool:
        task = self._tasks_by_parent.get(parent_session_id)
        if task is not None and not task.done():
            return True
        deferred = self._deferred.get(parent_session_id)
        return deferred is not None and deferred.drain_required

    @property
    def sealed(self) -> bool:
        return self._sealed

    def seal(self) -> None:
        """Refuse new background cascades for application shutdown.

        Refused work keeps its durable parent marker for the next process to
        recover. ``drain`` itself never seals, so it remains usable selectively.
        """

        self._sealed = True

    async def drain(self, *, timeout_s: float = 10.0) -> bool:
        """Wait for accepted background interruption cascades to finish.

        Returns ``False`` when the bounded wait expires. In-memory coordinators
        and workers are then cancelled; their durable parent markers remain for
        the next process to recover. Store writes they leave behind, and
        cancelled cascades, workers and the deferred cascade still finishing
        store writes, stay retained for the next drain.
        """

        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be a finite positive number.")
        self._draining = True
        try:
            return await self._drain_background_interruptions_started(float(timeout_s))
        except BaseException:
            # The caller's cancellation is already delivered; keep its request
            # count intact so enclosing timeouts and task groups stay balanced.
            await self._cancel_background_interruption_work()
            raise
        finally:
            self._deferred.clear()
            self._deferred_task = None
            self._draining = False
            self._notify_all_waiters()

    async def _drain_background_interruptions_started(self, timeout_s: float) -> bool:
        self._deferred = {
            parent_session_id: deferred
            for parent_session_id, deferred in self._deferred.items()
            if deferred.drain_required
        }
        self._deferred_wakeup.set()
        if self._deferred and (self._deferred_task is None or self._deferred_task.done()):
            self._deferred_task = asyncio.create_task(
                self._run_deferred_background_interruption_cascades()
            )
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        drained = True
        # Recovery may run a claimed cascade directly, without a scheduled task.
        while (
            self._tasks
            or self._cascade_completions
            or self._has_drain_required_background_interruptions()
            or self._detached_store_tasks
        ):
            remaining = deadline - loop.time()
            if remaining <= 0:
                drained = False
                break
            tasks: tuple[asyncio.Future[Any], ...] = (
                *self._tasks,
                *self._detached_store_tasks,
                *self._cascade_completions,
            )
            deferred_task = self._deferred_task
            if deferred_task is not None and not deferred_task.done():
                tasks = (*tasks, deferred_task)
            if not tasks:
                await asyncio.sleep(0)
                continue
            await asyncio.wait(
                tasks,
                timeout=remaining,
                return_when=asyncio.FIRST_COMPLETED,
            )
        if not drained:
            await self._cancel_background_interruption_work()
        else:
            await self._finish_background_interruption_work()
        return drained

    async def _cancel_background_interruption_work(self) -> None:
        pending_tasks = tuple(self._tasks)
        workers = tuple(self._workers)
        deferred_task = self._deferred_task
        self._deferred_task = None
        self._deferred.clear()
        self._stop.set()
        for state in self._states.values():
            state.claim_lost.set()
        self._worker_stop.set()
        if deferred_task is not None:
            deferred_task.cancel()
        self._shutdown_active = True
        self._workers_stopped.clear()
        try:
            for task in (*pending_tasks, *workers):
                task.cancel()
            self._discard_background_interruption_queue()
            self._workers.clear()
            self._workers_stopped.set()
            # Give cooperative tasks one event-loop turn to run their finally
            # blocks. Their captured stop events remain set, so they schedule no
            # new work.
            await asyncio.sleep(0)
        finally:
            # A cancelled cascade or worker may still be finishing a store write:
            # keep it retained, even if this cleanup is itself cancelled, so a
            # later drain waits for it.
            for task in (*pending_tasks, *workers, deferred_task):
                if task is not None and not task.done():
                    self._retain_detached_store_task(task)
            self._tasks.clear()
            self._tasks_by_parent.clear()
            self._workers.clear()
            self._states.clear()
            self._stop = asyncio.Event()
            self._worker_stop = asyncio.Event()
            self._shutdown_active = False
            self._workers_stopped.clear()
            self._notify_all_waiters()

    async def _finish_background_interruption_work(self) -> None:
        deferred_task = self._deferred_task
        self._deferred_task = None
        if deferred_task is not None and not deferred_task.done():
            deferred_task.cancel()
            await asyncio.gather(deferred_task, return_exceptions=True)
        await self._stop_background_interruption_workers()

    @property
    def pending(self) -> bool:
        """Whether cascade work, or a store write it left behind, still runs."""

        return (
            bool(self._tasks)
            or bool(self._cascade_completions)
            or bool(self._deferred)
            or bool(self._detached_store_tasks)
        )

    def _retain_detached_store_task(self, task: asyncio.Task[Any]) -> None:
        self._detached_store_tasks.add(task)

        def settled(completed: asyncio.Task[Any]) -> None:
            self._detached_store_tasks.discard(completed)
            _consume_background_interruption_store_task(completed)

        task.add_done_callback(settled)

    def _has_drain_required_background_interruptions(self) -> bool:
        return any(deferred.drain_required for deferred in self._deferred.values())

    def schedule(
        self,
        *,
        parent_session_id: str,
        interrupt_payload: dict[str, Any],
        create_if_missing: bool,
        retry_request: dict[str, Any] | None = None,
        allow_during_drain: bool = False,
        allow_failed_retry: bool = True,
        reclaim_unstarted_claim: tuple[str, int, str] | None = None,
    ) -> asyncio.Task[None] | None:
        retry_request = _copy_interruption_cascade_retry_request(retry_request)
        existing = self._tasks_by_parent.get(parent_session_id)
        if existing is not None and not existing.done():
            return existing
        deferred = self._deferred.get(parent_session_id)
        if deferred is not None:
            if (
                retry_request is not None
                or (allow_failed_retry and not deferred.allow_failed_retry)
                or (
                    reclaim_unstarted_claim is not None
                    and reclaim_unstarted_claim != deferred.reclaim_unstarted_claim
                )
            ):
                self._deferred[parent_session_id] = replace(
                    deferred,
                    retry_request=(
                        retry_request if retry_request is not None else deferred.retry_request
                    ),
                    allow_failed_retry=deferred.allow_failed_retry or allow_failed_retry,
                    reclaim_unstarted_claim=(
                        reclaim_unstarted_claim
                        if reclaim_unstarted_claim is not None
                        else deferred.reclaim_unstarted_claim
                    ),
                )
            return None
        if (self._draining or self._sealed) and not allow_during_drain:
            return None
        if len(self._tasks) >= _BACKGROUND_INTERRUPTION_CONCURRENCY:
            self.defer(
                parent_session_id=parent_session_id,
                interrupt_payload=interrupt_payload,
                retry_after_seconds=0.0,
                drain_required=True,
                retry_request=retry_request,
                allow_failed_retry=allow_failed_retry,
                reclaim_unstarted_claim=reclaim_unstarted_claim,
            )
            return None
        # The cascade outlives its run/request task. Preserve tracing and other
        # context, but detach the copied parent run fence so a later epoch change
        # cannot reject durable marker updates from this background task.
        task_context = copy_context()
        task_context.run(_deactivate_session_run_fence, parent_session_id)
        task_context.run(
            _BACKGROUND_INTERRUPTION_COORDINATOR_STOP.set,
            self._stop,
        )
        task_context.run(
            _BACKGROUND_CASCADE_ALLOW_FAILED_RETRY.set,
            allow_failed_retry,
        )
        task_context.run(
            _BACKGROUND_CASCADE_RECLAIM_UNSTARTED_CLAIM.set,
            reclaim_unstarted_claim,
        )
        if create_if_missing and retry_request is None:
            cascade = self.run_cascade(
                parent_session_id=parent_session_id,
                interrupt_payload=interrupt_payload,
            )
        elif retry_request is None:
            cascade = self.run_cascade(
                parent_session_id=parent_session_id,
                interrupt_payload=interrupt_payload,
                create_if_missing=False,
            )
        else:
            cascade = self.run_cascade(
                parent_session_id=parent_session_id,
                interrupt_payload=interrupt_payload,
                create_if_missing=create_if_missing,
                retry_request=retry_request,
            )
        task = asyncio.create_task(cascade, context=task_context)
        self._tasks.add(task)
        self._tasks_by_parent[parent_session_id] = task

        def discard(completed: asyncio.Task[None]) -> None:
            self._tasks.discard(completed)
            if self._tasks_by_parent.get(parent_session_id) is completed:
                self._tasks_by_parent.pop(parent_session_id, None)
            self._deferred_wakeup.set()
            self._notify_waiters(parent_session_id)
            if completed.cancelled():
                return
            exception = completed.exception()
            if exception is not None:
                logger.error(
                    "Background interruption cascade for parent %s failed unexpectedly: "
                    "error_type=%s error=%s",
                    parent_session_id,
                    type(exception).__name__,
                    self._safe_exception_message(exception),
                )

        task.add_done_callback(discard)
        return task

    def defer(
        self,
        *,
        parent_session_id: str,
        interrupt_payload: dict[str, Any],
        retry_after_seconds: float,
        drain_required: bool,
        retry_request: dict[str, Any] | None,
        allow_failed_retry: bool = True,
        reclaim_unstarted_claim: tuple[str, int, str] | None = None,
    ) -> None:
        if (self._draining or self._sealed) and not drain_required:
            return
        retry_at_monotonic = time.monotonic() + max(0.0, retry_after_seconds)
        existing = self._deferred.get(parent_session_id)
        if existing is None:
            self._deferred[parent_session_id] = _DeferredBackgroundInterruption(
                interrupt_payload=copy_json_value(
                    interrupt_payload,
                    "interrupt_payload",
                ),
                retry_at_monotonic=retry_at_monotonic,
                drain_required=drain_required,
                retry_request=_copy_interruption_cascade_retry_request(retry_request),
                allow_failed_retry=allow_failed_retry,
                reclaim_unstarted_claim=reclaim_unstarted_claim,
            )
        else:
            self._deferred[parent_session_id] = _DeferredBackgroundInterruption(
                interrupt_payload=existing.interrupt_payload,
                retry_at_monotonic=min(
                    existing.retry_at_monotonic,
                    retry_at_monotonic,
                ),
                drain_required=existing.drain_required or drain_required,
                retry_request=(
                    _copy_interruption_cascade_retry_request(retry_request)
                    if retry_request is not None
                    else existing.retry_request
                ),
                allow_failed_retry=existing.allow_failed_retry or allow_failed_retry,
                reclaim_unstarted_claim=(
                    reclaim_unstarted_claim
                    if reclaim_unstarted_claim is not None
                    else existing.reclaim_unstarted_claim
                ),
            )
        self._deferred_wakeup.set()
        task = self._deferred_task
        if task is None or task.done():
            self._deferred_task = asyncio.create_task(
                self._run_deferred_background_interruption_cascades()
            )

    async def _run_deferred_background_interruption_cascades(self) -> None:
        try:
            while self._deferred:
                self._deferred_wakeup.clear()
                now = time.monotonic()
                available = max(
                    0,
                    _BACKGROUND_INTERRUPTION_CONCURRENCY - len(self._tasks),
                )
                due = sorted(
                    (
                        (parent_session_id, deferred)
                        for parent_session_id, deferred in (self._deferred.items())
                        if deferred.retry_at_monotonic <= now
                    ),
                    key=lambda item: item[1].retry_at_monotonic,
                )[:available]
                for parent_session_id, deferred in due:
                    self._deferred.pop(parent_session_id, None)
                    self.schedule(
                        parent_session_id=parent_session_id,
                        interrupt_payload=deferred.interrupt_payload,
                        create_if_missing=False,
                        retry_request=deferred.retry_request,
                        allow_during_drain=True,
                        allow_failed_retry=deferred.allow_failed_retry,
                        reclaim_unstarted_claim=deferred.reclaim_unstarted_claim,
                    )
                    if not self._has_local_cascade_activity(parent_session_id):
                        self._notify_waiters(parent_session_id)
                if not self._deferred:
                    return
                if due:
                    continue
                if available == 0:
                    await self._deferred_wakeup.wait()
                    continue
                next_retry_at = min(
                    deferred.retry_at_monotonic for deferred in self._deferred.values()
                )
                delay = max(0.0, next_retry_at - time.monotonic())
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(
                        self._deferred_wakeup.wait(),
                        timeout=delay,
                    )
        finally:
            if asyncio.current_task() is self._deferred_task:
                self._deferred_task = None

    def _ensure_background_interruption_workers(self) -> None:
        self._workers = {task for task in self._workers if not task.done()}
        if not self._workers and self._worker_stop.is_set():
            self._worker_stop = asyncio.Event()
        stop = self._worker_stop
        missing = _BACKGROUND_INTERRUPTION_CONCURRENCY - len(self._workers)
        for _ in range(missing):
            worker = asyncio.create_task(self._background_interruption_worker(stop))
            self._workers.add(worker)
            worker.add_done_callback(self._workers.discard)

    async def _stop_background_interruption_workers(self) -> None:
        workers = tuple(self._workers)
        self._worker_stop.set()
        for worker in workers:
            worker.cancel()
        if workers:
            await asyncio.gather(*workers, return_exceptions=True)
        self._workers.clear()
        self._worker_stop = asyncio.Event()
        self._discard_background_interruption_queue()

    def _discard_background_interruption_queue(self) -> None:
        while True:
            try:
                node = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            node.state.claim_lost.set()
            node.state.outstanding -= 1
            if node.state.outstanding == 0:
                node.state.done.set()
            self._queue.task_done()

    async def run_cascade(
        self,
        *,
        parent_session_id: str,
        interrupt_payload: dict[str, Any],
        create_if_missing: bool = True,
        retry_request: dict[str, Any] | None = None,
        allow_failed_retry: bool | None = None,
        reclaim_unstarted_claim: tuple[str, int, str] | None = None,
    ) -> None:
        effective_allow_failed_retry = (
            _BACKGROUND_CASCADE_ALLOW_FAILED_RETRY.get()
            if allow_failed_retry is None
            else allow_failed_retry
        )
        effective_reclaim_unstarted_claim = (
            _BACKGROUND_CASCADE_RECLAIM_UNSTARTED_CLAIM.get()
            if reclaim_unstarted_claim is None
            else reclaim_unstarted_claim
        )
        if _SUPPRESS_BACKGROUND_INTERRUPTION_CASCADE.get():
            return
        coordinator_stop = _BACKGROUND_INTERRUPTION_COORDINATOR_STOP.get()
        if coordinator_stop is None:
            # Direct internal calls do not run in a scheduled coordinator's
            # copied context, so bind them to the application's current
            # generation.
            coordinator_stop = self._stop
        if coordinator_stop.is_set():
            return
        if interrupt_payload.get("interruption_type") != _INTERRUPTION_TYPE_OPERATOR_REQUESTED:
            return

        try:
            reason = interrupt_payload.get("reason")
            if reason is not None and type(reason) is not str:
                raise ValueError("Operator interruption reason must be a string or null.")
            metadata = interrupt_payload.get("metadata", {})
            if type(metadata) is not dict:
                raise ValueError("Operator interruption metadata must be an object.")
            requested_by_payload = interrupt_payload.get("requested_by")
            requested_by = (
                None
                if requested_by_payload is None
                else ResolutionActor.model_validate(requested_by_payload)
            )
        except (TypeError, ValueError) as exc:
            logger.warning(
                "Background interruption cascade for parent %s has an invalid durable payload: %s",
                parent_session_id,
                self._safe_exception_message(exc),
            )
            return

        claim_started_monotonic = time.monotonic()
        claim_kwargs: dict[str, Any] = {"create_if_missing": create_if_missing}
        if retry_request is not None:
            claim_kwargs["retry_request"] = retry_request
        if not effective_allow_failed_retry:
            claim_kwargs["allow_failed_retry"] = False
        if effective_reclaim_unstarted_claim is not None:
            claim_kwargs["reclaim_unstarted_claim"] = effective_reclaim_unstarted_claim
        marker = await self.claim_pending_interruption_cascade(
            parent_session_id,
            interrupt_payload,
            **claim_kwargs,
        )
        # A storage implementation may delay or suppress task cancellation.
        # The captured generation event remains set after hard cleanup even
        # after the application has installed a fresh event for future work.
        if coordinator_stop.is_set():
            return
        if marker is None:
            current_marker = await self.load_pending_interruption_cascade(parent_session_id)
            if coordinator_stop.is_set():
                return
            if current_marker is None:
                return
            matches_unstarted_reclaim = (
                effective_reclaim_unstarted_claim is not None
                and not current_marker.get("failure_recorded", False)
                and (
                    current_marker.get("attempt_id"),
                    current_marker.get("generation", 0),
                    current_marker.get("claim_id"),
                )
                == effective_reclaim_unstarted_claim
            )
            if (
                not effective_allow_failed_retry
                and not matches_unstarted_reclaim
                and (
                    current_marker.get("failure_recorded", False)
                    or current_marker.get("generation", 0) >= 1
                )
            ):
                return
            self.defer(
                parent_session_id=parent_session_id,
                interrupt_payload=current_marker["interrupt_payload"],
                # The marker's absolute expiry belongs to the session store's
                # clock domain.  Poll the authoritative claim boundary at a
                # bounded monotonic interval instead of comparing it with the
                # worker's application clock.
                retry_after_seconds=_BACKGROUND_INTERRUPTION_HEARTBEAT_RETRY_SECONDS,
                drain_required=False,
                retry_request=retry_request,
                allow_failed_retry=effective_allow_failed_retry,
                reclaim_unstarted_claim=(
                    effective_reclaim_unstarted_claim if matches_unstarted_reclaim else None
                ),
            )
            return
        claim_deadline_monotonic = claim_started_monotonic + _BACKGROUND_INTERRUPTION_LEASE_SECONDS
        remaining_claim_seconds = claim_deadline_monotonic - time.monotonic()
        if remaining_claim_seconds <= 0:
            # Claim publication may have committed long before its acknowledgement
            # arrived.  Do not start descendant effects without enough positively
            # known lease time. A short but positive remainder is renewed
            # immediately by the heartbeat before its normal sleep interval.
            self.defer(
                parent_session_id=parent_session_id,
                interrupt_payload=interrupt_payload,
                retry_after_seconds=_BACKGROUND_INTERRUPTION_HEARTBEAT_RETRY_SECONDS,
                drain_required=False,
                retry_request=retry_request,
                allow_failed_retry=effective_allow_failed_retry,
                reclaim_unstarted_claim=(
                    marker["attempt_id"],
                    marker["generation"],
                    marker["claim_id"],
                ),
            )
            return
        state = _BackgroundInterruptionCascadeState(
            parent_session_id=parent_session_id,
            attempt_id=marker["attempt_id"],
            generation=marker["generation"],
            claim_id=marker["claim_id"],
            claim_deadline_monotonic=claim_deadline_monotonic,
            reason=reason,
            metadata=copy_durable_metadata(metadata, "metadata"),
            requested_by=requested_by,
            retry_request=_copy_interruption_cascade_retry_request(marker.get("retry_request")),
            cascade_session_ids={parent_session_id},
        )
        self._states[parent_session_id] = state
        # Unlike the caller-owned recovery task, this signal covers only the
        # cascade, including claim release, and survives hard drain cleanup.
        completion: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._cascade_completions.add(completion)
        heartbeat = asyncio.create_task(self._heartbeat_background_interruption_claim(state))
        try:
            with _background_cascade_wait_reentrant():
                await self._run_claimed_background_interruption_cascade(state)
        finally:
            try:
                heartbeat.cancel()
                await asyncio.gather(heartbeat, return_exceptions=True)
                if self._shutdown_active:
                    await self._workers_stopped.wait()
                with contextlib.suppress(Exception):
                    await self.release_pending_interruption_cascade_claim(
                        state.parent_session_id,
                        state.attempt_id,
                        state.generation,
                        state.claim_id,
                    )
            finally:
                if self._states.get(parent_session_id) is state:
                    self._states.pop(parent_session_id, None)
                self._cascade_completions.discard(completion)
                completion.set_result(None)
                self._notify_waiters(parent_session_id)

    async def _run_claimed_background_interruption_cascade(
        self,
        state: _BackgroundInterruptionCascadeState,
    ) -> None:
        parent_session_id = state.parent_session_id
        self._ensure_background_interruption_workers()
        self._enqueue_background_interruption_node(
            state,
            session_id=parent_session_id,
            session=None,
        )
        await state.done.wait()
        if state.claim_lost.is_set():
            return

        if state.failure_count:
            try:
                recorded = await self.mark_pending_interruption_cascade_failed(
                    parent_session_id,
                    state.attempt_id,
                    state.generation,
                    state.claim_id,
                )
                if not recorded:
                    return
                parent = await self._session_store.load(parent_session_id)
                if parent is None:
                    return
                await self._event_writer.emit(
                    _runtime_interruption_cascade_event(
                        Event(
                            type=EventType.SESSION_INTERRUPTION_CASCADE_FAILED,
                            session_id=parent.id,
                            agent_name=parent.agent_name,
                            environment_name=parent.environment_name,
                            payload={
                                "interruption_type": _INTERRUPTION_TYPE_OPERATOR_REQUESTED,
                                "attempt_id": state.attempt_id,
                                "generation": state.generation,
                                "failure_count": state.failure_count,
                                "failures": state.failure_details,
                                "failures_truncated": state.failure_count
                                > len(state.failure_details),
                                **_interruption_cascade_retry_event_payload(state.retry_request),
                            },
                        )
                    )
                )
            except Exception as exc:
                logger.warning(
                    "Could not persist background interruption cascade failure for parent %s: %s",
                    parent_session_id,
                    self._safe_exception_message(exc),
                )
            return

        try:
            parent = await self._session_store.load(parent_session_id)
            if parent is None:
                return
            marker = await self.load_pending_interruption_cascade(parent_session_id)
            if (
                marker is None
                or marker.get("attempt_id") != state.attempt_id
                or marker.get("generation") != state.generation
                or marker.get("claim_id") != state.claim_id
            ):
                return
            failure_recorded = marker.get("failure_recorded", False)
            if failure_recorded:
                await self._event_writer.emit(
                    _runtime_interruption_cascade_event(
                        Event(
                            type=EventType.SESSION_INTERRUPTION_CASCADE_COMPLETED,
                            session_id=parent.id,
                            agent_name=parent.agent_name,
                            environment_name=parent.environment_name,
                            payload={
                                "interruption_type": _INTERRUPTION_TYPE_OPERATOR_REQUESTED,
                                "attempt_id": state.attempt_id,
                                "generation": state.generation,
                                "descendant_count": len(state.cascade_session_ids) - 1,
                                **_interruption_cascade_retry_event_payload(state.retry_request),
                            },
                        )
                    )
                )
            try:
                await self.complete_pending_interruption_cascade(
                    parent_session_id,
                    state.attempt_id,
                    state.generation,
                    state.claim_id,
                )
            except Exception as exc:
                await self._record_background_interruption_completion_failure(
                    state,
                    parent,
                    exc,
                )
        except Exception as exc:
            logger.warning(
                "Could not persist background interruption cascade completion for parent %s: %s",
                parent_session_id,
                self._safe_exception_message(exc),
            )

    async def _record_background_interruption_completion_failure(
        self,
        state: _BackgroundInterruptionCascadeState,
        parent: Session,
        exc: Exception,
    ) -> None:
        try:
            recorded = await self.mark_pending_interruption_cascade_failed(
                state.parent_session_id,
                state.attempt_id,
                state.generation,
                state.claim_id,
            )
            if not recorded:
                return
            await self._event_writer.emit(
                _runtime_interruption_cascade_event(
                    Event(
                        type=EventType.SESSION_INTERRUPTION_CASCADE_FAILED,
                        session_id=parent.id,
                        agent_name=parent.agent_name,
                        environment_name=parent.environment_name,
                        payload={
                            "interruption_type": _INTERRUPTION_TYPE_OPERATOR_REQUESTED,
                            "attempt_id": state.attempt_id,
                            "generation": state.generation,
                            "failure_count": 1,
                            "failures": [
                                {
                                    "scope": "parent",
                                    "session_id": parent.id,
                                    "reason": "completion_checkpoint_clear_failed",
                                    "error_type": type(exc).__name__,
                                }
                            ],
                            "failures_truncated": False,
                            **_interruption_cascade_retry_event_payload(state.retry_request),
                        },
                    )
                )
            )
        except Exception as record_exc:
            logger.warning(
                "Could not persist background interruption completion failure for parent %s: %s",
                state.parent_session_id,
                self._safe_exception_message(record_exc),
            )

    async def _heartbeat_background_interruption_claim(
        self,
        state: _BackgroundInterruptionCascadeState,
    ) -> None:
        claim_deadline = state.claim_deadline_monotonic
        sleep_seconds = _BACKGROUND_INTERRUPTION_HEARTBEAT_SECONDS
        while True:
            remaining = claim_deadline - time.monotonic()
            if remaining <= 0:
                state.claim_lost.set()
                return
            await asyncio.sleep(sleep_seconds if remaining > sleep_seconds else 0)
            renewal_started_monotonic = time.monotonic()

            async def renew_claim() -> bool:
                return await self.renew_pending_interruption_cascade_claim(
                    state.parent_session_id,
                    state.attempt_id,
                    state.generation,
                    state.claim_id,
                )

            renewal_task = asyncio.create_task(renew_claim())
            try:
                outcome = await await_shielded_task_outcome(
                    renewal_task,
                    timeout_s=max(0.0, claim_deadline - time.monotonic()),
                )
            except asyncio.CancelledError:
                self._retain_detached_store_task(renewal_task)
                raise
            if outcome.cancellation is not None:
                self._retain_detached_store_task(renewal_task)
                raise outcome.cancellation
            if outcome.timed_out:
                self._retain_detached_store_task(renewal_task)
                state.claim_lost.set()
                return
            if outcome.error is not None:
                if not isinstance(outcome.error, Exception):
                    raise outcome.error
                exc = outcome.error
                logger.warning(
                    "Could not renew background interruption claim for parent %s: %s",
                    state.parent_session_id,
                    self._safe_exception_message(exc),
                )
                now = time.monotonic()
                if now >= claim_deadline:
                    state.claim_lost.set()
                    return
                remaining = max(0.0, claim_deadline - now)
                sleep_seconds = min(
                    _BACKGROUND_INTERRUPTION_HEARTBEAT_RETRY_SECONDS,
                    remaining,
                )
                continue
            renewed = outcome.result
            if not renewed:
                state.claim_lost.set()
                return
            claim_deadline = renewal_started_monotonic + _BACKGROUND_INTERRUPTION_LEASE_SECONDS
            state.claim_deadline_monotonic = claim_deadline
            if time.monotonic() >= claim_deadline:
                state.claim_lost.set()
                return
            sleep_seconds = _BACKGROUND_INTERRUPTION_HEARTBEAT_SECONDS

    def _enqueue_background_interruption_node(
        self,
        state: _BackgroundInterruptionCascadeState,
        *,
        session_id: str,
        session: Session | None,
    ) -> None:
        state.outstanding += 1
        self._queue.put_nowait(
            _BackgroundInterruptionNode(
                state=state,
                session_id=session_id,
                session=session,
            )
        )

    async def _background_interruption_worker(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            node = await self._queue.get()
            try:
                with _background_cascade_wait_reentrant():
                    await self._process_background_interruption_node(node)
            except asyncio.CancelledError:
                node.state.claim_lost.set()
                raise
            except Exception as exc:
                self._record_background_interruption_failure(
                    node.state,
                    {
                        "scope": "worker",
                        "session_id": node.session_id,
                        "reason": "unexpected_worker_failure",
                        "error_type": type(exc).__name__,
                    },
                )
                logger.error(
                    "Unexpected background interruption worker failure for %s: "
                    "error_type=%s error=%s",
                    node.session_id,
                    type(exc).__name__,
                    self._safe_exception_message(exc),
                )
            finally:
                node.state.outstanding -= 1
                if node.state.outstanding == 0:
                    node.state.done.set()
                self._queue.task_done()
            if stop.is_set():
                return

    async def _process_background_interruption_node(
        self,
        node: _BackgroundInterruptionNode,
    ) -> None:
        state = node.state
        if state.claim_lost.is_set():
            return
        session = node.session
        if (
            session is not None
            and _is_background_subagent_session(session)
            and session.status
            in {
                *_INTERRUPTIBLE_SESSION_STATUSES,
                SessionStatus.INTERRUPTING,
            }
        ):
            await self._interrupt_background_session_while_claimed(state, session)
        if state.claim_lost.is_set():
            return
        await self._enqueue_background_descendants(state, node.session_id)

    async def _interrupt_background_session_while_claimed(
        self,
        state: _BackgroundInterruptionCascadeState,
        session: Session,
    ) -> None:
        """Stop one descendant operation when its cascade generation loses ownership."""

        interruption_task = asyncio.create_task(
            self._interrupt_background_session(state, session),
            name="cayu-background-interruption-node",
        )
        claim_lost_task = asyncio.create_task(
            state.claim_lost.wait(),
            name="cayu-background-interruption-claim-loss",
        )
        retained_cancellation: asyncio.CancelledError | None = None
        cancellation_requests_consumed = 0
        try:
            done, _pending = await asyncio.wait(
                {interruption_task, claim_lost_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if interruption_task in done:
                await interruption_task
                return
            interruption_task.cancel("Background interruption cascade ownership was lost.")
            outcome = await await_shielded_task_outcome(interruption_task)
            if outcome.cancellation is not None:
                retained_cancellation = outcome.cancellation
                cancellation_requests_consumed = outcome.cancellation_requests_consumed
            if outcome.error is not None and not isinstance(
                outcome.error,
                asyncio.CancelledError,
            ):
                raise outcome.error
            # Cancellation delivered by this branch is the expected cooperative
            # stop signal. The claim-lost generation must not record it as a child
            # interruption failure or enqueue more descendants.
        except asyncio.CancelledError:
            if not interruption_task.done():
                interruption_task.cancel()
            await asyncio.gather(interruption_task, return_exceptions=True)
            raise
        finally:
            if not claim_lost_task.done():
                claim_lost_task.cancel()
            await asyncio.gather(claim_lost_task, return_exceptions=True)
        if retained_cancellation is not None:
            restore_task_cancellation_requests(
                cancellation_requests_consumed,
                cancellation=retained_cancellation,
            )
            raise retained_cancellation

    async def _interrupt_background_session(
        self,
        state: _BackgroundInterruptionCascadeState,
        session: Session,
    ) -> None:
        if session.status == SessionStatus.INTERRUPTING:
            reconciled = await self._wait_for_background_session_interruption(session.id)
            if reconciled:
                return
            await self._record_background_interruption_error(
                state,
                session,
                TimeoutError(f"Session interruption is still finalizing: {session.id}"),
            )
            return
        try:
            with suppress_interruption_cascade(), _background_cascade_interruption():
                async for _event in self._interrupt_session(
                    InterruptSessionRequest(
                        session_id=session.id,
                        reason=state.reason or "Parent session interrupted.",
                        metadata={
                            "source": "background_subagent_parent_interrupt",
                            "parent_session_id": state.parent_session_id,
                            "parent_metadata": copy_json_value(state.metadata, "metadata"),
                        },
                        requested_by=state.requested_by,
                    )
                ):
                    pass
        except TimeoutError as exc:
            await self._record_background_interruption_error(state, session, exc)
        except (KeyError, ValueError) as exc:
            await self._record_background_interruption_error(state, session, exc)
        except Exception as exc:
            await self._record_background_interruption_error(state, session, exc)

    async def _wait_for_background_session_interruption(self, session_id: str) -> bool:
        pending_interrupt_payload = await self.load_pending_session_interrupt_payload(
            session_id,
            default={},
        )
        interruption_request_id = interruption_request_id_from_payload(pending_interrupt_payload)
        for attempt in range(_ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS):
            if (
                await self._session_control.latest_interrupted_event(
                    session_id,
                    interruption_request_id=interruption_request_id,
                )
                is not None
            ):
                return True
            session = await self._session_store.load(session_id)
            if session is None or session.status in {
                SessionStatus.COMPLETED,
                SessionStatus.FAILED,
            }:
                return True
            if session.status != SessionStatus.INTERRUPTING:
                return False
            if attempt < _ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS - 1:
                await asyncio.sleep(_ACTIVE_INTERRUPTED_EVENT_WAIT_INTERVAL_S)
        return False

    async def _record_background_interruption_error(
        self,
        state: _BackgroundInterruptionCascadeState,
        session: Session,
        exc: Exception,
    ) -> None:
        try:
            reloaded = await self._session_store.load(session.id)
        except Exception as reload_exc:
            self._record_background_interruption_failure(
                state,
                {
                    "scope": "child",
                    "session_id": session.id,
                    "reason": "status_unknown_after_interruption_error",
                    "error_type": type(exc).__name__,
                    "reload_error_type": type(reload_exc).__name__,
                },
            )
            return
        if reloaded is None or reloaded.status not in {
            *_INTERRUPTIBLE_SESSION_STATUSES,
            SessionStatus.INTERRUPTING,
        }:
            return
        self._record_background_interruption_failure(
            state,
            {
                "scope": "child",
                "session_id": session.id,
                "status": reloaded.status.value,
                "reason": (
                    "interruption_still_finalizing"
                    if reloaded.status == SessionStatus.INTERRUPTING
                    else "interruption_request_failed"
                ),
                "error_type": type(exc).__name__,
            },
        )

    async def _enqueue_background_descendants(
        self,
        state: _BackgroundInterruptionCascadeState,
        parent_session_id: str,
    ) -> None:
        offset = 0
        try:
            while True:
                if state.claim_lost.is_set():
                    return
                page = (
                    await self._session_store.list_sessions(
                        SessionQuery(
                            parent_session_id=parent_session_id,
                            limit=1000,
                            offset=offset,
                            order_by=SessionOrder.CREATED_AT_ASC,
                        )
                    )
                ).sessions
                if not page:
                    break
                for child in page:
                    if state.claim_lost.is_set():
                        return
                    if not _is_subagent_session(child):
                        continue
                    if child.id in state.seen_child_ids:
                        continue
                    state.seen_child_ids.add(child.id)
                    if _is_background_subagent_session(child):
                        state.cascade_session_ids.add(child.id)
                    self._enqueue_background_interruption_node(
                        state,
                        session_id=child.id,
                        session=child,
                    )
                if len(page) < 1000:
                    break
                offset += len(page)
        except Exception as exc:
            self._record_background_interruption_failure(
                state,
                {
                    "scope": "listing",
                    "parent_session_id": parent_session_id,
                    "reason": "child_listing_failed",
                    "error_type": type(exc).__name__,
                },
            )

    @staticmethod
    def _record_background_interruption_failure(
        state: _BackgroundInterruptionCascadeState,
        detail: dict[str, Any],
    ) -> None:
        state.failure_count += 1
        if len(state.failure_details) < _BACKGROUND_INTERRUPTION_FAILURE_DETAIL_LIMIT:
            state.failure_details.append(detail)

    async def load_pending_session_interrupt_payload(
        self,
        session_id: str,
        *,
        default: dict[str, Any],
    ) -> dict[str, Any]:
        from cayu.sessions import _page_reads as page_reads

        checkpoint = await page_reads.load_checkpoint_fields_or_full(
            self._session_store, session_id, (_PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY,)
        )
        if checkpoint is None:
            return copy_json_value(default, "interrupt_payload")
        copied_checkpoint = copy_durable_record(checkpoint, "checkpoint")
        value = copied_checkpoint.get(_PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY)
        if value is None:
            return copy_json_value(default, "interrupt_payload")
        if type(value) is not dict:
            raise ValueError("Pending session interrupt checkpoint must be an object.")
        payload = copy_json_value(value, "interrupt_payload")
        if "provider_cancellation_failures" in payload:
            failures = copy_provider_cancellation_failures(
                payload["provider_cancellation_failures"]
            )
            if not failures:
                raise ValueError("Provider cancellation diagnostics cannot be empty.")
            interruption_type = payload.get("interruption_type")
            if type(interruption_type) is not str or interruption_type not in (
                _INTERRUPTION_TYPE_LIMIT_REACHED,
                _INTERRUPTION_TYPE_OPERATOR_REQUESTED,
                _INTERRUPTION_TYPE_RUNTIME_INTERRUPTED,
            ):
                raise ValueError("Provider cancellation interruption type is invalid.")
            if interruption_request_id_from_payload(payload) is None:
                raise ValueError("Provider cancellation interruption request ID is missing.")
            payload["provider_cancellation_failures"] = [dict(item) for item in failures]
        return payload

    async def load_pending_interruption_cascade(
        self,
        session_id: str,
    ) -> dict[str, Any] | None:
        checkpoint = await self._session_store.load_checkpoint(session_id)
        if checkpoint is None:
            return None
        marker = checkpoint.get(_PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY)
        if marker is None:
            return None
        if type(marker) is not dict:
            raise ValueError("Pending interruption cascade checkpoint must be an object.")
        copied_marker = copy_json_value(marker, "pending_interruption_cascade")
        attempt_id = copied_marker.get("attempt_id")
        interrupt_payload = copied_marker.get("interrupt_payload")
        if type(attempt_id) is not str or not attempt_id.strip():
            raise ValueError("Pending interruption cascade attempt_id must be a non-blank string.")
        if type(interrupt_payload) is not dict:
            raise ValueError("Pending interruption cascade payload must be an object.")
        failure_recorded = copied_marker.get("failure_recorded", False)
        if type(failure_recorded) is not bool:
            raise ValueError("Pending interruption cascade failure_recorded must be a boolean.")
        generation = copied_marker.get("generation", 0)
        if type(generation) is not int or generation < 0:
            raise ValueError("Pending interruption cascade generation must be non-negative.")
        claim_id = copied_marker.get("claim_id")
        claim_expires_at = _interruption_cascade_marker_datetime(
            copied_marker,
            "claim_expires_at",
        )
        if claim_id is not None:
            if type(claim_id) is not str or not claim_id.strip() or claim_expires_at is None:
                raise ValueError("Pending interruption cascade claim is invalid.")
        elif claim_expires_at is not None:
            raise ValueError("Pending interruption cascade claim is invalid.")
        retry_request = _copy_interruption_cascade_retry_request(copied_marker.get("retry_request"))
        if retry_request is not None:
            copied_marker["retry_request"] = retry_request
        _interruption_cascade_marker_datetime(copied_marker, "created_at")
        return copied_marker

    async def claim_pending_interruption_cascade(
        self,
        session_id: str,
        interrupt_payload: dict[str, Any],
        *,
        create_if_missing: bool = True,
        retry_request: dict[str, Any] | None = None,
        allow_failed_retry: bool = True,
        reclaim_unstarted_claim: tuple[str, int, str] | None = None,
    ) -> dict[str, Any] | None:
        retry_request = _copy_interruption_cascade_retry_request(retry_request)
        resolved_marker: dict[str, Any] | None = None

        def transform(
            _session: Session,
            checkpoint: dict[str, Any] | None,
            now: datetime,
        ) -> dict[str, Any] | None:
            nonlocal resolved_marker
            copied_checkpoint = (
                {} if checkpoint is None else copy_durable_record(checkpoint, "checkpoint")
            )
            existing = copied_checkpoint.get(_PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY)
            if existing is None:
                if not create_if_missing:
                    return None
                marker = {
                    "attempt_id": str(uuid4()),
                    "interrupt_payload": copy_json_value(interrupt_payload, "interrupt_payload"),
                    "created_at": now.isoformat(),
                }
            elif type(existing) is not dict:
                raise ValueError("Pending interruption cascade checkpoint must be an object.")
            else:
                marker = copy_json_value(existing, "pending_interruption_cascade")
            attempt_id = marker.get("attempt_id")
            if type(attempt_id) is not str or not attempt_id.strip():
                raise ValueError(
                    "Pending interruption cascade attempt_id must be a non-blank string."
                )
            if type(marker.get("interrupt_payload")) is not dict:
                raise ValueError("Pending interruption cascade payload must be an object.")
            existing_retry_request = _copy_interruption_cascade_retry_request(
                marker.get("retry_request")
            )
            if retry_request is not None:
                marker["retry_request"] = copy_json_value(retry_request, "retry_request")
            elif existing_retry_request is not None:
                marker["retry_request"] = existing_retry_request
            failure_recorded = marker.get("failure_recorded", False)
            if type(failure_recorded) is not bool:
                raise ValueError("Pending interruption cascade failure_recorded must be a boolean.")
            generation = marker.get("generation", 0)
            if type(generation) is not int or generation < 0:
                raise ValueError("Pending interruption cascade generation must be non-negative.")
            claim_id = marker.get("claim_id")
            is_unstarted_reclaim = (
                reclaim_unstarted_claim is not None
                and not failure_recorded
                and (attempt_id, generation, claim_id) == reclaim_unstarted_claim
            )
            if (
                not allow_failed_retry
                and not is_unstarted_reclaim
                and (failure_recorded or generation >= 1)
            ):
                return None
            claim_expires_at = _interruption_cascade_marker_datetime(
                marker,
                "claim_expires_at",
            )
            if claim_id is not None:
                if type(claim_id) is not str or not claim_id.strip() or claim_expires_at is None:
                    raise ValueError("Pending interruption cascade claim is invalid.")
                if claim_expires_at > now:
                    return None
            elif claim_expires_at is not None:
                raise ValueError("Pending interruption cascade claim is invalid.")
            marker.setdefault("created_at", now.isoformat())
            marker["generation"] = generation + 1
            marker["claim_id"] = str(uuid4())
            marker["claim_expires_at"] = (
                now + timedelta(seconds=interruption_cascade_lease_seconds())
            ).isoformat()
            copied_checkpoint[_PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY] = marker
            resolved_marker = copy_json_value(marker, "pending_interruption_cascade")
            return copied_checkpoint

        await self._session_store.transform_checkpoint_with_store_time(session_id, transform)
        return resolved_marker

    async def mark_pending_interruption_cascade_failed(
        self,
        session_id: str,
        attempt_id: str,
        generation: int,
        claim_id: str,
    ) -> bool:
        recorded = False

        def transform(
            _session: Session,
            checkpoint: dict[str, Any] | None,
            now: datetime,
        ) -> dict[str, Any] | None:
            nonlocal recorded
            if checkpoint is None:
                return None
            copied_checkpoint = copy_durable_record(checkpoint, "checkpoint")
            marker = copied_checkpoint.get(_PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY)
            if (
                type(marker) is not dict
                or marker.get("attempt_id") != attempt_id
                or marker.get("generation") != generation
                or marker.get("claim_id") != claim_id
            ):
                return None
            claim_expires_at = _interruption_cascade_marker_datetime(
                marker,
                "claim_expires_at",
            )
            if claim_expires_at is None or claim_expires_at <= now:
                return None
            marker["failure_recorded"] = True
            marker.pop("claim_id", None)
            marker.pop("claim_expires_at", None)
            recorded = True
            return copied_checkpoint

        await self._session_store.transform_checkpoint_with_store_time(session_id, transform)
        return recorded

    async def complete_pending_interruption_cascade(
        self,
        session_id: str,
        attempt_id: str,
        generation: int,
        claim_id: str,
    ) -> tuple[bool, bool]:
        cleared = False
        failure_recorded = False

        def transform(
            _session: Session,
            checkpoint: dict[str, Any] | None,
            now: datetime,
        ) -> dict[str, Any] | None:
            nonlocal cleared, failure_recorded
            if checkpoint is None:
                return None
            copied_checkpoint = copy_durable_record(checkpoint, "checkpoint")
            marker = copied_checkpoint.get(_PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY)
            if (
                type(marker) is not dict
                or marker.get("attempt_id") != attempt_id
                or marker.get("generation") != generation
                or marker.get("claim_id") != claim_id
            ):
                return None
            claim_expires_at = _interruption_cascade_marker_datetime(
                marker,
                "claim_expires_at",
            )
            if claim_expires_at is None or claim_expires_at <= now:
                return None
            current_failure_recorded = marker.get("failure_recorded", False)
            if type(current_failure_recorded) is not bool:
                raise ValueError("Pending interruption cascade failure_recorded must be a boolean.")
            failure_recorded = current_failure_recorded
            copied_checkpoint.pop(_PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY)
            cleared = True
            return copied_checkpoint

        await self._session_store.transform_checkpoint_with_store_time(session_id, transform)
        return cleared, failure_recorded

    async def renew_pending_interruption_cascade_claim(
        self,
        session_id: str,
        attempt_id: str,
        generation: int,
        claim_id: str,
    ) -> bool:
        renewed = False

        def transform(
            _session: Session,
            checkpoint: dict[str, Any] | None,
            now: datetime,
        ) -> dict[str, Any] | None:
            nonlocal renewed
            if checkpoint is None:
                return None
            copied_checkpoint = copy_durable_record(checkpoint, "checkpoint")
            marker = copied_checkpoint.get(_PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY)
            if (
                type(marker) is not dict
                or marker.get("attempt_id") != attempt_id
                or marker.get("generation") != generation
                or marker.get("claim_id") != claim_id
            ):
                return None
            claim_expires_at = _interruption_cascade_marker_datetime(
                marker,
                "claim_expires_at",
            )
            if claim_expires_at is None or claim_expires_at <= now:
                return None
            marker["claim_expires_at"] = (
                now + timedelta(seconds=interruption_cascade_lease_seconds())
            ).isoformat()
            renewed = True
            return copied_checkpoint

        await self._session_store.transform_checkpoint_with_store_time(session_id, transform)
        return renewed

    async def release_pending_interruption_cascade_claim(
        self,
        session_id: str,
        attempt_id: str,
        generation: int,
        claim_id: str,
    ) -> None:
        def transform(
            _session: Session,
            checkpoint: dict[str, Any] | None,
            now: datetime,
        ) -> dict[str, Any] | None:
            if checkpoint is None:
                return None
            copied_checkpoint = copy_durable_record(checkpoint, "checkpoint")
            marker = copied_checkpoint.get(_PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY)
            if (
                type(marker) is not dict
                or marker.get("attempt_id") != attempt_id
                or marker.get("generation") != generation
                or marker.get("claim_id") != claim_id
            ):
                return None
            claim_expires_at = _interruption_cascade_marker_datetime(
                marker,
                "claim_expires_at",
            )
            if claim_expires_at is None or claim_expires_at <= now:
                return None
            marker.pop("claim_id", None)
            marker.pop("claim_expires_at", None)
            return copied_checkpoint

        await self._session_store.transform_checkpoint_with_store_time(session_id, transform)

    async def _inspect_durable_cascade_with_store_time(
        self,
        session_id: str,
    ) -> tuple[Literal["none", "pending", "failed"], tuple[Any, ...] | None, float | None]:
        durable_status: Literal["none", "pending", "failed"] = "none"
        fingerprint: tuple[Any, ...] | None = None
        remaining_s: float | None = None

        def inspect(
            _session: Session,
            checkpoint: dict[str, Any] | None,
            store_now: datetime,
        ) -> None:
            nonlocal durable_status, fingerprint, remaining_s
            marker = (
                None
                if checkpoint is None
                else checkpoint.get(_PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY)
            )
            durable_status, fingerprint, remaining_s = _classify_interruption_cascade_marker(
                marker,
                store_now=store_now,
            )
            return None

        await self._session_store.transform_checkpoint_with_store_time(session_id, inspect)
        return durable_status, fingerprint, remaining_s

    async def cascade_status(self, session_id: str) -> str:
        """Return the public control-plane state of a session's durable cascade."""
        durable_status, _, _ = await self._inspect_durable_cascade_with_store_time(session_id)
        if self.is_pending(session_id):
            return "pending"
        return durable_status

    async def wait_for_pending_interruption_cascade(
        self,
        session_id: str,
        *,
        deadline: ExecutionDeadline | None = None,
    ) -> Literal["none", "pending", "failed"]:
        """Observe an in-progress cascade until it settles, fails, or expires.

        Strictly read-only: never claims or retries a cascade, and returns
        ``"pending"`` immediately when invoked from inside a running cascade
        hook or event sink so coordinator-owned callbacks cannot deadlock
        against their own parent.
        """
        if background_cascade_interruption_active() or _BACKGROUND_CASCADE_WAIT_REENTRANT.get():
            return "pending"
        _require_cascade_wait_deadline(deadline)
        remaining = None if deadline is None else deadline.remaining_seconds()
        if remaining is not None and remaining <= 0:
            assert deadline is not None
            raise ExecutionDeadlineExceeded(deadline, "interruption_cascade")
        try:
            async with asyncio.timeout(remaining) as timer:
                result = await self._wait_for_pending_interruption_cascade_body(
                    session_id,
                    deadline=deadline,
                )
        except TimeoutError:
            if not timer.expired() or deadline is None:
                raise
            raise ExecutionDeadlineExceeded(deadline, "interruption_cascade") from None
        _require_cascade_wait_deadline(deadline)
        return result

    async def _wait_for_pending_interruption_cascade_body(
        self,
        session_id: str,
        *,
        deadline: ExecutionDeadline | None,
    ) -> Literal["none", "pending", "failed"]:
        while True:
            _require_cascade_wait_deadline(deadline)
            while self._has_local_cascade_activity(session_id):
                _require_cascade_wait_deadline(deadline)
                waiter = asyncio.Event()
                waiters = self._waiters.setdefault(session_id, set())
                waiters.add(waiter)
                try:
                    if not self._has_local_cascade_activity(session_id):
                        break
                    await waiter.wait()
                finally:
                    waiters.discard(waiter)
                    if not waiters:
                        self._waiters.pop(session_id, None)

            _require_cascade_wait_deadline(deadline)
            projected = await self._session_store.load_interruption_cascade_marker(session_id)
            _require_cascade_wait_deadline(deadline)
            proj_state, _ = _inspect_projected_interruption_cascade_marker(projected)
            if proj_state == "none":
                return "none"
            if proj_state == "failed":
                if self._has_local_cascade_activity(session_id):
                    continue
                return "failed"

            try:
                (
                    durable_status,
                    fingerprint,
                    remaining_s,
                ) = await self._inspect_durable_cascade_with_store_time(session_id)
            except KeyError:
                _require_cascade_wait_deadline(deadline)
                return "none"
            _require_cascade_wait_deadline(deadline)
            if durable_status == "none":
                return "none"
            if durable_status == "failed":
                if self._has_local_cascade_activity(session_id):
                    continue
                return "failed"

            assert remaining_s is not None
            recheck_window = min(
                max(remaining_s, _ACTIVE_INTERRUPTED_EVENT_WAIT_INTERVAL_S),
                _BACKGROUND_INTERRUPTION_HEARTBEAT_RETRY_SECONDS,
            )
            recheck_at = time.monotonic() + recheck_window
            poll_interval = _ACTIVE_INTERRUPTED_EVENT_WAIT_INTERVAL_S
            while True:
                if self._has_local_cascade_activity(session_id):
                    break
                _require_cascade_wait_deadline(deadline)
                until_recheck = max(0.0, recheck_at - time.monotonic())
                sleep_s = min(poll_interval, until_recheck)
                if deadline is not None:
                    deadline_remaining = deadline.remaining_seconds()
                    if deadline_remaining is not None:
                        if deadline_remaining <= 0:
                            raise ExecutionDeadlineExceeded(deadline, "interruption_cascade")
                        sleep_s = min(sleep_s, deadline_remaining)
                if sleep_s > 0:
                    await asyncio.sleep(sleep_s)
                if self._has_local_cascade_activity(session_id):
                    break
                _require_cascade_wait_deadline(deadline)
                projected = await self._session_store.load_interruption_cascade_marker(session_id)
                _require_cascade_wait_deadline(deadline)
                proj_state, proj_fingerprint = _inspect_projected_interruption_cascade_marker(
                    projected
                )
                if proj_state == "none":
                    return "none"
                if proj_state == "failed":
                    if self._has_local_cascade_activity(session_id):
                        break
                    return "failed"
                if proj_fingerprint != fingerprint or time.monotonic() >= recheck_at:
                    break
                poll_interval = min(
                    poll_interval * 2.0,
                    _BACKGROUND_INTERRUPTION_HEARTBEAT_RETRY_SECONDS,
                )

    async def clear_pending_interruption_cascade(self, session_id: str) -> str | None:
        cleared_attempt_id: str | None = None

        def transform(_session: Session, checkpoint: dict[str, Any] | None) -> dict[str, Any]:
            nonlocal cleared_attempt_id
            if checkpoint is None:
                return {}
            copied_checkpoint = copy_durable_record(checkpoint, "checkpoint")
            marker = copied_checkpoint.pop(_PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY, None)
            if marker is None:
                return copied_checkpoint
            if type(marker) is not dict or type(marker.get("attempt_id")) is not str:
                raise ValueError("Pending interruption cascade checkpoint is invalid.")
            cleared_attempt_id = marker["attempt_id"]
            return copied_checkpoint

        await self._session_store.transform_checkpoint(session_id, transform)
        return cleared_attempt_id
