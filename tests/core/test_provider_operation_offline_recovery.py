from __future__ import annotations

import asyncio
import logging
import traceback
import warnings
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from uuid import uuid4

import pytest
from tests.core._bounded_waits import (
    FAKE_STEP_TIMEOUT_SECONDS,
    wait_for_caller_settlement,
    wait_for_fake_step,
)
from tests.core._execution_profile_fixtures import (
    create_admitted_session,
    profiled_session_identity,
)
from tests.core._session_operation_fault_harness import (
    CommitEvidence,
    Delegate,
    FailBeforeCommit,
    InjectedSessionOperationPublicationError,
    PauseBeforeTransform,
    PublicationBarrier,
    PublicationFaultActionKind,
    SessionOperationFaultHarness,
    SessionOperationFaultRule,
    SessionOperationSelector,
)
from tests.provider_traceback_assertions import is_cayu_source_filename

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.approvals.tools import ResolutionActor, ToolApprovalDecision, ToolApprovalRequest
from cayu.budgets.base import (
    BudgetLedger,
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    InMemoryBudgetLedger,
    _effective_budget_limit_id,
    budget_settlement_event_id,
    budget_settlement_id,
    request_budget_limits_for_session,
)
from cayu.budgets.billing import BillingIdentity
from cayu.budgets.pricing import ModelPrice, PriceBook
from cayu.budgets.run_limits import RunLimits
from cayu.budgets.usage import SessionUsageSummary
from cayu.context.base import MessageWindowContextPolicy, context_input_coverage
from cayu.context.structured_output import (
    STRUCTURED_OUTPUT_TOOL_NAME,
    StructuredOutputSpec,
)
from cayu.context.thinking import ThinkingConfig
from cayu.events import Event, EventType
from cayu.execution_units import ModelAttemptIdentity
from cayu.messages import Message, ThinkingPart
from cayu.observability.events import EventSink, InMemoryEventSink
from cayu.observability.hooks import RuntimeHook, RuntimeHookContext, RuntimeHookPhase
from cayu.providers.base import ModelProvider, ModelProviderError, ModelRequest, ModelStreamEvent
from cayu.providers.operations import (
    ProviderOperationAdapter,
    ProviderOperationCancellationSupport,
    ProviderOperationConnection,
    ProviderOperationMode,
    ProviderOperationSnapshot,
    ProviderOperationStartIdempotencySupport,
    ProviderOperationStartRecoveryRequest,
    ProviderOperationStartRequest,
    ProviderOperationState,
    ProviderOperationStatus,
)
from cayu.providers.retry_policy import RetryPolicy
from cayu.releases import RELEASE_ID_ENV, ReleaseIdentity, recorded_release_identity
from cayu.runtime import _provider_disposition_recovery as provider_disposition_module
from cayu.runtime import _provider_operation_cancellation_owner as cancellation_owner
from cayu.runtime._event_projection import PRIVATE_EVENT_AUTHORITY
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._model_completion_contracts import (
    ModelCompletionManualRecoveryRequired,
    ModelCompletionRecoveryContext,
)
from cayu.runtime._model_errors import _BillingIdentityResolutionCancelled
from cayu.runtime._provider_operation_recovery_owner import (
    _ProviderRecoveryRequiredPublicationFailureEvidence,
)
from cayu.runtime._session_run.checkpoint_replacement import (
    _replace_checkpoint_preserving_runtime_state,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.execution_profiles import (
    ExecutionProfileComponentClass,
    ExecutionProfileIdentity,
    ExecutionProfileMismatchError,
    active_invocation_execution_profile_from_checkpoint,
    direct_tool_capability_ceiling_component,
    execution_profile_with_component,
)
from cayu.runtime.provider_operations import (
    ProviderOperationAccountingStatus,
    ProviderOperationCancellationStatus,
    ProviderOperationEvidenceError,
    ProviderOperationInspectionStatus,
    ProviderOperationPendingDisposition,
    ProviderOperationResolutionAction,
    ProviderOperationResolutionConflict,
    ProviderOperationResolutionRequest,
    ProviderOperationUnavailableReason,
    _parse_provider_operation_resolution_record,
    _resolution_record_digest,
    commit_provider_operation_progress,
    inspect_provider_operation,
    load_pending_provider_operation_disposition,
    load_provider_operation_resolution,
    provider_operation_progress_envelope,
    provider_operation_progress_event_id,
    provider_operation_resolution_outcome_event_id,
    provider_operation_resolution_storage_key,
    resolve_provider_operation_stage,
)
from cayu.sessions._invocation_scope import _deactivate_session_run_fence
from cayu.sessions._invocation_terminal_decision import (
    settled_invocation_terminal_decision_from_checkpoint,
)
from cayu.sessions._model_stage import ModelCompletionStageRequest
from cayu.sessions._operation_records import SessionOperationPublication
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.interactions import InteractionStatus, InteractionSummaryEvidence
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus, SessionStatusConflict
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
    IncompleteSessionsRecoveryRequest,
)
from cayu.sessions.requests import (
    ForkSessionRequest,
    InterruptSessionRequest,
    ResumeRequest,
    RunRequest,
)
from cayu.sessions.store import SessionStore
from cayu.storage.budget_ledger import SQLiteBudgetLedger
from cayu.storage.sqlite import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks.creation import TaskCreate
from cayu.tasks.handoff import interrupted_task_handoff_request
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import TaskClaimLost, TaskStatus
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.exposure import (
    ResolvedToolExposure,
    ToolCapabilityCeiling,
    ToolExposureDecision,
    ToolExposurePolicy,
    ToolExposurePolicyRequest,
    resolved_tool_exposure_authority,
)
from cayu.tools.policy import AllowAllToolPolicy, AlwaysRequireApprovalToolPolicy, ToolPolicy
from cayu.vaults.redaction import SecretRedactor


class _OfflineOperationAdapter(ProviderOperationAdapter):
    def __init__(
        self,
        status: ProviderOperationStatus,
        *,
        events: tuple[ModelStreamEvent, ...] | None = None,
    ) -> None:
        self.status = status
        self.state = ProviderOperationState(
            operation_id="response_offline_123",
            stream_protocol="responses-v1",
            recovery_metadata={"cursor": 0},
        )
        self.start_calls = 0
        self.start_requests: list[ProviderOperationStartRequest] = []
        self.retrieve_calls: list[ProviderOperationState] = []
        self.events = events
        self.start_events: tuple[ModelStreamEvent, ...] | None = None

    async def start(self, request: ProviderOperationStartRequest) -> ProviderOperationConnection:
        self.start_requests.append(request)
        self.start_calls += 1
        if self.start_events is None:
            raise AssertionError("offline recovery must not submit a replacement operation")

        async def events() -> AsyncIterator[ModelStreamEvent]:
            if self.start_events is None:  # pragma: no cover - captured above
                raise AssertionError("start events disappeared")
            for cursor, event in enumerate(self.start_events, start=1):
                if event.recovery_metadata is None:
                    event = ModelStreamEvent.model_validate(
                        {
                            **event.model_dump(mode="python"),
                            "recovery_metadata": {"cursor": cursor},
                        }
                    )
                yield event

        return ProviderOperationConnection(
            state=ProviderOperationState(
                operation_id=f"response_resumed_{self.start_calls}",
                stream_protocol="responses-v1",
                recovery_metadata={"cursor": 0},
            ),
            status=ProviderOperationStatus.IN_PROGRESS,
            events=events(),
        )

    async def retrieve(self, state: ProviderOperationState) -> ProviderOperationSnapshot:
        self.retrieve_calls.append(state)
        events = self.events or (
            ModelStreamEvent.text_delta("finished while offline"),
            ModelStreamEvent.completed(
                {
                    "finish_reason": "stop",
                    "usage": {"input_tokens": 3, "output_tokens": 4},
                }
            ),
        )
        return ProviderOperationSnapshot(
            state=self.state,
            status=self.status,
            events=events if self.status is ProviderOperationStatus.COMPLETED else (),
        )

    async def reconnect(self, state: ProviderOperationState) -> ProviderOperationConnection:
        raise AssertionError("offline terminal retrieval must not reconnect a stream")

    async def cancel(self, state: ProviderOperationState) -> ProviderOperationSnapshot:
        raise AssertionError("offline recovery must not cancel the operation")


class _SimulatedProcessLoss(BaseException):
    pass


class _BudgetedOfflineOperationAdapter(_OfflineOperationAdapter):
    def __init__(self) -> None:
        super().__init__(ProviderOperationStatus.IN_PROGRESS)

    async def start(self, request: ProviderOperationStartRequest) -> ProviderOperationConnection:
        del request
        self.start_calls += 1

        async def events() -> AsyncIterator[ModelStreamEvent]:
            raise _SimulatedProcessLoss("worker lost after provider operation publication")
            yield  # pragma: no cover - keeps this an async generator

        return ProviderOperationConnection(
            state=self.state,
            status=ProviderOperationStatus.IN_PROGRESS,
            events=events(),
        )


class _OfflineOperationProvider(ModelProvider):
    name = "offline-operation"

    def __init__(
        self,
        status: ProviderOperationStatus,
        *,
        events: tuple[ModelStreamEvent, ...] | None = None,
    ) -> None:
        self.adapter = _OfflineOperationAdapter(status, events=events)

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:opo-adapter",
            behavior_version="1",
            implementation_version="1",
        )

    @property
    def provider_operation_mode(self) -> ProviderOperationMode:
        return ProviderOperationMode.BACKGROUND

    @property
    def provider_operations(self) -> ProviderOperationAdapter:
        return self.adapter

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        raise AssertionError("offline recovery must not use the synchronous stream")
        yield  # pragma: no cover


class _FailOnceFallbackBillingProvider(_OfflineOperationProvider):
    name = "fail-once-fallback-billing"

    def __init__(self) -> None:
        super().__init__(ProviderOperationStatus.UNAVAILABLE)
        self.billing_calls = 0

    async def billing_identity_for_request(
        self,
        request: ModelRequest,
    ) -> BillingIdentity | None:
        del request
        self.billing_calls += 1
        if self.billing_calls == 1:
            raise RuntimeError("fallback billing lookup failed before provider dispatch")
        return None


class _BlockingFallbackBillingProvider(_OfflineOperationProvider):
    name = "blocking-fallback-billing"

    def __init__(self) -> None:
        super().__init__(ProviderOperationStatus.UNAVAILABLE)
        self.billing_calls = 0
        self.billing_entered = asyncio.Event()

    async def billing_identity_for_request(
        self,
        request: ModelRequest,
    ) -> BillingIdentity | None:
        del request
        self.billing_calls += 1
        if self.billing_calls == 1:
            self.billing_entered.set()
            await asyncio.Event().wait()
        return None


class _BudgetedOfflineOperationProvider(_OfflineOperationProvider):
    name = "budgeted-offline-operation"

    def __init__(self) -> None:
        self.adapter = _BudgetedOfflineOperationAdapter()


class _IdempotentAmbiguousStartAdapter(_OfflineOperationAdapter):
    def __init__(self) -> None:
        super().__init__(ProviderOperationStatus.COMPLETED)
        self.start_keys: list[str] = []
        self.recovery_keys: list[str] = []

    @property
    def start_idempotency_support(self) -> ProviderOperationStartIdempotencySupport:
        return ProviderOperationStartIdempotencySupport.EXACT

    async def start(self, request: ProviderOperationStartRequest) -> ProviderOperationConnection:
        self.start_calls += 1
        self.start_keys.append(request.idempotency_key)
        raise _SimulatedProcessLoss(
            "worker lost after provider acceptance but before identity publication"
        )

    async def recover_start(
        self,
        request: ProviderOperationStartRecoveryRequest,
    ) -> ProviderOperationConnection:
        self.recovery_keys.append(request.idempotency_key)

        async def events() -> AsyncIterator[ModelStreamEvent]:
            if False:  # pragma: no cover - defines an empty async iterator
                yield ModelStreamEvent.text_delta("")

        return ProviderOperationConnection(
            state=self.state,
            status=ProviderOperationStatus.COMPLETED,
            events=events(),
        )


class _IdempotentAmbiguousStartProvider(_OfflineOperationProvider):
    name = "idempotent-ambiguous-start"

    def __init__(self) -> None:
        self.adapter = _IdempotentAmbiguousStartAdapter()


class _CloseFailingRecoveryEvents:
    def __init__(self, failure: BaseException) -> None:
        self.failure = failure
        self.close_calls = 0

    def __aiter__(self) -> _CloseFailingRecoveryEvents:
        return self

    async def __anext__(self) -> ModelStreamEvent:
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.close_calls += 1
        raise self.failure


class _YieldThenCloseFailingRecoveryEvents:
    def __init__(self, event: Any, failure: BaseException) -> None:
        self.event = event
        self.failure = failure
        self.yielded = False
        self.close_calls = 0

    def __aiter__(self) -> _YieldThenCloseFailingRecoveryEvents:
        return self

    async def __anext__(self) -> Any:
        if self.yielded:
            raise StopAsyncIteration
        self.yielded = True
        return self.event

    async def aclose(self) -> None:
        self.close_calls += 1
        raise self.failure


class _CloseRecordingRecoveryEvents:
    def __init__(self) -> None:
        self.close_calls = 0

    def __aiter__(self) -> _CloseRecordingRecoveryEvents:
        return self

    async def __anext__(self) -> ModelStreamEvent:
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.close_calls += 1


class _BlockingRecoveryCloseEvents:
    def __init__(
        self,
        *,
        failure_after_release: BaseException | None = None,
    ) -> None:
        self.close_entered = asyncio.Event()
        self.release_close = asyncio.Event()
        self.close_finished = asyncio.Event()
        self.failure_after_release = failure_after_release
        self.cancellation_observed = False

    def __aiter__(self) -> _BlockingRecoveryCloseEvents:
        return self

    async def __anext__(self) -> ModelStreamEvent:
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.close_entered.set()
        try:
            await self.release_close.wait()
        except asyncio.CancelledError:
            self.cancellation_observed = True
            raise
        finally:
            self.close_finished.set()
        if self.failure_after_release is not None:
            raise self.failure_after_release


async def _cancel_recovery_owner_before_releasing_work(
    owner: asyncio.Task[Any],
    *,
    store: SessionStore,
    session_id: str,
    release: asyncio.Event,
    message: str,
) -> None:
    """Caller cancellation retains opaque work and its exact recovery claim."""

    try:
        checkpoint = await store.load_checkpoint(session_id)
        assert checkpoint is not None
        claim_id = checkpoint["incomplete_session_recovery_claim"]["claim_id"]
        assert owner.cancel(message)
        for _ in range(3):
            await asyncio.sleep(0)
        assert owner.cancelling() == 1
        assert not owner.done()
        retained = await store.load_checkpoint(session_id)
        assert retained is not None
        assert retained["incomplete_session_recovery_claim"]["claim_id"] == claim_id
    finally:
        release.set()


def _exception_graph_reference_count(
    error: BaseException,
    target: BaseException,
) -> int:
    """Count exact references while expanding each exception node once."""

    pending = [error]
    expanded: set[int] = set()
    references = 0
    while pending:
        candidate = pending.pop()
        if candidate is target:
            references += 1
        candidate_id = id(candidate)
        if candidate_id in expanded:
            continue
        expanded.add(candidate_id)
        if isinstance(candidate, BaseExceptionGroup):
            pending.extend(candidate.exceptions)
        if candidate.__cause__ is not None:
            pending.append(candidate.__cause__)
        if candidate.__context__ is not None:
            pending.append(candidate.__context__)
    return references


def _exception_graph_type_count(
    error: BaseException,
    expected_type: type[BaseException],
) -> int:
    pending = [error]
    expanded: set[int] = set()
    matches = 0
    while pending:
        candidate = pending.pop()
        candidate_id = id(candidate)
        if candidate_id in expanded:
            continue
        expanded.add(candidate_id)
        if isinstance(candidate, expected_type):
            matches += 1
        if isinstance(candidate, BaseExceptionGroup):
            pending.extend(candidate.exceptions)
        if candidate.__cause__ is not None:
            pending.append(candidate.__cause__)
        elif candidate.__context__ is not None:
            pending.append(candidate.__context__)
    return matches


class _UnsupportedAmbiguousStartAdapter(_OfflineOperationAdapter):
    def __init__(self) -> None:
        super().__init__(ProviderOperationStatus.IN_PROGRESS)

    async def start(self, request: ProviderOperationStartRequest) -> ProviderOperationConnection:
        if self.start_calls == 0:
            self.start_calls += 1
            raise _SimulatedProcessLoss(
                "worker lost after an unsupported start may have reached the provider"
            )
        return await _OfflineOperationAdapter.start(self, request)


class _UnsupportedAmbiguousStartProvider(_OfflineOperationProvider):
    name = "unsupported-ambiguous-start"

    def __init__(self) -> None:
        self.adapter = _UnsupportedAmbiguousStartAdapter()


class _ResumableBudgetedOfflineOperationAdapter(_BudgetedOfflineOperationAdapter):
    async def start(self, request: ProviderOperationStartRequest) -> ProviderOperationConnection:
        if self.start_calls == 0:
            return await super().start(request)
        return await _OfflineOperationAdapter.start(self, request)


class _ResumableBudgetedOfflineOperationProvider(_OfflineOperationProvider):
    name = "resumable-budgeted-offline-operation"

    def __init__(self) -> None:
        self.adapter = _ResumableBudgetedOfflineOperationAdapter()


class _LoseFirstRecoverySettlementAcknowledgement(InMemoryBudgetLedger):
    def __init__(self) -> None:
        super().__init__(reservation_ttl_seconds=None)
        self.reconcile_calls = 0

    async def reconcile(self, **kwargs):
        reconciliation = await super().reconcile(**kwargs)
        self.reconcile_calls += 1
        if self.reconcile_calls == 1:
            raise RuntimeError("provider recovery settlement acknowledgement lost after commit")
        return reconciliation


class _BlockingReservationLoadLedger(InMemoryBudgetLedger):
    def __init__(self) -> None:
        super().__init__(reservation_ttl_seconds=None)
        self.load_entered = asyncio.Event()
        self.load_release = asyncio.Event()

    async def load_reservation(self, reservation_id: str):
        self.load_entered.set()
        await self.load_release.wait()
        return await super().load_reservation(reservation_id)


class _ConcurrentResolutionReservationLoadLedger(InMemoryBudgetLedger):
    def __init__(self) -> None:
        super().__init__(reservation_ttl_seconds=None)
        self._remaining_blocked_loads = 0
        self.concurrent_loads_entered = asyncio.Event()
        self.concurrent_loads_release = asyncio.Event()

    def block_next_two_loads(self) -> None:
        self._remaining_blocked_loads = 2

    async def load_reservation(self, reservation_id: str):
        if self._remaining_blocked_loads > 0:
            self._remaining_blocked_loads -= 1
            if self._remaining_blocked_loads == 0:
                self.concurrent_loads_entered.set()
            await self.concurrent_loads_release.wait()
        return await super().load_reservation(reservation_id)


class _BlockingReconciliationLedger(InMemoryBudgetLedger):
    def __init__(self) -> None:
        super().__init__(reservation_ttl_seconds=None)
        self.reconcile_entered = asyncio.Event()
        self.reconcile_release = asyncio.Event()

    async def reconcile(self, **kwargs):
        self.reconcile_entered.set()
        await self.reconcile_release.wait()
        return await super().reconcile(**kwargs)


class _CancellableBudgetedOfflineOperationAdapter(_BudgetedOfflineOperationAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.cancel_calls: list[ProviderOperationState] = []

    @property
    def cancellation_support(self) -> ProviderOperationCancellationSupport:
        return ProviderOperationCancellationSupport.SUPPORTED

    async def cancel(self, state: ProviderOperationState) -> ProviderOperationSnapshot:
        self.cancel_calls.append(state)
        self.status = ProviderOperationStatus.CANCELLED
        return ProviderOperationSnapshot(state=state, status=self.status)


class _CancellableBudgetedOfflineOperationProvider(_OfflineOperationProvider):
    name = "cancellable-budgeted-offline-operation"

    def __init__(self) -> None:
        self.adapter = _CancellableBudgetedOfflineOperationAdapter()


class _LiveCancellableBudgetedOperationAdapter(_CancellableBudgetedOfflineOperationAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.stream_started = asyncio.Event()

    async def start(self, request: ProviderOperationStartRequest) -> ProviderOperationConnection:
        del request
        self.start_calls += 1

        async def events() -> AsyncIterator[ModelStreamEvent]:
            self.stream_started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")
            yield  # pragma: no cover - keeps this an async generator

        return ProviderOperationConnection(
            state=self.state,
            status=ProviderOperationStatus.IN_PROGRESS,
            events=events(),
        )


class _LiveCancellableBudgetedOperationProvider(_OfflineOperationProvider):
    name = "live-cancellable-budgeted-operation"

    def __init__(self) -> None:
        self.adapter = _LiveCancellableBudgetedOperationAdapter()


class _CancellableOfflineOperationAdapter(_OfflineOperationAdapter):
    def __init__(self) -> None:
        super().__init__(ProviderOperationStatus.IN_PROGRESS)
        self.cancel_calls: list[ProviderOperationState] = []

    @property
    def cancellation_support(self) -> ProviderOperationCancellationSupport:
        return ProviderOperationCancellationSupport.SUPPORTED

    async def cancel(self, state: ProviderOperationState) -> ProviderOperationSnapshot:
        self.cancel_calls.append(state)
        self.status = ProviderOperationStatus.CANCELLED
        return ProviderOperationSnapshot(state=state, status=self.status)


class _CancellableOfflineOperationProvider(_OfflineOperationProvider):
    name = "cancellable-offline-operation"

    def __init__(self) -> None:
        self.adapter = _CancellableOfflineOperationAdapter()


class _BlockingCancellationAdapter(_CancellableOfflineOperationAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.cancel_entered = asyncio.Event()
        self.cancel_release = asyncio.Event()
        self.cancel_exited = asyncio.Event()
        self.cancel_reason: str | None = None

    async def cancel(self, state: ProviderOperationState) -> ProviderOperationSnapshot:
        self.cancel_calls.append(state)
        self.cancel_entered.set()
        try:
            await self.cancel_release.wait()
            self.status = ProviderOperationStatus.CANCELLED
            return ProviderOperationSnapshot(state=state, status=self.status)
        except asyncio.CancelledError as exc:
            self.cancel_reason = str(exc)
            raise
        finally:
            self.cancel_exited.set()


class _BlockingCancellationProvider(_OfflineOperationProvider):
    name = "blocking-cancellation"

    def __init__(self) -> None:
        self.adapter = _BlockingCancellationAdapter()


class _CompletionWinsCancellationAdapter(_CancellableOfflineOperationAdapter):
    async def cancel(self, state: ProviderOperationState) -> ProviderOperationSnapshot:
        self.cancel_calls.append(state)
        self.status = ProviderOperationStatus.COMPLETED
        return await self.retrieve(state)


class _CompletionWinsCancellationProvider(_OfflineOperationProvider):
    name = "completion-wins-cancellation"

    def __init__(self) -> None:
        self.adapter = _CompletionWinsCancellationAdapter()


class _LostCancellationAcknowledgementAdapter(_CancellableOfflineOperationAdapter):
    async def cancel(self, state: ProviderOperationState) -> ProviderOperationSnapshot:
        self.cancel_calls.append(state)
        self.status = ProviderOperationStatus.CANCELLED
        raise TimeoutError("provider cancelled but acknowledgement was lost")


class _LostCancellationAcknowledgementProvider(_OfflineOperationProvider):
    name = "lost-cancellation-acknowledgement"

    def __init__(self) -> None:
        self.adapter = _LostCancellationAcknowledgementAdapter()


class _FenceOnCancellationRequestStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.fenced = False

    async def publish_checkpoint_and_events(self, session_id: str, **kwargs):
        events = kwargs["events"]
        if (
            any(event.type is EventType.PROVIDER_OPERATION_CANCEL_REQUESTED for event in events)
            and not self.fenced
        ):
            self.fenced = True
            fenced = await self.fence_stalled_run(
                session_id,
                statuses={SessionStatus.INTERRUPTING},
                inactive_for_seconds=0,
            )
            assert fenced is not None
        return await super().publish_checkpoint_and_events(session_id, **kwargs)

    async def publish_checkpoint_and_events_with_store_time(self, session_id: str, **kwargs):
        events = kwargs["events"]
        if (
            any(event.type is EventType.PROVIDER_OPERATION_CANCEL_REQUESTED for event in events)
            and not self.fenced
        ):
            self.fenced = True
            fenced = await self.fence_stalled_run(
                session_id,
                statuses={SessionStatus.INTERRUPTING},
                inactive_for_seconds=0,
            )
            assert fenced is not None
        return await super().publish_checkpoint_and_events_with_store_time(
            session_id,
            **kwargs,
        )


class _CommitThenRaiseInterruptionClaimStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.interruption_claim_committed = False

    async def fence_run_and_transform_checkpoint(self, session_id: str, **kwargs):
        result = await super().fence_run_and_transform_checkpoint(session_id, **kwargs)
        if not self.interruption_claim_committed and kwargs["statuses"] == {
            SessionStatus.INTERRUPTING
        }:
            self.interruption_claim_committed = True
            raise ConnectionError("interruption claim acknowledgement lost after commit")
        return result


class _CrashAfterCancellationEventStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1

    def __init__(self, crash_after: EventType, *, ownership_clock=None) -> None:
        super().__init__(ownership_clock=ownership_clock)
        self.crash_after = crash_after
        self.crashed = False

    async def publish_checkpoint_and_events(self, session_id: str, **kwargs):
        result = await super().publish_checkpoint_and_events(session_id, **kwargs)
        if not self.crashed and any(event.type is self.crash_after for event in kwargs["events"]):
            self.crashed = True
            raise _SimulatedProcessLoss("worker died after durable cancellation claim")
        return result

    async def publish_checkpoint_and_events_with_store_time(self, session_id: str, **kwargs):
        result = await super().publish_checkpoint_and_events_with_store_time(
            session_id,
            **kwargs,
        )
        if not self.crashed and any(event.type is self.crash_after for event in kwargs["events"]):
            self.crashed = True
            raise _SimulatedProcessLoss("worker died after durable cancellation claim")
        return result


class _CrashBeforeCancellationResolutionStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1

    def __init__(self, *, ownership_clock=None) -> None:
        super().__init__(ownership_clock=ownership_clock)
        self.crashed = False

    async def publish_checkpoint_and_events_with_store_time(self, session_id: str, **kwargs):
        if not self.crashed and any(
            event.type is EventType.PROVIDER_OPERATION_CANCEL_RESOLVED for event in kwargs["events"]
        ):
            self.crashed = True
            raise _SimulatedProcessLoss(
                "worker died after provider cancellation but before resolution publication"
            )
        return await super().publish_checkpoint_and_events_with_store_time(
            session_id,
            **kwargs,
        )


class _CorruptCancellationEvidenceStore(_CrashAfterCancellationEventStore):
    invocation_lifecycle_command_version = 1

    def __init__(self, corruption: Literal["event_id", "run_epoch"]) -> None:
        super().__init__(EventType.PROVIDER_OPERATION_CANCEL_RESOLVED)
        self.corruption = corruption
        self.corrupt_cancellation_evidence = False

    async def query_events(self, query):
        records = await super().query_events(query)
        if not self.corrupt_cancellation_evidence:
            return records
        corrupted = []
        for record in records:
            if record.event.type is not EventType.PROVIDER_OPERATION_CANCEL_RESOLVED:
                corrupted.append(record)
                continue
            if self.corruption == "event_id":
                event = record.event.model_copy(update={"id": "provider-cancel:v1:corrupt"})
            else:
                payload = dict(record.event.payload)
                payload["run_epoch"] = "corrupt"
                event = record.event.model_copy(update={"payload": payload})
            corrupted.append(record.model_copy(update={"event": event}))
        return corrupted


class _FailCancellationClaimHeartbeatStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1

    def __init__(self, *, ownership_clock, cancel_entered: asyncio.Event) -> None:
        super().__init__(ownership_clock=ownership_clock)
        self.cancel_entered = cancel_entered
        self.fail_heartbeat = False
        self.heartbeat_failed = asyncio.Event()

    async def publish_checkpoint_and_events(self, session_id: str, **kwargs):
        events = kwargs["events"]
        if any(event.type is EventType.PROVIDER_OPERATION_CANCEL_REQUESTED for event in events):
            self.fail_heartbeat = True
        elif self.fail_heartbeat and not events:
            self.fail_heartbeat = False
            await self.cancel_entered.wait()
            self.heartbeat_failed.set()
            raise OSError("transient cancellation-claim heartbeat failure")
        return await super().publish_checkpoint_and_events(session_id, **kwargs)

    async def publish_checkpoint_and_events_with_store_time(self, session_id: str, **kwargs):
        events = kwargs["events"]
        if any(event.type is EventType.PROVIDER_OPERATION_CANCEL_REQUESTED for event in events):
            self.fail_heartbeat = True
        elif self.fail_heartbeat and not events:
            self.fail_heartbeat = False
            await self.cancel_entered.wait()
            self.heartbeat_failed.set()
            raise OSError("transient cancellation-claim heartbeat failure")
        return await super().publish_checkpoint_and_events_with_store_time(
            session_id,
            **kwargs,
        )


class _DelayCancellationResolutionAcknowledgementStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.resolution_committed = asyncio.Event()
        self.heartbeat_observed_release = asyncio.Event()

    async def publish_checkpoint_and_events_with_store_time(self, session_id: str, **kwargs):
        try:
            result = await super().publish_checkpoint_and_events_with_store_time(
                session_id,
                **kwargs,
            )
        except cancellation_owner._ProviderOperationCancellationClaimReleaseObserved:
            assert self.resolution_committed.is_set()
            assert not kwargs["events"]
            self.heartbeat_observed_release.set()
            raise
        if any(
            event.type is EventType.PROVIDER_OPERATION_CANCEL_RESOLVED for event in kwargs["events"]
        ):
            self.resolution_committed.set()
            # Hold the acknowledgement until a real heartbeat observes the
            # intentional release, regardless of how the event loop is scheduled.
            await asyncio.wait_for(self.heartbeat_observed_release.wait(), timeout=5)
        return result


class _DelayCancellationClaimAcknowledgementStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.claim_committed = asyncio.Event()
        self.release_acknowledgement = asyncio.Event()

    async def publish_checkpoint_and_events_with_store_time(self, session_id: str, **kwargs):
        result = await super().publish_checkpoint_and_events_with_store_time(
            session_id,
            **kwargs,
        )
        if any(
            event.type is EventType.PROVIDER_OPERATION_CANCEL_REQUESTED
            for event in kwargs["events"]
        ):
            self.claim_committed.set()
            await self.release_acknowledgement.wait()
        return result


class _CorruptResolutionProfileEventStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.corrupt_resolution_profile = False

    async def query_events(self, query):
        records = await super().query_events(query)
        if not self.corrupt_resolution_profile:
            return records
        corrupted = []
        for record in records:
            if record.event.type is not EventType.PROVIDER_OPERATION_RESOLVED:
                corrupted.append(record)
                continue
            payload = dict(record.event.payload)
            payload["execution_profile_fingerprint"] = "0" * 64
            corrupted.append(
                record.model_copy(
                    update={"event": record.event.model_copy(update={"payload": payload})}
                )
            )
        return corrupted


class _LegacyResolutionProfileStore(InMemorySessionStore):
    """Persist provider-resolution evidence in the pre-attribution shape."""

    invocation_lifecycle_command_version = 1

    # This shim changes only the persisted resolution representation while
    # delegating the atomic checkpoint/stage-release transaction to the
    # conforming in-memory store below.
    supports_atomic_model_completion_stage_release = True

    async def publish_session_operation(self, session_id: str, **kwargs):
        events = kwargs["events"]
        if not any(event.type is EventType.PROVIDER_OPERATION_RESOLVED for event in events):
            return await super().publish_session_operation(session_id, **kwargs)

        operation_transform = kwargs["operation_transform"]

        def legacy_operation_transform(session, checkpoint, current_record):
            publication = operation_transform(session, checkpoint, current_record)
            operation_records = {
                key: dict(record) for key, record in publication.operation_records.items()
            }
            for record in operation_records.values():
                if record.get("record_type") != "cayu.provider-operation-resolution":
                    continue
                record.pop("execution_profile_fingerprint", None)
                record["record_digest"] = _resolution_record_digest(record)
            return publication.model_copy(update={"operation_records": operation_records})

        legacy_events = []
        for event in events:
            if event.type is not EventType.PROVIDER_OPERATION_RESOLVED:
                legacy_events.append(event)
                continue
            payload = dict(event.payload)
            payload.pop("execution_profile_fingerprint", None)
            legacy_events.append(event.model_copy(update={"payload": payload}))
        return await super().publish_session_operation(
            session_id,
            **{
                **kwargs,
                "operation_transform": legacy_operation_transform,
                "events": legacy_events,
            },
        )


class _BlockingInterruptionTransitionStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.transition_entered = asyncio.Event()
        self.transition_release = asyncio.Event()

    async def transition_status_and_checkpoint(self, session_id: str, **kwargs):
        self.transition_entered.set()
        await self.transition_release.wait()
        return await super().transition_status_and_checkpoint(session_id, **kwargs)


class _RecordingInterruptedProfileHook(RuntimeHook):
    name = "offline-interruption-profile-hook"

    def __init__(self) -> None:
        self.execution_profiles: list[ExecutionProfileIdentity | None] = []

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:provider-operation-offline-recovery:interruption-hook",
            behavior_version="1",
            implementation_version="1",
        )

    async def after_session_interrupted(self, context: RuntimeHookContext) -> None:
        self.execution_profiles.append(context.execution_profile)


class _IdentityAwareOfflineProvider(_OfflineOperationProvider):
    def __init__(self, identity: BillingIdentity) -> None:
        super().__init__(ProviderOperationStatus.COMPLETED)
        self.identity = identity

    def billing_identity_for_completion(
        self,
        identity: BillingIdentity | None,
        payload: dict,
    ) -> BillingIdentity | None:
        del payload
        assert identity == self.identity
        return identity


class _LookupTool(Tool):
    spec = ToolSpec(
        name="lookup",
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        effect=ToolEffect.NONE,
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests:provider-operation-offline-recovery:lookup-tool",
            behavior_version="1",
            implementation_version="1",
        ),
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        del ctx, args
        return ToolResult(content="lookup complete")


class _RecordingLookupTool(_LookupTool):
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        del ctx
        self.calls.append(args)
        return ToolResult(content="lookup complete")


class _ArchiveTool(Tool):
    spec = ToolSpec(
        name="archive",
        effect=ToolEffect.NONE,
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests:provider-operation-offline-recovery:archive-tool",
            behavior_version="1",
            implementation_version="1",
        ),
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        del ctx, args
        return ToolResult(content="archive complete")


class _RecomputedEmptyExposurePolicy(ToolExposurePolicy):
    def __init__(self) -> None:
        self.requests: list[ToolExposurePolicyRequest] = []

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:provider-operation-offline-recovery:request-dependent-exposure",
            behavior_version="1",
            implementation_version="1",
        )

    def select(self, request: ToolExposurePolicyRequest) -> ToolExposureDecision:
        self.requests.append(request)
        return ToolExposureDecision(profile_id="recomputed-empty", tool_names=())


def _budget_policy(provider_name: str) -> BudgetPolicy:
    return BudgetPolicy(
        limits=(
            BudgetLimit(
                scope="app",
                max_estimated_cost=Decimal("10"),
                pricing=PriceBook(
                    prices=(
                        ModelPrice.fixed(
                            provider_name=provider_name,
                            model="fake-model",
                            input_per_million=Decimal("1"),
                            output_per_million=Decimal("2"),
                        ),
                    )
                ),
                reservation=BudgetReservation(
                    max_input_tokens=1_000_000,
                    max_output_tokens=1_000_000,
                ),
            ),
        )
    )


async def _stage_offline_operation(
    store: SessionStore,
    *,
    session_id: str,
    provider: _OfflineOperationProvider,
    recovery_context: dict | None = None,
    record_input_coverage: bool = False,
    started_at: datetime | None = None,
    prior_events: tuple[Event, ...] = (),
    tools: tuple[Tool, ...] = (),
    step: int = 1,
    tool_policy: ToolPolicy | None = None,
    tool_exposure_policy: ToolExposurePolicy | None = None,
    runtime_hooks: tuple[RuntimeHook, ...] = (),
    include_tool_exposure: bool = True,
    tool_capability_ceiling: ToolCapabilityCeiling | None = None,
) -> Message:
    user_message = Message.text("user", "finish this while no worker is attached")
    typed_recovery_context = ModelCompletionRecoveryContext.model_validate(
        {} if recovery_context is None else recovery_context
    )
    authority_app = CayuApp(enable_logging=False)
    authority_app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=list(tools),
    )
    registered_agent = authority_app._agents["assistant"]
    effective_tool_capability_ceiling = (
        ToolCapabilityCeiling(tool_names=tuple(registered_agent.tools))
        if tool_capability_ceiling is None
        else tool_capability_ceiling
    )
    if typed_recovery_context.tool_exposure is None and include_tool_exposure:
        frozen_exposure = registered_agent.all_registered_tool_exposure
        typed_recovery_context = typed_recovery_context.model_copy(
            update={"tool_exposure": resolved_tool_exposure_authority(frozen_exposure)}
        )
    interaction_id = f"interaction-{session_id}"
    started_event_id = f"{session_id}:interaction-started"
    started_at = datetime.now(UTC) if started_at is None else started_at
    started_event = Event(
        id=started_event_id,
        type=EventType.INTERACTION_STARTED,
        session_id=session_id,
        interaction_id=interaction_id,
        timestamp=started_at,
        agent_name="assistant",
        payload=InteractionSummaryEvidence(
            status=InteractionStatus.ACTIVE,
            start_event_id=started_event_id,
            started_at=started_at,
        ).model_dump(mode="json"),
    )
    session_identity = profiled_session_identity(
        provider_name=provider.name,
        model="fake-model",
        tools=tools,
        tool_policy=tool_policy,
        tool_exposure_policy=tool_exposure_policy,
        runtime_hooks=runtime_hooks,
        provider=provider,
        structured_output=typed_recovery_context.structured_output,
        thinking=typed_recovery_context.thinking,
        request_budget_limits=typed_recovery_context.budget_limits,
        causal_budget_id=session_id,
        max_steps=typed_recovery_context.max_steps,
        limits=typed_recovery_context.limits,
        retry_policy=typed_recovery_context.retry_policy,
    )
    execution_profile = session_identity.execution_profile
    assert execution_profile is not None
    if effective_tool_capability_ceiling.tool_names != tuple(registered_agent.tools):
        execution_profile = execution_profile_with_component(
            execution_profile,
            direct_tool_capability_ceiling_component(effective_tool_capability_ceiling.tool_names),
        )
        session_identity = session_identity.model_copy(
            update={"execution_profile": execution_profile}
        )
    admitted = await create_admitted_session(
        store,
        request=RunRequest(
            agent_name="assistant",
            session_id=session_id,
            messages=[user_message],
            tool_capability_ceiling=effective_tool_capability_ceiling,
        ),
        provider_name=provider.name,
        model="fake-model",
        execution_profile=execution_profile,
        interaction_id=interaction_id,
        interaction_started_event=started_event,
    )
    session = admitted.session
    if prior_events:
        await store.append_events(session_id, list(prior_events))
    identity = ModelAttemptIdentity(
        model_step_id="mstep_" + "a" * 32,
        model_attempt_id="matt_" + "b" * 32,
    )
    stage_id = f"{identity.model_step_id}:dispatch:0"
    intent = {
        "schema_version": 1,
        "purpose": "assistant-turn",
        **identity.payload(),
        "logical_step_id": identity.model_step_id,
        "provider_name": provider.name,
        "requested_model": "fake-model",
        "source_transcript_cursor": 1,
        "request_fingerprint": "c" * 64,
    }
    typed_recovery_context = typed_recovery_context.model_copy(
        update={"execution_profile_fingerprint": execution_profile.fingerprint}
    )
    if record_input_coverage:
        intent["input_coverage"] = context_input_coverage(
            [user_message], transcript_cursor=1
        ).model_dump(mode="json")
    intent["recovery_context"] = typed_recovery_context.model_dump(mode="json")
    await store.prepare_model_completion_stage(
        session_id,
        request=ModelCompletionStageRequest(
            stage_id=stage_id,
            logical_step_id=identity.model_step_id,
            dispatch_ordinal=0,
            intent=intent,
            reservation_ids=(),
        ),
        expected_statuses={session.status},
        expected_run_epoch=session.run_epoch,
        expected_transcript_cursor=1,
    )
    await store.append_events(
        session_id,
        [
            Event(
                type=EventType.MODEL_STARTED,
                session_id=session_id,
                interaction_id=interaction_id,
                agent_name="assistant",
                payload={
                    "provider": provider.name,
                    "model": "fake-model",
                    "step": step,
                    "attempt": 1,
                    "max_attempts": 1,
                    **identity.payload(),
                    "execution_profile_fingerprint": execution_profile.fingerprint,
                },
            ),
            Event(
                type=EventType.PROVIDER_OPERATION_STARTED,
                session_id=session_id,
                interaction_id=interaction_id,
                agent_name="assistant",
                payload={
                    "provider": provider.name,
                    "model": "fake-model",
                    "step": step,
                    "attempt": 1,
                    "max_attempts": 1,
                    **identity.payload(),
                    "source_run_epoch": session.run_epoch,
                    "start_id": f"provider-operation:{identity.model_attempt_id}",
                    "state_version": provider.adapter.state.version,
                    "operation_id": provider.adapter.state.operation_id,
                    "stream_protocol": provider.adapter.state.stream_protocol,
                    "status": ProviderOperationStatus.IN_PROGRESS.value,
                    "recovery_metadata": {"cursor": 0},
                    "execution_profile_fingerprint": execution_profile.fingerprint,
                },
            ),
        ],
    )
    await store.release_run_fence(session_id)
    return user_message


async def _prepare_explicit_fallback_resolution(
    store: SessionStore,
    *,
    session_id: str,
    provider: _OfflineOperationProvider,
    recovery_context: dict | None = None,
    tools: tuple[Tool, ...] = (),
    tool_exposure_policy: ToolExposurePolicy | None = None,
    include_tool_exposure: bool = True,
    tool_capability_ceiling: ToolCapabilityCeiling | None = None,
) -> tuple[CayuApp, ProviderOperationResolutionRequest]:
    await _stage_offline_operation(
        store,
        session_id=session_id,
        provider=provider,
        recovery_context=recovery_context,
        tools=tools,
        tool_exposure_policy=tool_exposure_policy,
        include_tool_exposure=include_tool_exposure,
        tool_capability_ceiling=tool_capability_ceiling,
    )
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=list(tools),
        tool_exposure_policy=tool_exposure_policy,
    )
    await app.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(
            session_id=session_id,
            inactive_for_seconds=0,
        )
    )
    interrupted = await store.load(session_id)
    active = await store.load_active_model_completion_stage(session_id)
    assert interrupted is not None
    assert interrupted.status is SessionStatus.INTERRUPTED
    assert active is not None
    return app, ProviderOperationResolutionRequest(
        session_id=session_id,
        stage_id=active.stage.stage_id,
        expected_run_epoch=interrupted.run_epoch,
        action=ProviderOperationResolutionAction.FALLBACK_RETRY,
        reason="provider operation unavailable; accept explicit fallback",
    )


@pytest.mark.parametrize(
    "field_name",
    [
        "resolved_run_epoch",
        "source_step",
        "source_dispatch_ordinal",
        "target_dispatch_ordinal",
    ],
)
def test_provider_operation_resolution_rejects_boolean_epoch_and_disposition_authority(
    field_name: str,
) -> None:
    with pytest.raises(ValueError):
        ProviderOperationResolutionRequest(
            session_id="strict-resolution-session",
            stage_id="strict-resolution-stage",
            expected_run_epoch=True,
            action=ProviderOperationResolutionAction.FAIL,
        )

    pending = {
        "session_id": "strict-resolution-session",
        "stage_id": "strict-resolution-stage",
        "resolution_id": "strict-resolution-id",
        "request_digest": "a" * 64,
        "action": ProviderOperationResolutionAction.FALLBACK_RETRY,
        "resolved_run_epoch": 1,
        "logical_step_id": "strict-model-step",
        "source_step": 1,
        "source_dispatch_ordinal": 0,
        "target_dispatch_ordinal": 1,
        "execution_profile_fingerprint": "b" * 64,
    }
    pending[field_name] = True
    with pytest.raises(ValueError):
        ProviderOperationPendingDisposition.model_validate(pending)


@pytest.mark.parametrize(
    "field_name",
    ["preparation_digest", "model_attempt_id", "source_run_epoch"],
)
def test_pending_provider_resolution_rejects_conflicting_source_stage(
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = f"conflicting-resolution-source-{field_name}"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        interrupted = await store.load(session_id)
        active = await store.load_active_model_completion_stage(session_id)
        assert interrupted is not None
        assert active is not None
        await resolve_provider_operation_stage(
            store,
            ProviderOperationResolutionRequest(
                session_id=session_id,
                stage_id=active.stage.stage_id,
                expected_run_epoch=interrupted.run_epoch,
                action=ProviderOperationResolutionAction.FALLBACK_RETRY,
            ),
            redactor=SecretRedactor(),
        )

        original_load = store.load_model_completion_stage

        async def load_conflicting_stage(loaded_session_id: str, stage_id: str):
            stage = await original_load(loaded_session_id, stage_id)
            assert stage is not None
            if field_name == "model_attempt_id":
                return stage.model_copy(
                    update={
                        "intent": {
                            **stage.intent,
                            "model_attempt_id": "matt_" + "c" * 32,
                        }
                    }
                )
            if field_name == "preparation_digest":
                return stage.model_copy(update={"preparation_digest": "d" * 64})
            return stage.model_copy(update={"source_run_epoch": stage.source_run_epoch + 1})

        monkeypatch.setattr(store, "load_model_completion_stage", load_conflicting_stage)
        with pytest.raises(
            ProviderOperationEvidenceError,
            match="conflicts with its source stage",
        ):
            await load_pending_provider_operation_disposition(store, session_id)

    asyncio.run(scenario())


def test_pending_fail_resolution_rejects_conflicting_terminal_event() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "conflicting-resolution-terminal"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        interrupted = await store.load(session_id)
        active = await store.load_active_model_completion_stage(session_id)
        assert interrupted is not None
        assert active is not None
        request = ProviderOperationResolutionRequest(
            session_id=session_id,
            stage_id=active.stage.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=ProviderOperationResolutionAction.FAIL,
        )
        accepted = await resolve_provider_operation_stage(
            store,
            request,
            redactor=SecretRedactor(),
        )
        await store.append_event(
            session_id,
            Event(
                id=provider_operation_resolution_outcome_event_id(
                    accepted.record.resolution_id,
                    "session_failed",
                ),
                type="custom.provider-resolution-terminal-collision",
                session_id=session_id,
            ),
        )

        with pytest.raises(
            ProviderOperationEvidenceError,
            match="contradictory event identity",
        ):
            _ = [event async for event in app.resolve_provider_operation(request)]
        assert await load_pending_provider_operation_disposition(store, session_id) is not None
        unchanged = await store.load(session_id)
        assert unchanged is not None
        assert unchanged.status is SessionStatus.INTERRUPTED
        assert provider.adapter.start_calls == 0

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("outcome", "event_type"),
    (
        ("model_error", EventType.MODEL_ERROR),
        ("session_failed", EventType.SESSION_FAILED),
    ),
)
def test_pending_fail_resolution_rejects_conflicting_terminal_profile(
    outcome: Literal["model_error", "session_failed"],
    event_type: EventType,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = f"conflicting-resolution-profile-{outcome}"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        interrupted = await store.load(session_id)
        active = await store.load_active_model_completion_stage(session_id)
        assert interrupted is not None
        assert active is not None
        request = ProviderOperationResolutionRequest(
            session_id=session_id,
            stage_id=active.stage.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=ProviderOperationResolutionAction.FAIL,
        )
        accepted = await resolve_provider_operation_stage(
            store,
            request,
            redactor=SecretRedactor(),
        )
        fingerprint = accepted.event.payload.get("execution_profile_fingerprint")
        assert type(fingerprint) is str
        conflicting_fingerprint = "0" * 64 if fingerprint != "0" * 64 else "1" * 64
        payload = {
            **accepted.event.payload,
            "execution_profile_fingerprint": conflicting_fingerprint,
            "error": "Provider operation could not be recovered.",
        }
        interaction_id = accepted.event.interaction_id
        if outcome == "model_error":
            payload.update(
                error_type="provider_operation_unavailable",
                stage="provider_operation_recovery",
            )
        else:
            interaction_id = None
            payload["failure_type"] = "provider_operation_unavailable"
        await store.append_event(
            session_id,
            Event(
                id=provider_operation_resolution_outcome_event_id(
                    accepted.record.resolution_id,
                    outcome,
                ),
                type=event_type,
                session_id=session_id,
                interaction_id=interaction_id,
                agent_name=accepted.event.agent_name,
                environment_name=accepted.event.environment_name,
                timestamp=accepted.event.timestamp,
                payload=payload,
            ),
        )

        with pytest.raises(
            ProviderOperationEvidenceError,
            match="conflicts with its execution profile",
        ):
            _ = [event async for event in app.resolve_provider_operation(request)]
        assert await load_pending_provider_operation_disposition(store, session_id) is not None
        unchanged = await store.load(session_id)
        assert unchanged is not None
        assert unchanged.status is SessionStatus.INTERRUPTED
        assert provider.adapter.start_calls == 0

    asyncio.run(scenario())


async def stage_provider_resolution_process_loss(
    store: SessionStore,
    *,
    action: ProviderOperationResolutionAction,
    after_status_transition: bool,
) -> tuple[str, _OfflineOperationProvider]:
    """Accept a disposition, then stop at one durable crash boundary."""

    crash_point = "after-transition" if after_status_transition else "after-commit"
    session_id = f"provider-resolution-{action.value}-{crash_point}"
    provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
    await _stage_offline_operation(store, session_id=session_id, provider=provider)
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))
    await app.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(
            session_id=session_id,
            inactive_for_seconds=0,
        )
    )
    interrupted = await store.load(session_id)
    active = await store.load_active_model_completion_stage(session_id)
    assert interrupted is not None
    assert interrupted.status is SessionStatus.INTERRUPTED
    assert active is not None
    request = ProviderOperationResolutionRequest(
        session_id=session_id,
        stage_id=active.stage.stage_id,
        expected_run_epoch=interrupted.run_epoch,
        action=action,
        reason=f"simulate process loss {crash_point}",
    )

    if not after_status_transition:
        await resolve_provider_operation_stage(
            store,
            request,
            redactor=SecretRedactor(),
        )
    else:
        stream = app.resolve_provider_operation(request)
        stop_event = (
            EventType.INTERACTION_RESUMED
            if action is ProviderOperationResolutionAction.FALLBACK_RETRY
            else EventType.INTERACTION_FAILED
        )
        while True:
            event = await anext(stream)
            if event.type is stop_event:
                break
        await stream.aclose()
        _deactivate_session_run_fence(session_id)

    pending = await load_pending_provider_operation_disposition(store, session_id)
    assert pending is not None
    await store.transform_checkpoint(
        session_id,
        _replace_checkpoint_preserving_runtime_state(
            {
                "provider_operation_pending_resolution_disposition": {"record_type": "stale"},
                "provider_operation_fallback_dispatch_ordinals": {"stale": 99},
                "application_state": {"retained": True},
            }
        ),
    )
    assert await load_pending_provider_operation_disposition(store, session_id) == pending
    checkpoint = await store.load_checkpoint(session_id)
    assert checkpoint is not None
    assert checkpoint["application_state"] == {"retained": True}
    ordinals = checkpoint.get("provider_operation_fallback_dispatch_ordinals")
    if action is ProviderOperationResolutionAction.FALLBACK_RETRY:
        assert ordinals == {pending[0].logical_step_id: pending[0].target_dispatch_ordinal}
    else:
        assert ordinals is None
    return session_id, provider


async def assert_provider_resolution_process_loss_recovery(
    store: SessionStore,
    *,
    session_id: str,
    provider: _OfflineOperationProvider,
    action: ProviderOperationResolutionAction,
) -> None:
    """Prove a fresh coordinator finishes the accepted disposition exactly once."""

    if action is ProviderOperationResolutionAction.FALLBACK_RETRY:
        provider.adapter.start_events = (
            ModelStreamEvent.text_delta("recovered accepted fallback"),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        )
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))
    before_recovery = await store.load(session_id)
    assert before_recovery is not None
    if before_recovery.status in {
        SessionStatus.INTERRUPTED,
        SessionStatus.FAILED,
        SessionStatus.COMPLETED,
    }:
        with pytest.raises(
            RuntimeError,
            match="accepted provider-operation resolution pending",
        ):
            _ = [
                event
                async for event in app.resume(
                    ResumeRequest(
                        session_id=session_id,
                        messages=[Message.text("user", "do not bypass the accepted resolution")],
                    )
                )
            ]
        assert await load_pending_provider_operation_disposition(store, session_id) is not None
        assert provider.adapter.start_calls == 0
    recovered_page = await app.recover_incomplete_sessions(
        IncompleteSessionsRecoveryRequest(
            statuses={
                SessionStatus.INTERRUPTED,
                SessionStatus.RUNNING,
                SessionStatus.FAILED,
            },
            inactive_for_seconds=0,
        )
    )
    recovered = next(result for result in recovered_page.results if result.session_id == session_id)

    assert (
        IncompleteSessionRecoveryAction.REPAIRED_PROVIDER_OPERATION_RESOLUTION in recovered.actions
    )
    assert await load_pending_provider_operation_disposition(store, session_id) is None
    session = await store.load(session_id)
    assert session is not None
    events = await store.load_events(session_id)
    if action is ProviderOperationResolutionAction.FALLBACK_RETRY:
        assert session.status is SessionStatus.COMPLETED
        assert provider.adapter.start_calls == 1
        model_started = [event for event in events if event.type is EventType.MODEL_STARTED]
        assert len(model_started) == 2
        assert (
            model_started[1].payload["model_step_id"] == model_started[0].payload["model_step_id"]
        )
        assert (
            model_started[1].payload["model_attempt_id"]
            != model_started[0].payload["model_attempt_id"]
        )
    else:
        assert session.status is SessionStatus.FAILED
        assert provider.adapter.start_calls == 0
        assert sum(event.type is EventType.SESSION_FAILED for event in events) == 1

    replay_page = await app.recover_incomplete_sessions(
        IncompleteSessionsRecoveryRequest(
            statuses={SessionStatus.COMPLETED, SessionStatus.FAILED},
            inactive_for_seconds=0,
        )
    )
    assert not replay_page.results
    assert provider.adapter.start_calls == (
        1 if action is ProviderOperationResolutionAction.FALLBACK_RETRY else 0
    )


@pytest.mark.parametrize(
    "action",
    [
        ProviderOperationResolutionAction.FALLBACK_RETRY,
        ProviderOperationResolutionAction.FAIL,
    ],
)
def test_fork_rejects_accepted_provider_resolution_pending_recovery(
    action: ProviderOperationResolutionAction,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        source_session_id, provider = await stage_provider_resolution_process_loss(
            store,
            action=action,
            after_status_transition=False,
        )
        pending = await load_pending_provider_operation_disposition(store, source_session_id)
        assert pending is not None

        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        rejection = "accepted provider-operation resolution pending"

        with pytest.raises(RuntimeError, match=rejection):
            await app.snapshot_fork_source(source_session_id)

        child_session_id = f"{source_session_id}-fork"
        with pytest.raises(RuntimeError, match=rejection):
            _ = [
                event
                async for event in app.fork_session(
                    ForkSessionRequest(
                        source_session_id=source_session_id,
                        session_id=child_session_id,
                    )
                )
            ]
        assert await store.load(child_session_id) is None

        assert (
            await load_pending_provider_operation_disposition(store, source_session_id) == pending
        )
        assert provider.adapter.start_calls == 0

    asyncio.run(scenario())


async def _commit_partial_provider_progress(
    store: SessionStore,
    *,
    session_id: str,
    provider: _OfflineOperationProvider,
) -> None:
    active = await store.load_active_model_completion_stage(session_id)
    session = await store.load(session_id)
    assert active is not None
    assert session is not None
    stage = active.stage
    model_attempt_id = stage.intent["model_attempt_id"]
    assert isinstance(model_attempt_id, str)
    recovery_context = stage.intent.get("recovery_context")
    assert type(recovery_context) is dict
    execution_profile_fingerprint = recovery_context.get("execution_profile_fingerprint")
    assert type(execution_profile_fingerprint) is str
    identity = ModelAttemptIdentity(
        model_step_id=stage.logical_step_id,
        model_attempt_id=model_attempt_id,
    )
    stream_event = ModelStreamEvent.text_delta(
        "partial output",
        recovery_metadata={"cursor": 1},
    )
    envelope = provider_operation_progress_envelope(provider.adapter.state, stream_event)
    event = Event(
        id=provider_operation_progress_event_id(stage.stage_id, 1),
        type=EventType.MODEL_TEXT_DELTA,
        session_id=session_id,
        interaction_id=f"interaction-{session_id}",
        agent_name="assistant",
        payload={
            "provider": provider.name,
            "model": "fake-model",
            "step": 1,
            "attempt": 1,
            "max_attempts": 1,
            **identity.payload(),
            "source_run_epoch": stage.source_run_epoch,
            "provider_operation_progress": envelope.model_dump(mode="json"),
            "execution_profile_fingerprint": execution_profile_fingerprint,
        },
    )
    await commit_provider_operation_progress(
        store,
        stage=stage,
        model_attempt_identity=identity,
        current_state=provider.adapter.state,
        stream_event=stream_event,
        event=event,
        expected_run_epoch=session.run_epoch,
    )


async def assert_offline_provider_operation_recovery(store: SessionStore) -> None:
    provider = _OfflineOperationProvider(ProviderOperationStatus.COMPLETED)
    user_message = await _stage_offline_operation(
        store,
        session_id="offline-completed",
        provider=provider,
        record_input_coverage=True,
    )
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))

    await app.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(
            session_id="offline-completed",
            inactive_for_seconds=0,
        )
    )
    await app.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(session_id="offline-completed")
    )

    assert provider.adapter.start_calls == 0
    assert provider.adapter.retrieve_calls == [provider.adapter.state]
    transcript = await store.load_transcript("offline-completed")
    assert transcript[0] == user_message
    assert transcript[1].content[0].text == "finished while offline"
    events = await store.load_events("offline-completed")
    completed_events = [event for event in events if event.type is EventType.MODEL_COMPLETED]
    assert len(completed_events) == 1
    assert completed_events[0].payload["input_coverage"] == context_input_coverage(
        [user_message], transcript_cursor=1
    ).model_dump(mode="json")
    assert completed_events[0].payload["usage_metrics"]["input_tokens"] == 3
    assert completed_events[0].payload["usage_metrics"]["output_tokens"] == 4
    profiled_events = [
        event
        for event in events
        if event.type
        in {
            EventType.MODEL_STARTED,
            EventType.MODEL_COMPLETED,
            EventType.PROVIDER_OPERATION_STARTED,
            EventType.PROVIDER_OPERATION_RECONNECT_SCHEDULED,
            EventType.PROVIDER_OPERATION_RECONNECT_STARTED,
            EventType.PROVIDER_OPERATION_RECONCILED,
        }
    ]
    assert profiled_events
    assert {event.payload.get("execution_profile_fingerprint") for event in profiled_events} == {
        completed_events[0].payload["execution_profile_fingerprint"]
    }
    assert await store.load_active_model_completion_stage("offline-completed") is None
    inspection = await inspect_provider_operation(store, "offline-completed")
    assert inspection.status is ProviderOperationInspectionStatus.PROVIDER_OPERATION_RECONCILED


def test_offline_provider_operation_recovery_rejects_changed_context_before_retrieval() -> None:
    async def exercise() -> None:
        store = InMemorySessionStore()
        provider = _OfflineOperationProvider(ProviderOperationStatus.COMPLETED)
        await _stage_offline_operation(
            store,
            session_id="offline-context-profile-drift",
            provider=provider,
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            context_policy=MessageWindowContextPolicy(max_messages=3),
        )

        with pytest.raises(ExecutionProfileMismatchError) as caught:
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id="offline-context-profile-drift",
                    inactive_for_seconds=0,
                )
            )

        assert caught.value.changed_component_classes == (
            ExecutionProfileComponentClass.CONTEXT_SELECTION,
        )
        assert provider.adapter.retrieve_calls == []

    asyncio.run(exercise())


async def assert_terminal_session_fails_closed_with_active_provider_operation(
    store: SessionStore,
) -> None:
    session_id = "terminal-with-active-provider-operation"
    provider = _OfflineOperationProvider(ProviderOperationStatus.COMPLETED)
    await _stage_offline_operation(
        store,
        session_id=session_id,
        provider=provider,
    )
    await store.update_status(session_id, SessionStatus.COMPLETED)
    await store.append_event(
        session_id,
        Event(type=EventType.SESSION_COMPLETED, session_id=session_id),
    )

    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))

    with pytest.raises(
        ModelCompletionManualRecoveryRequired,
        match="terminal session retains an active model-completion stage",
    ):
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )

    assert provider.adapter.retrieve_calls == []
    assert await store.load_active_model_completion_stage(session_id) is not None


async def assert_terminal_session_fails_closed_without_active_provider(
    store: SessionStore,
) -> None:
    session_id = "terminal-with-unregistered-active-provider"
    provider = _OfflineOperationProvider(ProviderOperationStatus.IN_PROGRESS)
    await _stage_offline_operation(
        store,
        session_id=session_id,
        provider=provider,
    )
    await store.update_status(session_id, SessionStatus.COMPLETED)
    await store.append_event(
        session_id,
        Event(type=EventType.SESSION_COMPLETED, session_id=session_id),
    )

    app = CayuApp(session_store=store, enable_logging=False)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))
    with pytest.raises(KeyError, match="Provider not registered"):
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )

    assert provider.adapter.retrieve_calls == []
    assert await store.load_active_model_completion_stage(session_id) is not None


@pytest.mark.parametrize("batched", [False, True])
def test_unregistered_agent_recovery_leaves_terminal_interaction_and_stage_untouched(
    batched: bool,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = _OfflineOperationProvider(ProviderOperationStatus.IN_PROGRESS)
        session_id = f"terminal-unregistered-agent-{'batch' if batched else 'single'}"
        await _stage_offline_operation(
            store,
            session_id=session_id,
            provider=provider,
        )
        await store.update_status(session_id, SessionStatus.COMPLETED)
        await store.append_event(
            session_id,
            Event(type=EventType.SESSION_COMPLETED, session_id=session_id),
        )

        before_session = await store.load(session_id)
        before_checkpoint = await store.load_checkpoint(session_id)
        before_stage = await store.load_active_model_completion_stage(session_id)
        before_events = await store.load_events(session_id)

        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        if batched:
            page = await app.recover_incomplete_sessions(
                IncompleteSessionsRecoveryRequest(
                    statuses={SessionStatus.COMPLETED},
                    inactive_for_seconds=0,
                )
            )
            assert len(page.results) == 1
            result = page.results[0]
        else:
            result = await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )

        assert result.actions == (IncompleteSessionRecoveryAction.SKIPPED_UNREGISTERED_AGENT,)
        assert result.events == ()
        assert await store.load(session_id) == before_session
        assert await store.load_checkpoint(session_id) == before_checkpoint
        assert await store.load_active_model_completion_stage(session_id) == before_stage
        assert await store.load_events(session_id) == before_events

    asyncio.run(scenario())


async def assert_pending_provider_operation_later_completes(
    store: SessionStore,
    *,
    initial_status: ProviderOperationStatus,
) -> None:
    provider = _OfflineOperationProvider(initial_status)
    user_message = await _stage_offline_operation(
        store,
        session_id=f"offline-{initial_status.value}-then-completed",
        provider=provider,
    )
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))
    session_id = f"offline-{initial_status.value}-then-completed"

    await app.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(
            session_id=session_id,
            inactive_for_seconds=0,
        )
    )
    pending = await store.load(session_id)
    assert pending is not None
    assert pending.status in {SessionStatus.PENDING, SessionStatus.RUNNING}
    assert await store.load_active_model_completion_stage(session_id) is not None

    provider.adapter.status = ProviderOperationStatus.COMPLETED
    await app.recover_incomplete_session(IncompleteSessionRecoveryRequest(session_id=session_id))
    transcript = await store.load_transcript(session_id)
    assert transcript[0] == user_message
    assert transcript[1].content[0].text == "finished while offline"
    events = await store.load_events(session_id)
    assert sum(event.type is EventType.MODEL_COMPLETED for event in events) == 1
    assert provider.adapter.start_calls == 0
    assert provider.adapter.retrieve_calls == [provider.adapter.state] * 2


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_completed_operation_is_retrieved_and_published_exactly_once(
    store_kind: str,
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        store = (
            InMemorySessionStore()
            if store_kind == "memory"
            else SQLiteSessionStore(tmp_path / "offline-recovery.sqlite3")
        )
        await assert_offline_provider_operation_recovery(store)
        if isinstance(store, SQLiteSessionStore):
            await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("provider_status", "expected_reason"),
    [
        (ProviderOperationStatus.FAILED, ProviderOperationUnavailableReason.FAILED),
        (ProviderOperationStatus.EXPIRED, ProviderOperationUnavailableReason.EXPIRED),
        (ProviderOperationStatus.CANCELLED, ProviderOperationUnavailableReason.CANCELLED),
        (ProviderOperationStatus.UNAVAILABLE, ProviderOperationUnavailableReason.UNAVAILABLE),
    ],
)
def test_terminal_provider_operation_requires_explicit_resolution_without_redispatch(
    provider_status: ProviderOperationStatus,
    expected_reason: ProviderOperationUnavailableReason,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = f"offline-{provider_status.value}"
        provider = _OfflineOperationProvider(provider_status)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )

        session = await store.load(session_id)
        assert session is not None
        assert session.status is SessionStatus.INTERRUPTED
        assert provider.adapter.start_calls == 0
        assert provider.adapter.retrieve_calls == [provider.adapter.state]
        assert await store.load_active_model_completion_stage(session_id) is not None
        inspection = await inspect_provider_operation(store, session_id)
        assert inspection.status is ProviderOperationInspectionStatus.PROVIDER_OPERATION_UNAVAILABLE
        assert inspection.recovery_reason is expected_reason
        assert inspection.duplicate_request_risk is (
            expected_reason is ProviderOperationUnavailableReason.UNAVAILABLE
        )
        assert inspection.allowed_resolutions == ("fallback_retry", "fail")
        events = await store.load_events(session_id)
        assert (
            sum(event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED for event in events)
            == 1
        )
        assert EventType.MODEL_RETRY not in {event.type for event in events}

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("retrieval_outcome", "expected_reason"),
    [
        ("unavailable", ProviderOperationUnavailableReason.UNAVAILABLE),
        ("malformed", ProviderOperationUnavailableReason.MALFORMED),
        ("wrong_provider", ProviderOperationUnavailableReason.WRONG_PROVIDER),
    ],
)
def test_invalid_provider_retrieval_outcomes_require_typed_resolution(
    retrieval_outcome: str,
    expected_reason: ProviderOperationUnavailableReason,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = f"offline-retrieval-{retrieval_outcome}"
        provider = _OfflineOperationProvider(ProviderOperationStatus.COMPLETED)

        async def retrieve(state: ProviderOperationState):
            provider.adapter.retrieve_calls.append(state)
            if retrieval_outcome == "unavailable":
                raise RuntimeError("provider retrieval endpoint unavailable")
            if retrieval_outcome == "malformed":
                return {"unexpected": "response"}
            return ProviderOperationSnapshot(
                state=ProviderOperationState(
                    operation_id="different-provider-operation",
                    stream_protocol=state.stream_protocol,
                    recovery_metadata=state.recovery_metadata,
                ),
                status=ProviderOperationStatus.COMPLETED,
                events=(),
            )

        provider.adapter.retrieve = retrieve  # type: ignore[method-assign]
        await _stage_offline_operation(
            store,
            session_id=session_id,
            provider=provider,
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )

        session = await store.load(session_id)
        assert session is not None
        assert session.status is SessionStatus.INTERRUPTED
        inspection = await inspect_provider_operation(store, session_id)
        assert inspection.recovery_reason is expected_reason
        assert inspection.allowed_resolutions == ("fallback_retry", "fail")
        assert inspection.duplicate_request_risk
        assert provider.adapter.start_calls == 0

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("reconnect_outcome", "expected_reason", "duplicate_request_risk"),
    [
        ("unavailable", ProviderOperationUnavailableReason.UNAVAILABLE, True),
        ("malformed_connection", ProviderOperationUnavailableReason.MALFORMED, True),
        ("wrong_provider", ProviderOperationUnavailableReason.WRONG_PROVIDER, True),
        ("malformed_event", ProviderOperationUnavailableReason.MALFORMED, True),
        ("failed", ProviderOperationUnavailableReason.FAILED, False),
    ],
)
def test_partial_progress_reconnect_failures_require_typed_resolution(
    reconnect_outcome: str,
    expected_reason: ProviderOperationUnavailableReason,
    duplicate_request_risk: bool,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = f"offline-reconnect-{reconnect_outcome}"
        provider = _OfflineOperationProvider(ProviderOperationStatus.IN_PROGRESS)
        await _stage_offline_operation(
            store,
            session_id=session_id,
            provider=provider,
        )
        await _commit_partial_provider_progress(
            store,
            session_id=session_id,
            provider=provider,
        )

        async def reconnect(state: ProviderOperationState):
            if reconnect_outcome == "unavailable":
                raise RuntimeError("provider reconnect endpoint unavailable")
            if reconnect_outcome == "malformed_connection":
                return {"unexpected": "response"}

            async def events() -> AsyncIterator[ModelStreamEvent]:
                if reconnect_outcome == "malformed_event":
                    yield ModelStreamEvent.model_construct(
                        type="not-a-model-stream-event",
                        delta="",
                        payload={},
                        recovery_metadata={"cursor": 2},
                    )

            connection_state = state
            if reconnect_outcome == "wrong_provider":
                connection_state = ProviderOperationState(
                    operation_id="different-provider-operation",
                    stream_protocol=state.stream_protocol,
                    recovery_metadata=state.recovery_metadata,
                )
            return ProviderOperationConnection(
                state=connection_state,
                status=(
                    ProviderOperationStatus.FAILED
                    if reconnect_outcome == "failed"
                    else ProviderOperationStatus.IN_PROGRESS
                ),
                events=events(),
            )

        provider.adapter.reconnect = reconnect  # type: ignore[method-assign]
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )

        session = await store.load(session_id)
        assert session is not None
        assert session.status is SessionStatus.INTERRUPTED
        inspection = await inspect_provider_operation(store, session_id)
        assert inspection.recovery_reason is expected_reason
        assert inspection.duplicate_request_risk is duplicate_request_risk
        assert inspection.allowed_resolutions == ("fallback_retry", "fail")
        assert provider.adapter.start_calls == 0
        events_after_recovery = await store.load_events(session_id)
        required = [
            event
            for event in events_after_recovery
            if event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED
        ]
        assert len(required) == 1
        assert required[0].payload["recovery_reason"] == expected_reason.value
        interrupted = next(
            event for event in events_after_recovery if event.type is EventType.SESSION_INTERRUPTED
        )
        assert interrupted.payload["duplicate_request_risk"] is duplicate_request_risk

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "entrance",
    ["recover_start", "retrieve", "reconnect", "reconnect_stream"],
)
def test_provider_recovery_treats_child_cancellation_as_unavailable(
    entrance: str,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = f"provider-recovery-child-cancellation-{entrance}"
        if entrance == "recover_start":
            provider: _OfflineOperationProvider = _IdempotentAmbiguousStartProvider()

            def runtime() -> CayuApp:
                app = CayuApp(session_store=store, enable_logging=False)
                app.register_provider(provider, default=True)
                app.register_agent(AgentSpec(name="assistant", model="fake-model"))
                return app

            with pytest.raises(_SimulatedProcessLoss):
                async for _event in runtime().run(
                    RunRequest(
                        agent_name="assistant",
                        session_id=session_id,
                        messages=[Message.text("user", "recover one exact provider start")],
                    )
                ):
                    pass

            async def recover_start(
                _request: ProviderOperationStartRecoveryRequest,
            ) -> ProviderOperationConnection:
                raise asyncio.CancelledError("provider child cancelled start recovery")

            provider.adapter.recover_start = recover_start  # type: ignore[method-assign]
            app = runtime()
        else:
            provider = _OfflineOperationProvider(ProviderOperationStatus.IN_PROGRESS)
            await _stage_offline_operation(store, session_id=session_id, provider=provider)
            if entrance in {"reconnect", "reconnect_stream"}:
                await _commit_partial_provider_progress(
                    store,
                    session_id=session_id,
                    provider=provider,
                )

                async def reconnect(
                    state: ProviderOperationState,
                ) -> ProviderOperationConnection:
                    if entrance == "reconnect":
                        raise asyncio.CancelledError("provider child cancelled reconnect")

                    async def events() -> AsyncIterator[ModelStreamEvent]:
                        raise asyncio.CancelledError("provider child cancelled reconnect stream")
                        yield  # pragma: no cover - keeps this an async generator

                    return ProviderOperationConnection(
                        state=state,
                        status=ProviderOperationStatus.IN_PROGRESS,
                        events=events(),
                    )

                provider.adapter.reconnect = reconnect  # type: ignore[method-assign]
            else:

                async def retrieve(
                    _state: ProviderOperationState,
                ) -> ProviderOperationSnapshot:
                    raise asyncio.CancelledError("provider child cancelled retrieval")

                provider.adapter.retrieve = retrieve  # type: ignore[method-assign]
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        recovery_task = asyncio.create_task(
            app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )
        )
        await recovery_task

        assert recovery_task.cancelling() == 0
        assert not recovery_task.cancelled()
        session = await store.load(session_id)
        assert session is not None
        assert session.status is SessionStatus.INTERRUPTED
        inspection = await inspect_provider_operation(store, session_id)
        assert inspection.recovery_reason is ProviderOperationUnavailableReason.UNAVAILABLE
        assert inspection.allowed_resolutions == ("fallback_retry", "fail")
        events = await store.load_events(session_id)
        assert (
            sum(event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED for event in events)
            == 1
        )

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "cleanup_failure",
    [
        RuntimeError("provider close failed"),
        asyncio.CancelledError("provider child cancelled close"),
    ],
    ids=["ordinary", "child-cancellation"],
)
def test_malformed_start_recovery_preserves_typed_outcome_when_close_fails(
    cleanup_failure: BaseException,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "provider-recovery-malformed-close-" + type(cleanup_failure).__name__
        provider = _IdempotentAmbiguousStartProvider()

        def runtime() -> CayuApp:
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="fake-model"))
            return app

        with pytest.raises(_SimulatedProcessLoss):
            async for _event in runtime().run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "recover malformed provider start")],
                )
            ):
                pass

        close_events = _CloseFailingRecoveryEvents(cleanup_failure)

        async def recover_start(
            _request: ProviderOperationStartRecoveryRequest,
        ) -> ProviderOperationConnection:
            connection = ProviderOperationConnection(
                state=provider.adapter.state,
                status=ProviderOperationStatus.COMPLETED,
                events=close_events,
            )
            object.__setattr__(connection, "status", "malformed")
            return connection

        provider.adapter.recover_start = recover_start  # type: ignore[method-assign]
        recovery_task = asyncio.create_task(
            runtime().recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )
        )
        await recovery_task

        assert recovery_task.cancelling() == 0
        assert not recovery_task.cancelled()
        assert close_events.close_calls == 1
        session = await store.load(session_id)
        assert session is not None
        assert session.status is SessionStatus.INTERRUPTED
        required = [
            event
            for event in await store.load_events(session_id)
            if event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED
        ]
        assert len(required) == 1
        assert required[0].payload["recovery_reason"] == "malformed"
        cleanup_diagnostic = required[0].payload["provider_cleanup_failure"]
        assert cleanup_diagnostic["error_type"] == "RuntimeError"
        assert cleanup_diagnostic["phase"] == "provider_recovery_stream_cleanup"
        if isinstance(cleanup_failure, RuntimeError):
            assert cleanup_diagnostic["error"] == "provider close failed"
        else:
            assert "without caller cancellation" in cleanup_diagnostic["error"]

    asyncio.run(scenario())


def test_malformed_start_recovery_publication_preserves_cleanup_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "provider-recovery-malformed-start-publication-failure"
        provider = _IdempotentAmbiguousStartProvider()

        def runtime() -> CayuApp:
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="fake-model"))
            return app

        with pytest.raises(_SimulatedProcessLoss):
            async for _event in runtime().run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "recover malformed provider start")],
                )
            ):
                pass

        close_events = _CloseFailingRecoveryEvents(RuntimeError("provider close failed"))

        async def recover_start(
            _request: ProviderOperationStartRecoveryRequest,
        ) -> ProviderOperationConnection:
            connection = ProviderOperationConnection(
                state=provider.adapter.state,
                status=ProviderOperationStatus.COMPLETED,
                events=close_events,
            )
            object.__setattr__(connection, "status", "malformed")
            return connection

        provider.adapter.recover_start = recover_start  # type: ignore[method-assign]
        publication_failure = RuntimeError("provider recovery event publication failed")
        original_emit = RuntimeEventWriter.emit

        async def fail_recovery_required_publication(
            writer: RuntimeEventWriter,
            event: Event,
        ) -> Event:
            if event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED:
                raise publication_failure
            return await original_emit(writer, event)

        monkeypatch.setattr(
            RuntimeEventWriter,
            "emit",
            fail_recovery_required_publication,
        )
        with pytest.raises(RuntimeError, match="event publication failed") as raised:
            await runtime().recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )

        assert raised.value is publication_failure
        evidence_type = _ProviderRecoveryRequiredPublicationFailureEvidence
        assert isinstance(publication_failure.__cause__, BaseExceptionGroup)
        assert any(
            isinstance(failure, TypeError) for failure in publication_failure.__cause__.exceptions
        )
        [evidence] = [
            failure
            for failure in publication_failure.__cause__.exceptions
            if isinstance(failure, evidence_type)
        ]
        assert evidence.recovery_reason is ProviderOperationUnavailableReason.MALFORMED
        assert close_events.close_calls == 1
        assert await store.load_active_model_completion_stage(session_id) is not None

    asyncio.run(scenario())


def test_malformed_reconnect_preserves_typed_outcome_when_close_is_child_cancelled() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "provider-recovery-malformed-reconnect-close"
        provider = _OfflineOperationProvider(ProviderOperationStatus.IN_PROGRESS)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        await _commit_partial_provider_progress(
            store,
            session_id=session_id,
            provider=provider,
        )
        close_events = _CloseFailingRecoveryEvents(
            asyncio.CancelledError("provider child cancelled malformed reconnect close")
        )

        async def reconnect(
            state: ProviderOperationState,
        ) -> ProviderOperationConnection:
            connection = ProviderOperationConnection(
                state=state,
                status=ProviderOperationStatus.IN_PROGRESS,
                events=close_events,
            )
            object.__setattr__(connection, "status", "malformed")
            return connection

        provider.adapter.reconnect = reconnect  # type: ignore[method-assign]
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        recovery_task = asyncio.create_task(
            app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )
        )
        await recovery_task

        assert recovery_task.cancelling() == 0
        assert not recovery_task.cancelled()
        assert close_events.close_calls == 1
        session = await store.load(session_id)
        assert session is not None
        assert session.status is SessionStatus.INTERRUPTED
        required = [
            event
            for event in await store.load_events(session_id)
            if event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED
        ]
        assert len(required) == 1
        assert required[0].payload["recovery_reason"] == "malformed"
        assert required[0].payload["provider_cleanup_failure"]["error_type"] == "RuntimeError"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("stream_event", "cleanup_failure", "expected_reason"),
    [
        (
            object(),
            RuntimeError("provider close failed after malformed event"),
            ProviderOperationUnavailableReason.MALFORMED,
        ),
        (
            ModelStreamEvent.error(
                "provider rejected recovered operation",
                cause=ModelProviderError(
                    "provider rejected recovered operation",
                    provider="offline-operation",
                    retryable=False,
                ),
                recovery_metadata={"cursor": 2},
            ),
            asyncio.CancelledError("provider child cancelled close after error event"),
            ProviderOperationUnavailableReason.FAILED,
        ),
    ],
    ids=["malformed-ordinary-close", "provider-error-child-cancelled-close"],
)
def test_reconnect_event_failure_remains_authoritative_when_close_fails(
    stream_event: Any,
    cleanup_failure: BaseException,
    expected_reason: ProviderOperationUnavailableReason,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = f"provider-reconnect-event-close-{expected_reason.value}"
        provider = _OfflineOperationProvider(ProviderOperationStatus.IN_PROGRESS)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        await _commit_partial_provider_progress(
            store,
            session_id=session_id,
            provider=provider,
        )
        reconnect_events = _YieldThenCloseFailingRecoveryEvents(
            stream_event,
            cleanup_failure,
        )

        async def reconnect(state: ProviderOperationState) -> ProviderOperationConnection:
            return ProviderOperationConnection(
                state=state,
                status=ProviderOperationStatus.IN_PROGRESS,
                events=reconnect_events,
            )

        provider.adapter.reconnect = reconnect  # type: ignore[method-assign]
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        recovery_task = asyncio.create_task(
            app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )
        )
        await recovery_task

        assert recovery_task.cancelling() == 0
        assert not recovery_task.cancelled()
        assert reconnect_events.close_calls == 1
        session = await store.load(session_id)
        assert session is not None
        assert session.status is SessionStatus.INTERRUPTED
        required = [
            event
            for event in await store.load_events(session_id)
            if event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED
        ]
        assert len(required) == 1
        assert required[0].payload["recovery_reason"] == expected_reason.value
        cleanup = required[0].payload["provider_cleanup_failure"]
        assert cleanup["error_type"] == "ProviderStreamCleanupError"
        assert cleanup["phase"] == "provider_recovery_stream_cleanup"

    asyncio.run(scenario())


@pytest.mark.parametrize("commit_before_raise", [False, True], ids=["pre-commit", "ack-loss"])
@pytest.mark.parametrize(
    ("stream_event", "expected_reason"),
    [
        (object(), ProviderOperationUnavailableReason.MALFORMED),
        (
            ModelStreamEvent.error(
                "provider rejected recovered operation",
                cause=ModelProviderError(
                    "provider rejected recovered operation",
                    provider="offline-operation",
                    retryable=False,
                ),
                recovery_metadata={"cursor": 2},
            ),
            ProviderOperationUnavailableReason.FAILED,
        ),
    ],
    ids=["malformed", "provider-failed"],
)
def test_recovery_required_publication_preserves_sanitized_cleanup_evidence(
    monkeypatch: pytest.MonkeyPatch,
    commit_before_raise: bool,
    stream_event: Any,
    expected_reason: ProviderOperationUnavailableReason,
) -> None:
    async def scenario() -> None:
        canary = "provider-recovery-close-secret-canary-0123456789"
        store = InMemorySessionStore()
        session_id = (
            f"provider-recovery-required-publication-{expected_reason.value}-{commit_before_raise}"
        )
        provider = _OfflineOperationProvider(ProviderOperationStatus.IN_PROGRESS)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        await _commit_partial_provider_progress(
            store,
            session_id=session_id,
            provider=provider,
        )
        reconnect_events = _YieldThenCloseFailingRecoveryEvents(
            stream_event,
            RuntimeError(canary),
        )

        async def reconnect(state: ProviderOperationState) -> ProviderOperationConnection:
            return ProviderOperationConnection(
                state=state,
                status=ProviderOperationStatus.IN_PROGRESS,
                events=reconnect_events,
            )

        provider.adapter.reconnect = reconnect  # type: ignore[method-assign]
        app = CayuApp(
            session_store=store,
            secret_redactor=SecretRedactor(canary),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        publication_failure = RuntimeError("provider recovery event publication failed")
        original_emit = RuntimeEventWriter.emit

        async def fail_recovery_required_publication(
            writer: RuntimeEventWriter,
            event: Event,
        ) -> Event:
            if event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED:
                if commit_before_raise:
                    await original_emit(writer, event)
                raise publication_failure
            return await original_emit(writer, event)

        monkeypatch.setattr(
            RuntimeEventWriter,
            "emit",
            fail_recovery_required_publication,
        )
        with pytest.raises(RuntimeError, match="event publication failed") as raised:
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )

        assert raised.value is publication_failure
        evidence_type = _ProviderRecoveryRequiredPublicationFailureEvidence
        assert isinstance(publication_failure.__cause__, evidence_type)
        evidence = publication_failure.__cause__
        assert evidence.recovery_reason is expected_reason
        assert evidence.cleanup_diagnostic["error_type"] == "ProviderStreamCleanupError"
        assert evidence.cleanup_diagnostic["phase"] == "provider_recovery_stream_cleanup"
        assert _exception_graph_type_count(publication_failure, evidence_type) == 1
        diagnostics = "\n".join(
            (
                "".join(traceback.format_exception(publication_failure)),
                repr(vars(evidence)),
            )
        )
        assert canary not in diagnostics
        assert reconnect_events.close_calls == 1
        required = [
            event
            for event in await store.load_events(session_id)
            if event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED
        ]
        assert len(required) == int(commit_before_raise)
        if required:
            assert required[0].payload["recovery_reason"] == expected_reason.value
            assert canary not in repr(required[0].payload)
        assert await store.load_active_model_completion_stage(session_id) is not None

    asyncio.run(scenario())


def test_exact_start_recovery_ignores_child_only_close_cancellation_after_publication(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "provider-recovery-start-close-child-cancellation"
        provider = _IdempotentAmbiguousStartProvider()

        def runtime() -> CayuApp:
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="fake-model"))
            return app

        with pytest.raises(_SimulatedProcessLoss):
            async for _event in runtime().run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "recover exact provider start")],
                )
            ):
                pass

        close_events = _CloseFailingRecoveryEvents(
            asyncio.CancelledError("provider child cancelled exact-start close")
        )

        async def recover_start(
            _request: ProviderOperationStartRecoveryRequest,
        ) -> ProviderOperationConnection:
            return ProviderOperationConnection(
                state=provider.adapter.state,
                status=ProviderOperationStatus.COMPLETED,
                events=close_events,
            )

        provider.adapter.recover_start = recover_start  # type: ignore[method-assign]
        recovery_task = asyncio.create_task(
            runtime().recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )
        )
        await recovery_task

        assert recovery_task.cancelling() == 0
        assert not recovery_task.cancelled()
        assert close_events.close_calls == 1
        session = await store.load(session_id)
        assert session is not None
        assert session.status is SessionStatus.INTERRUPTED
        events = await store.load_events(session_id)
        assert sum(event.type is EventType.PROVIDER_OPERATION_STARTED for event in events) == 1

    with caplog.at_level(logging.WARNING):
        asyncio.run(scenario())
    assert "Provider recovery stream cleanup failed after exact start publication" in caplog.text
    assert "CancelledError" not in caplog.text


@pytest.mark.parametrize("close_fails", [False, True])
def test_exact_start_recovery_preserves_real_task_cancellation_during_close(
    close_fails: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "provider-recovery-start-close-owner-cancellation"
        provider = _IdempotentAmbiguousStartProvider()

        def runtime() -> CayuApp:
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="fake-model"))
            return app

        with pytest.raises(_SimulatedProcessLoss):
            async for _event in runtime().run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "cancel exact provider recovery close")],
                )
            ):
                pass

        close_events = _BlockingRecoveryCloseEvents(
            failure_after_release=RuntimeError("late close failure") if close_fails else None
        )

        async def recover_start(
            _request: ProviderOperationStartRecoveryRequest,
        ) -> ProviderOperationConnection:
            return ProviderOperationConnection(
                state=provider.adapter.state,
                status=ProviderOperationStatus.COMPLETED,
                events=close_events,
            )

        provider.adapter.recover_start = recover_start  # type: ignore[method-assign]
        recovery_task = asyncio.create_task(
            runtime().recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )
        )
        await asyncio.wait_for(close_events.close_entered.wait(), timeout=5)
        await _cancel_recovery_owner_before_releasing_work(
            recovery_task,
            store=store,
            session_id=session_id,
            release=close_events.release_close,
            message="caller cancelled provider recovery close",
        )
        with pytest.raises(
            asyncio.CancelledError, match="caller cancelled provider recovery close"
        ):
            await asyncio.wait_for(recovery_task, timeout=5)

        assert recovery_task.cancelling() == 1
        assert recovery_task.cancelled()
        assert not close_events.cancellation_observed
        assert close_events.close_finished.is_set()
        events = await store.load_events(session_id)
        assert sum(event.type is EventType.PROVIDER_OPERATION_STARTED for event in events) == 1

    asyncio.run(scenario())

    assert (
        "Provider recovery stream cleanup failed after exact start publication" in caplog.text
    ) is close_fails
    assert "late close failure" not in caplog.text


def test_exact_start_recovery_does_not_redeliver_cancellation_from_event_fan_out() -> None:
    class BlockingProviderStartedSink(EventSink):
        def __init__(self) -> None:
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def emit(self, event: Event) -> None:
            if event.type is not EventType.PROVIDER_OPERATION_STARTED:
                return
            self.entered.set()
            await self.release.wait()

    async def scenario() -> None:
        store = InMemorySessionStore()
        sink = BlockingProviderStartedSink()
        session_id = "provider-recovery-start-fan-out-owner-cancellation"
        provider = _IdempotentAmbiguousStartProvider()

        def runtime() -> CayuApp:
            app = CayuApp(
                session_store=store,
                event_sinks=[sink],
                enable_logging=False,
            )
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="fake-model"))
            return app

        with pytest.raises(_SimulatedProcessLoss):
            async for _event in runtime().run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "cancel exact recovery fan-out")],
                )
            ):
                pass

        close_events = _CloseRecordingRecoveryEvents()

        async def recover_start(
            _request: ProviderOperationStartRecoveryRequest,
        ) -> ProviderOperationConnection:
            return ProviderOperationConnection(
                state=provider.adapter.state,
                status=ProviderOperationStatus.COMPLETED,
                events=close_events,
            )

        provider.adapter.recover_start = recover_start  # type: ignore[method-assign]
        recovery_task = asyncio.create_task(
            runtime().recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )
        )
        await asyncio.wait_for(sink.entered.wait(), timeout=5)
        await _cancel_recovery_owner_before_releasing_work(
            recovery_task,
            store=store,
            session_id=session_id,
            release=sink.release,
            message="caller cancelled provider recovery fan-out",
        )
        with pytest.raises(
            asyncio.CancelledError, match="caller cancelled provider recovery fan-out"
        ) as raised:
            await asyncio.wait_for(recovery_task, timeout=5)

        assert recovery_task.cancelling() == 1
        assert recovery_task.cancelled()
        assert close_events.close_calls == 1
        assert _exception_graph_type_count(raised.value, asyncio.CancelledError) == 1

    asyncio.run(scenario())


def test_exact_start_recovery_preserves_publication_and_cleanup_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "provider-recovery-start-publication-cleanup-failures"
        provider = _IdempotentAmbiguousStartProvider()

        def runtime() -> CayuApp:
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="fake-model"))
            return app

        with pytest.raises(_SimulatedProcessLoss):
            async for _event in runtime().run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "fail recovery publication and cleanup")],
                )
            ):
                pass

        store_failure = RuntimeError("provider start recovery store failed")
        publication_failure = RuntimeError("provider start recovery publication failed")
        publication_failure.__context__ = store_failure
        cleanup_failure = RuntimeError("provider start recovery cleanup failed")
        close_events = _CloseFailingRecoveryEvents(cleanup_failure)

        async def recover_start(
            _request: ProviderOperationStartRecoveryRequest,
        ) -> ProviderOperationConnection:
            return ProviderOperationConnection(
                state=provider.adapter.state,
                status=ProviderOperationStatus.COMPLETED,
                events=close_events,
            )

        original_persist = RuntimeEventWriter.persist_exact_replay

        async def fail_started_publication(writer, event: Event) -> Event:
            if event.type is EventType.PROVIDER_OPERATION_STARTED:
                raise publication_failure
            return await original_persist(writer, event)

        provider.adapter.recover_start = recover_start  # type: ignore[method-assign]
        monkeypatch.setattr(
            RuntimeEventWriter,
            "persist_exact_replay",
            fail_started_publication,
        )

        with pytest.raises(RuntimeError, match="publication failed") as raised:
            await runtime().recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )

        assert raised.value is publication_failure
        assert isinstance(publication_failure.__cause__, BaseExceptionGroup)
        assert publication_failure.__cause__.exceptions == (
            store_failure,
            cleanup_failure,
        )
        assert publication_failure.__context__ is None
        assert cleanup_failure.__context__ is None
        assert _exception_graph_reference_count(publication_failure, store_failure) == 1
        assert _exception_graph_reference_count(publication_failure, cleanup_failure) == 1
        assert _exception_graph_reference_count(publication_failure, publication_failure) == 1
        assert close_events.close_calls == 1

    asyncio.run(scenario())


def test_exact_start_recovery_preserves_cleanup_failure_under_caller_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "provider-recovery-start-publication-cleanup-cancellation"
        provider = _IdempotentAmbiguousStartProvider()

        def runtime() -> CayuApp:
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="fake-model"))
            return app

        with pytest.raises(_SimulatedProcessLoss):
            async for _event in runtime().run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "cancel failed provider recovery cleanup")],
                )
            ):
                pass

        publication_failure = RuntimeError("provider start recovery publication failed")
        cleanup_failure = RuntimeError("provider start recovery cleanup failed")
        close_events = _BlockingRecoveryCloseEvents(failure_after_release=cleanup_failure)

        async def recover_start(
            _request: ProviderOperationStartRecoveryRequest,
        ) -> ProviderOperationConnection:
            return ProviderOperationConnection(
                state=provider.adapter.state,
                status=ProviderOperationStatus.COMPLETED,
                events=close_events,
            )

        original_persist = RuntimeEventWriter.persist_exact_replay

        async def fail_started_publication(writer, event: Event) -> Event:
            if event.type is EventType.PROVIDER_OPERATION_STARTED:
                raise publication_failure
            return await original_persist(writer, event)

        provider.adapter.recover_start = recover_start  # type: ignore[method-assign]
        monkeypatch.setattr(
            RuntimeEventWriter,
            "persist_exact_replay",
            fail_started_publication,
        )
        recovery_task = asyncio.create_task(
            runtime().recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )
        )
        await asyncio.wait_for(close_events.close_entered.wait(), timeout=5)
        await _cancel_recovery_owner_before_releasing_work(
            recovery_task,
            store=store,
            session_id=session_id,
            release=close_events.release_close,
            message="cancel provider recovery after publication failure",
        )
        with pytest.raises(
            asyncio.CancelledError, match="cancel provider recovery after publication failure"
        ):
            await asyncio.wait_for(recovery_task, timeout=5)

        assert recovery_task.cancelling() == 1
        assert recovery_task.cancelled()
        assert publication_failure.__cause__ is cleanup_failure
        assert close_events.close_finished.is_set()
        assert not close_events.cancellation_observed

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "settlement",
    ["snapshot", "failure", "child_cancel"],
)
def test_provider_recovery_preserves_real_task_cancellation(
    settlement: str,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "provider-recovery-real-caller-cancellation"
        provider = _OfflineOperationProvider(ProviderOperationStatus.IN_PROGRESS)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        retrieval_started = asyncio.Event()
        release_retrieval = asyncio.Event()

        async def retrieve(
            _state: ProviderOperationState,
        ) -> ProviderOperationSnapshot:
            retrieval_started.set()
            await release_retrieval.wait()
            if settlement == "failure":
                raise RuntimeError("provider retrieval failed while caller was cancelled")
            if settlement == "child_cancel":
                raise asyncio.CancelledError("provider-local cancellation")
            return ProviderOperationSnapshot(
                state=provider.adapter.state,
                status=ProviderOperationStatus.IN_PROGRESS,
            )

        provider.adapter.retrieve = retrieve  # type: ignore[method-assign]
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        recovery_task = asyncio.create_task(
            app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )
        )
        await asyncio.wait_for(retrieval_started.wait(), timeout=5)

        await _cancel_recovery_owner_before_releasing_work(
            recovery_task,
            store=store,
            session_id=session_id,
            release=release_retrieval,
            message="cancel provider recovery owner",
        )
        assert recovery_task.cancelling() == 1
        with pytest.raises(asyncio.CancelledError, match="cancel provider recovery owner"):
            await asyncio.wait_for(recovery_task, timeout=5)

        assert recovery_task.cancelled()
        events = await store.load_events(session_id)
        required = [
            event
            for event in events
            if event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED
        ]
        assert len(required) == (0 if settlement == "snapshot" else 1)
        if required:
            assert required[0].payload["recovery_reason"] == "unavailable"

    asyncio.run(scenario())


def test_provider_reconnect_settles_before_redelivering_caller_cancellation() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "provider-reconnect-suppressed-owner-cancellation"
        provider = _OfflineOperationProvider(ProviderOperationStatus.IN_PROGRESS)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        await _commit_partial_provider_progress(
            store,
            session_id=session_id,
            provider=provider,
        )
        reconnect_started = asyncio.Event()
        release_reconnect = asyncio.Event()
        close_events = _CloseRecordingRecoveryEvents()

        async def reconnect(
            state: ProviderOperationState,
        ) -> ProviderOperationConnection:
            reconnect_started.set()
            await release_reconnect.wait()
            return ProviderOperationConnection(
                state=state,
                status=ProviderOperationStatus.IN_PROGRESS,
                events=close_events,
            )

        provider.adapter.reconnect = reconnect  # type: ignore[method-assign]
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        recovery_task = asyncio.create_task(
            app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )
        )
        await asyncio.wait_for(reconnect_started.wait(), timeout=5)

        await _cancel_recovery_owner_before_releasing_work(
            recovery_task,
            store=store,
            session_id=session_id,
            release=release_reconnect,
            message="cancel provider reconnect owner",
        )
        with pytest.raises(asyncio.CancelledError, match="cancel provider reconnect owner"):
            await asyncio.wait_for(recovery_task, timeout=5)

        assert recovery_task.cancelling() == 1
        assert recovery_task.cancelled()
        assert close_events.close_calls == 1
        events = await store.load_events(session_id)
        assert not any(
            event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED for event in events
        )

    asyncio.run(scenario())


@pytest.mark.parametrize("entrance", ["recover_start", "reconnect"])
def test_provider_recovery_preserves_cancellation_after_malformed_settlement(
    entrance: str,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = f"provider-recovery-malformed-return-cancellation-{entrance}"
        adapter_entered = asyncio.Event()
        release_adapter = asyncio.Event()

        if entrance == "recover_start":
            provider: _OfflineOperationProvider = _IdempotentAmbiguousStartProvider()

            def runtime() -> CayuApp:
                app = CayuApp(session_store=store, enable_logging=False)
                app.register_provider(provider, default=True)
                app.register_agent(AgentSpec(name="assistant", model="fake-model"))
                return app

            with pytest.raises(_SimulatedProcessLoss):
                async for _event in runtime().run(
                    RunRequest(
                        agent_name="assistant",
                        session_id=session_id,
                        messages=[Message.text("user", "recover one malformed provider start")],
                    )
                ):
                    pass

            async def recover_start(
                _request: ProviderOperationStartRecoveryRequest,
            ) -> ProviderOperationConnection:
                adapter_entered.set()
                await release_adapter.wait()
                return object()  # type: ignore[return-value]

            provider.adapter.recover_start = recover_start  # type: ignore[method-assign]
            app = runtime()
        else:
            provider = _OfflineOperationProvider(ProviderOperationStatus.IN_PROGRESS)
            await _stage_offline_operation(store, session_id=session_id, provider=provider)
            await _commit_partial_provider_progress(
                store,
                session_id=session_id,
                provider=provider,
            )

            async def reconnect(
                _state: ProviderOperationState,
            ) -> ProviderOperationConnection:
                adapter_entered.set()
                await release_adapter.wait()
                return object()  # type: ignore[return-value]

            provider.adapter.reconnect = reconnect  # type: ignore[method-assign]
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        recovery_task = asyncio.create_task(
            app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )
        )
        await asyncio.wait_for(adapter_entered.wait(), timeout=5)

        await _cancel_recovery_owner_before_releasing_work(
            recovery_task,
            store=store,
            session_id=session_id,
            release=release_adapter,
            message=f"cancel malformed {entrance} owner",
        )
        with pytest.raises(asyncio.CancelledError, match=f"cancel malformed {entrance} owner"):
            await asyncio.wait_for(recovery_task, timeout=5)

        assert recovery_task.cancelling() == 1
        assert recovery_task.cancelled()
        events = await store.load_events(session_id)
        required = [
            event
            for event in events
            if event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED
        ]
        assert len(required) == 1
        assert required[0].payload["recovery_reason"] == "malformed"

    asyncio.run(scenario())


def test_provider_recovery_records_mixed_child_failure_under_caller_cancellation() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "provider-recovery-mixed-owner-cancellation"
        provider = _OfflineOperationProvider(ProviderOperationStatus.IN_PROGRESS)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        retrieval_started = asyncio.Event()
        release_retrieval = asyncio.Event()
        provider_failure = RuntimeError("provider retrieval also failed")

        async def retrieve(
            _state: ProviderOperationState,
        ) -> ProviderOperationSnapshot:
            retrieval_started.set()
            await release_retrieval.wait()
            raise BaseExceptionGroup(
                "provider mixed recovery failure",
                [asyncio.CancelledError("provider-local cancellation"), provider_failure],
            )

        provider.adapter.retrieve = retrieve  # type: ignore[method-assign]
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        recovery_task = asyncio.create_task(
            app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )
        )
        await asyncio.wait_for(retrieval_started.wait(), timeout=5)

        await _cancel_recovery_owner_before_releasing_work(
            recovery_task,
            store=store,
            session_id=session_id,
            release=release_retrieval,
            message="cancel provider recovery with mixed failure",
        )
        with pytest.raises(
            asyncio.CancelledError, match="cancel provider recovery with mixed failure"
        ) as raised:
            await asyncio.wait_for(recovery_task, timeout=5)

        assert recovery_task.cancelling() == 1
        assert recovery_task.cancelled()
        assert raised.value.__cause__ is None
        assert _exception_graph_reference_count(raised.value, raised.value) == 1
        assert _exception_graph_reference_count(raised.value, provider_failure) == 0
        events = await store.load_events(session_id)
        required = [
            event
            for event in events
            if event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED
        ]
        assert len(required) == 1
        assert required[0].payload["recovery_reason"] == "unavailable"

    asyncio.run(scenario())


@pytest.mark.parametrize("grouped", [False, True], ids=["direct", "grouped"])
def test_provider_recovery_preserves_fatal_signal_under_caller_cancellation(
    grouped: bool,
) -> None:
    class FatalProviderRecoverySignal(BaseException):
        pass

    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = f"provider-recovery-fatal-owner-cancellation-{grouped}"
        provider = _OfflineOperationProvider(ProviderOperationStatus.IN_PROGRESS)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        retrieval_started = asyncio.Event()
        release_retrieval = asyncio.Event()
        fatal = FatalProviderRecoverySignal("provider recovery fatal signal")
        provider_cancellations: list[asyncio.CancelledError] = []

        async def retrieve(
            _state: ProviderOperationState,
        ) -> ProviderOperationSnapshot:
            retrieval_started.set()
            await release_retrieval.wait()
            cancellation = asyncio.CancelledError("provider-local cancellation")
            provider_cancellations.append(cancellation)
            if grouped:
                raise BaseExceptionGroup(
                    "provider recovery cancellation and fatal signal",
                    [cancellation, fatal],
                )
            raise fatal

        provider.adapter.retrieve = retrieve  # type: ignore[method-assign]
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        recovery_task = asyncio.create_task(
            app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )
        )
        await asyncio.wait_for(retrieval_started.wait(), timeout=5)

        await _cancel_recovery_owner_before_releasing_work(
            recovery_task,
            store=store,
            session_id=session_id,
            release=release_retrieval,
            message="cancel provider recovery before fatal signal",
        )
        with pytest.raises((FatalProviderRecoverySignal, BaseExceptionGroup)) as raised:
            await asyncio.wait_for(recovery_task, timeout=5)

        assert recovery_task.cancelling() == 1
        assert not recovery_task.cancelled()
        assert len(provider_cancellations) == 1
        if grouped:
            assert isinstance(raised.value, BaseExceptionGroup)
            assert _exception_graph_reference_count(raised.value, fatal) == 1
            assert (
                _exception_graph_reference_count(
                    raised.value,
                    provider_cancellations[0],
                )
                == 1
            )
            assert _exception_graph_type_count(raised.value, asyncio.CancelledError) == 2
        else:
            assert raised.value is fatal
            assert isinstance(fatal.__cause__, asyncio.CancelledError)
            assert fatal.__cause__ is not provider_cancellations[0]
            assert fatal.__cause__.args == ("cancel provider recovery before fatal signal",)
        events = await store.load_events(session_id)
        assert not any(
            event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED for event in events
        )

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("action", "after_status_transition"),
    [
        (ProviderOperationResolutionAction.FALLBACK_RETRY, False),
        (ProviderOperationResolutionAction.FALLBACK_RETRY, True),
        (ProviderOperationResolutionAction.FAIL, False),
        (ProviderOperationResolutionAction.FAIL, True),
    ],
)
def test_sqlite_provider_resolution_process_loss_finishes_disposition(
    tmp_path: Path,
    action: ProviderOperationResolutionAction,
    after_status_transition: bool,
) -> None:
    async def scenario() -> None:
        path = tmp_path / f"provider-resolution-{action.value}-{after_status_transition}.sqlite3"
        store = SQLiteSessionStore(path)
        try:
            session_id, provider = await stage_provider_resolution_process_loss(
                store,
                action=action,
                after_status_transition=after_status_transition,
            )
        finally:
            await store.close()

        reopened = SQLiteSessionStore(path)
        try:
            await assert_provider_resolution_process_loss_recovery(
                reopened,
                session_id=session_id,
                provider=provider,
                action=action,
            )
        finally:
            await reopened.close()

    asyncio.run(scenario())


def test_legacy_fail_resolution_finishes_after_profile_attribution_upgrade() -> None:
    async def scenario() -> None:
        store = _LegacyResolutionProfileStore()
        session_id, provider = await stage_provider_resolution_process_loss(
            store,
            action=ProviderOperationResolutionAction.FAIL,
            after_status_transition=False,
        )
        pending_resolution = await load_pending_provider_operation_disposition(store, session_id)
        assert pending_resolution is not None
        pending, resolution = pending_resolution
        assert resolution.record.execution_profile_fingerprint is None
        assert "execution_profile_fingerprint" not in resolution.event.payload

        await assert_provider_resolution_process_loss_recovery(
            store,
            session_id=session_id,
            provider=provider,
            action=ProviderOperationResolutionAction.FAIL,
        )

        events = await store.load_events(session_id)
        profiled_outcomes = [
            event
            for event in events
            if event.type in {EventType.MODEL_ERROR, EventType.SESSION_FAILED}
        ]
        assert len(profiled_outcomes) == 2
        assert {
            event.payload.get("execution_profile_fingerprint") for event in profiled_outcomes
        } == {pending.execution_profile_fingerprint}
        assert provider.adapter.start_calls == 0

    asyncio.run(scenario())


def test_sqlite_fallback_pre_dispatch_failure_remains_recoverable_after_restart(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        path = tmp_path / "provider-resolution-pre-dispatch-failure.sqlite3"
        provider = _FailOnceFallbackBillingProvider()
        store = SQLiteSessionStore(path)
        session_id = "provider-resolution-pre-dispatch-failure"
        try:
            await _stage_offline_operation(
                store,
                session_id=session_id,
                provider=provider,
                recovery_context={"max_steps": 2},
            )
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="fake-model"))
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )
            interrupted = await store.load(session_id)
            active = await store.load_active_model_completion_stage(session_id)
            assert interrupted is not None
            assert interrupted.status is SessionStatus.INTERRUPTED
            assert active is not None
            request = ProviderOperationResolutionRequest(
                session_id=session_id,
                stage_id=active.stage.stage_id,
                expected_run_epoch=interrupted.run_epoch,
                action=ProviderOperationResolutionAction.FALLBACK_RETRY,
                reason="retry after exact continuation became unavailable",
            )

            with pytest.raises(
                RuntimeError,
                match="Model provider billing identity resolution failed",
            ):
                _ = [event async for event in app.resolve_provider_operation(request)]

            failed_attempt = await store.load(session_id)
            assert failed_attempt is not None
            assert failed_attempt.status is SessionStatus.RUNNING
            assert await load_pending_provider_operation_disposition(store, session_id) is not None
            assert await store.load_active_model_completion_stage(session_id) is None
            assert provider.adapter.start_calls == 0
            assert not any(
                event.type is EventType.SESSION_FAILED
                for event in await store.load_events(session_id)
            )
        finally:
            await store.close()

        reopened = SQLiteSessionStore(path)
        try:
            provider.adapter.start_events = (
                ModelStreamEvent.text_delta("recovered after pre-dispatch failure"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            )
            restarted = CayuApp(session_store=reopened, enable_logging=False)
            restarted.register_provider(provider, default=True)
            restarted.register_agent(AgentSpec(name="assistant", model="fake-model"))
            recovered = await restarted.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )

            assert (
                IncompleteSessionRecoveryAction.REPAIRED_PROVIDER_OPERATION_RESOLUTION
                in recovered.actions
            )
            assert await load_pending_provider_operation_disposition(reopened, session_id) is None
            completed = await reopened.load(session_id)
            assert completed is not None
            assert completed.status is SessionStatus.COMPLETED
            assert provider.billing_calls == 2
            assert provider.adapter.start_calls == 1
            events = await reopened.load_events(session_id)
            assert sum(event.type is EventType.SESSION_FAILED for event in events) == 0
            assert sum(event.type is EventType.PROVIDER_OPERATION_STARTING for event in events) == 1
        finally:
            await reopened.close()

    asyncio.run(scenario())


def test_explicit_fallback_resolution_is_fenced_idempotent_and_dispatches_one_new_attempt(
    monkeypatch,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "offline-fallback-resolution"
        provider = _OfflineOperationProvider(ProviderOperationStatus.EXPIRED)
        tool = _RecordingLookupTool()
        exposure_policy = _RecomputedEmptyExposurePolicy()
        monkeypatch.setenv(RELEASE_ID_ENV, "release-recovering")
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[tool],
            tool_exposure_policy=exposure_policy,
        )
        registered_agent = app._agents["assistant"]
        frozen_exposure = ResolvedToolExposure(
            profile_id="frozen-lookup",
            catalogue_revision=registered_agent.tool_catalogue.revision,
            tools=registered_agent.tool_capabilities,
            registered_count=1,
            ceiling_count=1,
        )
        user_message = await _stage_offline_operation(
            store,
            session_id=session_id,
            provider=provider,
            recovery_context={
                "max_steps": 2,
                "tool_exposure": resolved_tool_exposure_authority(frozen_exposure).model_dump(
                    mode="json"
                ),
            },
            tools=(tool,),
            tool_exposure_policy=exposure_policy,
            step=2,
        )
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        interrupted = await store.load(session_id)
        active = await store.load_active_model_completion_stage(session_id)
        assert interrupted is not None
        assert active is not None
        request = ProviderOperationResolutionRequest(
            session_id=session_id,
            stage_id=active.stage.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=ProviderOperationResolutionAction.FALLBACK_RETRY,
            reason="provider operation expired; accept duplicate-request risk",
        )

        with pytest.raises(SessionRunFenced):
            _ = [
                event
                async for event in app.resolve_provider_operation(
                    request.model_copy(update={"expected_run_epoch": interrupted.run_epoch + 1})
                )
            ]

        provider.adapter.start_events = (
            ModelStreamEvent.text_delta("retried after explicit fallback"),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        )
        events = [event async for event in app.resolve_provider_operation(request)]

        assert events[0].type is EventType.PROVIDER_OPERATION_RESOLVED
        assert events[0].payload["resolution_action"] == "fallback_retry"
        assert events[0].payload["recovery_reason"] == "expired"
        assert provider.adapter.start_calls == 1
        assert [
            tool_spec["name"] for tool_spec in provider.adapter.start_requests[0].request.tools
        ] == ["lookup"]
        assert exposure_policy.requests == []
        assert await store.load_active_model_completion_stage(session_id) is None
        transcript = await store.load_transcript(session_id)
        assert transcript[0] == user_message
        assert transcript[1].content[0].text == "retried after explicit fallback"
        stored_events = await store.load_events(session_id)
        model_attempt_ids = {
            event.payload["model_attempt_id"]
            for event in stored_events
            if event.type is EventType.MODEL_STARTED
        }
        assert len(model_attempt_ids) == 2
        model_started = [event for event in stored_events if event.type is EventType.MODEL_STARTED]
        assert [event.payload["step"] for event in model_started] == [2, 2]
        assert (
            model_started[0].payload["model_step_id"] == model_started[1].payload["model_step_id"]
        )
        # The fallback attempt records the Release of the process that dispatched it.
        assert recorded_release_identity(model_started[1].payload) == ReleaseIdentity(
            id="release-recovering"
        )
        assert (
            sum(event.type is EventType.PROVIDER_OPERATION_RESOLVED for event in stored_events) == 1
        )

        replay = [event async for event in app.resolve_provider_operation(request)]
        assert [event.type for event in replay] == [EventType.PROVIDER_OPERATION_RESOLVED]
        assert provider.adapter.start_calls == 1
        with pytest.raises(ProviderOperationResolutionConflict):
            _ = [
                event
                async for event in app.resolve_provider_operation(
                    request.model_copy(update={"action": ProviderOperationResolutionAction.FAIL})
                )
            ]

    asyncio.run(scenario())


def test_fallback_retry_without_frozen_exposure_fails_closed_across_recovery() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "offline-fallback-missing-exposure"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        tool = _RecordingLookupTool()
        exposure_policy = _RecomputedEmptyExposurePolicy()
        app, request = await _prepare_explicit_fallback_resolution(
            store,
            session_id=session_id,
            provider=provider,
            recovery_context={"max_steps": 2},
            tools=(tool,),
            tool_exposure_policy=exposure_policy,
            include_tool_exposure=False,
        )
        provider.adapter.start_events = (
            ModelStreamEvent.text_delta("must not be dispatched"),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        )

        with pytest.raises(
            ProviderOperationEvidenceError,
            match="no durable tool-exposure authority",
        ):
            _ = [event async for event in app.resolve_provider_operation(request)]

        assert await load_pending_provider_operation_disposition(store, session_id) is not None
        assert provider.adapter.start_calls == 0
        assert provider.adapter.start_requests == []
        assert exposure_policy.requests == []
        assert tool.calls == []

        with pytest.raises(
            ProviderOperationEvidenceError,
            match="no durable tool-exposure authority",
        ):
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )

        assert await load_pending_provider_operation_disposition(store, session_id) is not None
        assert provider.adapter.start_calls == 0
        assert provider.adapter.start_requests == []
        assert exposure_policy.requests == []
        assert tool.calls == []

    asyncio.run(scenario())


def test_fallback_retry_rejects_frozen_exposure_outside_durable_ceiling() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "offline-fallback-exposure-outside-ceiling"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        lookup = _RecordingLookupTool()
        archive = _ArchiveTool()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[lookup, archive],
        )
        registered_agent = app._agents["assistant"]
        archive_capability = tuple(
            capability
            for capability in registered_agent.tool_capabilities
            if capability.name == "archive"
        )
        frozen_exposure = ResolvedToolExposure(
            profile_id="frozen-archive",
            catalogue_revision=registered_agent.tool_catalogue.revision,
            tools=archive_capability,
            registered_count=2,
            ceiling_count=1,
        )
        await _stage_offline_operation(
            store,
            session_id=session_id,
            provider=provider,
            recovery_context={
                "max_steps": 2,
                "tool_exposure": resolved_tool_exposure_authority(frozen_exposure).model_dump(
                    mode="json"
                ),
            },
            tools=(lookup, archive),
            tool_capability_ceiling=ToolCapabilityCeiling(tool_names=("lookup",)),
        )
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        interrupted = await store.load(session_id)
        active = await store.load_active_model_completion_stage(session_id)
        assert interrupted is not None
        assert active is not None
        request = ProviderOperationResolutionRequest(
            session_id=session_id,
            stage_id=active.stage.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=ProviderOperationResolutionAction.FALLBACK_RETRY,
            reason="reject exposure outside the durable ceiling",
        )
        provider.adapter.start_events = (
            ModelStreamEvent.text_delta("must not be dispatched"),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        )

        with pytest.raises(
            ProviderOperationEvidenceError,
            match="conflicts with the session capability ceiling",
        ):
            _ = [event async for event in app.resolve_provider_operation(request)]

        assert provider.adapter.start_calls == 0
        assert provider.adapter.start_requests == []
        assert lookup.calls == []
        assert await load_pending_provider_operation_disposition(store, session_id) is not None

    asyncio.run(scenario())


def test_closing_fallback_before_dispatch_preserves_recoverable_disposition() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "fallback-stream-close-before-dispatch"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        app, request = await _prepare_explicit_fallback_resolution(
            store,
            session_id=session_id,
            provider=provider,
            recovery_context={"max_steps": 2},
        )
        provider.adapter.start_events = (
            ModelStreamEvent.text_delta("recovered after stream closure"),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        )

        stream = app.resolve_provider_operation(request)
        assert (await anext(stream)).type is EventType.PROVIDER_OPERATION_RESOLVED
        assert (await anext(stream)).type is EventType.INTERACTION_RESUMED
        await stream.aclose()

        preserved = await store.load(session_id)
        assert preserved is not None
        assert preserved.status is SessionStatus.RUNNING
        assert await load_pending_provider_operation_disposition(store, session_id) is not None
        assert provider.adapter.start_calls == 0

        recovered = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )

        assert (
            IncompleteSessionRecoveryAction.REPAIRED_PROVIDER_OPERATION_RESOLUTION
            in recovered.actions
        )
        assert await load_pending_provider_operation_disposition(store, session_id) is None
        completed = await store.load(session_id)
        assert completed is not None
        assert completed.status is SessionStatus.COMPLETED
        assert provider.adapter.start_calls == 1

    asyncio.run(scenario())


def test_cancelling_fallback_before_dispatch_preserves_recoverable_disposition() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "fallback-cancel-before-dispatch"
        provider = _BlockingFallbackBillingProvider()
        app, request = await _prepare_explicit_fallback_resolution(
            store,
            session_id=session_id,
            provider=provider,
            recovery_context={"max_steps": 2},
        )
        provider.adapter.start_events = (
            ModelStreamEvent.text_delta("recovered after cancellation"),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        )

        async def drain_resolution() -> list[Event]:
            return [event async for event in app.resolve_provider_operation(request)]

        resolution_task = asyncio.create_task(drain_resolution())
        await provider.billing_entered.wait()

        replay = [event async for event in app.resolve_provider_operation(request)]
        assert [event.type for event in replay] == [EventType.PROVIDER_OPERATION_RESOLVED]
        assert not resolution_task.done()
        assert provider.billing_calls == 1
        assert provider.adapter.start_calls == 0

        resolution_task.cancel("cancel fallback before provider dispatch")
        assert resolution_task.cancelling() == 1
        with pytest.raises(asyncio.CancelledError):
            await resolution_task
        assert resolution_task.cancelled()

        preserved = await store.load(session_id)
        assert preserved is not None
        assert preserved.status is SessionStatus.RUNNING
        assert await load_pending_provider_operation_disposition(store, session_id) is not None
        assert provider.adapter.start_calls == 0

        recovered = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )

        assert (
            IncompleteSessionRecoveryAction.REPAIRED_PROVIDER_OPERATION_RESOLUTION
            in recovered.actions
        )
        assert await load_pending_provider_operation_disposition(store, session_id) is None
        completed = await store.load(session_id)
        assert completed is not None
        assert completed.status is SessionStatus.COMPLETED
        assert provider.billing_calls == 2
        assert provider.adapter.start_calls == 1

    asyncio.run(scenario())


def test_concurrent_exact_fallback_replay_does_not_start_a_second_transition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "concurrent-exact-fallback-resolution"
        provider = _BlockingFallbackBillingProvider()
        app, request = await _prepare_explicit_fallback_resolution(
            store,
            session_id=session_id,
            provider=provider,
            recovery_context={"max_steps": 2},
        )
        provider.adapter.start_events = (
            ModelStreamEvent.text_delta("recovered after concurrent resolution"),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        )
        original_transition = app._recovery_admission.transition_recovery_session_to_running
        transition_call_count = 0
        both_callers_ready = asyncio.Event()
        release_transitions = asyncio.Event()

        async def blocked_transition(*args: Any, **kwargs: Any):
            nonlocal transition_call_count
            transition_call_count += 1
            if transition_call_count == 2:
                both_callers_ready.set()
            await release_transitions.wait()
            return await original_transition(*args, **kwargs)

        monkeypatch.setattr(
            app._recovery_admission,
            "transition_recovery_session_to_running",
            blocked_transition,
        )

        async def collect_resolution() -> list[Event]:
            return [event async for event in app.resolve_provider_operation(request)]

        first = asyncio.create_task(collect_resolution())
        second = asyncio.create_task(collect_resolution())
        async with asyncio.timeout(FAKE_STEP_TIMEOUT_SECONDS):
            await both_callers_ready.wait()
            release_transitions.set()
            await provider.billing_entered.wait()
            done, pending = await asyncio.wait({first, second}, return_when=asyncio.FIRST_COMPLETED)

        assert len(done) == 1
        assert len(pending) == 1
        replay_events = done.pop().result()
        assert [event.type for event in replay_events] == [EventType.PROVIDER_OPERATION_RESOLVED]
        assert transition_call_count == 2
        assert provider.billing_calls == 1
        assert provider.adapter.start_calls == 0

        owner = pending.pop()
        owner.cancel("stop the winning fallback owner")
        assert owner.cancelling() == 1
        with pytest.raises(asyncio.CancelledError):
            await owner
        assert owner.cancelled()

        recovered = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        assert (
            IncompleteSessionRecoveryAction.REPAIRED_PROVIDER_OPERATION_RESOLUTION
            in recovered.actions
        )
        assert await load_pending_provider_operation_disposition(store, session_id) is None
        completed = await store.load(session_id)
        assert completed is not None
        assert completed.status is SessionStatus.COMPLETED
        assert provider.billing_calls == 2
        assert provider.adapter.start_calls == 1

    asyncio.run(scenario())


def test_concurrent_exact_fail_replay_observes_in_progress_terminalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "concurrent-exact-fail-resolution"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        interrupted = await store.load(session_id)
        active = await store.load_active_model_completion_stage(session_id)
        assert interrupted is not None
        assert active is not None
        request = ProviderOperationResolutionRequest(
            session_id=session_id,
            stage_id=active.stage.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=ProviderOperationResolutionAction.FAIL,
            reason="fail once despite concurrent exact delivery",
        )
        terminalization_started = asyncio.Event()
        release_terminalization = asyncio.Event()
        original_fail = app._session_finalization.fail_recovered_provider_operation

        async def blocked_fail(request):
            async for event in original_fail(request):
                yield event
                if event.type is EventType.INTERACTION_FAILED:
                    terminalization_started.set()
                    await release_terminalization.wait()

        monkeypatch.setattr(
            app._session_finalization,
            "fail_recovered_provider_operation",
            blocked_fail,
        )

        async def collect_resolution() -> list[Event]:
            return [event async for event in app.resolve_provider_operation(request)]

        owner = asyncio.create_task(collect_resolution())
        await terminalization_started.wait()
        replay = await collect_resolution()
        assert [event.type for event in replay] == [
            EventType.PROVIDER_OPERATION_RESOLVED,
            EventType.SESSION_FAILED,
        ]
        assert not owner.done()

        release_terminalization.set()
        owner_events = await owner
        assert EventType.INTERACTION_FAILED in {event.type for event in owner_events}
        durable = await store.load_events(session_id)
        assert sum(event.type is EventType.MODEL_ERROR for event in durable) == 1
        assert sum(event.type is EventType.INTERACTION_FAILED for event in durable) == 1
        assert sum(event.type is EventType.SESSION_FAILED for event in durable) == 1
        assert await load_pending_provider_operation_disposition(store, session_id) is None
        assert provider.adapter.start_calls == 0

    asyncio.run(scenario())


def test_provider_failure_replay_runs_hooks_before_retiring_disposition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RecordingFailureHook(RuntimeHook):
        name = "provider-failure-replay-hook"

        def __init__(self) -> None:
            self.calls = 0

        @property
        def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
            return ExecutionProfileBehaviorIdentity(
                name="tests:provider-operation-offline-recovery:failure-replay-hook",
                behavior_version="1",
                implementation_version="1",
            )

        async def after_session_failed(self, context: RuntimeHookContext) -> None:
            self.calls += 1

    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "provider-failure-terminal-hook-replay"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        hook = RecordingFailureHook()
        await _stage_offline_operation(
            store,
            session_id=session_id,
            provider=provider,
            runtime_hooks=(hook,),
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            runtime_hooks=[hook],
        )
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        interrupted = await store.load(session_id)
        active = await store.load_active_model_completion_stage(session_id)
        assert interrupted is not None
        assert active is not None
        request = ProviderOperationResolutionRequest(
            session_id=session_id,
            stage_id=active.stage.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=ProviderOperationResolutionAction.FAIL,
        )
        original_runner = app._terminal_event_publication._run_runtime_hooks
        process_lost = False

        async def lose_before_hooks(**kwargs):
            nonlocal process_lost
            if kwargs["phase"] is RuntimeHookPhase.AFTER_SESSION_FAILED and not process_lost:
                process_lost = True
                raise _SimulatedProcessLoss("process lost after terminal event persistence")
            async for event in original_runner(**kwargs):
                yield event

        monkeypatch.setattr(
            app._terminal_event_publication, "_run_runtime_hooks", lose_before_hooks
        )
        with pytest.raises(_SimulatedProcessLoss):
            _ = [event async for event in app.resolve_provider_operation(request)]

        failed = await store.load(session_id)
        assert failed is not None
        assert failed.status is SessionStatus.FAILED
        assert hook.calls == 0
        assert await load_pending_provider_operation_disposition(store, session_id) is not None
        assert (
            sum(
                event.type is EventType.SESSION_FAILED
                for event in await store.load_events(session_id)
            )
            == 1
        )

        monkeypatch.setattr(app._terminal_event_publication, "_run_runtime_hooks", original_runner)
        replay = [event async for event in app.resolve_provider_operation(request)]

        assert replay[0].type is EventType.PROVIDER_OPERATION_RESOLVED
        assert {event.type for event in replay} >= {
            EventType.HOOK_STARTED,
            EventType.HOOK_COMPLETED,
        }
        assert hook.calls == 1
        assert await load_pending_provider_operation_disposition(store, session_id) is None
        exact_replay = [event async for event in app.resolve_provider_operation(request)]
        assert [event.type for event in exact_replay] == [EventType.PROVIDER_OPERATION_RESOLVED]
        assert hook.calls == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("task_store_kind", ["memory", "sqlite"])
def test_same_worker_new_handoff_continues_fallback_after_owner_loss(
    task_store_kind: str,
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        task_store = (
            InMemoryTaskStore()
            if task_store_kind == "memory"
            else SQLiteTaskStore(tmp_path / "fallback-successor-tasks.sqlite")
        )
        provider = _UnsupportedAmbiguousStartProvider()
        app = CayuApp(task_store=task_store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="worker-agent", model="fake-model"))

        await task_store.create_task(TaskCreate(task_id="fallback-task", type="job"))
        original = await task_store.claim_task("original-worker", lease_seconds=300)
        assert original is not None
        with pytest.raises(_SimulatedProcessLoss):
            async for _event in app.run(
                RunRequest(
                    agent_name="worker-agent",
                    session_id="fallback-session",
                    task_id=original.id,
                    task_worker_id="original-worker",
                    task_lease_expires_at=original.lease_expires_at,
                    messages=[Message.text("user", "start ambiguous provider work")],
                )
            ):
                pass
        recovered = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id="fallback-session",
                inactive_for_seconds=0,
            )
        )
        assert recovered.status is SessionStatus.INTERRUPTED
        attached = await task_store.load_task("fallback-task")
        interrupted = await app.session_store.load("fallback-session")
        assert attached is not None
        assert interrupted is not None
        await task_store.release_interrupted_task_worker(
            interrupted_task_handoff_request(
                attached,
                session_run_epoch=interrupted.run_epoch,
            )
        )
        first_owner = await task_store.claim_interrupted_task_continuation(
            "continuation-worker-a", handoff_id=str(uuid4())
        )
        assert first_owner.task is not None
        first_handoff_id = first_owner.task.interrupted_handoff_id
        assert first_handoff_id is not None
        inspection = await inspect_provider_operation(app.session_store, "fallback-session")
        assert inspection.stage_id is not None
        provider.adapter.start_events = (
            ModelStreamEvent.text_delta("successor completed fallback"),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        )
        request = ProviderOperationResolutionRequest(
            session_id="fallback-session",
            task_worker_id="continuation-worker-a",
            task_handoff_id=first_handoff_id,
            stage_id=inspection.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=ProviderOperationResolutionAction.FALLBACK_RETRY,
        )
        stream = app.resolve_provider_operation(request)
        assert (await anext(stream)).type is EventType.PROVIDER_OPERATION_RESOLVED
        assert (await anext(stream)).type is EventType.INTERACTION_RESUMED
        await stream.aclose()

        running = await app.session_store.load("fallback-session")
        current_owner = await task_store.load_task("fallback-task")
        assert running is not None and running.status is SessionStatus.RUNNING
        assert current_owner is not None
        assert provider.adapter.start_calls == 1
        await task_store.release_interrupted_task_worker(
            interrupted_task_handoff_request(
                current_owner,
                session_run_epoch=running.run_epoch,
            )
        )
        successor = await task_store.claim_interrupted_task_continuation(
            "continuation-worker-a", handoff_id=str(uuid4())
        )
        assert successor.task is not None
        assert successor.task.interrupted_handoff_id != first_handoff_id

        with pytest.raises(TaskClaimLost):
            _ = [event async for event in app.resolve_provider_operation(request)]
        request = request.model_copy(
            update={"task_handoff_id": successor.task.interrupted_handoff_id}
        )
        events = [event async for event in app.resolve_provider_operation(request)]
        completed = await app.session_store.load("fallback-session")
        completed_task = await task_store.load_task("fallback-task")
        assert EventType.SESSION_COMPLETED in {event.type for event in events}
        assert completed is not None and completed.status is SessionStatus.COMPLETED
        assert completed_task is not None and completed_task.status is TaskStatus.COMPLETED
        assert provider.adapter.start_calls == 2
        assert (
            await load_pending_provider_operation_disposition(
                app.session_store,
                "fallback-session",
            )
            is None
        )

        if isinstance(task_store, SQLiteTaskStore):
            await task_store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("task_store_kind", ["memory", "sqlite"])
def test_same_worker_new_handoff_takes_over_pre_execution_failure_claim(
    task_store_kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        task_store = (
            InMemoryTaskStore()
            if task_store_kind == "memory"
            else SQLiteTaskStore(tmp_path / "failure-claim-successor-tasks.sqlite")
        )
        provider = _UnsupportedAmbiguousStartProvider()
        app = CayuApp(task_store=task_store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="worker-agent", model="fake-model"))

        await task_store.create_task(TaskCreate(task_id="failure-task", type="job"))
        original = await task_store.claim_task("original-worker", lease_seconds=300)
        assert original is not None
        with pytest.raises(_SimulatedProcessLoss):
            async for _event in app.run(
                RunRequest(
                    agent_name="worker-agent",
                    session_id="failure-session",
                    task_id=original.id,
                    task_worker_id="original-worker",
                    task_lease_expires_at=original.lease_expires_at,
                    messages=[Message.text("user", "start ambiguous provider work")],
                )
            ):
                pass
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id="failure-session",
                inactive_for_seconds=0,
            )
        )
        interrupted = await app.session_store.load("failure-session")
        attached = await task_store.load_task("failure-task")
        assert interrupted is not None and interrupted.status is SessionStatus.INTERRUPTED
        assert attached is not None
        await task_store.release_interrupted_task_worker(
            interrupted_task_handoff_request(
                attached,
                session_run_epoch=interrupted.run_epoch,
            )
        )
        first_owner = await task_store.claim_interrupted_task_continuation(
            "continuation-worker", handoff_id=str(uuid4())
        )
        assert first_owner.task is not None
        first_handoff_id = first_owner.task.interrupted_handoff_id
        assert first_handoff_id is not None

        inspection = await inspect_provider_operation(app.session_store, "failure-session")
        assert inspection.stage_id is not None
        request = ProviderOperationResolutionRequest(
            session_id="failure-session",
            task_worker_id="continuation-worker",
            task_handoff_id=first_handoff_id,
            stage_id=inspection.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=ProviderOperationResolutionAction.FAIL,
        )
        original_claim = app._provider_disposition._claim_provider_operation_disposition_execution

        async def lose_after_execution_claim(**kwargs):
            claimed = await original_claim(**kwargs)
            assert claimed is True
            raise _SimulatedProcessLoss("process lost after the execution claim")

        monkeypatch.setattr(
            app._provider_disposition,
            "_claim_provider_operation_disposition_execution",
            lose_after_execution_claim,
        )
        with pytest.raises(_SimulatedProcessLoss):
            _ = [event async for event in app.resolve_provider_operation(request)]

        pending = await load_pending_provider_operation_disposition(
            app.session_store,
            "failure-session",
        )
        assert pending is not None
        assert pending[0].execution_task_worker_id == "continuation-worker"
        assert pending[0].execution_task_handoff_id == first_handoff_id
        retained = await app.session_store.load("failure-session")
        current_owner = await task_store.load_task("failure-task")
        assert retained is not None and retained.status is SessionStatus.INTERRUPTED
        assert current_owner is not None

        monkeypatch.setattr(
            app._provider_disposition,
            "_claim_provider_operation_disposition_execution",
            original_claim,
        )
        await task_store.release_interrupted_task_worker(
            interrupted_task_handoff_request(
                current_owner,
                session_run_epoch=retained.run_epoch,
            )
        )
        successor = await task_store.claim_interrupted_task_continuation(
            "continuation-worker", handoff_id=str(uuid4())
        )
        assert successor.task is not None
        assert successor.task.interrupted_handoff_id != first_handoff_id

        with pytest.raises(TaskClaimLost):
            _ = [event async for event in app.resolve_provider_operation(request)]
        request = request.model_copy(
            update={"task_handoff_id": successor.task.interrupted_handoff_id}
        )
        events = [event async for event in app.resolve_provider_operation(request)]
        failed_session = await app.session_store.load("failure-session")
        failed_task = await task_store.load_task("failure-task")
        assert EventType.SESSION_FAILED in {event.type for event in events}
        assert failed_session is not None and failed_session.status is SessionStatus.FAILED
        assert failed_task is not None and failed_task.status is TaskStatus.FAILED
        assert (
            await load_pending_provider_operation_disposition(
                app.session_store,
                "failure-session",
            )
            is None
        )

        if isinstance(task_store, SQLiteTaskStore):
            await task_store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("state_check_fails", [False, True])
def test_fallback_grouped_billing_cancellation_is_detached_before_publication(
    state_check_fails: bool,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    canary = "fallback-grouped-billing-secret-canary-0123456789"

    class CredentialBearingProvider(_OfflineOperationProvider):
        name = "credential-bearing-fallback"

        def __repr__(self) -> str:
            return f"CredentialBearingProvider(api_key={canary!r})"

    class GroupedCancellationRun:
        def __init__(self) -> None:
            self.entered = asyncio.Event()

        def execute(self, **kwargs):
            del kwargs

            async def events():
                self.entered.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    raise BaseExceptionGroup(
                        f"provider-bearing cancellation near {canary}",
                        [
                            _BillingIdentityResolutionCancelled(f"billing cancelled near {canary}"),
                            RuntimeError(f"cleanup failed near {canary}"),
                        ],
                    ) from None
                yield None, None

            return events()

    def traceback_frames(
        captured: traceback.TracebackException,
    ) -> list[traceback.FrameSummary]:
        frames = list(captured.stack)
        for child in captured.exceptions or ():
            frames.extend(traceback_frames(child))
        return frames

    async def scenario() -> tuple[BaseException, int, bool]:
        store = InMemorySessionStore()
        provider = CredentialBearingProvider(ProviderOperationStatus.UNAVAILABLE)
        app, request = await _prepare_explicit_fallback_resolution(
            store,
            session_id="fallback-grouped-billing-cancellation",
            provider=provider,
            recovery_context={"max_steps": 2},
        )
        if state_check_fails:

            async def fail_interruption_state_check(_session_id: str) -> bool:
                raise RuntimeError(f"store check failed near {canary}")

            monkeypatch.setattr(
                app._session_control,
                "interrupt_requested",
                fail_interruption_state_check,
            )
        grouped_run = GroupedCancellationRun()
        monkeypatch.setattr(
            app._model_step_executor,
            "create_run",
            lambda **_kwargs: grouped_run,
        )

        async def collect_resolution() -> list[Event]:
            return [event async for event in app.resolve_provider_operation(request)]

        task = asyncio.create_task(collect_resolution())
        await grouped_run.entered.wait()
        task.cancel("cancel grouped fallback")
        cancelling = task.cancelling()
        with pytest.raises((BaseExceptionGroup, RuntimeError)) as raised:
            await task
        return raised.value, cancelling, task.cancelled()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        failure, cancelling, cancelled = asyncio.run(scenario())
    captured_output = capsys.readouterr()
    assert cancelling == 1
    assert not cancelled
    if state_check_fails:
        assert type(failure) is RuntimeError
        assert str(failure) == (
            "Session interruption state check failed after provider billing cancellation"
        )
    else:
        assert isinstance(failure, BaseExceptionGroup)
    assert failure.__cause__ is None
    assert failure.__context__ is None
    captured = traceback.TracebackException.from_exception(failure, capture_locals=True)
    cayu_frames = [
        frame for frame in traceback_frames(captured) if is_cayu_source_filename(frame.filename)
    ]
    retained = "\n".join(
        (
            str(failure),
            repr(failure),
            repr(vars(failure)),
            repr([(frame.name, frame.locals) for frame in cayu_frames]),
            repr(caught),
            caplog.text,
            captured_output.out,
            captured_output.err,
        )
    )
    assert canary not in retained


def test_operator_interrupt_before_fallback_dispatch_supersedes_pending_retry() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "fallback-operator-interrupt-before-dispatch"
        provider = _BlockingFallbackBillingProvider()
        app, request = await _prepare_explicit_fallback_resolution(
            store,
            session_id=session_id,
            provider=provider,
            recovery_context={"max_steps": 2},
        )

        async def drain_resolution() -> list[Event]:
            return [event async for event in app.resolve_provider_operation(request)]

        resolution_task = asyncio.create_task(drain_resolution())
        await provider.billing_entered.wait()
        interruption_events = [
            event
            async for event in app.interrupt_session(
                InterruptSessionRequest(
                    session_id=session_id,
                    reason="operator supersedes accepted fallback",
                )
            )
        ]
        resolution_events = await resolution_task

        assert not resolution_task.cancelled()
        assert EventType.SESSION_INTERRUPTED in {
            event.type for event in (*resolution_events, *interruption_events)
        }
        assert await load_pending_provider_operation_disposition(store, session_id) is None
        interrupted = await store.load(session_id)
        assert interrupted is not None
        assert interrupted.status is SessionStatus.INTERRUPTED
        events = await store.load_events(session_id)
        terminal = [
            event
            for event in events
            if event.type is EventType.SESSION_INTERRUPTED
            and event.payload.get("interruption_type") == "operator_requested"
        ]
        assert len(terminal) == 1
        assert provider.adapter.start_calls == 0

    asyncio.run(scenario())


def test_fallback_limit_outcome_recovers_marker_clear_acknowledgement_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "fallback-limit-marker-ack-loss"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        started_at = datetime.now(UTC) - timedelta(seconds=10)
        app, request = await _prepare_explicit_fallback_resolution(
            store,
            session_id=session_id,
            provider=provider,
            recovery_context={
                "schema_version": 1,
                "max_steps": 2,
                "limits": RunLimits(
                    max_elapsed_seconds=1,
                    scope="run",
                ).model_dump(mode="json"),
                "run_limit_accounting": {
                    "schema_version": 1,
                    "started_at": started_at.isoformat(),
                    "baseline": SessionUsageSummary(session_id=session_id).model_dump(mode="json"),
                    "run_budget_authorities": [],
                },
            },
        )
        original_clear = provider_disposition_module.clear_pending_provider_operation_disposition
        failed_once = False

        async def lose_first_clear_acknowledgement(session_store, pending) -> None:
            nonlocal failed_once
            if not failed_once:
                failed_once = True
                raise ConnectionError("pending disposition clear acknowledgement lost")
            await original_clear(session_store, pending)

        monkeypatch.setattr(
            provider_disposition_module,
            "clear_pending_provider_operation_disposition",
            lose_first_clear_acknowledgement,
        )
        observed: list[Event] = []
        with pytest.raises(ConnectionError, match="acknowledgement lost"):
            async for event in app.resolve_provider_operation(request):
                observed.append(event)

        assert EventType.SESSION_LIMIT_REACHED in {event.type for event in observed}
        assert EventType.INTERACTION_INTERRUPTED in {event.type for event in observed}
        assert EventType.SESSION_INTERRUPTED in {event.type for event in observed}
        interrupted = await store.load(session_id)
        assert interrupted is not None
        assert interrupted.status is SessionStatus.INTERRUPTED
        assert await load_pending_provider_operation_disposition(store, session_id) is not None
        assert provider.adapter.start_calls == 0

        monkeypatch.setattr(
            provider_disposition_module,
            "clear_pending_provider_operation_disposition",
            original_clear,
        )
        recovered = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )

        assert (
            IncompleteSessionRecoveryAction.REPAIRED_PROVIDER_OPERATION_RESOLUTION
            in recovered.actions
        )
        assert await load_pending_provider_operation_disposition(store, session_id) is None
        assert provider.adapter.start_calls == 0

    asyncio.run(scenario())


def test_closing_fallback_at_limit_event_recovers_typed_limit_outcome() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "fallback-limit-stream-close"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        started_at = datetime.now(UTC) - timedelta(seconds=10)
        app, request = await _prepare_explicit_fallback_resolution(
            store,
            session_id=session_id,
            provider=provider,
            recovery_context={
                "schema_version": 1,
                "max_steps": 2,
                "limits": RunLimits(
                    max_elapsed_seconds=1,
                    scope="run",
                ).model_dump(mode="json"),
                "run_limit_accounting": {
                    "schema_version": 1,
                    "started_at": started_at.isoformat(),
                    "baseline": SessionUsageSummary(session_id=session_id).model_dump(mode="json"),
                    "run_budget_authorities": [],
                },
            },
        )

        stream = app.resolve_provider_operation(request)
        while (await anext(stream)).type is not EventType.SESSION_LIMIT_REACHED:
            pass
        await stream.aclose()

        assert await load_pending_provider_operation_disposition(store, session_id) is None
        interrupted = await store.load(session_id)
        assert interrupted is not None
        assert interrupted.status is SessionStatus.INTERRUPTED
        events = await store.load_events(session_id)
        assert sum(event.type is EventType.SESSION_LIMIT_REACHED for event in events) == 1
        assert (
            sum(
                event.type is EventType.SESSION_INTERRUPTED
                and event.payload.get("interruption_type") == "limit_reached"
                for event in events
            )
            == 1
        )
        assert provider.adapter.start_calls == 0

    asyncio.run(scenario())


def test_new_resolution_rejects_already_failed_session_without_partial_acceptance() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "failed-session-new-provider-resolution"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        app, request = await _prepare_explicit_fallback_resolution(
            store,
            session_id=session_id,
            provider=provider,
        )
        await store.update_status(session_id, SessionStatus.FAILED)

        with pytest.raises(
            SessionStatusConflict,
            match="requires an interrupted session",
        ):
            _ = [event async for event in app.resolve_provider_operation(request)]

        assert await load_pending_provider_operation_disposition(store, session_id) is None
        assert await store.load_active_model_completion_stage(session_id) is not None
        events = await store.load_events(session_id)
        assert EventType.PROVIDER_OPERATION_RESOLVED not in {event.type for event in events}
        assert provider.adapter.start_calls == 0

    asyncio.run(scenario())


def test_public_resolution_copy_rejects_mutation_without_diagnostic_leakage(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class SecretCanary:
        def __repr__(self) -> str:
            return "provider-resolution-copy-secret"

        __str__ = __repr__

    async def scenario() -> BaseException:
        store = InMemorySessionStore()
        session_id = "provider-resolution-mutated-public-request"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        request = ProviderOperationResolutionRequest(
            session_id=session_id,
            stage_id="unreached-stage",
            expected_run_epoch=0,
            action=ProviderOperationResolutionAction.FAIL,
            resolved_by=ResolutionActor(subject="operator"),
        )
        assert request.resolved_by is not None
        object.__setattr__(request.resolved_by, "subject", SecretCanary())
        app = CayuApp(session_store=store, enable_logging=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises((TypeError, ValueError)) as raised:
                _ = [event async for event in app.resolve_provider_operation(request)]
        assert caught == []
        return raised.value

    error = asyncio.run(scenario())
    captured = capsys.readouterr()
    combined_diagnostics = "\n".join(
        (str(error), repr(error), caplog.text, captured.out, captured.err)
    )
    assert "provider-resolution-copy-secret" not in combined_diagnostics


def test_successful_provider_resolution_redacts_audit_fields_before_persistence_and_sinks(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def scenario() -> str:
        canary = "provider-resolution-audit-secret-canary-0123456789"
        store = _CorruptResolutionProfileEventStore()
        sink = InMemoryEventSink()
        session_id = "provider-resolution-secret-audit-fields"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        app = CayuApp(
            session_store=store,
            event_sinks=[sink],
            secret_redactor=SecretRedactor(canary),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        interrupted = await store.load(session_id)
        active = await store.load_active_model_completion_stage(session_id)
        assert interrupted is not None
        assert active is not None
        request = ProviderOperationResolutionRequest(
            session_id=session_id,
            stage_id=active.stage.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=ProviderOperationResolutionAction.FAIL,
            reason=f"operator reason contains {canary}",
            metadata={"note": {"credential": canary}},
            resolved_by=ResolutionActor(
                subject=f"operator-{canary}",
                tenant=f"tenant-{canary}",
                claims={"credential": canary},
            ),
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # Earlier tests in the same worker can leave resources that the
            # garbage collector finalizes here. They are not resolution output.
            warnings.simplefilter("ignore", ResourceWarning)
            emitted = [event async for event in app.resolve_provider_operation(request)]
        assert caught == []
        stored_resolution = await load_provider_operation_resolution(
            store,
            session_id,
            active.stage.stage_id,
        )
        assert stored_resolution is not None
        assert stored_resolution.record.execution_profile_fingerprint is not None
        assert (
            stored_resolution.record.execution_profile_fingerprint
            == stored_resolution.event.payload["execution_profile_fingerprint"]
        )
        legacy_record_payload = stored_resolution.record.model_dump(mode="json")
        legacy_record_payload.pop("execution_profile_fingerprint")
        legacy_record_payload["record_digest"] = _resolution_record_digest(legacy_record_payload)
        legacy_record = _parse_provider_operation_resolution_record(
            legacy_record_payload,
            session_id=session_id,
            stage_id=active.stage.stage_id,
        )
        assert legacy_record.execution_profile_fingerprint is None
        malformed_record_payload = {
            **legacy_record_payload,
            "execution_profile_fingerprint": None,
        }
        malformed_record_payload["record_digest"] = _resolution_record_digest(
            malformed_record_payload
        )
        with pytest.raises(
            ProviderOperationResolutionConflict,
            match="profile evidence is malformed",
        ):
            _parse_provider_operation_resolution_record(
                malformed_record_payload,
                session_id=session_id,
                stage_id=active.stage.stage_id,
            )
        store.corrupt_resolution_profile = True
        with pytest.raises(
            ProviderOperationResolutionConflict,
            match="event conflicts with its record",
        ):
            await load_provider_operation_resolution(
                store,
                session_id,
                active.stage.stage_id,
            )
        durable_events = await store.load_events(session_id)
        combined = repr(
            (
                [event.model_dump(mode="json") for event in emitted],
                stored_resolution.record.model_dump(mode="json"),
                [event.model_dump(mode="json") for event in durable_events],
                [event.model_dump(mode="json") for event in sink.events],
            )
        )
        assert "[REDACTED_SECRET]" in combined
        assert canary not in combined
        return canary

    canary = asyncio.run(scenario())
    captured = capsys.readouterr()
    assert canary not in "\n".join((caplog.text, captured.out, captured.err))


@pytest.mark.parametrize(
    "secret",
    [
        "provider",
        "model_step_id",
        "model_attempt_id",
        "stage_id",
        "resolution_id",
        "metadata",
        "resolved_by",
        "source",
        "subject",
        "tenant",
        "unavailable",
        "fail",
    ],
)
def test_provider_resolved_event_contract_survives_short_schema_secret_collisions(
    secret: str,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "evt-schema-contract-757"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        recovery_app = CayuApp(session_store=store, enable_logging=False)
        recovery_app.register_provider(provider, default=True)
        recovery_app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        await recovery_app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        interrupted = await store.load(session_id)
        active = await store.load_active_model_completion_stage(session_id)
        assert interrupted is not None
        assert active is not None

        sink = InMemoryEventSink()
        app = CayuApp(
            session_store=store,
            event_sinks=[sink],
            secret_redactor=SecretRedactor(secret),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        resolution_stream = app.resolve_provider_operation(
            ProviderOperationResolutionRequest(
                session_id=session_id,
                stage_id=active.stage.stage_id,
                expected_run_epoch=interrupted.run_epoch,
                action=ProviderOperationResolutionAction.FAIL,
                metadata={"ticket": "INC-757"},
                resolved_by=ResolutionActor(
                    subject="operator",
                    tenant="tenant-a",
                ),
            )
        )
        yielded = await anext(resolution_stream)
        await resolution_stream.aclose()
        assert yielded.type is EventType.PROVIDER_OPERATION_RESOLVED

        durable_resolved = next(
            event
            for event in await store.load_events(session_id)
            if event.type is EventType.PROVIDER_OPERATION_RESOLVED
        )
        public_resolved = next(
            event for event in sink.events if event.type is EventType.PROVIDER_OPERATION_RESOLVED
        )
        assert durable_resolved.payload["stage_id"] == active.stage.stage_id
        assert durable_resolved.payload["resolution_id"].startswith("provider-resolution:v1:")
        assert "stage_id" not in public_resolved.payload
        assert "resolution_id" not in public_resolved.payload
        assert public_resolved.payload["operation_id"] == provider.adapter.state.operation_id
        assert public_resolved.payload["stream_protocol"] == (
            provider.adapter.state.stream_protocol
        )
        assert public_resolved.payload["model_step_id"] == PRIVATE_EVENT_AUTHORITY
        assert public_resolved.payload["model_attempt_id"] == PRIVATE_EVENT_AUTHORITY
        assert public_resolved.payload["recovery_reason"] == "unavailable"
        assert public_resolved.payload["resolution_action"] == "fail"
        assert public_resolved.payload["duplicate_request_risk"] is True
        assert public_resolved.payload["metadata"] == {"ticket": "INC-757"}
        assert set(public_resolved.payload["resolved_by"]) == {
            "source",
            "subject",
            "tenant",
        }

    asyncio.run(scenario())


@pytest.mark.parametrize("secret", ["idempotent_start_recovery", "unavailable"])
def test_real_provider_recovery_required_event_survives_schema_secret_collision(
    secret: str,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        sink = InMemoryEventSink()
        session_id = "evt-recovery-contract-757"
        provider = _IdempotentAmbiguousStartProvider()

        def runtime(*, with_secret: bool) -> CayuApp:
            app = CayuApp(
                session_store=store,
                event_sinks=[sink] if with_secret else (),
                secret_redactor=SecretRedactor(secret) if with_secret else None,
                enable_logging=False,
            )
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="fake-model"))
            return app

        with pytest.raises(_SimulatedProcessLoss):
            async for _event in runtime(with_secret=False).run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "recover exact provider start")],
                )
            ):
                pass

        async def unavailable_start(
            _request: ProviderOperationStartRecoveryRequest,
        ) -> ProviderOperationConnection:
            raise RuntimeError("provider recovery is temporarily unavailable")

        provider.adapter.recover_start = unavailable_start  # type: ignore[method-assign]
        app = runtime(with_secret=True)

        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )

        durable_required = next(
            event
            for event in await store.load_events(session_id)
            if event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED
        )
        public_required = next(
            event
            for event in sink.events
            if event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED
        )
        assert durable_required.payload["recovery_reason"] == "unavailable"
        assert durable_required.payload["status"] == "unavailable"
        assert durable_required.payload["idempotent_start_recovery"] is True
        assert public_required.payload["recovery_reason"] == "unavailable"
        assert public_required.payload["status"] == "unavailable"
        assert public_required.payload["idempotent_start_recovery"] is True
        assert public_required.payload["model_step_id"] == PRIVATE_EVENT_AUTHORITY
        assert public_required.payload["model_attempt_id"] == PRIVATE_EVENT_AUTHORITY

    asyncio.run(scenario())


@pytest.mark.parametrize("key_location", ["metadata", "actor_claims"])
def test_provider_resolution_rejects_secret_bearing_audit_keys_before_persistence(
    key_location: str,
) -> None:
    async def scenario() -> None:
        canary = "provider-resolution-audit-key-secret-0123456789"
        store = InMemorySessionStore()
        session_id = f"provider-resolution-secret-key-{key_location}"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        app = CayuApp(
            session_store=store,
            secret_redactor=SecretRedactor(canary),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        interrupted = await store.load(session_id)
        active = await store.load_active_model_completion_stage(session_id)
        assert interrupted is not None
        assert active is not None
        metadata = {f"secret-{canary}": "value"} if key_location == "metadata" else {}
        actor_claims = {f"secret-{canary}": "value"} if key_location == "actor_claims" else {}
        request = ProviderOperationResolutionRequest(
            session_id=session_id,
            stage_id=active.stage.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=ProviderOperationResolutionAction.FAIL,
            metadata=metadata,
            resolved_by=ResolutionActor(subject="operator", claims=actor_claims),
        )

        with pytest.raises(ValueError, match="contains a workload secret"):
            _ = [event async for event in app.resolve_provider_operation(request)]

        assert (
            await load_provider_operation_resolution(
                store,
                session_id,
                active.stage.stage_id,
            )
            is None
        )
        assert EventType.PROVIDER_OPERATION_RESOLVED not in {
            event.type for event in await store.load_events(session_id)
        }

    asyncio.run(scenario())


def test_provider_resolution_rejects_legacy_store_before_any_publication() -> None:
    class LegacyOperationStore(InMemorySessionStore):
        invocation_lifecycle_command_version = 1

        def __init__(self) -> None:
            super().__init__()
            self.publication_calls = 0

        async def publish_session_operation(
            self,
            session_id: str,
            *,
            idempotency_key: str,
            operation_transform,
            events: list[Event],
            expected_statuses: set[SessionStatus] | None = None,
            expected_run_epoch: int | None = None,
            expected_transcript_cursor: int | None = None,
        ):
            self.publication_calls += 1

            def legacy_transform(session, checkpoint, current_record):
                publication = operation_transform(session, checkpoint, current_record)
                return SessionOperationPublication(
                    checkpoint=publication.checkpoint,
                    operation_records=publication.operation_records,
                )

            return await super().publish_session_operation(
                session_id,
                idempotency_key=idempotency_key,
                operation_transform=legacy_transform,
                events=events,
                expected_statuses=expected_statuses,
                expected_run_epoch=expected_run_epoch,
                expected_transcript_cursor=expected_transcript_cursor,
            )

    async def scenario() -> None:
        store = LegacyOperationStore()
        session_id = "provider-resolution-legacy-store"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        interrupted = await store.load(session_id)
        active_before = await store.load_active_model_completion_stage(session_id)
        checkpoint_before = await store.load_checkpoint(session_id)
        events_before = await store.load_events(session_id)
        assert interrupted is not None
        assert active_before is not None
        assert not store._supports_atomic_model_completion_stage_release_protocol()

        with pytest.raises(
            ProviderOperationResolutionConflict,
            match="does not support atomic provider-operation stage release",
        ):
            _ = [
                event
                async for event in app.resolve_provider_operation(
                    ProviderOperationResolutionRequest(
                        session_id=session_id,
                        stage_id=active_before.stage.stage_id,
                        expected_run_epoch=interrupted.run_epoch,
                        action=ProviderOperationResolutionAction.FAIL,
                    )
                )
            ]

        assert store.publication_calls == 0
        assert await store.load_checkpoint(session_id) == checkpoint_before
        assert await store.load_active_model_completion_stage(session_id) == active_before
        assert await store.load_events(session_id) == events_before
        assert (
            await load_provider_operation_resolution(
                store,
                session_id,
                active_before.stage.stage_id,
            )
            is None
        )

    asyncio.run(scenario())


def test_explicit_fail_resolution_terminalizes_without_provider_redispatch() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "offline-fail-resolution"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        await _stage_offline_operation(
            store,
            session_id=session_id,
            provider=provider,
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        interrupted = await store.load(session_id)
        active = await store.load_active_model_completion_stage(session_id)
        assert interrupted is not None
        assert active is not None
        session_before = interrupted.model_copy(deep=True)
        checkpoint_before = await store.load_checkpoint(session_id)
        active_before = active.model_copy(deep=True)
        events_before = await store.load_events(session_id)
        request = ProviderOperationResolutionRequest(
            session_id=session_id,
            stage_id=active.stage.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=ProviderOperationResolutionAction.FAIL,
            reason="provider operation unavailable; fail this model attempt",
        )
        resolution_key = provider_operation_resolution_storage_key(active.stage.stage_id)
        rule = SessionOperationFaultRule(
            rule_id="provider-fail-retry",
            selector=SessionOperationSelector(
                session_id=session_id,
                idempotency_key=resolution_key,
                event_types=frozenset({EventType.PROVIDER_OPERATION_RESOLVED}),
            ),
            actions=(FailBeforeCommit(count=2), Delegate()),
        )

        async with SessionOperationFaultHarness(store, rules=(rule,)) as harness:
            for _ in range(2):
                with pytest.raises(InjectedSessionOperationPublicationError):
                    _ = [event async for event in app.resolve_provider_operation(request)]

                assert await store.load(session_id) == session_before
                assert await store.load_checkpoint(session_id) == checkpoint_before
                assert await store.load_active_model_completion_stage(session_id) == active_before
                assert await store.load_events(session_id) == events_before
                assert (
                    await load_provider_operation_resolution(
                        store,
                        session_id,
                        active.stage.stage_id,
                    )
                    is None
                )
                assert await load_pending_provider_operation_disposition(store, session_id) is None

            events = [event async for event in app.resolve_provider_operation(request)]

            assert [event.type for event in events] == [
                EventType.PROVIDER_OPERATION_RESOLVED,
                EventType.MODEL_ERROR,
                EventType.INTERACTION_FAILED,
                EventType.SESSION_FAILED,
            ]
            assert events[1].payload["error_type"] == "provider_operation_unavailable"
            assert events[1].payload["recovery_reason"] == "unavailable"
            assert events[0].payload["duplicate_request_risk"] is True
            assert events[3].payload["failure_type"] == "provider_operation_unavailable"
            expected_profile_fingerprint = active.stage.intent["recovery_context"][
                "execution_profile_fingerprint"
            ]
            assert (
                events[0].payload["execution_profile_fingerprint"] == expected_profile_fingerprint
            )
            assert (
                events[1].payload["execution_profile_fingerprint"] == expected_profile_fingerprint
            )
            assert (
                events[3].payload["execution_profile_fingerprint"] == expected_profile_fingerprint
            )
            failed = await store.load(session_id)
            assert failed is not None
            assert failed.status is SessionStatus.FAILED
            assert provider.adapter.start_calls == 0
            assert await store.load_active_model_completion_stage(session_id) is None

            replay = [event async for event in app.resolve_provider_operation(request)]
            assert [event.type for event in replay] == [EventType.PROVIDER_OPERATION_RESOLVED]

        assert [entry.action for entry in harness.trace] == [
            PublicationFaultActionKind.FAIL_BEFORE_COMMIT,
            PublicationFaultActionKind.FAIL_BEFORE_COMMIT,
            PublicationFaultActionKind.DELEGATE,
        ]
        assert [entry.committed for entry in harness.trace[:3]] == [
            CommitEvidence.NO,
            CommitEvidence.NO,
            CommitEvidence.YES,
        ]
        stored_events = await store.load_events(session_id)
        assert (
            sum(event.type is EventType.PROVIDER_OPERATION_RESOLVED for event in stored_events) == 1
        )
        assert sum(event.type is EventType.MODEL_ERROR for event in stored_events) == 1
        assert sum(event.type is EventType.INTERACTION_FAILED for event in stored_events) == 1
        assert sum(event.type is EventType.SESSION_FAILED for event in stored_events) == 1
        assert provider.adapter.start_calls == 0

    asyncio.run(scenario())


def test_provider_resolution_stale_owner_cannot_overwrite_successor_publication() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "provider-resolution-stale-publication-owner"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        app, fallback_request = await _prepare_explicit_fallback_resolution(
            store,
            session_id=session_id,
            provider=provider,
        )
        request = fallback_request.model_copy(
            update={
                "action": ProviderOperationResolutionAction.FAIL,
                "reason": "fence the stale provider-resolution owner",
            }
        )
        active = await store.load_active_model_completion_stage(session_id)
        interrupted = await store.load(session_id)
        assert active is not None
        assert interrupted is not None
        resolution_key = provider_operation_resolution_storage_key(active.stage.stage_id)
        barrier = PublicationBarrier()
        rule = SessionOperationFaultRule(
            rule_id="provider-stale-owner",
            selector=SessionOperationSelector(
                session_id=session_id,
                idempotency_key=resolution_key,
                event_types=frozenset({EventType.PROVIDER_OPERATION_RESOLVED}),
            ),
            actions=(PauseBeforeTransform(barrier), Delegate()),
        )

        async def collect_stale_resolution() -> list[Event]:
            return [event async for event in app.resolve_provider_operation(request)]

        successor_owned = False
        async with SessionOperationFaultHarness(store, rules=(rule,)) as harness:
            stale = asyncio.create_task(collect_stale_resolution())
            await barrier.wait_until_entered()
            try:
                successor = await store.fence_stalled_run(
                    session_id,
                    statuses={SessionStatus.INTERRUPTED},
                    inactive_for_seconds=0,
                )
                assert successor is not None
                assert successor.run_epoch == interrupted.run_epoch + 1
                successor_owned = True
                successor_request = request.model_copy(
                    update={"expected_run_epoch": successor.run_epoch}
                )
                accepted = await resolve_provider_operation_stage(
                    store,
                    successor_request,
                    redactor=SecretRedactor(),
                )
                assert accepted.replayed is False
            finally:
                barrier.release()

            with pytest.raises(SessionRunFenced):
                await stale

            durable = await load_provider_operation_resolution(
                store,
                session_id,
                active.stage.stage_id,
            )
            assert durable is not None
            assert durable.record.request_digest == accepted.record.request_digest
            pending = await load_pending_provider_operation_disposition(store, session_id)
            assert pending is not None
            assert pending[1].record.request_digest == accepted.record.request_digest
            assert await store.load_active_model_completion_stage(session_id) is None
            stored_events = await store.load_events(session_id)
            assert (
                sum(event.type is EventType.PROVIDER_OPERATION_RESOLVED for event in stored_events)
                == 1
            )
            assert provider.adapter.start_calls == 0

        assert [entry.action for entry in harness.trace] == [
            PublicationFaultActionKind.PAUSE_BEFORE_TRANSFORM,
            PublicationFaultActionKind.DELEGATE,
        ]
        assert harness.trace[0].committed is CommitEvidence.NO
        assert harness.trace[1].committed is CommitEvidence.YES
        if successor_owned:
            await store.release_run_fence(session_id)

    asyncio.run(scenario())


def test_existing_provider_resolution_replays_after_store_capability_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "provider-resolution-capability-upgrade-replay"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        await _stage_offline_operation(
            store,
            session_id=session_id,
            provider=provider,
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        interrupted = await store.load(session_id)
        active = await store.load_active_model_completion_stage(session_id)
        assert interrupted is not None
        assert active is not None
        request = ProviderOperationResolutionRequest(
            session_id=session_id,
            stage_id=active.stage.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=ProviderOperationResolutionAction.FAIL,
        )

        accepted = [event async for event in app.resolve_provider_operation(request)]
        monkeypatch.setattr(
            type(store),
            "supports_atomic_model_completion_stage_release",
            False,
        )

        replayed = [event async for event in app.resolve_provider_operation(request)]

        assert replayed == [accepted[0]]
        assert provider.adapter.start_calls == 0
        stored_events = await store.load_events(session_id)
        assert (
            sum(event.type is EventType.PROVIDER_OPERATION_RESOLVED for event in stored_events) == 1
        )

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "capability_after_upgrade",
    [False, True],
    ids=["unsupported", "supported"],
)
def test_legacy_resolution_replay_rejects_an_unreleased_source_stage(
    monkeypatch: pytest.MonkeyPatch,
    capability_after_upgrade: bool,
) -> None:
    class UnsafeLegacyOperationStore(InMemorySessionStore):
        invocation_lifecycle_command_version = 1
        supports_atomic_model_completion_stage_release = True

        def __init__(self) -> None:
            super().__init__()
            self.publication_calls = 0

        async def publish_session_operation(
            self,
            session_id: str,
            *,
            idempotency_key: str,
            operation_transform,
            events: list[Event],
            expected_statuses: set[SessionStatus] | None = None,
            expected_run_epoch: int | None = None,
            expected_transcript_cursor: int | None = None,
        ):
            self.publication_calls += 1

            def legacy_transform(session, checkpoint, current_record):
                publication = operation_transform(session, checkpoint, current_record)
                return SessionOperationPublication(
                    checkpoint=publication.checkpoint,
                    operation_records=publication.operation_records,
                )

            return await super().publish_session_operation(
                session_id,
                idempotency_key=idempotency_key,
                operation_transform=legacy_transform,
                events=events,
                expected_statuses=expected_statuses,
                expected_run_epoch=expected_run_epoch,
                expected_transcript_cursor=expected_transcript_cursor,
            )

    async def scenario() -> None:
        store = UnsafeLegacyOperationStore()
        session_id = "provider-resolution-legacy-unreleased-replay"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        interrupted = await store.load(session_id)
        active = await store.load_active_model_completion_stage(session_id)
        assert interrupted is not None
        assert active is not None
        request = ProviderOperationResolutionRequest(
            session_id=session_id,
            stage_id=active.stage.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=ProviderOperationResolutionAction.FAIL,
        )

        first = app.resolve_provider_operation(request)
        accepted = await anext(first)
        await first.aclose()
        assert accepted.type is EventType.PROVIDER_OPERATION_RESOLVED
        assert store.publication_calls == 1
        assert await store.load_active_model_completion_stage(session_id) == active
        assert await load_pending_provider_operation_disposition(store, session_id) is not None

        monkeypatch.setattr(
            type(store),
            "supports_atomic_model_completion_stage_release",
            capability_after_upgrade,
        )
        assert (
            store._supports_atomic_model_completion_stage_release_protocol()
            is capability_after_upgrade
        )
        session_before = await store.load(session_id)
        checkpoint_before = await store.load_checkpoint(session_id)
        events_before = await store.load_events(session_id)

        with pytest.raises(
            ProviderOperationResolutionConflict,
            match="does not prove atomic source-stage release",
        ):
            _ = [event async for event in app.resolve_provider_operation(request)]

        assert store.publication_calls == 1
        assert await store.load(session_id) == session_before
        assert await store.load_checkpoint(session_id) == checkpoint_before
        assert await store.load_active_model_completion_stage(session_id) == active
        assert await store.load_events(session_id) == events_before
        assert provider.adapter.start_calls == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_terminal_session_does_not_skip_active_provider_operation(
    store_kind: str,
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        store: SessionStore = (
            InMemorySessionStore()
            if store_kind == "memory"
            else SQLiteSessionStore(tmp_path / "terminal-provider-recovery.sqlite3")
        )
        try:
            await assert_terminal_session_fails_closed_with_active_provider_operation(store)
        finally:
            if isinstance(store, SQLiteSessionStore):
                await store.close()

    asyncio.run(scenario())


def test_terminal_session_with_unregistered_active_provider_fails_closed() -> None:
    asyncio.run(
        assert_terminal_session_fails_closed_without_active_provider(InMemorySessionStore())
    )


def test_exact_start_idempotency_recovers_ambiguous_acceptance_without_new_request() -> None:
    async def scenario() -> None:
        session_id = "idempotent-ambiguous-start"
        store = InMemorySessionStore()
        provider = _IdempotentAmbiguousStartProvider()

        def runtime() -> CayuApp:
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="fake-model"))
            return app

        with pytest.raises(_SimulatedProcessLoss):
            async for _event in runtime().run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[
                        Message.text("user", f"{index}:" + "x" * 65_000) for index in range(9)
                    ],
                )
            ):
                pass

        active = await store.load_active_model_completion_stage(session_id)
        assert active is not None
        assert active.stage.intent["provider_operation_start"] == {
            "schema_version": 1,
            "idempotency_support": "exact",
            "idempotency_key": active.stage.intent["provider_operation_start"]["idempotency_key"],
        }
        before = await inspect_provider_operation(store, session_id)
        assert before.status is ProviderOperationInspectionStatus.AMBIGUOUS_SUBMISSION
        assert provider.adapter.start_calls == 1

        result = await runtime().recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )

        assert result.session_id == session_id
        assert provider.adapter.start_calls == 1
        assert provider.adapter.recovery_keys == provider.adapter.start_keys
        assert await store.load_active_model_completion_stage(session_id) is None
        transcript = await store.load_transcript(session_id)
        assert transcript[-1].content[0].text == "finished while offline"
        events = await store.load_events(session_id)
        started = [event for event in events if event.type is EventType.PROVIDER_OPERATION_STARTED]
        assert len(started) == 1
        assert started[0].payload["idempotent_start_recovery"] is True
        assert EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED not in {
            event.type for event in events
        }

    asyncio.run(scenario())


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
@pytest.mark.parametrize(
    "action",
    [
        ProviderOperationResolutionAction.FALLBACK_RETRY,
        ProviderOperationResolutionAction.FAIL,
    ],
)
def test_unsupported_start_process_loss_requires_explicit_resolution_after_restart(
    store_kind: str,
    action: ProviderOperationResolutionAction,
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        session_id = f"unsupported-ambiguous-start-{store_kind}-{action.value}"
        path = tmp_path / f"{session_id}.sqlite3"
        provider = _UnsupportedAmbiguousStartProvider()

        def runtime(store: SessionStore) -> CayuApp:
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="fake-model"))
            return app

        first_store: SessionStore = (
            InMemorySessionStore() if store_kind == "memory" else SQLiteSessionStore(path)
        )
        with pytest.raises(_SimulatedProcessLoss):
            async for _event in runtime(first_store).run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "do not silently retry")],
                )
            ):
                pass
        staged = await first_store.load_active_model_completion_stage(session_id)
        assert staged is not None
        assert staged.stage.intent["provider_operation_start"] == {
            "schema_version": 1,
            "idempotency_support": "unsupported",
            "idempotency_key": staged.stage.intent["provider_operation_start"]["idempotency_key"],
        }
        assert provider.adapter.start_calls == 1
        if isinstance(first_store, SQLiteSessionStore):
            await first_store.close()
            store: SessionStore = SQLiteSessionStore(path)
        else:
            store = first_store

        try:
            await runtime(store).recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )

            interrupted = await store.load(session_id)
            active = await store.load_active_model_completion_stage(session_id)
            assert interrupted is not None
            assert interrupted.status is SessionStatus.INTERRUPTED
            assert active is not None
            assert provider.adapter.start_calls == 1
            inspection = await inspect_provider_operation(store, session_id)
            assert inspection.status is ProviderOperationInspectionStatus.AMBIGUOUS_SUBMISSION
            assert inspection.duplicate_request_risk is True
            assert inspection.allowed_resolutions == ("fallback_retry", "fail")
            durable_before_resolution = await store.load_events(session_id)
            assert (
                sum(
                    event.type is EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED
                    for event in durable_before_resolution
                )
                == 1
            )
            assert EventType.INTERACTION_FAILED not in {
                event.type for event in durable_before_resolution
            }

            if action is ProviderOperationResolutionAction.FALLBACK_RETRY:
                provider.adapter.start_events = (
                    ModelStreamEvent.text_delta("explicit fallback only"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                )
            resolved = [
                event
                async for event in runtime(store).resolve_provider_operation(
                    ProviderOperationResolutionRequest(
                        session_id=session_id,
                        stage_id=active.stage.stage_id,
                        expected_run_epoch=interrupted.run_epoch,
                        action=action,
                        reason="operator accepts the explicit disposition",
                    )
                )
            ]

            assert resolved[0].type is EventType.PROVIDER_OPERATION_RESOLVED
            final = await store.load(session_id)
            assert final is not None
            if action is ProviderOperationResolutionAction.FALLBACK_RETRY:
                assert provider.adapter.start_calls == 2
                assert final.status is SessionStatus.COMPLETED
                transcript = await store.load_transcript(session_id)
                assert transcript[-1].content[0].text == "explicit fallback only"
            else:
                assert provider.adapter.start_calls == 1
                assert final.status is SessionStatus.FAILED
        finally:
            if isinstance(store, SQLiteSessionStore):
                await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("task_store_kind", ["memory", "sqlite"])
@pytest.mark.parametrize("continuation_owner", ["original", "elected"])
@pytest.mark.parametrize(
    "action",
    [
        ProviderOperationResolutionAction.FAIL,
        ProviderOperationResolutionAction.FALLBACK_RETRY,
    ],
)
def test_accepted_attached_task_provider_disposition_awaits_typed_continuation(
    task_store_kind: str,
    continuation_owner: str,
    action: ProviderOperationResolutionAction,
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        task_store = (
            InMemoryTaskStore()
            if task_store_kind == "memory"
            else SQLiteTaskStore(tmp_path / f"accepted-{action.value}-tasks.sqlite")
        )
        provider = _UnsupportedAmbiguousStartProvider()
        app = CayuApp(task_store=task_store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="worker-agent", model="fake-model"))

        await task_store.create_task(TaskCreate(task_id="provider-task", type="job"))
        claimed = await task_store.claim_task("prior-worker", lease_seconds=300)
        assert claimed is not None
        with pytest.raises(_SimulatedProcessLoss):
            async for _event in app.run(
                RunRequest(
                    agent_name="worker-agent",
                    session_id="provider-task-session",
                    task_id=claimed.id,
                    task_worker_id="prior-worker",
                    task_lease_expires_at=claimed.lease_expires_at,
                    messages=[Message.text("user", "start ambiguous provider work")],
                )
            ):
                pass

        recovered = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id="provider-task-session",
                inactive_for_seconds=0,
            )
        )
        assert recovered.status is SessionStatus.INTERRUPTED
        interrupted = await app.session_store.load("provider-task-session")
        attached = await task_store.load_task("provider-task")
        assert interrupted is not None
        assert attached is not None
        continuation_worker = "prior-worker"
        continuation_handoff_id = attached.interrupted_handoff_id
        if continuation_owner == "elected":
            await task_store.release_interrupted_task_worker(
                interrupted_task_handoff_request(
                    attached,
                    session_run_epoch=interrupted.run_epoch,
                )
            )
            continuation_worker = "elected-worker"
            continuation = await task_store.claim_interrupted_task_continuation(
                continuation_worker,
                TaskQuery(type="job"),
                handoff_id=str(uuid4()),
            )
            assert continuation.task is not None
            continuation_handoff_id = continuation.task.interrupted_handoff_id

        inspection = await inspect_provider_operation(
            app.session_store,
            "provider-task-session",
        )
        assert inspection.stage_id is not None
        if action is ProviderOperationResolutionAction.FALLBACK_RETRY:
            provider.adapter.start_events = (
                ModelStreamEvent.text_delta("fallback completed"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            )
        request = ProviderOperationResolutionRequest(
            session_id="provider-task-session",
            task_worker_id=continuation_worker,
            task_handoff_id=continuation_handoff_id,
            stage_id=inspection.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=action,
            reason="operator selected the durable disposition",
        )
        stream = app.resolve_provider_operation(request)
        assert (await anext(stream)).type is EventType.PROVIDER_OPERATION_RESOLVED
        await stream.aclose()

        generic_recovery = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id="provider-task-session",
                inactive_for_seconds=0,
            )
        )
        retained_session = await app.session_store.load("provider-task-session")
        retained_task = await task_store.load_task("provider-task")
        assert generic_recovery.status is SessionStatus.INTERRUPTED
        assert retained_session is not None
        assert retained_session.status is SessionStatus.INTERRUPTED
        assert retained_task is not None
        assert retained_task.status is TaskStatus.RUNNING
        assert retained_task.worker_id == continuation_worker
        assert (
            await load_pending_provider_operation_disposition(
                app.session_store,
                "provider-task-session",
            )
            is not None
        )

        resolved = [event async for event in app.resolve_provider_operation(request)]
        final_session = await app.session_store.load("provider-task-session")
        final_task = await task_store.load_task("provider-task")
        assert resolved[0].type is EventType.PROVIDER_OPERATION_RESOLVED
        assert final_session is not None
        assert final_task is not None
        if action is ProviderOperationResolutionAction.FAIL:
            assert resolved[-1].type is EventType.SESSION_FAILED
            assert final_session.status is SessionStatus.FAILED
            assert final_task.status is TaskStatus.FAILED
        else:
            assert resolved[-1].type is EventType.SESSION_COMPLETED
            assert final_session.status is SessionStatus.COMPLETED
            assert final_task.status is TaskStatus.COMPLETED

        if isinstance(task_store, SQLiteTaskStore):
            await task_store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("task_store_kind", ["memory", "sqlite"])
def test_attached_task_provider_failure_terminalizes_once_and_replays(
    task_store_kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        task_store = (
            InMemoryTaskStore()
            if task_store_kind == "memory"
            else SQLiteTaskStore(tmp_path / "provider-tasks.sqlite")
        )
        provider = _UnsupportedAmbiguousStartProvider()
        app = CayuApp(task_store=task_store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="worker-agent", model="fake-model"))

        await task_store.create_task(TaskCreate(task_id="provider-task", type="job"))
        claimed = await task_store.claim_task("prior-worker", lease_seconds=300)
        assert claimed is not None
        with pytest.raises(_SimulatedProcessLoss):
            async for _event in app.run(
                RunRequest(
                    agent_name="worker-agent",
                    session_id="provider-task-session",
                    task_id=claimed.id,
                    task_worker_id="prior-worker",
                    task_lease_expires_at=claimed.lease_expires_at,
                    messages=[Message.text("user", "start ambiguous provider work")],
                )
            ):
                pass

        recovered = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id="provider-task-session",
                inactive_for_seconds=0,
            )
        )
        assert recovered.status is SessionStatus.INTERRUPTED
        interrupted = await app.session_store.load("provider-task-session")
        attached = await task_store.load_task("provider-task")
        assert interrupted is not None
        assert attached is not None
        await task_store.release_interrupted_task_worker(
            interrupted_task_handoff_request(
                attached,
                session_run_epoch=interrupted.run_epoch,
            )
        )
        continuation = await task_store.claim_interrupted_task_continuation(
            "elected-worker",
            TaskQuery(type="job"),
            handoff_id=str(uuid4()),
        )
        assert continuation.task is not None

        inspection = await inspect_provider_operation(
            app.session_store,
            "provider-task-session",
        )
        assert inspection.stage_id is not None
        request = ProviderOperationResolutionRequest(
            session_id="provider-task-session",
            task_worker_id="elected-worker",
            task_handoff_id=continuation.task.interrupted_handoff_id,
            stage_id=inspection.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=ProviderOperationResolutionAction.FAIL,
            reason="operator selected the terminal disposition",
        )
        publish_transition = app._session_finalization.publish_sibling_interaction_transition
        injected_failure = False

        async def lose_process_after_task_terminalization(*args, **kwargs):
            nonlocal injected_failure
            if kwargs.get("to_status") is SessionStatus.FAILED and not injected_failure:
                injected_failure = True
                raise _SimulatedProcessLoss(
                    "process lost after task failure and before session failure"
                )
            return await publish_transition(*args, **kwargs)

        monkeypatch.setattr(
            app._session_finalization,
            "publish_sibling_interaction_transition",
            lose_process_after_task_terminalization,
        )
        first_attempt: list[Event] = []
        with pytest.raises(_SimulatedProcessLoss):
            async for event in app.resolve_provider_operation(request):
                first_attempt.append(event)

        interrupted_after_loss = await app.session_store.load("provider-task-session")
        failed_before_replay = await task_store.load_task("provider-task")
        assert interrupted_after_loss is not None
        assert interrupted_after_loss.status is SessionStatus.INTERRUPTED
        assert failed_before_replay is not None
        assert failed_before_replay.status is TaskStatus.FAILED
        assert sum(event.type is EventType.TASK_FAILED for event in first_attempt) == 1

        monkeypatch.setattr(
            app._session_finalization,
            "publish_sibling_interaction_transition",
            publish_transition,
        )
        events = [event async for event in app.resolve_provider_operation(request)]

        failed_session = await app.session_store.load("provider-task-session")
        failed_task = await task_store.load_task("provider-task")
        assert failed_session is not None
        assert failed_session.status is SessionStatus.FAILED
        assert failed_task is not None
        assert failed_task.status is TaskStatus.FAILED
        assert failed_task.worker_id is None
        assert failed_task.error == {
            "message": "Provider operation was explicitly failed after recovery.",
            "type": "provider_operation_unavailable",
            "session_id": "provider-task-session",
        }
        assert sum(event.type is EventType.TASK_FAILED for event in events) == 1
        assert events[-1].type is EventType.SESSION_FAILED

        replay = [event async for event in app.resolve_provider_operation(request)]
        assert [event.type for event in replay] == [EventType.PROVIDER_OPERATION_RESOLVED]
        with pytest.raises(TaskClaimLost):
            async for _event in app.resolve_provider_operation(
                request.model_copy(update={"task_worker_id": "stale-worker"})
            ):
                pass
        with pytest.raises(TaskClaimLost):
            async for _event in app.resolve_provider_operation(
                request.model_copy(update={"task_worker_id": None, "task_handoff_id": None})
            ):
                pass
        assert await task_store.load_task("provider-task") == failed_task
        stored = await app.session_store.load_events("provider-task-session")
        assert sum(event.type is EventType.TASK_FAILED for event in stored) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("task_store_kind", ["memory", "sqlite"])
@pytest.mark.parametrize("replay_entrance", ["typed", "generic"])
def test_workerless_provider_failure_replays_after_task_terminalization_loss(
    task_store_kind: str,
    replay_entrance: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        task_store = (
            InMemoryTaskStore()
            if task_store_kind == "memory"
            else SQLiteTaskStore(tmp_path / f"workerless-{replay_entrance}-provider-tasks.sqlite")
        )
        provider = _UnsupportedAmbiguousStartProvider()
        app = CayuApp(task_store=task_store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="worker-agent", model="fake-model"))

        await task_store.create_task(TaskCreate(task_id="workerless-provider-task", type="job"))
        with pytest.raises(_SimulatedProcessLoss):
            async for _event in app.run(
                RunRequest(
                    agent_name="worker-agent",
                    session_id="workerless-provider-session",
                    task_id="workerless-provider-task",
                    messages=[Message.text("user", "start ambiguous provider work")],
                )
            ):
                pass

        recovered = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id="workerless-provider-session",
                inactive_for_seconds=0,
            )
        )
        assert recovered.status is SessionStatus.INTERRUPTED
        interrupted = await app.session_store.load("workerless-provider-session")
        attached = await task_store.load_task("workerless-provider-task")
        assert interrupted is not None
        assert attached is not None
        assert attached.status is TaskStatus.RUNNING
        assert attached.worker_id is None

        inspection = await inspect_provider_operation(
            app.session_store,
            "workerless-provider-session",
        )
        assert inspection.stage_id is not None
        request = ProviderOperationResolutionRequest(
            session_id="workerless-provider-session",
            stage_id=inspection.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=ProviderOperationResolutionAction.FAIL,
            reason="operator selected the terminal disposition",
        )
        publish_transition = app._session_finalization.publish_sibling_interaction_transition
        injected_failure = False

        async def lose_process_after_task_terminalization(*args, **kwargs):
            nonlocal injected_failure
            if kwargs.get("to_status") is SessionStatus.FAILED and not injected_failure:
                injected_failure = True
                raise _SimulatedProcessLoss(
                    "process lost after workerless task failure and before session failure"
                )
            return await publish_transition(*args, **kwargs)

        monkeypatch.setattr(
            app._session_finalization,
            "publish_sibling_interaction_transition",
            lose_process_after_task_terminalization,
        )
        first_attempt: list[Event] = []
        with pytest.raises(_SimulatedProcessLoss):
            async for event in app.resolve_provider_operation(request):
                first_attempt.append(event)

        interrupted_after_loss = await app.session_store.load("workerless-provider-session")
        failed_before_replay = await task_store.load_task("workerless-provider-task")
        assert interrupted_after_loss is not None
        assert interrupted_after_loss.status is SessionStatus.INTERRUPTED
        assert failed_before_replay is not None
        assert failed_before_replay.status is TaskStatus.FAILED
        assert sum(event.type is EventType.TASK_FAILED for event in first_attempt) == 1

        monkeypatch.setattr(
            app._session_finalization,
            "publish_sibling_interaction_transition",
            publish_transition,
        )
        if replay_entrance == "typed":
            replay_events = [event async for event in app.resolve_provider_operation(request)]
        else:
            replay_result = await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id="workerless-provider-session",
                    inactive_for_seconds=0,
                )
            )
            assert replay_result.status is SessionStatus.FAILED
            replay_events = list(replay_result.events)

        failed_session = await app.session_store.load("workerless-provider-session")
        failed_task = await task_store.load_task("workerless-provider-task")
        assert failed_session is not None
        assert failed_session.status is SessionStatus.FAILED
        assert failed_task is not None
        assert failed_task == failed_before_replay
        assert EventType.TASK_FAILED in {event.type for event in replay_events}
        assert EventType.SESSION_FAILED in {event.type for event in replay_events}

        completed_replay = [event async for event in app.resolve_provider_operation(request)]
        assert [event.type for event in completed_replay] == [EventType.PROVIDER_OPERATION_RESOLVED]
        with pytest.raises(TaskClaimLost):
            async for _event in app.resolve_provider_operation(
                request.model_copy(update={"task_worker_id": "unrelated-worker"})
            ):
                pass
        stored = await app.session_store.load_events("workerless-provider-session")
        assert sum(event.type is EventType.TASK_FAILED for event in stored) == 1
        assert sum(event.type is EventType.SESSION_FAILED for event in stored) == 1

        if isinstance(task_store, SQLiteTaskStore):
            await task_store.close()

    asyncio.run(scenario())


async def assert_budgeted_offline_provider_operation_recovery(
    store: SessionStore,
    ledger: BudgetLedger,
    *,
    expect_settlement_acknowledgement_loss: bool = False,
) -> None:
    provider = _BudgetedOfflineOperationProvider()
    budget_policy = _budget_policy(provider.name)
    app = CayuApp(
        session_store=store,
        budget_ledger=ledger,
        budget_policy=budget_policy,
        enable_logging=False,
    )
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))

    first_events: list[Event] = []
    with pytest.raises(_SimulatedProcessLoss):
        async for event in app.run(
            RunRequest(
                agent_name="assistant",
                session_id="offline-budget-recovery",
                messages=[Message.text("user", "finish after the worker is replaced")],
                limits=RunLimits(max_total_tokens=100, scope="run"),
                budget_limits=(
                    BudgetLimit(
                        scope="run",
                        max_estimated_cost=Decimal("10"),
                        pricing=PriceBook(
                            prices=(
                                ModelPrice.fixed(
                                    provider_name=provider.name,
                                    model="fake-model",
                                    input_per_million=Decimal("1"),
                                    output_per_million=Decimal("2"),
                                ),
                            )
                        ),
                    ),
                ),
            )
        ):
            first_events.append(event)
    assert EventType.PROVIDER_OPERATION_STARTED in {event.type for event in first_events}

    stage = await store.load_active_model_completion_stage("offline-budget-recovery")
    assert stage is not None
    assert len(stage.stage.reservation_ids) == 1
    recovery_context = ModelCompletionRecoveryContext.model_validate(
        stage.stage.intent["recovery_context"]
    )
    assert recovery_context.run_limit_accounting is not None
    assert recovery_context.run_limit_accounting.baseline == SessionUsageSummary(
        session_id="offline-budget-recovery"
    )
    assert recovery_context.run_limit_accounting.started_at.tzinfo is not None
    assert len(recovery_context.run_limit_accounting.run_budget_authorities) == 1
    assert (
        recovery_context.run_limit_accounting.run_budget_authorities[0].started_at
        == recovery_context.run_limit_accounting.started_at
    )
    provider.adapter.status = ProviderOperationStatus.COMPLETED

    request = IncompleteSessionRecoveryRequest(
        session_id="offline-budget-recovery",
        inactive_for_seconds=0,
    )
    if expect_settlement_acknowledgement_loss:
        from cayu.runtime._run_limits import ModelCompletionBudgetSettlementPending

        with pytest.raises(ModelCompletionBudgetSettlementPending) as blocked:
            await app.recover_incomplete_session(request)
        assert isinstance(blocked.value.__cause__, RuntimeError)
        assert "acknowledgement lost" in str(blocked.value.__cause__)
    else:
        await app.recover_incomplete_session(request)
    await app.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(session_id="offline-budget-recovery")
    )

    events = await store.load_events("offline-budget-recovery")
    reserved = [event for event in events if event.type is EventType.BUDGET_RESERVED]
    reconciled = [event for event in events if event.type is EventType.BUDGET_RECONCILED]
    completed = [event for event in events if event.type is EventType.MODEL_COMPLETED]
    assert len(reserved) == 1
    assert len(reconciled) == 1
    assert len(completed) == 1
    assert reconciled[0].payload["reservation_id"] == stage.stage.reservation_ids[0]
    assert reconciled[0].payload["actual_amount"] == "0.000011"
    assert len(completed[0].payload["budget_settlements"]) == 1
    assert provider.adapter.start_calls == 1
    assert provider.adapter.retrieve_calls == [provider.adapter.state]


async def assert_offline_provider_operation_reuses_run_limit_accounting(
    store: SessionStore,
    *,
    limit_kind: str,
    approval_limits: RunLimits | None = None,
    approval_budget_limits: tuple[BudgetLimit, ...] | None = None,
    expected_profile_change: ExecutionProfileComponentClass | None = None,
) -> None:
    session_id = f"offline-run-limit-{limit_kind}"
    provider = _OfflineOperationProvider(
        ProviderOperationStatus.COMPLETED,
        events=(
            ModelStreamEvent.tool_call(
                id="run-limited-call",
                name="lookup",
                arguments={"query": "must not execute"},
            ),
            ModelStreamEvent.completed(
                {
                    "finish_reason": "tool_calls",
                    "usage": {"input_tokens": 6, "output_tokens": 0},
                }
            ),
        ),
    )
    started_at = datetime.now(UTC) - timedelta(seconds=10)
    limits = {
        "tokens": RunLimits(max_total_tokens=10, scope="run"),
        "tools": RunLimits(max_tool_calls=1, scope="run"),
        "elapsed": RunLimits(max_elapsed_seconds=1, scope="run"),
        "cost": RunLimits(scope="run"),
    }[limit_kind]
    budget_limits: tuple[BudgetLimit, ...] = ()
    run_budget_authorities: list[dict[str, object]] = []
    if limit_kind == "cost":
        budget_limits = (
            BudgetLimit(
                scope="run",
                max_estimated_cost=Decimal("0.000007"),
                pricing=PriceBook(
                    prices=(
                        ModelPrice.fixed(
                            provider_name=provider.name,
                            model="fake-model",
                            input_per_million=Decimal("1"),
                            output_per_million=Decimal("1"),
                        ),
                    )
                ),
            ),
        )
        effective_limit = request_budget_limits_for_session(
            limits=budget_limits,
            agent_name="assistant",
            causal_budget_id=session_id,
        )[0]
        run_budget_authorities = [
            {
                "budget_limit_id": _effective_budget_limit_id(effective_limit),
                "currency": "USD",
                "started_at": started_at.isoformat(),
            }
        ]
    recovery_context = {
        "schema_version": 1,
        "limits": limits.model_dump(mode="json"),
        "budget_limits": [limit.model_dump(mode="json") for limit in budget_limits],
        "run_limit_accounting": {
            "schema_version": 1,
            "started_at": started_at.isoformat(),
            "baseline": SessionUsageSummary(session_id=session_id).model_dump(mode="json"),
            "run_budget_authorities": run_budget_authorities,
        },
    }
    prior_events: tuple[Event, ...] = ()
    if limit_kind in {"tokens", "cost"}:
        prior_events = (
            Event(
                type=EventType.MODEL_COMPLETED,
                session_id=session_id,
                agent_name="assistant",
                payload={
                    "usage_metrics": {
                        "provider_name": provider.name,
                        "model": "fake-model",
                        "input_tokens": 5,
                        "output_tokens": 0,
                        "total_tokens": 5,
                    },
                },
            ),
        )
    elif limit_kind == "tools":
        prior_events = tuple(
            Event(
                type=EventType.TOOL_CALL_STARTED,
                session_id=session_id,
                agent_name="assistant",
                tool_name="earlier-tool",
                payload={"tool_call_id": f"earlier-call-{index}"},
            )
            for index in range(2)
        )
    tool = _RecordingLookupTool()
    await _stage_offline_operation(
        store,
        session_id=session_id,
        provider=provider,
        recovery_context=recovery_context,
        started_at=started_at,
        prior_events=prior_events,
        tools=(tool,),
        tool_policy=AlwaysRequireApprovalToolPolicy(),
    )

    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[tool],
        tool_policy=AlwaysRequireApprovalToolPolicy(),
    )

    recovery = await app.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(
            session_id=session_id,
            inactive_for_seconds=0,
        )
    )
    assert recovery.pending_approval_id is not None
    checkpoint = await store.load_checkpoint(session_id)
    pending = app._pending_tool_approval_from_checkpoint(checkpoint)
    assert pending is not None
    session_before_resolution = await store.load(session_id)
    assert session_before_resolution is not None

    if expected_profile_change is not None:
        with pytest.raises(ExecutionProfileMismatchError) as caught:
            _ = [
                event
                async for event in app.resolve_tool_approval(
                    ToolApprovalRequest(
                        session_id=session_id,
                        approval_id=pending.approval_id,
                        tool_round_id=pending.tool_round_id,
                        tool_call_id=pending.tool_call_id,
                        decision=ToolApprovalDecision.APPROVE,
                        limits=approval_limits,
                        budget_limits=approval_budget_limits,
                    )
                )
            ]
        assert caught.value.changed_component_classes == (expected_profile_change,)
        session_after_resolution = await store.load(session_id)
        assert session_after_resolution is not None
        assert session_after_resolution.status is session_before_resolution.status
        assert session_after_resolution.run_epoch == session_before_resolution.run_epoch
        assert tool.calls == []
        assert provider.adapter.start_calls == 0
        assert provider.adapter.retrieve_calls == [provider.adapter.state]
        return

    resolution_events = [
        event
        async for event in app.resolve_tool_approval(
            ToolApprovalRequest(
                session_id=session_id,
                approval_id=pending.approval_id,
                tool_round_id=pending.tool_round_id,
                tool_call_id=pending.tool_call_id,
                decision=ToolApprovalDecision.APPROVE,
                limits=approval_limits,
                budget_limits=approval_budget_limits,
            )
        )
    ]

    limit_event = next(
        event for event in resolution_events if event.type is EventType.SESSION_LIMIT_REACHED
    )
    if limit_kind == "cost":
        assert limit_event.payload["limit"] == "estimated_cost"
        assert limit_event.payload["actual"] == "0.000011"
    assert all(
        "run_limit_accounting" not in event.model_dump_json()
        for event in (*recovery.events, *resolution_events)
    )
    assert tool.calls == []
    assert provider.adapter.start_calls == 0
    assert provider.adapter.retrieve_calls == [provider.adapter.state]


@pytest.mark.parametrize("limit_kind", ["tokens", "tools", "elapsed", "cost"])
@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_offline_recovery_reuses_original_run_limit_accounting(
    limit_kind: str,
    store_kind: str,
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        store: SessionStore = (
            InMemorySessionStore()
            if store_kind == "memory"
            else SQLiteSessionStore(tmp_path / f"run-limit-{limit_kind}.sqlite3")
        )
        try:
            await assert_offline_provider_operation_reuses_run_limit_accounting(
                store,
                limit_kind=limit_kind,
            )
        finally:
            if isinstance(store, SQLiteSessionStore):
                await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
@pytest.mark.parametrize("override_kind", ["changed_limits", "same_budget_limits"])
def test_offline_recovery_field_restatement_obeys_frozen_profile(
    store_kind: str,
    override_kind: str,
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        store: SessionStore = (
            InMemorySessionStore()
            if store_kind == "memory"
            else SQLiteSessionStore(tmp_path / "run-budget-limit-override.sqlite3")
        )
        try:
            await assert_offline_provider_operation_reuses_run_limit_accounting(
                store,
                limit_kind="cost" if override_kind == "changed_limits" else "tokens",
                approval_limits=(
                    RunLimits(max_total_tokens=1_000, scope="run")
                    if override_kind == "changed_limits"
                    else None
                ),
                approval_budget_limits=(() if override_kind == "same_budget_limits" else None),
                expected_profile_change=(
                    ExecutionProfileComponentClass.FINALIZATION
                    if override_kind == "changed_limits"
                    else None
                ),
            )
        finally:
            if isinstance(store, SQLiteSessionStore):
                await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_offline_recovery_reuses_original_budget_reservation_and_pricing(
    store_kind: str,
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        if store_kind == "memory":
            store = InMemorySessionStore()
            ledger = InMemoryBudgetLedger(reservation_ttl_seconds=None)
        else:
            store = SQLiteSessionStore(tmp_path / "budget-recovery-session.sqlite3")
            ledger = SQLiteBudgetLedger(
                tmp_path / "budget-recovery-ledger.sqlite3",
                reservation_ttl_seconds=None,
            )
        try:
            await assert_budgeted_offline_provider_operation_recovery(store, ledger)
        finally:
            if isinstance(store, SQLiteSessionStore):
                await store.close()
                await ledger.close()

    asyncio.run(scenario())


def test_provider_recovery_replays_a_lost_settlement_acknowledgement_exactly_once() -> None:
    async def scenario() -> None:
        ledger = _LoseFirstRecoverySettlementAcknowledgement()
        await assert_budgeted_offline_provider_operation_recovery(
            InMemorySessionStore(),
            ledger,
            expect_settlement_acknowledgement_loss=True,
        )
        assert ledger.reconcile_calls == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "action",
    [
        ProviderOperationResolutionAction.FALLBACK_RETRY,
        ProviderOperationResolutionAction.FAIL,
    ],
)
def test_operator_resolution_conservatively_settles_original_provider_reservation(
    action: ProviderOperationResolutionAction,
) -> None:
    async def scenario() -> None:
        session_id = f"budgeted-provider-resolution-{action.value}"
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger(reservation_ttl_seconds=None)
        provider = _ResumableBudgetedOfflineOperationProvider()

        def runtime() -> CayuApp:
            app = CayuApp(
                session_store=store,
                budget_ledger=ledger,
                budget_policy=_budget_policy(provider.name),
                enable_logging=False,
            )
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="fake-model"))
            return app

        with pytest.raises(_SimulatedProcessLoss):
            async for _event in runtime().run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "settle before the operator disposition")],
                )
            ):
                pass
        active = await store.load_active_model_completion_stage(session_id)
        assert active is not None
        [reservation_id] = active.stage.reservation_ids
        reserved = await ledger.load_reservation(reservation_id)
        assert reserved is not None
        assert reserved.status == "active"

        provider.adapter.status = ProviderOperationStatus.UNAVAILABLE
        await runtime().recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        interrupted = await store.load(session_id)
        assert interrupted is not None
        assert interrupted.status is SessionStatus.INTERRUPTED
        if action is ProviderOperationResolutionAction.FALLBACK_RETRY:
            provider.adapter.start_events = (
                ModelStreamEvent.text_delta("completed after conservative settlement"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            )

        emitted = [
            event
            async for event in runtime().resolve_provider_operation(
                ProviderOperationResolutionRequest(
                    session_id=session_id,
                    stage_id=active.stage.stage_id,
                    expected_run_epoch=interrupted.run_epoch,
                    action=action,
                    reason="operator selected a disposition with unknown provider usage",
                )
            )
        ]

        assert emitted[0].type is EventType.PROVIDER_OPERATION_RESOLVED
        assert emitted[1].type is EventType.BUDGET_RECONCILED
        settled = await ledger.load_reservation(reservation_id)
        assert settled is not None
        assert settled.status == "reconciled"
        settlement = await ledger.load_settlement(budget_settlement_id(reservation_id))
        assert settlement is not None
        assert settlement.reconciliation.actual_amount == reserved.reserved_amount
        assert settlement.reconciliation.settlement_kind == "conservative"
        assert await load_pending_provider_operation_disposition(store, session_id) is None
        durable = await store.load_events(session_id)
        assert (
            sum(
                event.type is EventType.BUDGET_RECONCILED
                and event.payload.get("reservation_id") == reservation_id
                for event in durable
            )
            == 1
        )
        if action is ProviderOperationResolutionAction.FALLBACK_RETRY:
            assert provider.adapter.start_calls == 2
            replacement_start = next(
                index
                for index, event in enumerate(durable)
                if event.type is EventType.PROVIDER_OPERATION_STARTING
                and event.payload.get("model_attempt_id") != active.stage.intent["model_attempt_id"]
            )
            settlement_index = next(
                index
                for index, event in enumerate(durable)
                if event.type is EventType.BUDGET_RECONCILED
            )
            assert settlement_index < replacement_start
        else:
            assert provider.adapter.start_calls == 1
            final = await store.load(session_id)
            assert final is not None
            assert final.status is SessionStatus.FAILED

    asyncio.run(scenario())


def test_concurrent_exact_resolution_replays_one_budget_settlement() -> None:
    async def scenario() -> None:
        session_id = "concurrent-budgeted-provider-resolution"
        store = InMemorySessionStore()
        ledger = _ConcurrentResolutionReservationLoadLedger()
        provider = _ResumableBudgetedOfflineOperationProvider()
        app = CayuApp(
            session_store=store,
            budget_ledger=ledger,
            budget_policy=_budget_policy(provider.name),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        with pytest.raises(_SimulatedProcessLoss):
            async for _event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "settle one exact concurrent disposition")],
                )
            ):
                pass
        active = await store.load_active_model_completion_stage(session_id)
        assert active is not None
        [reservation_id] = active.stage.reservation_ids
        provider.adapter.status = ProviderOperationStatus.UNAVAILABLE
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        interrupted = await store.load(session_id)
        assert interrupted is not None
        request = ProviderOperationResolutionRequest(
            session_id=session_id,
            stage_id=active.stage.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=ProviderOperationResolutionAction.FAIL,
            reason="accept one exact concurrent failure disposition",
        )
        ledger.block_next_two_loads()

        async def collect_resolution() -> list[Event]:
            return [event async for event in app.resolve_provider_operation(request)]

        first = asyncio.create_task(collect_resolution())
        second = asyncio.create_task(collect_resolution())
        await asyncio.gather(
            wait_for_fake_step(ledger.concurrent_loads_entered, first),
            wait_for_fake_step(ledger.concurrent_loads_entered, second),
        )
        ledger.concurrent_loads_release.set()
        first_events, second_events = await asyncio.gather(first, second)

        assert first_events[0].type is EventType.PROVIDER_OPERATION_RESOLVED
        assert second_events[0].type is EventType.PROVIDER_OPERATION_RESOLVED
        settlement = await ledger.load_settlement(budget_settlement_id(reservation_id))
        assert settlement is not None
        assert settlement.reconciliation.settled_at == first_events[0].timestamp
        durable = await store.load_events(session_id)
        assert (
            sum(
                event.type is EventType.BUDGET_RECONCILED
                and event.payload.get("reservation_id") == reservation_id
                for event in durable
            )
            == 1
        )
        assert sum(event.type is EventType.SESSION_FAILED for event in durable) == 1
        assert await load_pending_provider_operation_disposition(store, session_id) is None
        assert provider.adapter.start_calls == 1

    asyncio.run(scenario())


def test_resolution_does_not_suppress_unrelated_grouped_terminalization_failure() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = "provider-resolution-grouped-terminalization-failure"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        interrupted = await store.load(session_id)
        active = await store.load_active_model_completion_stage(session_id)
        assert interrupted is not None
        assert active is not None
        request = ProviderOperationResolutionRequest(
            session_id=session_id,
            stage_id=active.stage.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=ProviderOperationResolutionAction.FAIL,
        )
        original_finalize = app._environment_lifecycle.finalize_terminal_event
        terminalization_failure = ExceptionGroup(
            "provider resolution terminalization failed",
            [RuntimeError("environment cleanup failed")],
        )

        async def fail_terminalization(**_kwargs: Any) -> Any:
            raise terminalization_failure

        app._environment_lifecycle.finalize_terminal_event = fail_terminalization
        with pytest.raises(ExceptionGroup) as raised:
            _ = [event async for event in app.resolve_provider_operation(request)]

        assert raised.value is terminalization_failure
        failed = await store.load(session_id)
        assert failed is not None
        assert failed.status is SessionStatus.FAILED
        durable = await store.load_events(session_id)
        assert sum(event.type is EventType.INTERACTION_FAILED for event in durable) == 1
        assert not any(event.type is EventType.SESSION_FAILED for event in durable)
        assert await load_pending_provider_operation_disposition(store, session_id) is not None

        app._environment_lifecycle.finalize_terminal_event = original_finalize
        recovered = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )

        assert recovered.status is SessionStatus.FAILED
        repaired = await store.load_events(session_id)
        assert sum(event.type is EventType.SESSION_FAILED for event in repaired) == 1
        assert await load_pending_provider_operation_disposition(store, session_id) is None
        assert provider.adapter.start_calls == 0

    asyncio.run(scenario())


def test_operator_resolution_recovers_lost_budget_settlement_acknowledgement() -> None:
    async def scenario() -> None:
        session_id = "provider-resolution-budget-acknowledgement-loss"
        store = InMemorySessionStore()
        ledger = _LoseFirstRecoverySettlementAcknowledgement()
        provider = _ResumableBudgetedOfflineOperationProvider()

        def runtime() -> CayuApp:
            app = CayuApp(
                session_store=store,
                budget_ledger=ledger,
                budget_policy=_budget_policy(provider.name),
                enable_logging=False,
            )
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="fake-model"))
            return app

        with pytest.raises(_SimulatedProcessLoss):
            async for _event in runtime().run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "recover settlement acknowledgement loss")],
                )
            ):
                pass
        active = await store.load_active_model_completion_stage(session_id)
        assert active is not None
        [reservation_id] = active.stage.reservation_ids
        provider.adapter.status = ProviderOperationStatus.UNAVAILABLE
        await runtime().recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        interrupted = await store.load(session_id)
        assert interrupted is not None
        request = ProviderOperationResolutionRequest(
            session_id=session_id,
            stage_id=active.stage.stage_id,
            expected_run_epoch=interrupted.run_epoch,
            action=ProviderOperationResolutionAction.FAIL,
            reason="finish failure after settlement acknowledgement loss",
        )

        with pytest.raises(RuntimeError, match="acknowledgement lost"):
            _ = [event async for event in runtime().resolve_provider_operation(request)]

        committed = await ledger.load_reservation(reservation_id)
        assert committed is not None
        assert committed.status == "reconciled"
        retained = await ledger.load_settlement(budget_settlement_id(reservation_id))
        assert retained is not None
        assert retained.event_published is False
        assert await load_pending_provider_operation_disposition(store, session_id) is not None

        replay = [event async for event in runtime().resolve_provider_operation(request)]

        assert replay[0].type is EventType.PROVIDER_OPERATION_RESOLVED
        assert EventType.BUDGET_RECONCILED in {event.type for event in replay}
        assert replay[-1].type is EventType.SESSION_FAILED
        assert ledger.reconcile_calls == 1
        repaired = await ledger.load_settlement(budget_settlement_id(reservation_id))
        assert repaired is not None
        assert repaired.event_published is True
        assert await load_pending_provider_operation_disposition(store, session_id) is None
        assert (
            sum(
                event.type is EventType.BUDGET_RECONCILED
                and event.payload.get("reservation_id") == reservation_id
                for event in await store.load_events(session_id)
            )
            == 1
        )

    asyncio.run(scenario())


def test_competing_provider_recovery_workers_settle_original_reservation_once() -> None:
    async def scenario() -> None:
        session_id = "offline-budget-competing-recovery"
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger(reservation_ttl_seconds=None)
        provider = _BudgetedOfflineOperationProvider()
        budget_policy = _budget_policy(provider.name)

        def runtime() -> CayuApp:
            app = CayuApp(
                session_store=store,
                budget_ledger=ledger,
                budget_policy=budget_policy,
                enable_logging=False,
            )
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="fake-model"))
            return app

        with pytest.raises(_SimulatedProcessLoss):
            async for _event in runtime().run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "recover exactly once")],
                )
            ):
                pass
        stage = await store.load_active_model_completion_stage(session_id)
        assert stage is not None
        [reservation_id] = stage.stage.reservation_ids
        provider.adapter.status = ProviderOperationStatus.COMPLETED
        request = IncompleteSessionRecoveryRequest(
            session_id=session_id,
            inactive_for_seconds=0,
        )

        results = await asyncio.gather(
            runtime().recover_incomplete_session(request),
            runtime().recover_incomplete_session(request),
            return_exceptions=True,
        )

        assert all(not isinstance(result, BaseException) for result in results), results
        assert provider.adapter.retrieve_calls == [provider.adapter.state]
        durable = await store.load_events(session_id)
        matching = [
            event
            for event in durable
            if event.type is EventType.BUDGET_RECONCILED
            and event.payload.get("reservation_id") == reservation_id
        ]
        assert len(matching) == 1
        assert sum(event.type is EventType.MODEL_COMPLETED for event in durable) == 1
        settlement = await ledger.load_settlement(budget_settlement_id(reservation_id))
        assert settlement is not None
        assert settlement.reservation_id == reservation_id
        assert settlement.event_published is True

    asyncio.run(scenario())


def test_interruption_after_worker_loss_cancels_the_durable_provider_operation() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = _CancellableOfflineOperationProvider()
        await _stage_offline_operation(
            store,
            session_id="offline-provider-cancellation",
            provider=provider,
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        events = [
            event
            async for event in app.interrupt_session(
                InterruptSessionRequest(
                    session_id="offline-provider-cancellation",
                    reason="cancel after worker loss",
                )
            )
        ]

        assert [event.type for event in events] == [
            EventType.INTERACTION_PAUSED,
            EventType.SESSION_INTERRUPTED,
        ]
        assert provider.adapter.cancel_calls == [provider.adapter.state]
        durable_events = await store.load_events("offline-provider-cancellation")
        assert [
            event.payload["cancellation_status"]
            for event in durable_events
            if event.type
            in {
                EventType.PROVIDER_OPERATION_CANCEL_REQUESTED,
                EventType.PROVIDER_OPERATION_CANCEL_RESOLVED,
            }
        ] == ["requested", "cancelled"]
        inspection = await inspect_provider_operation(store, "offline-provider-cancellation")
        assert inspection.cancellation_status is ProviderOperationCancellationStatus.CANCELLED
        assert inspection.accounting_status is ProviderOperationAccountingStatus.NOT_APPLICABLE

    asyncio.run(scenario())


def test_worker_loss_interruption_reports_unsupported_provider_cancellation() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = _OfflineOperationProvider(ProviderOperationStatus.IN_PROGRESS)
        await _stage_offline_operation(
            store,
            session_id="offline-provider-cancellation-unsupported",
            provider=provider,
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        events = [
            event
            async for event in app.interrupt_session(
                InterruptSessionRequest(
                    session_id="offline-provider-cancellation-unsupported",
                    reason="interrupt locally even when provider cancellation is unavailable",
                )
            )
        ]

        assert [event.type for event in events] == [
            EventType.INTERACTION_PAUSED,
            EventType.SESSION_INTERRUPTED,
        ]
        inspection = await inspect_provider_operation(
            store,
            "offline-provider-cancellation-unsupported",
        )
        assert inspection.cancellation_status is ProviderOperationCancellationStatus.UNSUPPORTED
        assert inspection.accounting_status is ProviderOperationAccountingStatus.NOT_APPLICABLE

    asyncio.run(scenario())


def test_interruption_claim_acknowledgement_loss_reconciles_committed_epoch() -> None:
    async def scenario() -> None:
        session_id = "offline-provider-interruption-claim-ack-loss"
        store = _CommitThenRaiseInterruptionClaimStore()
        provider = _OfflineOperationProvider(ProviderOperationStatus.IN_PROGRESS)
        await _stage_offline_operation(
            store,
            session_id=session_id,
            provider=provider,
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        events = [
            event
            async for event in app.interrupt_session(
                InterruptSessionRequest(
                    session_id=session_id,
                    reason="lose the interruption claim acknowledgement",
                )
            )
        ]

        assert store.interruption_claim_committed is True
        assert [event.type for event in events] == [
            EventType.INTERACTION_PAUSED,
            EventType.SESSION_INTERRUPTED,
        ]
        interrupted = await store.load(session_id)
        checkpoint = await store.load_checkpoint(session_id)
        interrupted_profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
        settled_decision = settled_invocation_terminal_decision_from_checkpoint(checkpoint)
        assert interrupted is not None
        assert interrupted.status is SessionStatus.INTERRUPTED
        assert interrupted_profile is not None
        assert interrupted_profile.run_epoch == interrupted.run_epoch - 1
        # A lost acknowledgement must retain the same recoverable pause, not
        # commit a terminal decision for the still-open provider interaction.
        assert settled_decision is None
        assert events[0].interaction_id == interrupted_profile.interaction_id
        durable_events = await store.load_events(session_id)
        assert not any(event.type is EventType.INTERACTION_INTERRUPTED for event in durable_events)

    asyncio.run(scenario())


def test_budgeted_unsupported_cancellation_retains_then_settles_original_reservation() -> None:
    async def scenario() -> None:
        session_id = "offline-budget-cancellation-unsupported"
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger(reservation_ttl_seconds=None)
        provider = _ResumableBudgetedOfflineOperationProvider()
        app = CayuApp(
            session_store=store,
            budget_ledger=ledger,
            budget_policy=_budget_policy(provider.name),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        with pytest.raises(_SimulatedProcessLoss):
            async for _event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "continue outside this worker")],
                )
            ):
                pass
        stage = await store.load_active_model_completion_stage(session_id)
        assert stage is not None
        [reservation_id] = stage.stage.reservation_ids

        async for _event in app.interrupt_session(
            InterruptSessionRequest(
                session_id=session_id,
                reason="interrupt locally without claiming provider cancellation",
            )
        ):
            pass

        retained = await ledger.load_reservation(reservation_id)
        assert retained is not None
        assert retained.status == "active"
        assert await store.load_active_model_completion_stage(session_id) is not None
        interrupted = await inspect_provider_operation(store, session_id)
        assert interrupted.cancellation_status is ProviderOperationCancellationStatus.UNSUPPORTED
        assert interrupted.accounting_status is ProviderOperationAccountingStatus.RESERVED
        interrupted_session = await store.load(session_id)
        interrupted_profile = active_invocation_execution_profile_from_checkpoint(
            await store.load_checkpoint(session_id)
        )
        assert interrupted_session is not None
        assert interrupted_profile is not None
        assert interrupted_profile.run_epoch == interrupted_session.run_epoch - 1
        interrupted_events = await store.load_events(session_id)
        pauses = [
            event for event in interrupted_events if event.type is EventType.INTERACTION_PAUSED
        ]
        assert len(pauses) == 1
        assert pauses[0].interaction_id == interrupted_profile.interaction_id
        assert pauses[0].payload["pending_action_kind"] == "provider_operation_recovery"
        assert not any(
            event.type is EventType.INTERACTION_INTERRUPTED for event in interrupted_events
        )

        provider.adapter.status = ProviderOperationStatus.COMPLETED
        provider.adapter.start_events = (
            ModelStreamEvent.text_delta("continued after recovery"),
            ModelStreamEvent.completed(
                {
                    "finish_reason": "stop",
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                }
            ),
        )
        resumed = [
            event
            async for event in app.resume(
                ResumeRequest(
                    session_id=session_id,
                    messages=[Message.text("user", "continue")],
                )
            )
        ]
        assert resumed[-1].type is EventType.SESSION_COMPLETED

        settled = await ledger.load_reservation(reservation_id)
        assert settled is not None
        assert settled.status == "reconciled"
        durable = await store.load_events(session_id)
        matching = [
            event
            for event in durable
            if event.type is EventType.BUDGET_RECONCILED
            and event.payload.get("reservation_id") == reservation_id
        ]
        assert len(matching) == 1
        assert provider.adapter.retrieve_calls == [provider.adapter.state]

    asyncio.run(scenario())


def test_stale_worker_loss_owner_cannot_cancel_or_resolve_provider_operation() -> None:
    async def scenario() -> None:
        store = _FenceOnCancellationRequestStore()
        provider = _CancellableOfflineOperationProvider()
        await _stage_offline_operation(
            store,
            session_id="offline-provider-cancellation-fenced",
            provider=provider,
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        with pytest.raises(SessionRunFenced):
            async for _event in app.interrupt_session(
                InterruptSessionRequest(
                    session_id="offline-provider-cancellation-fenced",
                    reason="race a replacement owner",
                )
            ):
                pass

        assert store.fenced is True
        assert provider.adapter.cancel_calls == []
        cancellation_events = [
            event
            for event in await store.load_events("offline-provider-cancellation-fenced")
            if event.type
            in {
                EventType.PROVIDER_OPERATION_CANCEL_REQUESTED,
                EventType.PROVIDER_OPERATION_CANCEL_RESOLVED,
            }
        ]
        assert cancellation_events == []

    asyncio.run(scenario())


def test_offline_interruption_keeps_provider_frozen_across_status_transition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        store = _BlockingInterruptionTransitionStore()
        provider = _CancellableOfflineOperationProvider()
        replacement_provider = _CancellableOfflineOperationProvider()
        hook = _RecordingInterruptedProfileHook()
        session_id = "offline-interruption-frozen-provider"
        await _stage_offline_operation(
            store,
            session_id=session_id,
            provider=provider,
            runtime_hooks=(hook,),
        )
        active_profile = active_invocation_execution_profile_from_checkpoint(
            await store.load_checkpoint(session_id)
        )
        assert active_profile is not None

        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            runtime_hooks=[hook],
        )
        admitted_registered_provider = app._provider_registry.registrations[provider.name]
        captured_contexts: list[Any] = []
        cancel_provider_operation = (
            app._model_completion_recovery.cancel_provider_operation_for_interruption
        )

        async def capture_context(*args: Any, **kwargs: Any):
            authority = await cancel_provider_operation(*args, **kwargs)
            assert authority is not None
            captured_contexts.append(authority.invocation_context)
            return authority

        monkeypatch.setattr(
            app._model_completion_recovery,
            "cancel_provider_operation_for_interruption",
            capture_context,
        )
        replacement_app = CayuApp(enable_logging=False)
        replacement_app.register_provider(replacement_provider, default=True)

        async def interrupt() -> list[Event]:
            return [
                event
                async for event in app.interrupt_session(
                    InterruptSessionRequest(
                        session_id=session_id,
                        reason="freeze the admitted provider runtime",
                    )
                )
            ]

        interrupt_task = asyncio.create_task(interrupt())
        await wait_for_fake_step(store.transition_entered, interrupt_task)
        app._provider_registry._providers[provider.name] = (
            replacement_app._provider_registry.registrations[provider.name]
        )
        store.transition_release.set()

        assert [event.type for event in await interrupt_task] == [
            EventType.INTERACTION_PAUSED,
            EventType.SESSION_INTERRUPTED,
            EventType.HOOK_STARTED,
            EventType.HOOK_COMPLETED,
        ]
        assert provider.adapter.cancel_calls == [provider.adapter.state]
        assert replacement_provider.adapter.cancel_calls == []
        assert len(captured_contexts) == 1
        assert captured_contexts[0].registered_provider is admitted_registered_provider
        assert hook.execution_profiles == [active_profile.profile]
        assert hook.execution_profiles[0] is captured_contexts[0].profile

    asyncio.run(scenario())


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_cancellation_claim_blocks_epoch_takeover_during_provider_call(
    store_kind: str,
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        store: SessionStore = (
            InMemorySessionStore()
            if store_kind == "memory"
            else SQLiteSessionStore(tmp_path / "cancellation-claim.sqlite3")
        )
        provider = _BlockingCancellationProvider()
        session_id = "offline-provider-cancellation-claimed"
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        async def interrupt() -> list[Event]:
            return [
                event
                async for event in app.interrupt_session(
                    InterruptSessionRequest(
                        session_id=session_id,
                        reason="hold durable cancellation ownership",
                    )
                )
            ]

        interrupt_task = asyncio.create_task(interrupt())
        await wait_for_fake_step(provider.adapter.cancel_entered, interrupt_task)
        before = await store.load(session_id)
        assert before is not None
        fenced = await store.fence_stalled_run(
            session_id,
            statuses={SessionStatus.INTERRUPTING},
            inactive_for_seconds=0,
        )
        assert fenced is None
        during = await store.load(session_id)
        assert during is not None
        assert during.run_epoch == before.run_epoch

        provider.adapter.cancel_release.set()
        assert [event.type for event in await interrupt_task] == [
            EventType.INTERACTION_PAUSED,
            EventType.SESSION_INTERRUPTED,
        ]
        try:
            inspection = await inspect_provider_operation(store, session_id)
            assert inspection.cancellation_status is ProviderOperationCancellationStatus.CANCELLED
        finally:
            if isinstance(store, SQLiteSessionStore):
                await store.close()

    asyncio.run(scenario())


def test_cancellation_claim_heartbeat_failure_stops_the_active_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cancellation_owner,
        "_PROVIDER_OPERATION_CANCELLATION_CLAIM_HEARTBEAT_SECONDS",
        0.005,
    )

    async def scenario() -> None:
        provider = _BlockingCancellationProvider()
        store_now = datetime.now(UTC)
        store = _FailCancellationClaimHeartbeatStore(
            ownership_clock=lambda: store_now, cancel_entered=provider.adapter.cancel_entered
        )
        session_id = "provider-cancellation-heartbeat-lost"
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        async def interrupt() -> None:
            async for _event in app.interrupt_session(
                InterruptSessionRequest(
                    session_id=session_id,
                    reason="fail cancellation ownership heartbeat",
                )
            ):
                pass

        interrupt_task = asyncio.create_task(interrupt())
        await wait_for_fake_step(provider.adapter.cancel_entered, interrupt_task)
        await wait_for_fake_step(store.heartbeat_failed, interrupt_task)
        await wait_for_caller_settlement(interrupt_task)
        with pytest.raises(asyncio.CancelledError):
            await interrupt_task
        assert provider.adapter.cancel_exited.is_set()
        # The fallback cleanup timeout can also stop the provider, without this reason.
        assert (
            provider.adapter.cancel_reason == "Provider-operation cancellation ownership was lost."
        )

        store_now += cancellation_owner._PROVIDER_OPERATION_CANCELLATION_CLAIM_LEASE
        fenced = await store.fence_stalled_run(
            session_id,
            statuses={SessionStatus.INTERRUPTING},
            inactive_for_seconds=0,
        )
        assert fenced is not None

    asyncio.run(scenario())


def test_cancellation_claim_acknowledgement_expiry_prevents_provider_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        elapsed = 0.0
        monkeypatch.setattr(cancellation_owner, "time", SimpleNamespace(monotonic=lambda: elapsed))
        store = _DelayCancellationClaimAcknowledgementStore()
        provider = _CancellableOfflineOperationProvider()
        session_id = "provider-cancellation-delayed-claim-ack"
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        async def interrupt() -> list[Event]:
            return [
                event
                async for event in app.interrupt_session(
                    InterruptSessionRequest(
                        session_id=session_id,
                        reason="delay cancellation claim acknowledgement",
                    )
                )
            ]

        interrupt_task = asyncio.create_task(interrupt())
        try:
            await wait_for_fake_step(store.claim_committed, interrupt_task)
            # Consume the owner's lease only after publication, before acknowledgement.
            elapsed = (
                cancellation_owner._PROVIDER_OPERATION_CANCELLATION_CLAIM_LEASE.total_seconds()
            )
        finally:
            store.release_acknowledgement.set()
        await wait_for_caller_settlement(interrupt_task)
        with pytest.raises(
            RuntimeError,
            match="claim acknowledgement consumed its lease",
        ):
            await interrupt_task
        assert provider.adapter.cancel_calls == []

    asyncio.run(scenario())


def test_successful_claim_release_does_not_trigger_heartbeat_ownership_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cancellation_owner,
        "_PROVIDER_OPERATION_CANCELLATION_CLAIM_HEARTBEAT_SECONDS",
        0.005,
    )

    async def scenario() -> None:
        store = _DelayCancellationResolutionAcknowledgementStore()
        provider = _CancellableOfflineOperationProvider()
        session_id = "provider-cancellation-release-heartbeat"
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        events = [
            event
            async for event in app.interrupt_session(
                InterruptSessionRequest(
                    session_id=session_id,
                    reason="release cancellation ownership normally",
                )
            )
        ]

        assert store.heartbeat_observed_release.is_set()
        assert [event.type for event in events] == [
            EventType.INTERACTION_PAUSED,
            EventType.SESSION_INTERRUPTED,
        ]
        current = await store.load(session_id)
        assert current is not None
        assert current.status is SessionStatus.INTERRUPTED
        assert provider.adapter.cancel_calls == [provider.adapter.state]

    asyncio.run(scenario())


def test_provider_completion_winning_cancellation_is_reconciled_before_interruption() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = _CompletionWinsCancellationProvider()
        session_id = "offline-provider-completion-wins-cancel"
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        emitted = [
            event
            async for event in app.interrupt_session(
                InterruptSessionRequest(
                    session_id=session_id,
                    reason="provider completed before cancellation took effect",
                )
            )
        ]

        durable = await store.load_events(session_id)
        assert provider.adapter.cancel_calls == [provider.adapter.state]
        assert sum(event.type is EventType.MODEL_COMPLETED for event in durable) == 1
        completed = next(event for event in durable if event.type is EventType.MODEL_COMPLETED)
        assert completed.interaction_id is not None, completed.model_dump(mode="json")
        assert await store.load_active_model_completion_stage(session_id) is None
        assert EventType.SESSION_INTERRUPTED in {event.type for event in emitted}
        inspection = await inspect_provider_operation(store, session_id)
        assert inspection.cancellation_status is ProviderOperationCancellationStatus.COMPLETED
        assert inspection.status is ProviderOperationInspectionStatus.PROVIDER_OPERATION_RECONCILED

        interrupted_session = await store.load(session_id)
        interrupted_profile = active_invocation_execution_profile_from_checkpoint(
            await store.load_checkpoint(session_id)
        )
        assert interrupted_session is not None
        assert interrupted_profile is not None
        assert interrupted_profile.run_epoch == interrupted_session.run_epoch - 1

        provider.adapter.start_events = (
            ModelStreamEvent.text_delta("new invocation after interruption"),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        )
        resumed = [
            event
            async for event in app.resume(
                ResumeRequest(
                    session_id=session_id,
                    max_steps=ModelCompletionRecoveryContext().max_steps,
                    messages=[Message.text("user", "continue after interruption")],
                )
            )
        ]
        assert resumed[-1].type is EventType.SESSION_COMPLETED
        assert provider.adapter.start_calls == 1

    asyncio.run(scenario())


def test_recovery_reuses_completed_cancellation_resolution_before_retrieval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cancellation_owner,
        "_PROVIDER_OPERATION_CANCELLATION_CLAIM_LEASE",
        timedelta(seconds=120),
    )
    monkeypatch.setattr(
        cancellation_owner,
        "_PROVIDER_OPERATION_CANCELLATION_CLAIM_HEARTBEAT_SECONDS",
        60.0,
    )

    async def scenario() -> None:
        store_now = [datetime(2026, 1, 1, tzinfo=UTC)]
        store = _CrashAfterCancellationEventStore(
            EventType.PROVIDER_OPERATION_CANCEL_RESOLVED,
            ownership_clock=lambda: store_now[0],
        )
        provider = _CompletionWinsCancellationProvider()
        session_id = "offline-provider-completion-resolved-before-crash"
        await _stage_offline_operation(store, session_id=session_id, provider=provider)

        first_app = CayuApp(session_store=store, enable_logging=False)
        first_app.register_provider(provider, default=True)
        first_app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        with pytest.raises(_SimulatedProcessLoss):
            async for _event in first_app.interrupt_session(
                InterruptSessionRequest(
                    session_id=session_id,
                    reason="lose the worker before retrieving the completed operation",
                )
            ):
                pass
        assert provider.adapter.cancel_calls == [provider.adapter.state]
        assert not any(
            event.type is EventType.MODEL_COMPLETED for event in await store.load_events(session_id)
        )

        store_now[0] += timedelta(seconds=240)
        recovered_app = CayuApp(session_store=store, enable_logging=False)
        recovered_app.register_provider(provider, default=True)
        recovered_app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        recovery = await recovered_app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )

        assert recovery.status is SessionStatus.INTERRUPTED
        assert provider.adapter.cancel_calls == [provider.adapter.state]
        durable = await store.load_events(session_id)
        assert sum(event.type is EventType.MODEL_COMPLETED for event in durable) == 1
        assert await store.load_active_model_completion_stage(session_id) is None

    asyncio.run(scenario())


def test_lost_cancellation_acknowledgement_remains_truthfully_unconfirmed() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = _LostCancellationAcknowledgementProvider()
        session_id = "offline-provider-cancellation-ack-loss"
        await _stage_offline_operation(store, session_id=session_id, provider=provider)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        events = [
            event
            async for event in app.interrupt_session(
                InterruptSessionRequest(
                    session_id=session_id,
                    reason="provider acknowledgement may be lost",
                )
            )
        ]

        assert [event.type for event in events] == [
            EventType.INTERACTION_PAUSED,
            EventType.SESSION_INTERRUPTED,
        ]
        assert provider.adapter.cancel_calls == [provider.adapter.state]
        inspection = await inspect_provider_operation(store, session_id)
        assert inspection.cancellation_status is ProviderOperationCancellationStatus.FAILED
        assert inspection.accounting_status is ProviderOperationAccountingStatus.NOT_APPLICABLE
        resolved = [
            event
            for event in await store.load_events(session_id)
            if event.type is EventType.PROVIDER_OPERATION_CANCEL_RESOLVED
        ]
        assert len(resolved) == 1
        assert resolved[0].payload["error_type"] == "CancellationUnconfirmed"
        assert await store.load_active_model_completion_stage(session_id) is not None

    asyncio.run(scenario())


def test_recovery_does_not_repeat_a_durably_resolved_provider_cancellation() -> None:
    async def scenario() -> None:
        store = _CrashAfterCancellationEventStore(EventType.PROVIDER_OPERATION_CANCEL_RESOLVED)
        provider = _LostCancellationAcknowledgementProvider()
        session_id = "offline-provider-cancellation-resolved-before-crash"
        await _stage_offline_operation(store, session_id=session_id, provider=provider)

        first_app = CayuApp(session_store=store, enable_logging=False)
        first_app.register_provider(provider, default=True)
        first_app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        with pytest.raises(_SimulatedProcessLoss):
            async for _event in first_app.interrupt_session(
                InterruptSessionRequest(
                    session_id=session_id,
                    reason="lose the worker after durable cancellation resolution",
                )
            ):
                pass
        assert provider.adapter.cancel_calls == [provider.adapter.state]

        recovered_app = CayuApp(session_store=store, enable_logging=False)
        recovered_app.register_provider(provider, default=True)
        recovered_app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        recovery = await recovered_app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )

        assert recovery.status is SessionStatus.INTERRUPTED
        assert provider.adapter.cancel_calls == [provider.adapter.state]
        assert (
            sum(
                event.type is EventType.PROVIDER_OPERATION_CANCEL_RESOLVED
                for event in await store.load_events(session_id)
            )
            == 1
        )
        inspection = await inspect_provider_operation(store, session_id)
        assert inspection.cancellation_status is ProviderOperationCancellationStatus.FAILED

    asyncio.run(scenario())


@pytest.mark.parametrize("corruption", ["event_id", "run_epoch"])
def test_recovery_rejects_malformed_durable_cancellation_authority(
    corruption: Literal["event_id", "run_epoch"],
) -> None:
    async def scenario() -> None:
        store = _CorruptCancellationEvidenceStore(corruption)
        provider = _LostCancellationAcknowledgementProvider()
        session_id = f"offline-provider-cancellation-corrupt-{corruption}"
        await _stage_offline_operation(store, session_id=session_id, provider=provider)

        first_app = CayuApp(session_store=store, enable_logging=False)
        first_app.register_provider(provider, default=True)
        first_app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        with pytest.raises(_SimulatedProcessLoss):
            async for _event in first_app.interrupt_session(
                InterruptSessionRequest(
                    session_id=session_id,
                    reason="lose the worker after durable cancellation resolution",
                )
            ):
                pass
        assert provider.adapter.cancel_calls == [provider.adapter.state]

        store.corrupt_cancellation_evidence = True
        recovered_app = CayuApp(session_store=store, enable_logging=False)
        recovered_app.register_provider(provider, default=True)
        recovered_app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        with pytest.raises(ProviderOperationEvidenceError):
            await recovered_app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )
        assert provider.adapter.cancel_calls == [provider.adapter.state]

    asyncio.run(scenario())


def test_recovery_does_not_repeat_an_uncertain_provider_cancellation_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cancellation_owner,
        "_PROVIDER_OPERATION_CANCELLATION_CLAIM_LEASE",
        timedelta(seconds=120),
    )
    monkeypatch.setattr(
        cancellation_owner,
        "_PROVIDER_OPERATION_CANCELLATION_CLAIM_HEARTBEAT_SECONDS",
        60.0,
    )

    async def scenario() -> None:
        store_now = [datetime(2026, 1, 1, tzinfo=UTC)]
        store = _CrashBeforeCancellationResolutionStore(ownership_clock=lambda: store_now[0])
        provider = _CancellableOfflineOperationProvider()
        session_id = "offline-provider-cancellation-dispatched-before-crash"
        await _stage_offline_operation(store, session_id=session_id, provider=provider)

        first_app = CayuApp(session_store=store, enable_logging=False)
        first_app.register_provider(provider, default=True)
        first_app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        with pytest.raises(_SimulatedProcessLoss):
            async for _event in first_app.interrupt_session(
                InterruptSessionRequest(
                    session_id=session_id,
                    reason="lose the worker before cancellation resolution publication",
                )
            ):
                pass
        assert provider.adapter.cancel_calls == [provider.adapter.state]
        assert [
            event.type
            for event in await store.load_events(session_id)
            if event.type
            in {
                EventType.PROVIDER_OPERATION_CANCEL_REQUESTED,
                EventType.PROVIDER_OPERATION_CANCEL_RESOLVED,
            }
        ] == [EventType.PROVIDER_OPERATION_CANCEL_REQUESTED]

        store_now[0] += timedelta(seconds=240)
        recovered_app = CayuApp(session_store=store, enable_logging=False)
        recovered_app.register_provider(provider, default=True)
        recovered_app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        recovery = await recovered_app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )

        assert recovery.status is SessionStatus.INTERRUPTED
        assert provider.adapter.cancel_calls == [provider.adapter.state]
        cancellation_events = [
            event
            for event in await store.load_events(session_id)
            if event.type
            in {
                EventType.PROVIDER_OPERATION_CANCEL_REQUESTED,
                EventType.PROVIDER_OPERATION_CANCEL_RESOLVED,
            }
        ]
        assert [event.type for event in cancellation_events] == [
            EventType.PROVIDER_OPERATION_CANCEL_REQUESTED,
            EventType.PROVIDER_OPERATION_CANCEL_RESOLVED,
        ]
        inspection = await inspect_provider_operation(store, session_id)
        assert inspection.cancellation_status is ProviderOperationCancellationStatus.FAILED

    asyncio.run(scenario())


def test_confirmed_offline_cancellation_settles_the_original_reservation() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger(reservation_ttl_seconds=None)
        provider = _CancellableBudgetedOfflineOperationProvider()
        budget_policy = _budget_policy(provider.name)
        app = CayuApp(
            session_store=store,
            budget_ledger=ledger,
            budget_policy=budget_policy,
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        with pytest.raises(_SimulatedProcessLoss):
            async for _event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="offline-budget-cancellation",
                    messages=[Message.text("user", "cancel after the worker is lost")],
                )
            ):
                pass
        stage = await store.load_active_model_completion_stage("offline-budget-cancellation")
        assert stage is not None

        async for _event in app.interrupt_session(
            InterruptSessionRequest(
                session_id="offline-budget-cancellation",
                reason="cancel the exact provider job",
            )
        ):
            pass

        events = await store.load_events("offline-budget-cancellation")
        reserved = [event for event in events if event.type is EventType.BUDGET_RESERVED]
        reconciled = [event for event in events if event.type is EventType.BUDGET_RECONCILED]
        assert len(reserved) == 1
        assert len(reconciled) == 1
        assert reconciled[0].payload["reservation_id"] == stage.stage.reservation_ids[0]
        assert reconciled[0].payload["settlement_kind"] == "conservative"
        assert provider.adapter.cancel_calls == [provider.adapter.state]
        inspection = await inspect_provider_operation(store, "offline-budget-cancellation")
        assert inspection.cancellation_status is ProviderOperationCancellationStatus.CANCELLED
        assert inspection.accounting_status is ProviderOperationAccountingStatus.SETTLED
        assert inspection.reservation_count == 1

        unrelated: list[Event] = []
        for index in range(33):
            reservation_id = f"bres_unrelated_{index:02}"
            settlement_id = budget_settlement_id(reservation_id)
            unrelated.append(
                reconciled[0].model_copy(
                    update={
                        "id": budget_settlement_event_id(settlement_id),
                        "payload": {
                            **reconciled[0].payload,
                            "reservation_id": reservation_id,
                            "settlement_id": settlement_id,
                        },
                    },
                    deep=True,
                )
            )
        await store.append_events("offline-budget-cancellation", unrelated)

        after_unrelated = await inspect_provider_operation(
            store,
            "offline-budget-cancellation",
        )
        assert after_unrelated.accounting_status is ProviderOperationAccountingStatus.SETTLED
        assert after_unrelated.reservation_count == 1

    asyncio.run(scenario())


def test_cancellation_claim_blocks_epoch_takeover_during_budget_settlement() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        ledger = _BlockingReservationLoadLedger()
        provider = _CancellableBudgetedOfflineOperationProvider()
        budget_policy = _budget_policy(provider.name)
        app = CayuApp(
            session_store=store,
            budget_ledger=ledger,
            budget_policy=budget_policy,
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        session_id = "offline-budget-cancellation-claimed"

        with pytest.raises(_SimulatedProcessLoss):
            async for _event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "cancel after the worker is lost")],
                )
            ):
                pass

        async def interrupt() -> None:
            async for _event in app.interrupt_session(
                InterruptSessionRequest(
                    session_id=session_id,
                    reason="retain settlement ownership",
                )
            ):
                pass

        interrupt_task = asyncio.create_task(interrupt())
        await wait_for_fake_step(ledger.load_entered, interrupt_task)
        before = await store.load(session_id)
        assert before is not None
        fenced = await store.fence_stalled_run(
            session_id,
            statuses={SessionStatus.INTERRUPTING},
            inactive_for_seconds=0,
        )
        assert fenced is None
        during = await store.load(session_id)
        assert during is not None
        assert during.run_epoch == before.run_epoch

        ledger.load_release.set()
        await interrupt_task
        events = await store.load_events(session_id)
        assert sum(event.type is EventType.BUDGET_RECONCILED for event in events) == 1

    asyncio.run(scenario())


def test_live_cancellation_claim_blocks_takeover_through_budget_settlement() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        ledger = _BlockingReconciliationLedger()
        provider = _LiveCancellableBudgetedOperationProvider()
        app = CayuApp(
            session_store=store,
            budget_ledger=ledger,
            budget_policy=_budget_policy(provider.name),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        session_id = "live-budget-cancellation-claimed"

        async def run_session() -> list[Event]:
            return [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id=session_id,
                        messages=[Message.text("user", "cancel and settle exactly once")],
                    )
                )
            ]

        run_task = asyncio.create_task(run_session())
        await wait_for_fake_step(provider.adapter.stream_started, run_task)

        async def interrupt() -> list[Event]:
            return [
                event
                async for event in app.interrupt_session(
                    InterruptSessionRequest(
                        session_id=session_id,
                        reason="retain settlement ownership",
                    )
                )
            ]

        interrupt_task = asyncio.create_task(interrupt())
        await wait_for_fake_step(ledger.reconcile_entered, interrupt_task)
        before = await store.load(session_id)
        assert before is not None
        fenced = await store.fence_stalled_run(
            session_id,
            statuses={SessionStatus.INTERRUPTING},
            inactive_for_seconds=0,
        )
        assert fenced is None
        during = await store.load(session_id)
        assert during is not None
        assert during.run_epoch == before.run_epoch

        ledger.reconcile_release.set()
        run_events = await run_task
        interrupt_events = await interrupt_task
        durable = await store.load_events(session_id)
        assert EventType.SESSION_INTERRUPTED in {event.type for event in run_events}
        assert [event.type for event in interrupt_events] == [EventType.SESSION_INTERRUPTED]
        assert sum(event.type is EventType.BUDGET_RECONCILED for event in durable) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "crash_after",
    [
        EventType.PROVIDER_OPERATION_CANCEL_REQUESTED,
        EventType.PROVIDER_OPERATION_CANCEL_RESOLVED,
    ],
)
def test_expired_cancellation_claim_allows_worker_loss_takeover(
    crash_after: EventType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cancellation_owner,
        "_PROVIDER_OPERATION_CANCELLATION_CLAIM_LEASE",
        timedelta(seconds=120),
    )
    monkeypatch.setattr(
        cancellation_owner,
        "_PROVIDER_OPERATION_CANCELLATION_CLAIM_HEARTBEAT_SECONDS",
        60.0,
    )

    async def scenario() -> None:
        def fixed_clock() -> datetime:
            return datetime(2020, 1, 1, tzinfo=UTC)

        store_now = [datetime(2026, 1, 1, tzinfo=UTC)]
        store = _CrashAfterCancellationEventStore(
            crash_after,
            ownership_clock=lambda: store_now[0],
        )
        session_id = f"expired-cancellation-claim-{crash_after.value}"
        if crash_after is EventType.PROVIDER_OPERATION_CANCEL_RESOLVED:
            provider = _CancellableBudgetedOfflineOperationProvider()
            ledger = InMemoryBudgetLedger(reservation_ttl_seconds=None)
            app = CayuApp(
                session_store=store,
                budget_ledger=ledger,
                budget_policy=_budget_policy(provider.name),
                clock=fixed_clock,
                enable_logging=False,
            )
        else:
            provider = _CancellableOfflineOperationProvider()
            app = CayuApp(
                session_store=store,
                clock=fixed_clock,
                enable_logging=False,
            )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        if crash_after is EventType.PROVIDER_OPERATION_CANCEL_RESOLVED:
            with pytest.raises(_SimulatedProcessLoss):
                async for _event in app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id=session_id,
                        messages=[Message.text("user", "lose worker before cancellation")],
                    )
                ):
                    pass
        else:
            await _stage_offline_operation(
                store,
                session_id=session_id,
                provider=provider,
                started_at=fixed_clock(),
            )

        with pytest.raises(_SimulatedProcessLoss):
            async for _event in app.interrupt_session(
                InterruptSessionRequest(
                    session_id=session_id,
                    reason="simulate process loss under cancellation ownership",
                )
            ):
                pass

        store_now[0] += timedelta(seconds=240)
        recovery = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        assert recovery.status is SessionStatus.INTERRUPTED
        current = await store.load(session_id)
        assert current is not None
        assert current.status is SessionStatus.INTERRUPTED
        checkpoint = await store.load_checkpoint(session_id)
        assert checkpoint is not None
        assert "__cayu_provider_operation_cancellation_claim_v1__" not in checkpoint
        expected_cancel_calls = (
            1 if crash_after is EventType.PROVIDER_OPERATION_CANCEL_RESOLVED else 0
        )
        assert provider.adapter.cancel_calls == [provider.adapter.state] * expected_cancel_calls
        if crash_after is EventType.PROVIDER_OPERATION_CANCEL_RESOLVED:
            durable = await store.load_events(session_id)
            assert sum(event.type is EventType.BUDGET_RECONCILED for event in durable) == 1
            inspection = await inspect_provider_operation(store, session_id)
            assert inspection.accounting_status is ProviderOperationAccountingStatus.SETTLED

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "initial_status",
    [ProviderOperationStatus.QUEUED, ProviderOperationStatus.IN_PROGRESS],
)
@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_pending_operation_later_completes_without_losing_publication_eligibility(
    initial_status: ProviderOperationStatus,
    store_kind: str,
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        store = (
            InMemorySessionStore()
            if store_kind == "memory"
            else SQLiteSessionStore(tmp_path / f"{initial_status.value}.sqlite3")
        )
        await assert_pending_provider_operation_later_completes(
            store,
            initial_status=initial_status,
        )
        if isinstance(store, SQLiteSessionStore):
            await store.close()

    asyncio.run(scenario())


def test_recovery_rejects_an_operation_after_provider_output_was_accepted() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = _OfflineOperationProvider(ProviderOperationStatus.COMPLETED)
        await _stage_offline_operation(
            store,
            session_id="offline-partial-output",
            provider=provider,
        )
        await store.append_events(
            "offline-partial-output",
            [
                Event(
                    type=EventType.MODEL_TEXT_DELTA,
                    session_id="offline-partial-output",
                    agent_name="assistant",
                    payload={
                        "delta": "already accepted",
                        "model_step_id": "mstep_" + "a" * 32,
                        "model_attempt_id": "matt_" + "b" * 32,
                    },
                )
            ],
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        with pytest.raises(ModelCompletionManualRecoveryRequired):
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id="offline-partial-output",
                    inactive_for_seconds=0,
                )
            )

        assert provider.adapter.retrieve_calls == []
        assert await store.load_transcript("offline-partial-output") == [
            Message.text("user", "finish this while no worker is attached")
        ]

    asyncio.run(scenario())


def test_offline_recovery_preserves_request_billing_identity() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        identity = BillingIdentity(
            provider_name="offline-operation",
            resource_id="offline-model",
            request_evidence={"region": "us-test-1"},
        )
        provider = _IdentityAwareOfflineProvider(identity)
        context = ModelCompletionRecoveryContext(
            billing_identity=identity,
        )
        await _stage_offline_operation(
            store,
            session_id="offline-billing-identity",
            provider=provider,
            recovery_context=context.model_dump(mode="json"),
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id="offline-billing-identity",
                inactive_for_seconds=0,
            )
        )

        completed = next(
            event
            for event in await store.load_events("offline-billing-identity")
            if event.type is EventType.MODEL_COMPLETED
        )
        assert completed.payload["billing_identity"] == identity.model_dump(mode="json")

    asyncio.run(scenario())


def test_offline_recovery_honors_hidden_thinking_transcript_policy() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = _OfflineOperationProvider(
            ProviderOperationStatus.COMPLETED,
            events=(
                ModelStreamEvent.thinking("private reasoning"),
                ModelStreamEvent.text_delta("public answer"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ),
        )
        context = ModelCompletionRecoveryContext(
            thinking=ThinkingConfig(include_in_transcript=False),
        )
        await _stage_offline_operation(
            store,
            session_id="offline-hidden-thinking",
            provider=provider,
            recovery_context=context.model_dump(mode="json"),
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id="offline-hidden-thinking",
                inactive_for_seconds=0,
            )
        )

        assistant = (await store.load_transcript("offline-hidden-thinking"))[1]
        assert not any(isinstance(part, ThinkingPart) for part in assistant.content)
        assert assistant.content[0].text == "public answer"

    asyncio.run(scenario())


def test_offline_recovery_accepts_hidden_thinking_only_completion() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = _OfflineOperationProvider(
            ProviderOperationStatus.COMPLETED,
            events=(
                ModelStreamEvent.thinking("private reasoning"),
                ModelStreamEvent.completed({"finish_reason": "length"}),
            ),
        )
        context = ModelCompletionRecoveryContext(
            thinking=ThinkingConfig(include_in_transcript=False),
        )
        session_id = "offline-hidden-thinking-only"
        user_message = await _stage_offline_operation(
            store,
            session_id=session_id,
            provider=provider,
            recovery_context=context.model_dump(mode="json"),
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )
        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=session_id)
        )

        assert provider.adapter.start_calls == 0
        assert provider.adapter.retrieve_calls == [provider.adapter.state]
        assert await store.load_transcript(session_id) == [user_message]
        events = await store.load_events(session_id)
        completed_events = [event for event in events if event.type is EventType.MODEL_COMPLETED]
        assert len(completed_events) == 1
        assert completed_events[0].payload["transcript_cursor"] == 1
        assert await store.load_active_model_completion_stage(session_id) is None
        inspection = await inspect_provider_operation(store, session_id)
        assert inspection.status is ProviderOperationInspectionStatus.PROVIDER_OPERATION_RECONCILED

    asyncio.run(scenario())


def test_offline_tool_call_recovery_rejects_missing_exposure_authority() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = _OfflineOperationProvider(
            ProviderOperationStatus.COMPLETED,
            events=(
                ModelStreamEvent.tool_call(
                    id="unfrozen-tool-call",
                    name="lookup",
                    arguments={"query": "must remain quarantined"},
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ),
        )
        tool = _RecordingLookupTool()
        session_id = "offline-missing-tool-exposure"
        user_message = await _stage_offline_operation(
            store,
            session_id=session_id,
            provider=provider,
            tools=(tool,),
            include_tool_exposure=False,
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[tool],
        )

        with pytest.raises(
            ProviderOperationEvidenceError,
            match="no durable tool-exposure authority",
        ):
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )

        assert tool.calls == []
        assert await store.load_transcript(session_id) == [user_message]
        assert await store.load_active_model_completion_stage(session_id) is not None

    asyncio.run(scenario())


def test_offline_recovery_restores_structured_output_tool_contract() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = _OfflineOperationProvider(
            ProviderOperationStatus.COMPLETED,
            events=(
                ModelStreamEvent.tool_call(
                    id="structured-output-call",
                    name=STRUCTURED_OUTPUT_TOOL_NAME,
                    arguments={"output": {"answer": "recovered"}},
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ),
        )
        spec = StructuredOutputSpec(
            name="answer",
            json_schema={
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
                "additionalProperties": False,
            },
        )
        context = ModelCompletionRecoveryContext(
            request_metadata={"traceparent": "00-" + "1" * 32 + "-" + "2" * 16 + "-01"},
            structured_output=spec,
            max_steps=3,
            limits=RunLimits(max_tool_calls=2),
            retry_policy=RetryPolicy(max_attempts=2),
            structured_output_attempt=1,
        )
        await _stage_offline_operation(
            store,
            session_id="offline-structured-output",
            provider=provider,
            recovery_context=context.model_dump(mode="json"),
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        result = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id="offline-structured-output",
                inactive_for_seconds=0,
            )
        )

        event_types = {event.type for event in result.events}
        assert EventType.STRUCTURED_OUTPUT_VALIDATING in event_types
        assert EventType.STRUCTURED_OUTPUT_VALIDATED in event_types
        assert EventType.TOOL_CALL_STARTED not in event_types

    asyncio.run(scenario())


_CHECKED_SPEC = StructuredOutputSpec(
    json_schema={
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    },
    check="cited",
)


def _broken_check(_output):
    raise ZeroDivisionError("division by zero")


async def _lose_a_budgeted_call(
    check,
    *,
    answer,
    cancellable=False,
    task_store=None,
    task=None,
    spec=_CHECKED_SPEC,
    labels=None,
):
    """Run a priced background call, lose its worker, then let the provider finish it."""

    provider = (
        _CancellableBudgetedOfflineOperationProvider()
        if cancellable
        else _BudgetedOfflineOperationProvider()
    )
    ledger = InMemoryBudgetLedger(reservation_ttl_seconds=None)
    store = InMemorySessionStore()

    def application(*, registered=True) -> CayuApp:
        app = CayuApp(
            session_store=store,
            task_store=task_store,
            budget_ledger=ledger,
            budget_policy=_budget_policy(provider.name),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        if registered:
            app.register_structured_output_check(
                "cited", check, with_context=spec.check_argument is not None
            )
        return app

    with pytest.raises(_SimulatedProcessLoss):
        async for _event in application().run(
            RunRequest(
                agent_name="assistant",
                session_id="checked",
                messages=[Message.text("user", "answer with a citation")],
                structured_output=spec,
                labels=labels or {},
                **(
                    {}
                    if task is None
                    else {
                        "task_id": task.id,
                        "task_worker_id": task.worker_id,
                        "task_lease_expires_at": task.lease_expires_at,
                    }
                ),
            )
        ):
            pass
    provider.adapter.events = (
        ModelStreamEvent.tool_call(
            id="final", name=STRUCTURED_OUTPUT_TOOL_NAME, arguments={"output": answer}
        ),
        ModelStreamEvent.completed(
            {
                "finish_reason": "tool_calls",
                "usage": {"input_tokens": 3, "output_tokens": 4},
            }
        ),
    )
    provider.adapter.status = ProviderOperationStatus.COMPLETED
    stage = await store.load_active_model_completion_stage("checked")
    assert stage is not None
    [reservation_id] = stage.stage.reservation_ids
    return application, store, ledger, reservation_id


_RECOVER_CHECKED = IncompleteSessionRecoveryRequest(session_id="checked", inactive_for_seconds=0)


def test_recovery_settles_every_verdict_as_it_settles_a_schema_failure() -> None:
    """A check that refuses or breaks changes what is recorded, never how it is settled."""

    async def settle(check, answer):
        application, store, ledger, reservation_id = await _lose_a_budgeted_call(
            check, answer=answer
        )
        app = application()
        result = await app.recover_incomplete_session(_RECOVER_CHECKED)
        again = await app.recover_incomplete_session(_RECOVER_CHECKED)
        session = await store.load("checked")
        assert session is not None
        assert await store.load_active_model_completion_stage("checked") is None
        reservation = await ledger.load_reservation(reservation_id)
        events = await store.load_events("checked")
        [failed] = [e for e in events if e.type is EventType.STRUCTURED_OUTPUT_FAILED]
        return failed.payload["errors"][0]["message"], {
            "session": session.status,
            "actions": (result.actions, again.actions),
            "events": [event.type for event in events],
            "reservation": (reservation.status, reservation.actual_amount),
        }

    async def scenario() -> None:
        invalid, expected = await settle(lambda _output: None, {"wrong": "shape"})
        refused, refused_state = await settle(lambda _output: "cites nothing", {"answer": "x"})
        broken, broken_state = await settle(_broken_check, {"answer": "x"})

        assert "required property" in invalid
        assert refused == "cites nothing"
        assert broken == "Structured output check cited failed (ZeroDivisionError)."
        assert refused_state == expected
        assert broken_state == expected
        # The paid call is priced, not left reserved, and the session isn't left running.
        assert expected["reservation"][0] == "reconciled"
        assert expected["reservation"][1] == Decimal("0.000011")
        assert expected["session"] is SessionStatus.INTERRUPTED
        assert EventType.STRUCTURED_OUTPUT_RETRY not in expected["events"]

    asyncio.run(scenario())


def test_recovery_checks_a_background_answer_against_the_stored_argument() -> None:
    async def scenario() -> None:
        seen = []

        def check(output, context):
            seen.append((output, context.session_id, context.labels, context.argument))

        application, store, _ledger, _reservation = await _lose_a_budgeted_call(
            check,
            answer={"answer": "x"},
            spec=_CHECKED_SPEC.model_copy(update={"check_argument": {"question": "q-1"}}),
            labels={"team": "billing"},
        )
        assert seen == []
        await application().recover_incomplete_session(_RECOVER_CHECKED)
        assert seen == [({"answer": "x"}, "checked", {"team": "billing"}, {"question": "q-1"})]
        events = await store.load_events("checked")
        assert EventType.STRUCTURED_OUTPUT_VALIDATED in {event.type for event in events}

    asyncio.run(scenario())


def test_a_broken_check_hands_an_expired_workers_task_to_the_next_one() -> None:
    from cayu.tasks import run_task_worker

    async def scenario() -> None:
        now = [datetime.now(UTC)]
        tasks = InMemoryTaskStore(ownership_clock=lambda: now[0])
        await tasks.create_task(TaskCreate(task_id="checked-task", type="job"))
        task = await tasks.claim_task("lost-worker", lease_seconds=30)
        assert task is not None
        application, _store, _ledger, _reservation = await _lose_a_budgeted_call(
            _broken_check, answer={"answer": "x"}, task_store=tasks, task=task
        )
        app = application()
        await app.recover_incomplete_session(_RECOVER_CHECKED)
        held = await tasks.load_task("checked-task")
        assert held is not None and held.worker_id == "lost-worker"

        now[0] += timedelta(minutes=5)
        continued = []

        async def fresh(_app, task, _worker_id):
            raise AssertionError(f"{task.id} already has a session")

        async def continuation(_app, task, worker_id):
            continued.append((task.id, task.session_id, worker_id))

        await run_task_worker(
            app,
            tasks,
            fresh,
            worker_id="next-worker",
            max_tasks=1,
            poll_interval_s=0.01,
            recovered_interrupted_task_handler=continuation,
        )
        assert continued == [("checked-task", "checked", "next-worker")]

    asyncio.run(asyncio.wait_for(scenario(), 60))


def test_recovery_leaves_the_answer_for_a_process_that_has_the_check() -> None:
    async def scenario() -> None:
        application, store, _ledger, _reservation = await _lose_a_budgeted_call(
            lambda _output: None, answer={"answer": "x"}
        )
        before = await store.load("checked")
        recorded = [event.id for event in await store.load_events("checked")]
        with pytest.raises(ValueError, match="not registered: cited"):
            await application(registered=False).recover_incomplete_session(_RECOVER_CHECKED)
        # Refused before it fenced the session or asked the provider.
        assert await store.load("checked") == before
        assert [event.id for event in await store.load_events("checked")] == recorded

        result = await application().recover_incomplete_session(_RECOVER_CHECKED)
        assert EventType.STRUCTURED_OUTPUT_VALIDATED in {event.type for event in result.events}

    asyncio.run(scenario())


def test_interrupting_does_not_need_the_check() -> None:
    """The provider finished before it could be cancelled, in a process without the check."""

    async def scenario() -> None:
        application, store, ledger, reservation_id = await _lose_a_budgeted_call(
            lambda _output: None, answer={"answer": "x"}, cancellable=True
        )
        app = application(registered=False)
        provider = app.get_provider(_CancellableBudgetedOfflineOperationProvider.name)

        async def already_completed(state):
            return ProviderOperationSnapshot(state=state, status=ProviderOperationStatus.COMPLETED)

        provider.adapter.cancel = already_completed
        async for _event in app.interrupt_session(
            InterruptSessionRequest(session_id="checked", reason="stop")
        ):
            pass
        await app.recover_incomplete_session(_RECOVER_CHECKED)
        session = await store.load("checked")
        assert session is not None and session.status is SessionStatus.INTERRUPTED
        assert (await ledger.load_reservation(reservation_id)).status == "reconciled"
        [failed] = [
            event
            for event in await store.load_events("checked")
            if event.type is EventType.STRUCTURED_OUTPUT_FAILED
        ]
        assert "not registered in this process" in failed.payload["errors"][0]["message"]

    asyncio.run(scenario())


def test_offline_recovery_preserves_an_ordinary_tool_call_during_structured_output() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = _OfflineOperationProvider(
            ProviderOperationStatus.COMPLETED,
            events=(
                ModelStreamEvent.tool_call(
                    id="ordinary-tool-call",
                    name="lookup",
                    arguments={"query": "recovered"},
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ),
        )
        spec = StructuredOutputSpec(
            name="answer",
            json_schema={
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
                "additionalProperties": False,
            },
            max_retries=1,
        )
        context = ModelCompletionRecoveryContext(
            structured_output=spec,
            structured_output_attempt=2,
        )
        session_id = "offline-structured-output-ordinary-tool"
        await _stage_offline_operation(
            store,
            session_id=session_id,
            provider=provider,
            recovery_context=context.model_dump(mode="json"),
            tools=(_LookupTool(),),
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[_LookupTool()],
            tool_policy=AllowAllToolPolicy(),
        )

        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=session_id,
                inactive_for_seconds=0,
            )
        )

        events = await store.load_events(session_id)
        completed = next(event for event in events if event.type is EventType.MODEL_COMPLETED)
        assert completed.payload["step_classification"]["type"] == "continue"
        assert EventType.STRUCTURED_OUTPUT_VALIDATING not in {event.type for event in events}
        stage = await store.load_model_completion_stage(
            session_id,
            "mstep_" + "a" * 32 + ":dispatch:0",
        )
        assert stage is not None
        assert stage.publication is not None
        pending_operation = next(
            operation
            for operation in stage.publication.mutation.operations
            if operation.key == "pending_tool_round"
        )
        assert pending_operation.value["structured_output_retries"] == 1
        checkpoint = await store.load_checkpoint(session_id)
        assert checkpoint is not None
        checkpoint.pop("pending_tool_approval")
        pending_round = checkpoint["pending_tool_round"]
        pending_round["policy_state"] = "planned"
        pending_round["policy_context_version"] = 1
        for call in pending_round["tool_calls"]:
            call["policy_evidence"] = "authoritative"
            call["policy_decision"] = "allow"
        await store.checkpoint(session_id, checkpoint)

        provider.adapter.start_events = (
            ModelStreamEvent.tool_call(
                id="invalid-finalizer-after-ordinary-tool",
                name=STRUCTURED_OUTPUT_TOOL_NAME,
                arguments={"output": {"wrong": "value"}},
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        )
        resumed_events = [
            event
            async for event in app.resume(
                ResumeRequest(
                    session_id=session_id,
                    messages=[Message.text("user", "continue")],
                    structured_output=spec,
                    max_steps=context.max_steps,
                )
            )
        ]
        failed = [
            event for event in resumed_events if event.type is EventType.STRUCTURED_OUTPUT_FAILED
        ]
        assert [event.payload["attempt"] for event in failed] == [2]
        assert EventType.STRUCTURED_OUTPUT_RETRY not in {event.type for event in resumed_events}
        assert provider.adapter.start_calls == 1

    asyncio.run(scenario())


def test_queued_operation_remains_recoverable_without_redispatch() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = _OfflineOperationProvider(ProviderOperationStatus.QUEUED)
        user_message = await _stage_offline_operation(
            store,
            session_id="offline-queued",
            provider=provider,
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id="offline-queued",
                inactive_for_seconds=0,
            )
        )
        for _ in range(4):
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id="offline-queued")
            )

        assert provider.adapter.start_calls == 0
        assert provider.adapter.retrieve_calls == [provider.adapter.state] * 5
        assert await store.load_transcript("offline-queued") == [user_message]
        assert await store.load_active_model_completion_stage("offline-queued") is not None
        inspection = await inspect_provider_operation(store, "offline-queued")
        assert inspection.status is ProviderOperationInspectionStatus.RECONNECT_SCHEDULED

    asyncio.run(scenario())


def test_resume_retrieves_queued_operation_then_relinquishes_run_fence() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = _OfflineOperationProvider(ProviderOperationStatus.QUEUED)
        await _stage_offline_operation(
            store,
            session_id="resume-offline-queued",
            provider=provider,
        )
        await store.update_status("resume-offline-queued", SessionStatus.INTERRUPTED)
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        events = [
            event
            async for event in app.resume(
                ResumeRequest(
                    session_id="resume-offline-queued",
                    messages=[Message.text("user", "continue when the operation finishes")],
                    max_steps=ModelCompletionRecoveryContext().max_steps,
                )
            )
        ]

        assert provider.adapter.start_calls == 0
        assert provider.adapter.retrieve_calls == [provider.adapter.state]
        assert EventType.SESSION_FAILED not in {event.type for event in events}
        assert EventType.PROVIDER_OPERATION_RECONNECT_STARTED in {event.type for event in events}
        persisted = await store.load("resume-offline-queued")
        assert persisted is not None
        assert persisted.status is SessionStatus.INTERRUPTED
        assert await store.load_active_model_completion_stage("resume-offline-queued") is not None

    asyncio.run(scenario())


def test_competing_offline_recovery_workers_converge_on_one_completion() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = _OfflineOperationProvider(ProviderOperationStatus.COMPLETED)
        await _stage_offline_operation(
            store,
            session_id="competing-offline-recovery",
            provider=provider,
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        request = IncompleteSessionRecoveryRequest(
            session_id="competing-offline-recovery",
            inactive_for_seconds=0,
        )

        await asyncio.gather(
            app.recover_incomplete_session(request),
            app.recover_incomplete_session(request),
        )

        assert provider.adapter.start_calls == 0
        assert provider.adapter.retrieve_calls == [provider.adapter.state]
        events = await store.load_events("competing-offline-recovery")
        assert sum(event.type is EventType.MODEL_COMPLETED for event in events) == 1
        assert len(await store.load_transcript("competing-offline-recovery")) == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("task_store_kind", ["memory", "sqlite"])
@pytest.mark.parametrize("worker_owned", [False, True])
def test_deadline_failed_task_allows_provider_failure_settlement_only(
    task_store_kind, worker_owned, tmp_path
):
    from cayu.deadlines import ExecutionDeadline
    from cayu.tasks import run_task_worker

    class PendingAdapter(_BudgetedOfflineOperationAdapter):
        async def start(self, request):
            self.start_calls += 1
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    async def scenario():
        store = (
            InMemoryTaskStore()
            if task_store_kind == "memory"
            else SQLiteTaskStore(tmp_path / "deadline-provider.db")
        )
        provider = _OfflineOperationProvider(ProviderOperationStatus.IN_PROGRESS)
        provider.adapter = PendingAdapter()
        ledger = InMemoryBudgetLedger(reservation_ttl_seconds=None)
        app = CayuApp(
            task_store=store,
            budget_policy=_budget_policy(provider.name),
            budget_ledger=ledger,
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="worker", model="fake-model"))
        task = await store.create_task(TaskCreate(type="job"))

        async def handler(app, task, worker_id=None):
            async for _ in app.run(
                RunRequest(
                    agent_name="worker",
                    session_id="deadline-provider",
                    task_id=task.id,
                    task_worker_id=worker_id,
                    task_lease_expires_at=task.lease_expires_at,
                    messages=[Message.text("user", "start")],
                    execution_deadline=ExecutionDeadline.after(5),
                )
            ):
                pass

        try:
            if worker_owned:
                await run_task_worker(app, store, handler, worker_id="original", max_tasks=1)
            else:
                await handler(app, task)
            failed = await store.load_task(task.id)
            assert failed.status is TaskStatus.FAILED
            assert failed.error["error"] == "ExecutionDeadlineExceeded"
            session = await app.session_store.load("deadline-provider")
            stage = await app.session_store.load_active_model_completion_stage(session.id)
            assert stage is not None and stage.stage.reservation_ids
            [reservation_id] = stage.stage.reservation_ids
            request = ProviderOperationResolutionRequest(
                session_id=session.id,
                stage_id=stage.stage.stage_id,
                expected_run_epoch=session.run_epoch,
                task_worker_id="original" if worker_owned else None,
                action=ProviderOperationResolutionAction.FAIL,
                reason="settle the expired run without replacement work",
            )
            with pytest.raises(TaskClaimLost):
                _ = [
                    e
                    async for e in app.resolve_provider_operation(
                        request.model_copy(
                            update={"action": ProviderOperationResolutionAction.FALLBACK_RETRY}
                        )
                    )
                ]
            events = [e async for e in app.resolve_provider_operation(request)]
            assert events[-1].type is EventType.SESSION_FAILED
            assert provider.adapter.start_calls == 1
            assert await store.load_task(task.id) == failed
            assert (await ledger.load_reservation(reservation_id)).status == "reconciled"
            replay = [e async for e in app.resolve_provider_operation(request)]
            assert [e.type for e in replay] == [EventType.PROVIDER_OPERATION_RESOLVED]
            if worker_owned:
                with pytest.raises(TaskClaimLost):
                    _ = [
                        e
                        async for e in app.resolve_provider_operation(
                            request.model_copy(update={"task_worker_id": "foreign"})
                        )
                    ]
        finally:
            if task_store_kind == "sqlite":
                await store.close()

    asyncio.run(scenario())


def test_native_offline_recovery_preserves_manual_reconciliation_boundary() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = _OfflineOperationProvider(
            ProviderOperationStatus.COMPLETED,
            events=(
                ModelStreamEvent.text_delta('{"answer":"recovered"}'),
                ModelStreamEvent.completed(),
            ),
        )
        context = ModelCompletionRecoveryContext(
            structured_output=StructuredOutputSpec(
                name="answer", strategy="native", json_schema={"type": "object"}
            )
        )
        await _stage_offline_operation(
            store,
            session_id="offline-native-boundary",
            provider=provider,
            recovery_context=context.model_dump(mode="json"),
        )
        before = await store.load_transcript("offline-native-boundary")
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        with pytest.raises(
            ProviderOperationEvidenceError,
            match="native structured output requires manual reconciliation",
        ):
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id="offline-native-boundary", inactive_for_seconds=0
                )
            )
        assert await store.load_transcript("offline-native-boundary") == before
        assert await store.load_active_model_completion_stage("offline-native-boundary") is not None

    asyncio.run(scenario())
