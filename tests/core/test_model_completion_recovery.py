from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import pytest
from tests.core._execution_profile_fixtures import (
    create_admitted_session,
    versioned_test_provider_identity,
)

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.approvals.tools import (
    PendingToolApproval,
    PendingToolCallApproval,
    ToolApprovalDecision,
    ToolApprovalRequest,
)
from cayu.approvals.user_input import PendingUserInput
from cayu.budgets.base import (
    BudgetLimit,
    BudgetReservation,
    BudgetReservationRecoveryContext,
    InMemoryBudgetLedger,
    InMemoryBudgetStore,
    budget_reservation_authority_sha256,
    budget_settlement_id,
)
from cayu.budgets.pricing import ModelPrice, PriceBook
from cayu.budgets.run_limits import RunLimits
from cayu.configuration import DEFAULT_MAX_STEPS
from cayu.events import Event, EventType
from cayu.execution_units import ModelAttemptIdentity, ToolRoundIdentity
from cayu.messages import Message, ToolCallPart, ToolResultPart
from cayu.providers.base import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime import _execution_profile_admission as execution_profile_admission
from cayu.runtime import _execution_profile_continuation as execution_profile_continuation
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime import _session_finalization as session_finalization_module
from cayu.runtime import _tool_execution as tool_execution
from cayu.runtime import _tool_round_publication as tool_round_publication
from cayu.runtime import _tool_round_recovery as tool_round_recovery
from cayu.runtime import _transcript as transcript_helpers
from cayu.runtime._event_projection import PRIVATE_EVENT_AUTHORITY, public_event_id
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._model_completion_contracts import (
    ModelCompletionManualRecoveryRequired,
    ModelCompletionRecoveryContext,
)
from cayu.runtime._model_step_executor import reconstruct_assistant_step_result
from cayu.runtime.build_provenance import current_runtime_build_provenance
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.execution_profiles import ExecutionProfileIdentity, ExecutionProfileMismatchError
from cayu.sessions import _model_completion_publication as model_completion_publication
from cayu.sessions import _pending_approval_reader as pending_approval_reader
from cayu.sessions import _pending_tool_round as pending_rounds
from cayu.sessions import _pending_tool_round_reader as pending_round_reader
from cayu.sessions._checkpoint_mutations import (
    RuntimePublicationMutation,
    runtime_publication_checkpoint_mutation,
)
from cayu.sessions._model_completion_publication import ModelCompletionStageDisposition
from cayu.sessions._model_stage import (
    ModelCompletionManualRecoveryRequest,
    ModelCompletionStage,
    ModelCompletionStageRequest,
)
from cayu.sessions._runtime_publication import RuntimePublicationRequest
from cayu.sessions.checkpoints import (
    CHECKPOINT_SCHEMA_VERSION_KEY,
    CURRENT_CHECKPOINT_SCHEMA_VERSION,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
    RecoveryBlockerCode,
    RecoveryDecision,
    RecoveryExecutionRequest,
    RecoveryItemExecutionStatus,
    RecoveryPlanAction,
    RecoveryPlanRequest,
    RecoveryPlanSelection,
)
from cayu.sessions.requests import ResumeRequest, RunRequest
from cayu.storage.budget_ledger import SQLiteBudgetLedger
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.base import Tool, ToolContext, ToolResult, ToolSpec
from cayu.tools.exposure import (
    ResolvedToolExposureAuthority,
    ToolCapabilityCeiling,
    resolved_tool_exposure_authority,
)
from cayu.tools.user_input import UserInputTool


class _RecordingProvider(ModelProvider):
    name = "model-completion-recovery"

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return versioned_test_provider_identity(self)

    def __init__(self, responses: list[list[ModelStreamEvent]] | None = None) -> None:
        self._responses = [] if responses is None else responses
        self.requests: list[ModelRequest] = []

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        call_index = len(self.requests)
        self.requests.append(request)
        if call_index >= len(self._responses):
            raise AssertionError("Recovery must not redispatch the staged model completion.")
        for event in self._responses[call_index]:
            yield event


class _ChangedRecordingProvider(_RecordingProvider):
    """Same registration name with deliberately different behavior identity."""


class _LegacyTerminalModelCompletionMixin:
    """Persist terminal model material in its legacy v1 nested schema."""

    async def complete_model_completion_stage(
        self,
        session_id,
        *,
        stage_id,
        publication,
    ):
        operations = []
        for operation in publication.mutation.operations:
            if operation.action != "set" or type(operation.value) is not dict:
                operations.append(operation)
                continue
            legacy_value = dict(operation.value)
            if (
                operation.key
                == model_completion_publication.LAST_MODEL_STEP_PUBLICATION_CHECKPOINT_KEY
            ):
                legacy_value["schema_version"] = 1
                legacy_value.pop("assistant_message_deferred", None)
            elif operation.key == "pending_tool_round":
                legacy_value.pop("assistant_message_state", None)
                legacy_value.pop("quarantined_assistant_message", None)
                legacy_value.pop("assistant_publication", None)
            operations.append(operation.model_copy(update={"value": legacy_value}, deep=True))
        return await super().complete_model_completion_stage(
            session_id,
            stage_id=stage_id,
            publication=publication.model_copy(
                update={
                    "mutation": RuntimePublicationMutation(
                        operations=tuple(operations),
                    )
                },
                deep=True,
            ),
        )


class _LegacyTerminalModelCompletionStore(
    _LegacyTerminalModelCompletionMixin,
    InMemorySessionStore,
):
    invocation_lifecycle_command_version = 1
    pass


class _LegacyTerminalSQLiteModelCompletionStore(
    _LegacyTerminalModelCompletionMixin,
    SQLiteSessionStore,
):
    invocation_lifecycle_command_version = 1
    pass


class _NeverExecutedTool(Tool):
    spec = ToolSpec(
        name="echo",
        description="Echo one value.",
        input_schema={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        },
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests:model-completion-recovery:echo-tool",
            behavior_version="1",
            implementation_version="1",
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        del ctx, args
        self.calls += 1
        return ToolResult(content="must not execute during recovery")


def _test_tool(tool_name: str | None) -> Tool | None:
    if tool_name == _NeverExecutedTool.spec.name:
        return _NeverExecutedTool()
    if tool_name == UserInputTool.spec.name:
        return UserInputTool()
    if tool_name is not None:
        raise ValueError(f"Unsupported test tool: {tool_name}")
    return None


def _test_execution_profile(
    *,
    provider_name: str,
    tool_name: str | None = None,
    limits: RunLimits | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> ExecutionProfileIdentity:
    tool = _test_tool(tool_name)
    profile_app = CayuApp(enable_logging=False)
    profile_provider = _RecordingProvider()
    if profile_provider.name != provider_name:
        raise ValueError(f"Unsupported test provider: {provider_name}")
    profile_app.register_provider(profile_provider, default=True)
    profile_app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[] if tool is None else [tool],
    )
    return execution_profile_admission.resolve_execution_profile_identity(
        registered_agent=profile_app._agents["assistant"],
        runtime_name="cayu",
        runtime_version=execution_profile_continuation._runtime_version(),
        provider_name=provider_name,
        model="fake-model",
        durable_system_prompt=None,
        runtime_build_provenance=current_runtime_build_provenance(),
        redactor=profile_app._secret_redactor,
        process_identity=profile_app._execution_profile_process_identity,
        registered_provider=profile_app._provider_registry.registrations[provider_name],
        finalization=execution_profile_admission.model_finalization_material(
            max_steps=max_steps,
            limits=RunLimits() if limits is None else limits,
            retry_policy=profile_app._effective_retry_policy(None),
        ),
    )


def _test_tool_exposure_authority(tool_name: str) -> ResolvedToolExposureAuthority:
    app = CayuApp(enable_logging=False)
    tool = _test_tool(tool_name)
    if tool is None:
        raise AssertionError("Tool-exposure authority requires a test tool.")
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[tool],
    )
    exposure = app._agents["assistant"].all_registered_tool_exposure
    if exposure is None:
        raise AssertionError("Test agent did not freeze its registered tool exposure.")
    return resolved_tool_exposure_authority(exposure)


class _PromotionAcknowledgementLostStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.promotion_calls = 0
        self.lost_acknowledgement = False

    async def _promote_model_completion_stage_atomic(self, **kwargs):
        self.promotion_calls += 1
        result = await super()._promote_model_completion_stage_atomic(**kwargs)
        if not self.lost_acknowledgement and result.replayed is False:
            self.lost_acknowledgement = True
            raise ConnectionError("recovered model promotion acknowledgement lost")
        return result


class _FailMaterializationStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1

    def __init__(self, *, failures: int) -> None:
        super().__init__()
        self.remaining_materialization_failures = failures

    async def materialize_deferred_interaction_input(self, session_id: str, **kwargs) -> bool:
        if self.remaining_materialization_failures:
            self.remaining_materialization_failures -= 1
            raise OSError("process stopped before deferred input materialization")
        return await super().materialize_deferred_interaction_input(session_id, **kwargs)


class _FailApprovalCloseBeforeCommitStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.failed_close = False

    async def publish_runtime_publication(self, session_id: str, **kwargs):
        if not self.failed_close and kwargs["request"].kind == "approval-close":
            self.failed_close = True
            raise OSError("approval close failed before commit")
        return await super().publish_runtime_publication(session_id, **kwargs)


class _PauseCommittedApprovalCloseStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.close_committed = asyncio.Event()
        self.release_close_acknowledgement = asyncio.Event()
        self.paused_close = False

    async def publish_runtime_publication(self, session_id: str, **kwargs):
        result = await super().publish_runtime_publication(session_id, **kwargs)
        if not self.paused_close and kwargs["request"].kind == "approval-close":
            self.paused_close = True
            self.close_committed.set()
            await self.release_close_acknowledgement.wait()
        return result


class _FailResumeSetupTranscriptStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.fail_after_deferred_admission = False
        self._fail_next_transcript_load = False

    async def transition_status_and_checkpoint(self, session_id: str, **kwargs):
        transitioned = await super().transition_status_and_checkpoint(session_id, **kwargs)
        if self.fail_after_deferred_admission and kwargs.get("defer_interaction_source") is True:
            self.fail_after_deferred_admission = False
            self._fail_next_transcript_load = True
        return transitioned

    async def load_transcript_snapshot(self, session_id: str):
        if self._fail_next_transcript_load:
            self._fail_next_transcript_load = False
            raise OSError("resume setup transcript load failed")
        return await super().load_transcript_snapshot(session_id)


class _FailResumePromotionStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.promotion_failures = 0

    async def _promote_model_completion_stage_atomic(self, **kwargs):
        if self.promotion_failures:
            self.promotion_failures -= 1
            raise OSError("model-stage promotion failed before commit")
        return await super()._promote_model_completion_stage_atomic(**kwargs)


class _FailResumeCheckpointInspectionStore(_FailResumeSetupTranscriptStore):
    invocation_lifecycle_command_version = 1

    def __init__(self, *, failure_mode: str) -> None:
        super().__init__()
        self.failure_mode = failure_mode
        self._fail_next_checkpoint_inspection = False

    async def load_transcript_snapshot(self, session_id: str):
        try:
            return await super().load_transcript_snapshot(session_id)
        except OSError:
            self._fail_next_checkpoint_inspection = True
            raise

    async def load_checkpoint(self, session_id: str):
        checkpoint = await super().load_checkpoint(session_id)
        if not self._fail_next_checkpoint_inspection:
            return checkpoint
        self._fail_next_checkpoint_inspection = False
        if self.failure_mode == "read":
            raise OSError("resume failure checkpoint inspection failed")
        if self.failure_mode == "malformed":
            assert checkpoint is not None
            checkpoint["pending_tool_round"] = {"invalid": True}
            return checkpoint
        raise AssertionError(f"Unsupported failure mode: {self.failure_mode}")


@dataclass(frozen=True)
class _StagedCompletion:
    session: Session
    stage: ModelCompletionStage
    user_message: Message
    assistant_message: Message
    completion_event: Event
    pointer: model_completion_publication.ModelStepPublicationCheckpoint
    publication: RuntimePublicationRequest


def _register_runtime(
    store: InMemorySessionStore,
    provider: _RecordingProvider,
    *,
    tool: _NeverExecutedTool | None = None,
) -> CayuApp:
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[] if tool is None else [tool],
    )
    return app


async def _private_pending_approval(
    store: InMemorySessionStore,
    session_id: str,
) -> PendingToolApproval:
    pending = pending_approval_reader.pending_approval_from_checkpoint(
        await store.load_checkpoint(session_id)
    )
    assert pending is not None
    return pending


async def _stage_completed_model_boundary(
    store: InMemorySessionStore,
    *,
    session_id: str,
    provider_name: str,
    with_tool_call: bool = False,
    tool_arguments: dict | None = None,
    tool_name: str = "echo",
    tool_call_count: int = 1,
    usage: dict[str, int] | None = None,
    limits: RunLimits | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    pending_source_run_epoch: int | None = 1,
    retain_empty_prefix: bool = False,
    non_turn_classification: str | None = None,
    end_turn: bool | None = None,
) -> _StagedCompletion:
    user_message = Message.text("user", "complete this model step once")
    interaction_id = f"interaction-{session_id}"
    execution_profile = _test_execution_profile(
        provider_name=provider_name,
        tool_name=tool_name if with_tool_call else None,
        limits=limits,
        max_steps=max_steps,
    )
    admitted = await create_admitted_session(
        store,
        request=RunRequest(
            agent_name="assistant",
            session_id=session_id,
            messages=[user_message],
            max_steps=max_steps,
            limits=RunLimits() if limits is None else limits,
            tool_capability_ceiling=ToolCapabilityCeiling(
                tool_names=((tool_name,) if with_tool_call else ())
            ),
        ),
        provider_name=provider_name,
        model="fake-model",
        execution_profile=execution_profile,
        interaction_id=interaction_id,
    )
    running = admitted.session
    started_event = admitted.interaction_started_event

    if retain_empty_prefix:
        assert isinstance(store, SQLiteSessionStore)
        assert await store.compact_transcript(session_id, keep_last=0) == 1
        assert await store.load_transcript_cursor(session_id) == 1
        assert await store.load_transcript(session_id) == []

    source_cursor = 1
    model_attempt_identity = ModelAttemptIdentity(
        model_step_id=f"mstep_{'1' * 32}",
        model_attempt_id=f"matt_{'2' * 32}",
    )
    logical_step_id = model_attempt_identity.model_step_id
    stage_id = f"{logical_step_id}:dispatch:0"
    intent = {
        "schema_version": 1,
        "purpose": "assistant-turn",
        **model_attempt_identity.payload(),
        "logical_step_id": logical_step_id,
        "provider_name": provider_name,
        "requested_model": "fake-model",
        "source_transcript_cursor": source_cursor,
        "request_fingerprint": "0" * 64,
        "recovery_context": ModelCompletionRecoveryContext(
            max_steps=max_steps,
            execution_profile_fingerprint=execution_profile.fingerprint,
            tool_exposure=(_test_tool_exposure_authority(tool_name) if with_tool_call else None),
        ).model_dump(mode="json"),
    }
    await store.prepare_model_completion_stage(
        session_id,
        request=ModelCompletionStageRequest(
            stage_id=stage_id,
            logical_step_id=logical_step_id,
            dispatch_ordinal=0,
            purpose="assistant-turn",
            intent=intent,
            reservation_ids=(),
        ),
        expected_statuses={SessionStatus.RUNNING},
        expected_run_epoch=running.run_epoch,
        expected_transcript_cursor=source_cursor,
    )

    tool_round_id: str | None = None
    source_checkpoint = await store.load_checkpoint(session_id)
    assert source_checkpoint is not None
    target_checkpoint = dict(source_checkpoint)
    if with_tool_call:
        if not 1 <= tool_call_count <= 256:
            raise ValueError("tool_call_count must be between 1 and 256.")
        resolved_tool_arguments = (
            {"value": "recover me"} if tool_arguments is None else tool_arguments
        )
        tool_round_identity = ToolRoundIdentity(
            **model_attempt_identity.payload(),
            tool_round_id=f"tround_{'3' * 32}",
        )
        tool_calls = [
            runtime_records.ToolCallRequest(
                id=("call-recovered" if tool_call_count == 1 else f"call-recovered-{index:03d}"),
                name=tool_name,
                arguments=(
                    resolved_tool_arguments
                    if tool_call_count == 1
                    else {"value": f"recover me {index}"}
                ),
            )
            for index in range(tool_call_count)
        ]
        assistant_message = transcript_helpers.assistant_message_with_tool_round(
            Message.tool_call(
                calls=[
                    ToolCallPart(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        arguments=call.arguments,
                    )
                    for call in tool_calls
                ],
            ),
            tool_round_identity,
        )
        tool_round_id = tool_round_identity.tool_round_id
        target_checkpoint, _pending_round = tool_round_recovery.checkpoint_with_pending_tool_round(
            source_checkpoint,
            agent_name="assistant",
            environment_name=None,
            task_id=None,
            source_run_epoch=pending_source_run_epoch,
            tool_calls=tool_calls,
            policy_outcomes=None,
            structured_output=None,
            tool_round_identity=tool_round_identity,
            max_steps=max_steps,
            limits=RunLimits() if limits is None else limits,
            budget_limits=(),
            retry_policy=RetryPolicy(),
            source_model_step_id=logical_step_id,
            source_transcript_cursor=source_cursor,
            model_step=1,
        )
        classification = {
            "type": "continue",
            "reason": "assistant requested tool calls",
        }
    else:
        assistant_message = Message.text("assistant", "recovered authoritative answer")
        classification = {
            "type": "final",
            "reason": "assistant produced user-visible content",
        }

    if non_turn_classification is not None:
        assert not with_tool_call
        assert non_turn_classification in {"failed", "filtered", "invalid", "length"}
        classification = {"type": non_turn_classification, "reason": "non-turn completion"}
    elif end_turn is False and not with_tool_call:
        classification = {"type": "continue", "reason": "provider requested another model step"}
    message_published = non_turn_classification is None
    end_cursor = source_cursor + int(message_published)
    completion_event = Event(
        id=f"{session_id}:model-completed",
        type=EventType.MODEL_COMPLETED,
        session_id=session_id,
        interaction_id=interaction_id,
        agent_name="assistant",
        payload={
            **model_attempt_identity.payload(),
            **({} if tool_round_id is None else {"tool_round_id": tool_round_id}),
            "step": 1,
            "attempt": 1,
            "completion": {
                "finish_reason": "tool_calls" if with_tool_call else "stop",
                "raw_finish_reason": "tool_calls" if with_tool_call else "stop",
                "status": None,
                **({} if end_turn is None else {"end_turn": end_turn}),
            },
            **({} if usage is None else {"usage": dict(usage)}),
            "step_classification": classification,
            "transcript_cursor": end_cursor,
        },
    )
    pointer = model_completion_publication.ModelStepPublicationCheckpoint(
        logical_step_id=logical_step_id,
        stage_id=stage_id,
        source_transcript_cursor=source_cursor,
        transcript_end_cursor=end_cursor,
        completion_event_id=completion_event.id,
        classification=classification,
        assistant_message_published=message_published,
        tool_round_id=tool_round_id,
    )
    target_checkpoint[model_completion_publication.LAST_MODEL_STEP_PUBLICATION_CHECKPOINT_KEY] = (
        pointer.model_dump(mode="json")
    )
    publication = RuntimePublicationRequest(
        publication_id=logical_step_id,
        kind="model-step",
        interaction_id=interaction_id,
        intent=intent,
        mutation=runtime_publication_checkpoint_mutation(
            source_checkpoint,
            target_checkpoint,
        ),
        transcript_messages=(assistant_message,) if message_published else (),
        events=(completion_event,),
    )
    completed = await store.complete_model_completion_stage(
        session_id,
        stage_id=stage_id,
        publication=publication,
    )
    assert completed.stage.state == "completed"
    assert await store.load_active_model_completion_stage(session_id) is not None
    assert await store.load_transcript(session_id) == (
        [] if retain_empty_prefix else [user_message]
    )
    assert await store.load_events(session_id) == [started_event]
    return _StagedCompletion(
        session=running,
        stage=completed.stage,
        user_message=user_message,
        assistant_message=assistant_message,
        completion_event=completion_event,
        pointer=pointer,
        publication=publication,
    )


def test_model_completion_rejects_pending_round_without_source_run_epoch() -> None:
    async def run() -> None:
        with pytest.raises(ValueError, match="conflicting source run epoch"):
            await _stage_completed_model_boundary(
                InMemorySessionStore(),
                session_id="missing-pending-source-run-epoch",
                provider_name=_RecordingProvider.name,
                with_tool_call=True,
                pending_source_run_epoch=None,
            )

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("with_tool_call", [False, True])
def test_current_worker_promotes_v1_terminal_model_completion(
    with_tool_call: bool,
    backend: str,
    tmp_path: Path,
) -> None:
    async def run() -> None:
        raw_store = (
            _LegacyTerminalModelCompletionStore()
            if backend == "memory"
            else _LegacyTerminalSQLiteModelCompletionStore(
                tmp_path / f"legacy-terminal-{with_tool_call}.sqlite"
            )
        )
        provider = _RecordingProvider()
        tool = _NeverExecutedTool() if with_tool_call else None
        staged = await _stage_completed_model_boundary(
            raw_store,
            session_id=f"legacy-terminal-promotion-{with_tool_call}",
            provider_name=provider.name,
            with_tool_call=with_tool_call,
        )
        await raw_store.release_run_fence(staged.session.id)
        app = _register_runtime(raw_store, provider, tool=tool)

        recovery = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=staged.session.id)
        )

        assert provider.requests == []
        assert tool is None or tool.calls == 0
        assert await raw_store.load_transcript(staged.session.id) == [
            staged.user_message,
            staged.assistant_message,
        ]
        durable_events = await raw_store.load_events(staged.session.id)
        assert [event for event in durable_events if event.type is EventType.MODEL_COMPLETED] == [
            staged.completion_event
        ]
        checkpoint = await app._runtime_session_store.load_checkpoint(staged.session.id)
        assert checkpoint is not None
        assert checkpoint[CHECKPOINT_SCHEMA_VERSION_KEY] == CURRENT_CHECKPOINT_SCHEMA_VERSION
        pointer = checkpoint[
            model_completion_publication.LAST_MODEL_STEP_PUBLICATION_CHECKPOINT_KEY
        ]
        assert pointer["schema_version"] == 2
        assert pointer["assistant_message_deferred"] is False
        if with_tool_call:
            assert recovery.actions == (
                IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND,
                IncompleteSessionRecoveryAction.PENDING_APPROVAL,
            )
            pending_round = checkpoint["pending_tool_round"]
            assert pending_round["assistant_message_state"] == "published"
            assert pending_round["quarantined_assistant_message"] is None

    asyncio.run(run())


async def _stage_in_flight_model_boundary(
    store: InMemorySessionStore,
    *,
    session_id: str,
    provider_name: str,
    dispatched: bool = True,
    reservation_ids: tuple[str, ...] = ("reservation:ambiguous-dispatch",),
    budget_reservations: tuple[BudgetReservationRecoveryContext, ...] = (),
) -> tuple[Session, Message, ModelCompletionStage]:
    user_message = Message.text("user", "do not dispatch twice")
    interaction_id = f"interaction-{session_id}"
    execution_profile = _test_execution_profile(provider_name=provider_name)
    admitted = await create_admitted_session(
        store,
        request=RunRequest(
            agent_name="assistant",
            session_id=session_id,
            messages=[user_message],
            tool_capability_ceiling=ToolCapabilityCeiling(tool_names=()),
        ),
        provider_name=provider_name,
        model="fake-model",
        execution_profile=execution_profile,
        interaction_id=interaction_id,
    )
    running = admitted.session
    logical_step_id = f"mstep_{'4' * 32}"
    model_attempt_id = f"matt_{'5' * 32}"
    prepared = await store.prepare_model_completion_stage(
        session_id,
        request=ModelCompletionStageRequest(
            stage_id=f"{logical_step_id}:dispatch:0",
            logical_step_id=logical_step_id,
            dispatch_ordinal=0,
            intent={
                "schema_version": 1,
                "purpose": "assistant-turn",
                "logical_step_id": logical_step_id,
                "model_attempt_id": model_attempt_id,
                "interaction_id": interaction_id,
                "provider_name": provider_name,
                "requested_model": "fake-model",
                "source_transcript_cursor": 1,
                "request_fingerprint": "1" * 64,
                "recovery_context": ModelCompletionRecoveryContext(
                    max_steps=DEFAULT_MAX_STEPS,
                    interaction_id=interaction_id,
                    execution_profile_fingerprint=execution_profile.fingerprint,
                    budget_reservations=budget_reservations,
                ).model_dump(mode="json"),
            },
            reservation_ids=reservation_ids,
        ),
        expected_statuses={SessionStatus.RUNNING},
        expected_run_epoch=running.run_epoch,
        expected_transcript_cursor=1,
    )
    if dispatched:
        await store.mark_model_completion_stage_dispatched(
            session_id,
            stage=prepared.stage,
        )
    return running, user_message, prepared.stage


def test_manual_model_recovery_validates_context_before_budget_mutation() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = _RecordingProvider()
        running, _message, stage = await _stage_in_flight_model_boundary(
            store,
            session_id="model-recovery-validates-context-before-budget",
            provider_name=provider.name,
        )
        app = _register_runtime(store, provider)
        replacement = _ChangedRecordingProvider()
        replacement_app = CayuApp(enable_logging=False)
        replacement_app.register_provider(replacement, default=True)
        replacement_app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        app._provider_registry._providers[provider.name] = (
            replacement_app._provider_registry.registrations[provider.name]
        )

        budget_mutations = 0

        async def reject_budget_mutation(**_kwargs):
            nonlocal budget_mutations
            budget_mutations += 1
            raise AssertionError("budget mutation must follow context validation")

        app._run_limit_controller.reconcile_manual_model_completion_reservations = (
            reject_budget_mutation
        )
        with pytest.raises(ExecutionProfileMismatchError):
            await app.recover_model_completion_stage(
                ModelCompletionManualRecoveryRequest(
                    session_id=running.id,
                    stage_id=stage.stage_id,
                    expected_run_epoch=running.run_epoch,
                    terminal_status=SessionStatus.FAILED,
                )
            )

        assert budget_mutations == 0
        retained = await store.load_active_model_completion_stage(running.id)
        assert retained is not None and retained.stage == stage
        current = await store.load(running.id)
        assert current is not None and current.status is SessionStatus.RUNNING
        assert (
            await store.load_model_completion_stage_settlement(running.id, stage.stage_id) is None
        )

    asyncio.run(scenario())


@dataclass(frozen=True)
class _ReceiptlessPauseTail:
    store: InMemorySessionStore
    provider: _RecordingProvider
    staged: _StagedCompletion
    promoted_session: Session
    pause_id: str
    interruption_event: Event
    resume_event: Event
    started_events: tuple[Event, ...]
    terminal_events: tuple[Event, ...]
    tool_result_message: Message


async def _receiptless_pause_tail(
    *,
    pause_kind: str,
    session_id: str,
    tool_arguments: dict | None = None,
    tool_call_count: int = 1,
) -> _ReceiptlessPauseTail:
    store = InMemorySessionStore()
    provider = _RecordingProvider()
    tool_name = "echo" if pause_kind == "approval" else "ask_user"
    resolved_tool_arguments = (
        tool_arguments
        if tool_arguments is not None
        else ({"value": "recover me"} if pause_kind == "approval" else {"question": "Continue?"})
    )
    staged = await _stage_completed_model_boundary(
        store,
        session_id=session_id,
        provider_name=provider.name,
        with_tool_call=True,
        tool_arguments=resolved_tool_arguments,
        tool_name=tool_name,
        tool_call_count=tool_call_count,
    )
    promoted = await store.promote_model_completion_stage(
        staged.session.id,
        stage_id=staged.stage.stage_id,
        expected_run_epoch=staged.session.run_epoch,
    )
    checkpoint = await store.load_checkpoint(staged.session.id)
    assert checkpoint is not None
    checkpoint.pop("pending_tool_round")
    await store.checkpoint(staged.session.id, checkpoint)

    assistant_calls = tuple(
        part for part in staged.assistant_message.content if isinstance(part, ToolCallPart)
    )
    assert len(assistant_calls) == tool_call_count
    assistant_call = assistant_calls[0]
    identity = ToolRoundIdentity(
        model_step_id=assistant_call.model_step_id,
        model_attempt_id=assistant_call.model_attempt_id,
        tool_round_id=assistant_call.tool_round_id,
    )
    pause_id = f"{pause_kind}-pause-id"
    pause_payload = (
        {"approval_id": pause_id} if pause_kind == "approval" else {"input_id": pause_id}
    )
    resume_payload = {
        **identity.payload(),
        **pause_payload,
        "tool_call_id": assistant_call.tool_call_id,
    }
    if pause_kind == "approval":
        resume_payload["decision"] = "approve"
    else:
        resume_payload["interruption_type"] = "user_input_required"
    pending_calls = [
        PendingToolCallApproval(
            tool_call_id=call.tool_call_id,
            tool_name=call.tool_name,
            arguments=call.arguments,
        )
        for call in assistant_calls
    ]
    if pause_kind == "approval":
        pending_pause = PendingToolApproval(
            approval_id=pause_id,
            **identity.payload(),
            tool_call_id=assistant_call.tool_call_id,
            tool_name=assistant_call.tool_name,
            arguments=assistant_call.arguments,
            agent_name="assistant",
            publish_arguments=True,
            tool_calls=pending_calls,
        )
        approval_event_payload = pending_pause.model_dump(mode="json")
        approval_event_payload.pop("publish_arguments")
        interruption_payload = {
            **identity.payload(),
            "interruption_type": "tool_approval_required",
            "approval": approval_event_payload,
        }
    else:
        pending_pause = PendingUserInput(
            session_id=session_id,
            session_instance_id=promoted.session.instance_id,
            source_interaction_id=staged.completion_event.interaction_id,
            source_run_epoch=promoted.session.run_epoch,
            input_id=pause_id,
            **identity.payload(),
            tool_call_id=assistant_call.tool_call_id,
            tool_name=assistant_call.tool_name,
            question="Continue?",
            arguments=assistant_call.arguments,
            agent_name="assistant",
            execution_profile_fingerprint="e" * 64,
            tool_calls=pending_calls,
        )
        interruption_payload = {
            **identity.payload(),
            "interruption_type": "user_input_required",
            "user_input": pending_pause.model_dump(mode="json"),
        }
    interruption_event = Event(
        id=f"{session_id}:interrupted",
        type=EventType.SESSION_INTERRUPTED,
        session_id=session_id,
        agent_name="assistant",
        payload=interruption_payload,
    )
    resume_event = Event(
        id=f"{session_id}:resumed",
        type=EventType.SESSION_RESUMED,
        session_id=session_id,
        interaction_id=staged.completion_event.interaction_id,
        agent_name="assistant",
        payload=resume_payload,
    )
    started_events: list[Event] = []
    terminal_events: list[Event] = []
    outcomes: list[runtime_records.ToolCallOutcome] = []
    for index, call in enumerate(assistant_calls):
        idempotency_key = tool_execution.tool_idempotency_key(
            session_id=session_id,
            tool_round_id=identity.tool_round_id,
            tool_call_id=call.tool_call_id,
            approval_id=pause_id if pause_kind == "approval" else None,
            pause_id=pause_id if pause_kind == "user-input" else None,
        )
        started_events.append(
            Event(
                id=f"{session_id}:started:{index}",
                type=EventType.TOOL_CALL_STARTED,
                session_id=session_id,
                interaction_id=staged.completion_event.interaction_id,
                agent_name="assistant",
                tool_name=call.tool_name,
                payload={
                    **identity.payload(),
                    **pause_payload,
                    "tool_call_id": call.tool_call_id,
                    "idempotency_key": idempotency_key,
                    "arguments": call.arguments,
                },
            )
        )
        result = ToolResult(content=f"{pause_kind} continuation result {index}")
        terminal_events.append(
            Event(
                id=f"{session_id}:completed:{index}",
                type=EventType.TOOL_CALL_COMPLETED,
                session_id=session_id,
                interaction_id=staged.completion_event.interaction_id,
                agent_name="assistant",
                tool_name=call.tool_name,
                payload={
                    **identity.payload(),
                    **pause_payload,
                    "tool_call_id": call.tool_call_id,
                    "idempotency_key": idempotency_key,
                    "result": result.model_dump(mode="json"),
                },
            )
        )
        outcomes.append(
            runtime_records.ToolCallOutcome(
                call=runtime_records.ToolCallRequest(
                    id=call.tool_call_id,
                    name=call.tool_name,
                    arguments=call.arguments,
                ),
                result=result,
            )
        )
    tool_result_message = transcript_helpers.tool_result_messages(
        outcomes,
        tool_round_identity=identity,
    )[0]
    return _ReceiptlessPauseTail(
        store=store,
        provider=provider,
        staged=staged,
        promoted_session=promoted.session,
        pause_id=pause_id,
        interruption_event=interruption_event,
        resume_event=resume_event,
        started_events=tuple(started_events),
        terminal_events=tuple(terminal_events),
        tool_result_message=tool_result_message,
    )


@pytest.mark.parametrize("already_promoted", [False, True])
@pytest.mark.parametrize("with_tool_call", [False, True])
def test_model_reconciliation_retains_exact_detached_completed_stage(
    already_promoted, with_tool_call
) -> None:
    async def run():
        store = InMemorySessionStore()
        provider = _RecordingProvider()
        staged = await _stage_completed_model_boundary(
            store,
            session_id="model-recovery-owned-stage",
            provider_name=provider.name,
            with_tool_call=with_tool_call,
        )
        session = staged.session
        if already_promoted:
            publication = await store.promote_model_completion_stage(
                session.id,
                stage_id=staged.stage.stage_id,
                expected_run_epoch=session.run_epoch,
            )
            session = publication.session
        expected = await store.load_model_completion_stage(session.id, staged.stage.stage_id)
        app = _register_runtime(store, provider)
        result = await app._model_completion_recovery.reconcile_model_completion_boundary(session)
        assert result.state == ("already_promoted" if already_promoted else "promoted")
        assert result.completed_stage == expected
        assert result.completed_stage.publication.events == (result.completion_event,)
        assert result.completed_stage.logical_step_id == result.pointer.logical_step_id
        if with_tool_call:
            assert result.pending_tool_round.tool_round_id == result.pointer.tool_round_id
        else:
            assert result.pending_tool_round is None
        result.completed_stage.intent["caller-mutation"] = True
        result.completed_stage.publication.events[0].payload["caller-mutation"] = True
        assert (
            await store.load_model_completion_stage(session.id, staged.stage.stage_id) == expected
        )
        assert "caller-mutation" not in result.completion_event.payload
        replay = await app._model_completion_recovery.reconcile_model_completion_boundary(
            result.session
        )
        assert replay.completed_stage == expected
        assert provider.requests == []

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("with_tool_call", [False, True])
@pytest.mark.parametrize("end_turn", [None, False], ids=["default", "follow_up"])
@pytest.mark.parametrize("max_steps", [64, 257, 10000])
def test_reconstruct_reconciled_model_result(
    backend, with_tool_call, end_turn, max_steps, tmp_path
) -> None:
    async def run():
        store = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(tmp_path / "reconstruct.sqlite")
        )
        try:
            provider = _RecordingProvider()
            staged = await _stage_completed_model_boundary(
                store,
                session_id="reconstruct-model-result",
                provider_name=provider.name,
                with_tool_call=with_tool_call,
                end_turn=end_turn,
                max_steps=max_steps,
            )
            boundary = await _register_runtime(
                store, provider
            )._model_completion_recovery.reconcile_model_completion_boundary(staged.session)
            result = reconstruct_assistant_step_result(
                stage=boundary.completed_stage,
                pointer=boundary.pointer,
                pending_round=boundary.pending_tool_round,
                session_id=staged.session.id,
                interaction_id=staged.publication.interaction_id,
                source_run_epoch=staged.session.run_epoch,
            )
            assert boundary.completed_stage.intent["recovery_context"]["max_steps"] == max_steps
            if with_tool_call:
                assert boundary.pending_tool_round.max_steps == max_steps
            assert result is not None
            assert result.step == 1
            assert result.model_step_id == staged.stage.logical_step_id
            assert result.model_attempt_id == staged.stage.intent["model_attempt_id"]
            assert result.assistant_message == staged.assistant_message
            assert result.assistant_message is not staged.assistant_message
            assert result.completion.finish_reason.value == (
                "tool_calls" if with_tool_call else "stop"
            )
            assert result.completion.end_turn is end_turn
            if with_tool_call:
                assert result.tool_round_identity == pending_rounds.pending_tool_round_identity(
                    boundary.pending_tool_round
                )
                assert result.tool_calls == tool_round_recovery.pending_round_tool_calls(
                    boundary.pending_tool_round
                )
                result.tool_calls[0].arguments["caller-mutation"] = True
                assert "caller-mutation" not in boundary.pending_tool_round.tool_calls[0].arguments
                result.assistant_message.content[0].arguments["caller-mutation"] = True
                assert (
                    "caller-mutation"
                    not in boundary.completed_stage.publication.transcript_messages[0]
                    .content[0]
                    .arguments
                )
            else:
                assert result.tool_round_identity is None
                assert result.tool_calls == []
                assert result.text_content == "recovered authoritative answer"
            result.completion.status = "caller mutation"
            assert boundary.completion_event.payload["completion"]["status"] is None
            assert (
                await store.load_model_completion_stage(staged.session.id, staged.stage.stage_id)
                == staged.stage
            )
            assert provider.requests == []
        finally:
            if backend == "sqlite":
                await store.close()

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("classification", ["failed", "filtered", "invalid", "length"])
def test_reconstruct_non_turn_does_not_accept_earlier_stop_metadata(
    backend, classification, tmp_path
) -> None:
    async def run():
        store = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(tmp_path / "non-turn.sqlite")
        )
        try:
            provider = _RecordingProvider()
            staged = await _stage_completed_model_boundary(
                store,
                session_id="reconstruct-non-turn",
                provider_name=provider.name,
                non_turn_classification=classification,
            )
            boundary = await _register_runtime(
                store, provider
            )._model_completion_recovery.reconcile_model_completion_boundary(staged.session)
            assert boundary.completion_event.payload["completion"]["finish_reason"] == "stop"
            assert (
                reconstruct_assistant_step_result(
                    stage=boundary.completed_stage,
                    pointer=boundary.pointer,
                    pending_round=boundary.pending_tool_round,
                    session_id=staged.session.id,
                    interaction_id=staged.publication.interaction_id,
                    source_run_epoch=staged.session.run_epoch,
                )
                is None
            )
            assert boundary.pointer.classification["type"] == classification
            assert await store.load_transcript(staged.session.id) == [staged.user_message]
            assert provider.requests == []
        finally:
            if backend == "sqlite":
                await store.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "conflict",
    [
        "session_id",
        "interaction_id",
        "source_run_epoch",
        "boolean_epoch",
        "step",
        "model_attempt_id",
        "missing_completion",
        "missing_finish_reason",
        "boolean_end_turn",
        "classification",
        "tool_round_id",
        "missing_pending_round",
    ],
)
def test_reconstruct_model_result_rejects_conflicting_evidence(conflict) -> None:
    async def run():
        store = InMemorySessionStore()
        provider = _RecordingProvider()
        staged = await _stage_completed_model_boundary(
            store,
            session_id="reconstruct-conflict",
            provider_name=provider.name,
            with_tool_call=conflict == "missing_pending_round",
        )
        boundary = await _register_runtime(
            store, provider
        )._model_completion_recovery.reconcile_model_completion_boundary(staged.session)
        stage = boundary.completed_stage
        pointer = boundary.pointer
        kwargs = {
            "stage": stage,
            "pointer": pointer,
            "pending_round": boundary.pending_tool_round,
            "session_id": staged.session.id,
            "interaction_id": staged.publication.interaction_id,
            "source_run_epoch": staged.session.run_epoch,
        }
        payload = stage.publication.events[0].payload
        if conflict in {"session_id", "interaction_id"}:
            kwargs[conflict] = "different-owner"
        elif conflict == "source_run_epoch":
            kwargs[conflict] += 1
        elif conflict == "boolean_epoch":
            kwargs["source_run_epoch"] = True
        elif conflict == "step":
            payload["step"] = True
        elif conflict == "model_attempt_id":
            payload["model_attempt_id"] = f"matt_{'9' * 32}"
        elif conflict == "missing_completion":
            payload.pop("completion")
        elif conflict == "missing_finish_reason":
            payload["completion"].pop("finish_reason")
        elif conflict == "boolean_end_turn":
            payload["completion"]["end_turn"] = 1
        elif conflict == "classification":
            pointer.classification["type"] = "think_only"
            payload["step_classification"]["type"] = "think_only"
        elif conflict == "tool_round_id":
            payload["tool_round_id"] = f"tround_{'9' * 32}"
        else:
            kwargs["pending_round"] = None
        with pytest.raises(ValueError):
            reconstruct_assistant_step_result(**kwargs)
        assert provider.requests == []
        assert (
            await store.load_model_completion_stage(staged.session.id, staged.stage.stage_id)
            == staged.stage
        )

    asyncio.run(run())


def test_incomplete_recovery_promotes_completed_model_boundary_without_redispatch() -> None:
    async def run():
        store = InMemorySessionStore()
        provider = _RecordingProvider()
        staged = await _stage_completed_model_boundary(
            store,
            session_id="model-recovery-completed",
            provider_name=provider.name,
        )
        await store.release_run_fence(staged.session.id)
        app = _register_runtime(store, provider)

        recovery = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=staged.session.id)
        )
        return store, provider, staged, recovery

    store, provider, staged, recovery = asyncio.run(run())
    session_id = staged.session.id
    transcript = asyncio.run(store.load_transcript(session_id))
    durable_events = asyncio.run(store.load_events(session_id))
    checkpoint = asyncio.run(store.load_checkpoint(session_id))
    receipt = asyncio.run(
        store.load_runtime_publication_receipt(
            session_id,
            staged.stage.logical_step_id,
        )
    )

    assert provider.requests == []
    assert transcript == [staged.user_message, staged.assistant_message]
    assert [event for event in durable_events if event.type == EventType.MODEL_COMPLETED] == [
        staged.completion_event
    ]
    assert receipt is not None
    assert receipt.publication_id == staged.stage.logical_step_id
    assert receipt.transcript_start_cursor == 1
    assert receipt.transcript_end_cursor == 2
    assert receipt.appended_event_ids == (staged.completion_event.id,)
    assert (
        model_completion_publication.model_step_publication_from_checkpoint(checkpoint)
        == staged.pointer
    )
    assert asyncio.run(store.load_active_model_completion_stage(session_id)) is None
    completion_record = next(
        record
        for record in asyncio.run(store.query_events(EventQuery(session_id=session_id, limit=100)))
        if record.event.id == staged.completion_event.id
    )
    assert public_event_id(completion_record.sequence) in {event.id for event in recovery.events}


def test_resume_rejects_in_flight_model_boundary_before_status_change() -> None:
    async def run():
        store = InMemorySessionStore()
        provider = _RecordingProvider()
        running, user_message, stage = await _stage_in_flight_model_boundary(
            store,
            session_id="model-recovery-in-flight",
            provider_name=provider.name,
        )
        await store.release_run_fence(running.id)
        interrupted = await store.update_status(running.id, SessionStatus.INTERRUPTED)
        app = _register_runtime(store, provider)

        with pytest.raises(ModelCompletionManualRecoveryRequired):
            async for _event in app.resume(
                ResumeRequest(
                    session_id=running.id,
                    messages=[Message.text("user", "unsafe retry")],
                )
            ):
                pass
        return store, provider, interrupted, user_message, stage

    store, provider, interrupted, user_message, stage = asyncio.run(run())
    persisted = asyncio.run(store.load(interrupted.id))
    active = asyncio.run(store.load_active_model_completion_stage(interrupted.id))

    assert persisted == interrupted
    assert active is not None
    assert active.stage == stage
    assert active.stage.reservation_ids == ("reservation:ambiguous-dispatch",)
    assert asyncio.run(store.load_transcript(interrupted.id)) == [user_message]
    assert provider.requests == []


def test_incomplete_recovery_abandons_prepared_stage_before_provider_dispatch() -> None:
    async def run():
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger(reservation_ttl_seconds=None)
        provider = _RecordingProvider(
            [
                [
                    ModelStreamEvent.text_delta("continued once"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ]
            ]
        )
        limit = BudgetLimit(
            scope="app",
            max_estimated_cost=Decimal("1"),
            pricing=PriceBook(
                prices=(
                    ModelPrice.fixed(
                        provider_name=provider.name,
                        model="fake-model",
                        input_per_million=Decimal("1"),
                        output_per_million=Decimal("0"),
                    ),
                )
            ),
            reservation=BudgetReservation(
                max_input_tokens=1_000_000,
                max_output_tokens=0,
            ),
        )
        attempt_identity = ModelAttemptIdentity(
            model_step_id=f"mstep_{'4' * 32}",
            model_attempt_id=f"matt_{'5' * 32}",
        )
        reserved = await ledger.reserve(
            limit=limit,
            session_id="model-recovery-prepared-before-dispatch",
            agent_name="assistant",
            provider_name=provider.name,
            model="fake-model",
            model_attempt_identity=attempt_identity,
            settlement_event_payload={
                "interaction_id": "interaction-model-recovery-prepared-before-dispatch"
            },
        )
        assert reserved.record is not None
        running, user_message, stage = await _stage_in_flight_model_boundary(
            store,
            session_id="model-recovery-prepared-before-dispatch",
            provider_name=provider.name,
            dispatched=False,
            reservation_ids=(reserved.record.reservation_id,),
            budget_reservations=(
                BudgetReservationRecoveryContext(
                    reservation_id=reserved.record.reservation_id,
                    budget_limit_id=reserved.record.budget_limit_id,
                    reservation_authority_sha256=budget_reservation_authority_sha256(
                        reserved.record
                    ),
                ),
            ),
        )
        await ledger.mark_dispatched(
            reservation_ids=(reserved.record.reservation_id,),
            dispatch_id=stage.stage_id,
        )
        app = CayuApp(
            session_store=store,
            budget_ledger=ledger,
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        recovery = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=running.id,
                inactive_for_seconds=0,
            )
        )
        assert provider.requests == []
        assert await store.load_active_model_completion_stage(running.id) is None
        assert await store.load_model_completion_stage_dispatch(running.id, stage.stage_id) is None
        assert await store.load_model_completion_stage(running.id, stage.stage_id) is None
        released = await ledger.load_reservation(reserved.record.reservation_id)
        assert released is not None
        assert released.status == "released"
        assert released.dispatch_id == stage.stage_id
        settlement = await ledger.load_settlement(
            budget_settlement_id(reserved.record.reservation_id)
        )
        assert settlement is not None and settlement.event_published is True
        replacement = await ledger.reserve(
            limit=limit,
            session_id="model-recovery-replacement-budget",
            agent_name="assistant",
            provider_name=provider.name,
            model="fake-model",
            model_attempt_identity=ModelAttemptIdentity(
                model_step_id=f"mstep_{'6' * 32}",
                model_attempt_id=f"matt_{'7' * 32}",
            ),
        )
        assert replacement.accepted is True

        resume_events = [
            event
            async for event in app.resume(
                ResumeRequest(
                    session_id=running.id,
                    messages=[Message.text("user", "continue safely")],
                )
            )
        ]
        return store, provider, running, user_message, recovery, resume_events

    store, provider, running, user_message, recovery, resume_events = asyncio.run(run())
    persisted = asyncio.run(store.load(running.id))

    assert recovery.status is SessionStatus.INTERRUPTED
    assert persisted is not None and persisted.status is SessionStatus.COMPLETED
    assert len(provider.requests) == 1
    assert asyncio.run(store.load_transcript(running.id))[0] == user_message
    assert resume_events[-1].type is EventType.SESSION_COMPLETED


@pytest.mark.parametrize("ledger_backend", ["memory", "sqlite"])
def test_manual_model_recovery_settles_budget_before_clearing_stage(
    ledger_backend: str,
    tmp_path: Path,
) -> None:
    class FailSecondManualReconciliationLedger(InMemoryBudgetLedger):
        def __init__(self) -> None:
            super().__init__(reservation_ttl_seconds=None)
            self.reconcile_calls = 0

        async def reconcile(self, **kwargs):
            self.reconcile_calls += 1
            if self.reconcile_calls == 2:
                raise RuntimeError("simulated partial manual reconciliation failure")
            return await super().reconcile(**kwargs)

    async def run():
        store = InMemorySessionStore()
        ledger = (
            FailSecondManualReconciliationLedger()
            if ledger_backend == "memory"
            else SQLiteBudgetLedger(
                tmp_path / "manual-model-recovery-budget.sqlite",
                reservation_ttl_seconds=None,
            )
        )
        provider = _RecordingProvider(
            [
                [
                    ModelStreamEvent.text_delta("continued after manual settlement"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ]
            ]
        )
        limit = BudgetLimit(
            scope="app",
            max_estimated_cost=Decimal("1"),
            pricing=PriceBook(
                prices=(
                    ModelPrice.fixed(
                        provider_name=provider.name,
                        model="fake-model",
                        input_per_million=Decimal("1"),
                        output_per_million=Decimal("0"),
                    ),
                )
            ),
            reservation=BudgetReservation(
                max_input_tokens=1_000_000,
                max_output_tokens=0,
            ),
        )
        attempt_identity = ModelAttemptIdentity(
            model_step_id=f"mstep_{'4' * 32}",
            model_attempt_id=f"matt_{'5' * 32}",
        )
        reserved = await ledger.reserve(
            limit=limit,
            session_id="model-recovery-explicit-terminal-settlement",
            agent_name="assistant",
            provider_name=provider.name,
            model="fake-model",
            model_attempt_identity=attempt_identity,
            settlement_event_payload={
                "interaction_id": ("interaction-model-recovery-explicit-terminal-settlement")
            },
        )
        assert reserved.record is not None
        second_reserved = await ledger.reserve(
            limit=BudgetLimit(
                scope="agent",
                key="assistant",
                max_estimated_cost=Decimal("1"),
                pricing=limit.pricing,
                reservation=limit.reservation,
            ),
            session_id="model-recovery-explicit-terminal-settlement",
            agent_name="assistant",
            provider_name=provider.name,
            model="fake-model",
            model_attempt_identity=attempt_identity,
            settlement_event_payload={
                "interaction_id": ("interaction-model-recovery-explicit-terminal-settlement")
            },
        )
        assert second_reserved.record is not None
        reservation_records = (reserved.record, second_reserved.record)
        reservation_ids = tuple(record.reservation_id for record in reservation_records)
        running, _user_message, stage = await _stage_in_flight_model_boundary(
            store,
            session_id="model-recovery-explicit-terminal-settlement",
            provider_name=provider.name,
            reservation_ids=reservation_ids,
            budget_reservations=tuple(
                BudgetReservationRecoveryContext(
                    reservation_id=record.reservation_id,
                    budget_limit_id=record.budget_limit_id,
                    reservation_authority_sha256=budget_reservation_authority_sha256(record),
                )
                for record in reservation_records
            ),
        )
        await ledger.mark_dispatched(
            reservation_ids=reservation_ids,
            dispatch_id=stage.stage_id,
        )
        app = CayuApp(
            session_store=store,
            budget_ledger=ledger,
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        with pytest.raises(ModelCompletionManualRecoveryRequired):
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=running.id,
                    inactive_for_seconds=0,
                )
            )
        recovered_owner = await store.load(running.id)
        assert recovered_owner is not None
        assert recovered_owner.run_epoch > stage.source_run_epoch
        manual_request = ModelCompletionManualRecoveryRequest(
            session_id=running.id,
            stage_id=stage.stage_id,
            expected_run_epoch=recovered_owner.run_epoch,
            terminal_status=SessionStatus.FAILED,
        )
        if ledger_backend == "memory":
            with pytest.raises(
                RuntimeError,
                match="simulated partial manual reconciliation failure",
            ):
                await app.recover_model_completion_stage(manual_request)
            retained = await store.load_active_model_completion_stage(running.id)
            assert retained is not None and retained.stage == stage
            retained_session = await store.load(running.id)
            assert retained_session is not None
            assert retained_session.status is SessionStatus.RUNNING
            first_partial = await ledger.load_reservation(reservation_ids[0])
            second_partial = await ledger.load_reservation(reservation_ids[1])
            assert first_partial is not None and first_partial.status == "reconciled"
            assert second_partial is not None and second_partial.status == "active"
            assert (
                await store.load_model_completion_stage_settlement(
                    running.id,
                    stage.stage_id,
                )
                is None
            )
        result = await app.recover_model_completion_stage(manual_request)
        assert result.session.status is SessionStatus.FAILED
        assert result.settlement.disposition is (
            ModelCompletionStageDisposition.PROVIDER_EFFECT_OUTCOME_UNKNOWN
        )
        assert result.settlement.settled_reservation_ids == reservation_ids
        assert [event.type for event in result.budget_events] == [
            EventType.BUDGET_RECONCILED,
            EventType.BUDGET_RECONCILED,
        ]
        assert await store.load_active_model_completion_stage(running.id) is None
        for reservation_id in reservation_ids:
            reconciled = await ledger.load_reservation(reservation_id)
            assert reconciled is not None and reconciled.status == "reconciled"
            budget_settlement = await ledger.load_settlement(budget_settlement_id(reservation_id))
            assert budget_settlement is not None
            assert budget_settlement.settlement_kind == "conservative"
            assert budget_settlement.reconciliation.actual_amount == reconciled.reserved_amount
            assert budget_settlement.event_published is True

        replay = await app.recover_model_completion_stage(manual_request)
        assert replay.replayed is True
        assert replay.settlement == result.settlement

        recovery = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(
                session_id=running.id,
                inactive_for_seconds=0,
            )
        )
        resumed = [
            event
            async for event in app.resume(
                ResumeRequest(
                    session_id=running.id,
                    messages=[Message.text("user", "continue after explicit recovery")],
                )
            )
        ]
        if isinstance(ledger, SQLiteBudgetLedger):
            await ledger.close()
        return store, provider, result, stage, recovery, resumed

    store, provider, result, stage, recovery, resumed = asyncio.run(run())
    settlement = asyncio.run(
        store.load_model_completion_stage_settlement(result.session.id, stage.stage_id)
    )

    assert settlement == result.settlement
    assert recovery.status is SessionStatus.FAILED
    assert len(provider.requests) == 1
    assert resumed[-1].type is EventType.SESSION_COMPLETED


def test_resume_promotes_tool_completion_and_recovers_round_before_next_provider_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile_resolutions = 0
    original_profile_resolver = execution_profile_admission.resolve_execution_profile_identity

    def count_profile_resolution(*args, **kwargs):
        nonlocal profile_resolutions
        profile_resolutions += 1
        return original_profile_resolver(*args, **kwargs)

    monkeypatch.setattr(
        execution_profile_admission,
        "resolve_execution_profile_identity",
        count_profile_resolution,
    )

    async def run():
        nonlocal profile_resolutions
        store = InMemorySessionStore()
        provider = _RecordingProvider(
            [
                [
                    ModelStreamEvent.text_delta("continued after durable recovery"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ]
            ]
        )
        tool = _NeverExecutedTool()
        staged = await _stage_completed_model_boundary(
            store,
            session_id="model-recovery-tool-round",
            provider_name=provider.name,
            with_tool_call=True,
        )
        await store.release_run_fence(staged.session.id)
        await store.update_status(staged.session.id, SessionStatus.INTERRUPTED)
        app = _register_runtime(store, provider, tool=tool)
        profile_resolutions = 0

        resume_events = [
            event
            async for event in app.resume(
                ResumeRequest(
                    session_id=staged.session.id,
                    messages=[Message.text("user", "continue after recovery")],
                )
            )
        ]
        resume_profile_resolutions = profile_resolutions
        assert provider.requests == []
        assert tool.calls == 0
        pending = await _private_pending_approval(store, staged.session.id)
        pending_round = pending_round_reader.pending_tool_round_from_checkpoint(
            await store.load_checkpoint(staged.session.id)
        )
        assert pending_round is not None
        assert pending_round.deferred_messages == [Message.text("user", "continue after recovery")]
        resolution_events = [
            event
            async for event in app.resolve_tool_approval(
                ToolApprovalRequest(
                    session_id=staged.session.id,
                    approval_id=pending.approval_id,
                    tool_round_id=pending.tool_round_id,
                    tool_call_id=pending.tool_call_id,
                    decision=ToolApprovalDecision.DENY,
                )
            )
        ]
        return (
            store,
            provider,
            tool,
            staged,
            [*resume_events, *resolution_events],
            resume_profile_resolutions,
        )

    store, provider, tool, staged, events, resume_profile_resolutions = asyncio.run(run())
    session_id = staged.session.id
    assert resume_profile_resolutions == 1
    transcript = asyncio.run(store.load_transcript(session_id))
    durable_events = asyncio.run(store.load_events(session_id))
    model_receipt = asyncio.run(
        store.load_runtime_publication_receipt(
            session_id,
            staged.stage.logical_step_id,
        )
    )
    tool_receipt = asyncio.run(
        store.load_runtime_publication_receipt(
            session_id,
            f"tool-round:{staged.pointer.tool_round_id}",
        )
    )

    assert tool.calls == 0
    assert len(provider.requests) == 1
    assert [message.role.value for message in provider.requests[0].messages] == [
        "user",
        "assistant",
        "tool",
        "user",
    ]
    recovered_result = provider.requests[0].messages[2].content[0]
    assert recovered_result.type == "tool_result"
    assert recovered_result.tool_call_id == "call-recovered"
    assert recovered_result.structured is not None
    assert recovered_result.structured["denied_by_approval"] is True
    assert [message.role.value for message in transcript] == [
        "user",
        "assistant",
        "tool",
        "user",
        "assistant",
    ]
    assert asyncio.run(store.load_deferred_interaction_input(session_id)) is None
    assert model_receipt is not None
    # Approval continuations close the paired checkpoint atomically instead of
    # publishing an ordinary tool-round receipt.
    assert tool_receipt is None
    assert (
        pending_round_reader.pending_tool_round_from_checkpoint(
            asyncio.run(store.load_checkpoint(session_id))
        )
        is None
    )
    staged_record = next(
        record
        for record in asyncio.run(store.query_events(EventQuery(session_id=session_id, limit=100)))
        if record.event.id == staged.completion_event.id
    )
    assert [event.id for event in events].index(public_event_id(staged_record.sequence)) < next(
        index for index, event in enumerate(events) if event.type == EventType.MODEL_STARTED
    )
    assert sum(event.type == EventType.MODEL_COMPLETED for event in durable_events) == 2


def test_resume_setup_failure_keeps_input_private_while_tool_round_is_pending() -> None:
    async def run():
        store = _FailResumeSetupTranscriptStore()
        provider = _RecordingProvider()
        tool = _NeverExecutedTool()
        deferred_message = Message.text("user", "remain private until the tool result")
        staged = await _stage_completed_model_boundary(
            store,
            session_id="model-recovery-resume-setup-failure",
            provider_name=provider.name,
            with_tool_call=True,
        )
        promoted = await store.promote_model_completion_stage(
            staged.session.id,
            stage_id=staged.stage.stage_id,
            expected_run_epoch=staged.session.run_epoch,
        )
        await store.release_run_fence(staged.session.id)
        await store.update_status(staged.session.id, SessionStatus.INTERRUPTED)
        app = _register_runtime(store, provider, tool=tool)
        store.fail_after_deferred_admission = True

        events = [
            event
            async for event in app.resume(
                ResumeRequest(
                    session_id=staged.session.id,
                    messages=[deferred_message],
                )
            )
        ]
        return store, provider, tool, staged, promoted.session, deferred_message, events

    store, provider, tool, staged, promoted, deferred_message, events = asyncio.run(run())
    checkpoint = asyncio.run(store.load_checkpoint(staged.session.id))
    pending_round = pending_round_reader.pending_tool_round_from_checkpoint(checkpoint)
    deferred = asyncio.run(store.load_deferred_interaction_input(staged.session.id))
    session = asyncio.run(store.load(staged.session.id))
    transcript = asyncio.run(store.load_transcript(staged.session.id))

    assert events[-1].type is EventType.SESSION_FAILED
    assert session is not None and session.status is SessionStatus.FAILED
    assert pending_round is not None
    assert pending_round.tool_round_id == staged.pointer.tool_round_id
    assert deferred is not None
    assert deferred.interaction_id == staged.completion_event.interaction_id
    assert deferred.source_messages == [deferred_message]
    assert transcript == [staged.user_message, staged.assistant_message]
    assert deferred_message not in transcript
    assert promoted.run_epoch < session.run_epoch
    assert provider.requests == []
    assert tool.calls == 0


def test_resume_promotion_failure_keeps_input_private_until_restart_recovery() -> None:
    async def run():
        store = _FailResumePromotionStore()
        provider = _RecordingProvider(
            [
                [
                    ModelStreamEvent.text_delta("continued after recovered approval"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ]
            ]
        )
        tool = _NeverExecutedTool()
        deferred_message = Message.text("user", "remain private until promotion commits")
        staged = await _stage_completed_model_boundary(
            store,
            session_id="model-recovery-resume-promotion-failure",
            provider_name=provider.name,
            with_tool_call=True,
        )
        await store.release_run_fence(staged.session.id)
        await store.update_status(staged.session.id, SessionStatus.INTERRUPTED)
        app = _register_runtime(store, provider, tool=tool)
        store.promotion_failures = 2

        failed_events = [
            event
            async for event in app.resume(
                ResumeRequest(
                    session_id=staged.session.id,
                    messages=[deferred_message],
                )
            )
        ]
        transcript_after_failure = await store.load_transcript(staged.session.id)
        deferred_after_failure = await store.load_deferred_interaction_input(staged.session.id)
        active_after_failure = await store.load_active_model_completion_stage(staged.session.id)
        recovered = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=staged.session.id)
        )
        checkpoint_after_recovery = await store.load_checkpoint(staged.session.id)
        pending_approval = pending_approval_reader.pending_approval_from_checkpoint(
            checkpoint_after_recovery
        )
        assert pending_approval is not None
        transcript_after_recovery = await store.load_transcript(staged.session.id)
        deferred_after_recovery = await store.load_deferred_interaction_input(staged.session.id)
        active_after_recovery = await store.load_active_model_completion_stage(staged.session.id)
        resolution_events = [
            event
            async for event in app.resolve_tool_approval(
                ToolApprovalRequest(
                    session_id=staged.session.id,
                    approval_id=pending_approval.approval_id,
                    tool_round_id=pending_approval.tool_round_id,
                    tool_call_id=pending_approval.tool_call_id,
                    decision=ToolApprovalDecision.DENY,
                )
            )
        ]
        return (
            store,
            provider,
            tool,
            staged,
            deferred_message,
            failed_events,
            transcript_after_failure,
            deferred_after_failure,
            active_after_failure,
            recovered,
            pending_approval,
            transcript_after_recovery,
            deferred_after_recovery,
            active_after_recovery,
            resolution_events,
        )

    (
        store,
        provider,
        tool,
        staged,
        deferred_message,
        failed_events,
        transcript_after_failure,
        deferred_after_failure,
        active_after_failure,
        recovered,
        pending_approval,
        transcript_after_recovery,
        deferred_after_recovery,
        active_after_recovery,
        resolution_events,
    ) = asyncio.run(run())

    assert failed_events[-1].type is EventType.SESSION_FAILED
    assert transcript_after_failure == [staged.user_message]
    assert deferred_after_failure is not None
    assert deferred_after_failure.source_messages == [deferred_message]
    assert active_after_failure is not None
    assert recovered.status is SessionStatus.INTERRUPTED
    assert IncompleteSessionRecoveryAction.PENDING_APPROVAL in recovered.actions
    assert any(event.type is EventType.SESSION_INTERRUPTED for event in recovered.events)
    assert transcript_after_recovery == [staged.user_message, staged.assistant_message]
    assert deferred_message not in transcript_after_recovery
    assert deferred_after_recovery is not None
    assert deferred_after_recovery.source_messages == [deferred_message]
    assert active_after_recovery is None
    checkpoint = asyncio.run(store.load_checkpoint(staged.session.id))
    assert pending_approval_reader.pending_approval_from_checkpoint(checkpoint) is None
    assert pending_approval.tool_round_id == staged.pointer.tool_round_id
    assert resolution_events[-1].type is EventType.SESSION_COMPLETED
    assert len(provider.requests) == 1
    assert [message.role.value for message in provider.requests[0].messages] == [
        "user",
        "assistant",
        "tool",
        "user",
    ]
    final_transcript = asyncio.run(store.load_transcript(staged.session.id))
    assert [message.role.value for message in final_transcript] == [
        "user",
        "assistant",
        "tool",
        "user",
        "assistant",
    ]
    assert final_transcript.count(deferred_message) == 1
    assert asyncio.run(store.load_deferred_interaction_input(staged.session.id)) is None
    assert tool.calls == 0


@pytest.mark.parametrize("failure_mode", ["read", "malformed"])
def test_resume_setup_checkpoint_inspection_failure_still_finalizes(
    failure_mode: str,
) -> None:
    async def run():
        store = _FailResumeCheckpointInspectionStore(failure_mode=failure_mode)
        provider = _RecordingProvider()
        tool = _NeverExecutedTool()
        deferred_message = Message.text("user", "retain on uncertain checkpoint inspection")
        staged = await _stage_completed_model_boundary(
            store,
            session_id=f"model-recovery-checkpoint-inspection-{failure_mode}",
            provider_name=provider.name,
            with_tool_call=True,
        )
        await store.promote_model_completion_stage(
            staged.session.id,
            stage_id=staged.stage.stage_id,
            expected_run_epoch=staged.session.run_epoch,
        )
        await store.release_run_fence(staged.session.id)
        await store.update_status(staged.session.id, SessionStatus.INTERRUPTED)
        app = _register_runtime(store, provider, tool=tool)
        store.fail_after_deferred_admission = True

        events = [
            event
            async for event in app.resume(
                ResumeRequest(
                    session_id=staged.session.id,
                    messages=[deferred_message],
                )
            )
        ]
        return store, provider, tool, staged, deferred_message, events

    store, provider, tool, staged, deferred_message, events = asyncio.run(run())
    session = asyncio.run(store.load(staged.session.id))
    deferred = asyncio.run(store.load_deferred_interaction_input(staged.session.id))
    transcript = asyncio.run(store.load_transcript(staged.session.id))

    assert events[-1].type is EventType.SESSION_FAILED
    assert session is not None and session.status is SessionStatus.FAILED
    assert deferred is not None
    assert deferred.source_messages == [deferred_message]
    assert transcript == [staged.user_message, staged.assistant_message]
    assert provider.requests == []
    assert tool.calls == 0


def test_restart_closes_recovered_approval_before_materializing_deferred_tail() -> None:
    async def run():
        store = InMemorySessionStore()
        provider = _RecordingProvider()
        tool = _NeverExecutedTool()
        staged = await _stage_completed_model_boundary(
            store,
            session_id="model-recovery-restart-after-approval-clear",
            provider_name=provider.name,
            with_tool_call=True,
        )
        await store.release_run_fence(staged.session.id)
        await store.update_status(staged.session.id, SessionStatus.INTERRUPTED)
        app = _register_runtime(store, provider, tool=tool)
        deferred_message = Message.text("user", "continue after recovered approval")

        resume_events = [
            event
            async for event in app.resume(
                ResumeRequest(
                    session_id=staged.session.id,
                    messages=[deferred_message],
                )
            )
        ]
        checkpoint = await store.load_checkpoint(staged.session.id)
        approval = PendingToolApproval.model_validate(checkpoint["pending_tool_approval"])
        assert approval.tool_calls[0].policy_evidence == "ambiguous"
        assert await store.load_deferred_interaction_input(staged.session.id) is not None

        # Recreate the durable boundary left when an operator interruption clears
        # an approval, then the process exits before it can close the retained
        # tool round. The runtime interruption tests exercise Task.cancel()
        # delivery; this test isolates restart recovery with real ResumeRequest
        # admission so its private deferred input is present.
        await store.transition_status_and_checkpoint(
            staged.session.id,
            from_statuses={SessionStatus.INTERRUPTED},
            to_status=SessionStatus.INTERRUPTING,
            checkpoint_transform=session_finalization_module._checkpoint_with_pending_session_interrupt(
                {
                    "interruption_type": "operator_requested",
                    "interruption_request_id": "interrupt-recovered-approval",
                    "reason": "operator stopped recovered approval",
                }
            ),
        )
        await app._tool_round_executor.clear_pending_tool_approval_for_tool_round(
            staged.session.id,
            [
                runtime_records.ToolCallRequest(
                    id=call.tool_call_id,
                    name=call.tool_name,
                    arguments=call.arguments,
                )
                for call in approval.tool_calls
            ],
        )
        recovery = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=staged.session.id)
        )
        return (
            store,
            provider,
            tool,
            staged,
            deferred_message,
            resume_events,
            recovery,
        )

    (
        store,
        provider,
        tool,
        staged,
        deferred_message,
        resume_events,
        recovery,
    ) = asyncio.run(run())
    session_id = staged.session.id
    transcript = asyncio.run(store.load_transcript(session_id))
    checkpoint = asyncio.run(store.load_checkpoint(session_id))
    session = asyncio.run(store.load(session_id))
    receipt = asyncio.run(
        store.load_runtime_publication_receipt(
            session_id,
            f"tool-round:{staged.pointer.tool_round_id}",
        )
    )

    assert resume_events[-1].type is EventType.SESSION_INTERRUPTED
    assert recovery.status is SessionStatus.INTERRUPTED
    assert session is not None and session.status is SessionStatus.INTERRUPTED
    assert provider.requests == []
    assert tool.calls == 0
    assert receipt is not None
    transcript_roles = [message.role.value for message in transcript]
    assert transcript_roles == ["user", "assistant", "tool", "user"]
    assert transcript[-1] == deferred_message
    assert transcript.count(deferred_message) == 1
    assert asyncio.run(store.load_deferred_interaction_input(session_id)) is None
    assert "pending_tool_approval" not in (checkpoint or {})
    assert "pending_tool_round" not in (checkpoint or {})
    assert receipt.transcript_end_cursor - receipt.transcript_start_cursor == 1


def test_terminal_restart_materializes_tail_after_tool_publication_commit() -> None:
    async def run():
        store = _FailMaterializationStore(failures=1)
        provider = _RecordingProvider()
        tool = _NeverExecutedTool()
        staged = await _stage_completed_model_boundary(
            store,
            session_id="model-recovery-terminal-after-tool-publication",
            provider_name=provider.name,
            with_tool_call=True,
        )
        await store.release_run_fence(staged.session.id)
        await store.update_status(staged.session.id, SessionStatus.INTERRUPTED)
        app = _register_runtime(store, provider, tool=tool)
        deferred_message = Message.text("user", "continue after terminal recovery")

        resume_events = [
            event
            async for event in app.resume(
                ResumeRequest(
                    session_id=staged.session.id,
                    messages=[deferred_message],
                )
            )
        ]
        checkpoint = await store.load_checkpoint(staged.session.id)
        approval = PendingToolApproval.model_validate(checkpoint["pending_tool_approval"])

        await store.transition_status_and_checkpoint(
            staged.session.id,
            from_statuses={SessionStatus.INTERRUPTED},
            to_status=SessionStatus.INTERRUPTING,
            checkpoint_transform=session_finalization_module._checkpoint_with_pending_session_interrupt(
                {
                    "interruption_type": "operator_requested",
                    "interruption_request_id": "interrupt-before-terminal-materialization",
                    "reason": "operator stopped recovered approval",
                }
            ),
        )
        await app._tool_round_executor.clear_pending_tool_approval_for_tool_round(
            staged.session.id,
            [
                runtime_records.ToolCallRequest(
                    id=call.tool_call_id,
                    name=call.tool_name,
                    arguments=call.arguments,
                )
                for call in approval.tool_calls
            ],
        )
        with pytest.raises(OSError, match="process stopped before deferred input materialization"):
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=staged.session.id)
            )
        checkpoint_after_commit = await store.load_checkpoint(staged.session.id)
        transcript_after_commit = await store.load_transcript(staged.session.id)
        deferred_after_commit = await store.load_deferred_interaction_input(staged.session.id)
        receipt_after_commit = await store.load_runtime_publication_receipt(
            staged.session.id,
            f"tool-round:{staged.pointer.tool_round_id}",
        )

        await store.update_status(staged.session.id, SessionStatus.INTERRUPTED)
        await store.release_run_fence(staged.session.id)
        second_recovery = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=staged.session.id)
        )
        settled_recovery = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=staged.session.id)
        )
        return (
            store,
            tool,
            staged,
            deferred_message,
            resume_events,
            checkpoint_after_commit,
            transcript_after_commit,
            deferred_after_commit,
            receipt_after_commit,
            second_recovery,
            settled_recovery,
        )

    (
        store,
        tool,
        staged,
        deferred_message,
        resume_events,
        checkpoint_after_commit,
        transcript_after_commit,
        deferred_after_commit,
        receipt_after_commit,
        second_recovery,
        settled_recovery,
    ) = asyncio.run(run())

    assert resume_events[-1].type is EventType.SESSION_INTERRUPTED
    assert receipt_after_commit is not None
    assert pending_round_reader.pending_tool_round_from_checkpoint(checkpoint_after_commit) is None
    assert transcript_after_commit[-1].role.value == "tool"
    assert deferred_after_commit is not None
    assert deferred_after_commit.source_messages == [deferred_message]

    assert second_recovery.status is SessionStatus.INTERRUPTED
    assert second_recovery.actions == (
        IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_EVIDENCE,
        IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND,
    )
    repaired_interrupts = [
        event
        for event in second_recovery.events
        if event.type is EventType.SESSION_INTERRUPTED
        and event.payload.get("interruption_request_id") == PRIVATE_EVENT_AUTHORITY
    ]
    assert len(repaired_interrupts) == 1
    durable_repaired_interrupts = [
        record.event
        for record in asyncio.run(
            store.query_events(
                EventQuery(
                    session_id=staged.session.id,
                    event_type=EventType.SESSION_INTERRUPTED,
                )
            )
        )
        if record.event.payload.get("interruption_request_id")
        == "interrupt-before-terminal-materialization"
    ]
    assert len(durable_repaired_interrupts) == 1
    assert settled_recovery.actions == (IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,)
    assert settled_recovery.events == ()
    transcript = asyncio.run(store.load_transcript(staged.session.id))
    assert transcript[-2:] == [transcript_after_commit[-1], deferred_message]
    assert transcript.count(deferred_message) == 1
    assert asyncio.run(store.load_deferred_interaction_input(staged.session.id)) is None
    assert tool.calls == 0


def test_approval_close_failure_stays_closed_and_exact_retry_survives_recovery_fence() -> None:
    async def run():
        store = _FailMaterializationStore(failures=2)
        provider = _RecordingProvider()
        tool = _NeverExecutedTool()
        staged = await _stage_completed_model_boundary(
            store,
            session_id="model-recovery-approval-close-materialization",
            provider_name=provider.name,
            with_tool_call=True,
        )
        await store.release_run_fence(staged.session.id)
        await store.update_status(staged.session.id, SessionStatus.INTERRUPTED)
        app = _register_runtime(store, provider, tool=tool)
        deferred_message = Message.text("user", "continue after exact approval retry")

        _ = [
            event
            async for event in app.resume(
                ResumeRequest(
                    session_id=staged.session.id,
                    messages=[deferred_message],
                )
            )
        ]
        approval = await _private_pending_approval(store, staged.session.id)
        request = ToolApprovalRequest(
            session_id=staged.session.id,
            approval_id=approval.approval_id,
            tool_round_id=approval.tool_round_id,
            tool_call_id=approval.tool_call_id,
            decision=ToolApprovalDecision.DENY,
        )
        failed_close = [event async for event in app.resolve_tool_approval(request)]
        receipt = await store.load_runtime_publication_receipt(
            staged.session.id,
            f"approval-close:{approval.approval_id}",
        )
        checkpoint_after_close = await store.load_checkpoint(staged.session.id)
        session_after_close = await store.load(staged.session.id)
        deferred_after_close = await store.load_deferred_interaction_input(staged.session.id)

        with pytest.raises(OSError, match="process stopped before deferred input materialization"):
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=staged.session.id)
            )
        session_after_recovery_fence = await store.load(staged.session.id)
        replayed = [event async for event in app.resolve_tool_approval(request)]
        return (
            store,
            provider,
            tool,
            staged,
            deferred_message,
            failed_close,
            receipt,
            checkpoint_after_close,
            session_after_close,
            deferred_after_close,
            session_after_recovery_fence,
            replayed,
        )

    (
        store,
        provider,
        tool,
        staged,
        deferred_message,
        failed_close,
        receipt,
        checkpoint_after_close,
        session_after_close,
        deferred_after_close,
        session_after_recovery_fence,
        replayed,
    ) = asyncio.run(run())

    assert failed_close[-1].type is EventType.SESSION_FAILED
    assert EventType.SESSION_INTERRUPTED not in [event.type for event in failed_close]
    assert receipt is not None
    assert "pending_tool_approval" not in (checkpoint_after_close or {})
    assert "pending_tool_round" not in (checkpoint_after_close or {})
    assert session_after_close is not None
    assert session_after_close.status is SessionStatus.FAILED
    assert deferred_after_close is not None
    assert deferred_after_close.source_messages == [deferred_message]
    assert session_after_recovery_fence is not None
    assert session_after_recovery_fence.run_epoch > session_after_close.run_epoch
    records = asyncio.run(store.query_events(EventQuery(session_id=staged.session.id, limit=100)))
    sequence_by_id = {record.event.id: record.sequence for record in records}
    # The retry returns the closure and then the failure stored after it, once.
    [stored_failure] = [r.event.id for r in records if r.event.type is EventType.SESSION_FAILED]
    assert stored_failure.startswith("approval-failure:v1:")
    assert tuple(event.id for event in replayed) == tuple(
        public_event_id(sequence_by_id[event_id])
        for event_id in (*receipt.appended_event_ids, stored_failure)
    )
    transcript = asyncio.run(store.load_transcript(staged.session.id))
    assert transcript[-1] == deferred_message
    assert transcript.count(deferred_message) == 1
    assert asyncio.run(store.load_deferred_interaction_input(staged.session.id)) is None
    assert provider.requests == []
    assert tool.calls == 0


def test_limit_approval_close_precommit_failure_reuses_bound_terminal_evidence() -> None:
    async def run():
        store = _FailApprovalCloseBeforeCommitStore()
        provider = _RecordingProvider()
        tool = _NeverExecutedTool()
        limits = RunLimits(max_total_tokens=1, scope="session")
        staged = await _stage_completed_model_boundary(
            store,
            session_id="model-recovery-limit-close-precommit",
            provider_name=provider.name,
            with_tool_call=True,
            usage={"input_tokens": 10, "output_tokens": 1, "total_tokens": 11},
            limits=limits,
        )
        await store.release_run_fence(staged.session.id)
        await store.update_status(staged.session.id, SessionStatus.INTERRUPTED)
        app = _register_runtime(store, provider, tool=tool)
        deferred_message = Message.text("user", "continue after precommit limit retry")

        _ = [
            event
            async for event in app.resume(
                ResumeRequest(
                    session_id=staged.session.id,
                    messages=[deferred_message],
                    limits=limits,
                )
            )
        ]
        approval = await _private_pending_approval(store, staged.session.id)
        request = ToolApprovalRequest(
            session_id=staged.session.id,
            approval_id=approval.approval_id,
            tool_round_id=approval.tool_round_id,
            tool_call_id=approval.tool_call_id,
            decision=ToolApprovalDecision.APPROVE,
            limits=limits,
        )
        first = [event async for event in app.resolve_tool_approval(request)]
        checkpoint_after_failure = await store.load_checkpoint(staged.session.id)
        receipt_after_failure = await store.load_runtime_publication_receipt(
            staged.session.id,
            f"approval-close:{approval.approval_id}",
        )
        second = [event async for event in app.resolve_tool_approval(request)]
        durable_events = await store.load_events(staged.session.id)
        receipt = await store.load_runtime_publication_receipt(
            staged.session.id,
            f"approval-close:{approval.approval_id}",
        )
        return (
            store,
            provider,
            tool,
            staged,
            deferred_message,
            approval,
            first,
            checkpoint_after_failure,
            receipt_after_failure,
            second,
            durable_events,
            receipt,
        )

    (
        store,
        provider,
        tool,
        staged,
        deferred_message,
        approval,
        first,
        checkpoint_after_failure,
        receipt_after_failure,
        second,
        durable_events,
        receipt,
    ) = asyncio.run(run())

    assert first[-1].type is EventType.SESSION_INTERRUPTED
    assert receipt_after_failure is None
    assert (
        pending_approval_reader.pending_approval_from_checkpoint(checkpoint_after_failure)
        is not None
    )
    assert EventType.SESSION_LIMIT_REACHED in [event.type for event in second]
    assert second[-1].type is EventType.SESSION_INTERRUPTED
    assert receipt is not None
    limit_failures = [
        event
        for event in durable_events
        if event.type is EventType.TOOL_CALL_FAILED
        and event.payload.get("reason") == "limit_reached"
    ]
    assert len(limit_failures) == 1
    assert limit_failures[0].payload["approval_id"] == approval.approval_id
    assert limit_failures[0].payload["idempotency_key"] == (
        tool_execution.tool_idempotency_key(
            session_id=staged.session.id,
            tool_round_id=approval.tool_round_id,
            tool_call_id=approval.tool_call_id,
            approval_id=approval.approval_id,
        )
    )
    checkpoint = asyncio.run(store.load_checkpoint(staged.session.id))
    assert pending_approval_reader.pending_approval_from_checkpoint(checkpoint) is None
    transcript = asyncio.run(store.load_transcript(staged.session.id))
    assert transcript[-1] == deferred_message
    assert transcript.count(deferred_message) == 1
    assert asyncio.run(store.load_deferred_interaction_input(staged.session.id)) is None
    assert provider.requests == []
    assert tool.calls == 0


def test_approval_close_cancellation_materializes_deferred_input_before_propagation() -> None:
    async def run():
        store = _PauseCommittedApprovalCloseStore()
        provider = _RecordingProvider()
        tool = _NeverExecutedTool()
        staged = await _stage_completed_model_boundary(
            store,
            session_id="model-recovery-close-commit-cancellation",
            provider_name=provider.name,
            with_tool_call=True,
        )
        await store.release_run_fence(staged.session.id)
        await store.update_status(staged.session.id, SessionStatus.INTERRUPTED)
        app = _register_runtime(store, provider, tool=tool)
        deferred_message = Message.text("user", "materialize before cancellation propagates")

        _ = [
            event
            async for event in app.resume(
                ResumeRequest(
                    session_id=staged.session.id,
                    messages=[deferred_message],
                )
            )
        ]
        approval = await _private_pending_approval(store, staged.session.id)

        async def resolve() -> list[Event]:
            return [
                event
                async for event in app.resolve_tool_approval(
                    ToolApprovalRequest(
                        session_id=staged.session.id,
                        approval_id=approval.approval_id,
                        tool_round_id=approval.tool_round_id,
                        tool_call_id=approval.tool_call_id,
                        decision=ToolApprovalDecision.DENY,
                    )
                )
            ]

        resolution_task = asyncio.create_task(resolve())
        # This is setup for cancellation at the committed-close barrier, not
        # a five-second approval-throughput contract under parallel CI load.
        await asyncio.wait_for(store.close_committed.wait(), timeout=30)
        assert resolution_task.cancelling() == 0
        resolution_task.cancel("cancel after approval close commit")
        assert resolution_task.cancelling() == 1
        store.release_close_acknowledgement.set()
        try:
            await resolution_task
        except asyncio.CancelledError as cancellation:
            assert cancellation.args == ("cancel after approval close commit",)
        else:
            pytest.fail("Approval close did not preserve caller cancellation.")
        assert resolution_task.cancelled() is True
        # The shield helper consumes the request while durable work drains,
        # then re-raises the captured cancellation as the task's final state.
        assert resolution_task.cancelling() == 0
        return store, provider, tool, staged, deferred_message, approval

    store, provider, tool, staged, deferred_message, approval = asyncio.run(run())

    receipt = asyncio.run(
        store.load_runtime_publication_receipt(
            staged.session.id,
            f"approval-close:{approval.approval_id}",
        )
    )
    checkpoint = asyncio.run(store.load_checkpoint(staged.session.id))
    transcript = asyncio.run(store.load_transcript(staged.session.id))
    session = asyncio.run(store.load(staged.session.id))
    assert receipt is not None
    assert pending_approval_reader.pending_approval_from_checkpoint(checkpoint) is None
    assert session is not None and session.status is SessionStatus.INTERRUPTED
    assert [message.role.value for message in transcript] == [
        "user",
        "assistant",
        "tool",
        "user",
    ]
    assert transcript[-1] == deferred_message
    assert transcript.count(deferred_message) == 1
    assert asyncio.run(store.load_deferred_interaction_input(staged.session.id)) is None
    assert provider.requests == []
    assert tool.calls == 0


@pytest.mark.parametrize("backend", ["memory", "sqlite-retained"])
def test_limit_approval_close_materialization_failure_stays_closed(
    backend: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    addfinalizer = request.addfinalizer

    async def run():
        if backend == "memory":
            store = _FailMaterializationStore(failures=1)
        else:
            store = SQLiteSessionStore(tmp_path / "approval-retention.sqlite")
            addfinalizer(lambda: asyncio.run(store.close()))
            materialize = store.materialize_deferred_interaction_input
            failures = 1

            async def fail_once(session_id: str, **kwargs) -> bool:
                nonlocal failures
                if failures:
                    failures -= 1
                    raise OSError("process stopped before deferred input materialization")
                return await materialize(session_id, **kwargs)

            monkeypatch.setattr(store, "materialize_deferred_interaction_input", fail_once)
        provider = _RecordingProvider()
        tool = _NeverExecutedTool()
        limits = RunLimits(max_total_tokens=1, scope="session")
        staged = await _stage_completed_model_boundary(
            store,
            session_id="model-recovery-limit-close-materialization",
            retain_empty_prefix=backend == "sqlite-retained",
            provider_name=provider.name,
            with_tool_call=True,
            usage={"input_tokens": 10, "output_tokens": 1, "total_tokens": 11},
            limits=limits,
        )
        await store.release_run_fence(staged.session.id)
        await store.update_status(staged.session.id, SessionStatus.INTERRUPTED)
        app = _register_runtime(store, provider, tool=tool)
        deferred_message = Message.text("user", "continue after limit approval retry")

        _ = [
            event
            async for event in app.resume(
                ResumeRequest(
                    session_id=staged.session.id,
                    messages=[deferred_message],
                    limits=limits,
                )
            )
        ]
        approval = await _private_pending_approval(store, staged.session.id)
        request = ToolApprovalRequest(
            session_id=staged.session.id,
            approval_id=approval.approval_id,
            tool_round_id=approval.tool_round_id,
            tool_call_id=approval.tool_call_id,
            decision=ToolApprovalDecision.APPROVE,
            limits=limits,
        )
        failed_close = [event async for event in app.resolve_tool_approval(request)]
        receipt = await store.load_runtime_publication_receipt(
            staged.session.id,
            f"approval-close:{approval.approval_id}",
        )
        checkpoint_after_close = await store.load_checkpoint(staged.session.id)
        session_after_close = await store.load(staged.session.id)
        deferred_after_close = await store.load_deferred_interaction_input(staged.session.id)
        if backend == "sqlite-retained":
            assert receipt is not None
            assert (
                len(await store.load_transcript(staged.session.id)) < receipt.transcript_end_cursor
            )
            assert (
                await store.load_transcript_cursor(staged.session.id)
                == receipt.transcript_end_cursor
            )
        replayed = [event async for event in app.resolve_tool_approval(request)]
        replayed_again = [event async for event in app.resolve_tool_approval(request)]
        assert replayed_again == replayed
        return (
            store,
            provider,
            tool,
            staged,
            deferred_message,
            failed_close,
            receipt,
            checkpoint_after_close,
            session_after_close,
            deferred_after_close,
            replayed,
        )

    (
        store,
        provider,
        tool,
        staged,
        deferred_message,
        failed_close,
        receipt,
        checkpoint_after_close,
        session_after_close,
        deferred_after_close,
        replayed,
    ) = asyncio.run(run())

    assert EventType.SESSION_LIMIT_REACHED in [event.type for event in failed_close]
    assert failed_close[-1].type is EventType.SESSION_FAILED
    assert EventType.SESSION_INTERRUPTED not in [event.type for event in failed_close]
    assert receipt is not None
    assert receipt.intent["decision"] == "limit_reached"
    assert "pending_tool_approval" not in (checkpoint_after_close or {})
    assert "pending_tool_round" not in (checkpoint_after_close or {})
    assert session_after_close is not None
    assert session_after_close.status is SessionStatus.FAILED
    assert deferred_after_close is not None
    assert deferred_after_close.source_messages == [deferred_message]
    records = asyncio.run(store.query_events(EventQuery(session_id=staged.session.id, limit=100)))
    sequence_by_id = {record.event.id: record.sequence for record in records}
    # The retry returns the closure and then the failure stored after it, once.
    [stored_failure] = [r.event.id for r in records if r.event.type is EventType.SESSION_FAILED]
    assert stored_failure.startswith("approval-failure:v1:")
    assert tuple(event.id for event in replayed) == tuple(
        public_event_id(sequence_by_id[event_id])
        for event_id in (*receipt.appended_event_ids, stored_failure)
    )
    transcript = asyncio.run(store.load_transcript(staged.session.id))
    assert transcript[-1] == deferred_message
    assert transcript.count(deferred_message) == 1
    assert asyncio.run(store.load_deferred_interaction_input(staged.session.id)) is None
    assert provider.requests == []
    assert tool.calls == 0


@pytest.mark.parametrize(
    ("case", "tail"),
    [
        (
            "user-message",
            Message.text("user", "this does not close the assistant tool call"),
        ),
        (
            "mismatched-result",
            Message.tool_result(
                tool_call_id="wrong-call",
                tool_name="echo",
                content="wrong identity",
            ),
        ),
        (
            "duplicate-result",
            Message.tool_result(
                results=[
                    ToolResultPart(
                        tool_call_id="call-recovered",
                        tool_name="echo",
                        content="first",
                    ),
                    ToolResultPart(
                        tool_call_id="call-recovered",
                        tool_name="echo",
                        content="duplicate",
                    ),
                ]
            ),
        ),
    ],
)
def test_model_boundary_rejects_invalid_tail_after_missing_tool_round_marker(
    case: str,
    tail: Message,
) -> None:
    async def run() -> None:
        store = InMemorySessionStore()
        provider = _RecordingProvider()
        staged = await _stage_completed_model_boundary(
            store,
            session_id=f"model-recovery-invalid-tool-tail-{case}",
            provider_name=provider.name,
            with_tool_call=True,
        )
        promoted = await store.promote_model_completion_stage(
            staged.session.id,
            stage_id=staged.stage.stage_id,
            expected_run_epoch=staged.session.run_epoch,
        )
        checkpoint = await store.load_checkpoint(staged.session.id)
        assert checkpoint is not None
        checkpoint.pop("pending_tool_round")
        await store.checkpoint(staged.session.id, checkpoint)
        await store.append_transcript_messages(
            staged.session.id,
            [tail],
        )
        app = _register_runtime(store, provider)

        with pytest.raises(RuntimeError, match="does not exactly close"):
            await app._model_completion_recovery.reconcile_model_completion_boundary(
                promoted.session
            )

        assert provider.requests == []

    asyncio.run(run())


def test_model_boundary_rejects_tool_results_without_publication_receipt() -> None:
    async def run() -> None:
        store = InMemorySessionStore()
        provider = _RecordingProvider()
        staged = await _stage_completed_model_boundary(
            store,
            session_id="model-recovery-unreceipted-tool-tail",
            provider_name=provider.name,
            with_tool_call=True,
        )
        promoted = await store.promote_model_completion_stage(
            staged.session.id,
            stage_id=staged.stage.stage_id,
            expected_run_epoch=staged.session.run_epoch,
        )
        checkpoint = await store.load_checkpoint(staged.session.id)
        assert checkpoint is not None
        checkpoint.pop("pending_tool_round")
        await store.checkpoint(staged.session.id, checkpoint)
        assistant_call = staged.assistant_message.content[0]
        assert assistant_call.type == "tool_call"
        await store.append_transcript_messages(
            staged.session.id,
            [
                Message.tool_result(
                    tool_call_id=assistant_call.tool_call_id,
                    tool_name=assistant_call.tool_name,
                    content="forged matching result",
                    model_step_id=assistant_call.model_step_id,
                    model_attempt_id=assistant_call.model_attempt_id,
                    tool_round_id=assistant_call.tool_round_id,
                )
            ],
        )
        app = _register_runtime(store, provider)

        with pytest.raises(RuntimeError, match="without durable tool-round publication provenance"):
            await app._model_completion_recovery.reconcile_model_completion_boundary(
                promoted.session
            )

        assert provider.requests == []

    asyncio.run(run())


def test_model_boundary_accepts_exact_receiptless_approval_continuation() -> None:
    async def run() -> None:
        tail = await _receiptless_pause_tail(
            pause_kind="approval",
            session_id="model-recovery-approval-tail",
        )
        await tail.store.append_events(
            tail.staged.session.id,
            [
                tail.interruption_event,
                tail.resume_event,
                *tail.started_events,
                *tail.terminal_events,
            ],
        )
        await tail.store.append_transcript_messages(
            tail.staged.session.id,
            [tail.tool_result_message],
        )
        app = _register_runtime(tail.store, tail.provider)

        reconciliation = await app._model_completion_recovery.reconcile_model_completion_boundary(
            tail.promoted_session
        )

        assert reconciliation.state == "already_promoted"
        assert reconciliation.transcript_cursor == tail.staged.pointer.transcript_end_cursor + 1
        assert tail.provider.requests == []

    asyncio.run(run())


def test_model_boundary_rejects_receiptless_user_input_continuation() -> None:
    async def run() -> None:
        tail = await _receiptless_pause_tail(
            pause_kind="user-input",
            session_id="model-recovery-user-input-receiptless-tail",
        )
        await tail.store.append_events(
            tail.staged.session.id,
            [
                tail.interruption_event,
                tail.resume_event,
                *tail.started_events,
                *tail.terminal_events,
            ],
        )
        await tail.store.append_transcript_messages(
            tail.staged.session.id,
            [tail.tool_result_message],
        )
        app = _register_runtime(tail.store, tail.provider)

        with pytest.raises(
            RuntimeError,
            match="no exact publication authority",
        ):
            await app._model_completion_recovery.reconcile_model_completion_boundary(
                tail.promoted_session
            )

        assert tail.provider.requests == []

    asyncio.run(run())


@pytest.mark.parametrize("repeated_resume_anchor", [False, True])
def test_model_boundary_accepts_maximum_receiptless_pause_continuation(
    repeated_resume_anchor: bool,
) -> None:
    async def run() -> None:
        tail = await _receiptless_pause_tail(
            pause_kind="approval",
            session_id=(
                "model-recovery-maximum-pause-repeated"
                if repeated_resume_anchor
                else "model-recovery-maximum-pause"
            ),
            tool_call_count=256,
        )
        await tail.store.append_events(
            tail.staged.session.id,
            [tail.interruption_event, tail.resume_event],
        )
        await tail.store.append_events(
            tail.staged.session.id,
            [*tail.started_events, *tail.terminal_events],
        )
        if repeated_resume_anchor:
            await tail.store.append_event(
                tail.staged.session.id,
                tail.resume_event.model_copy(
                    update={"id": f"{tail.resume_event.id}:acknowledgement-retry"},
                    deep=True,
                ),
            )
        await tail.store.append_transcript_messages(
            tail.staged.session.id,
            [tail.tool_result_message],
        )
        tool = _NeverExecutedTool()
        app = _register_runtime(tail.store, tail.provider, tool=tool)

        reconciliation = await app._model_completion_recovery.reconcile_model_completion_boundary(
            tail.promoted_session
        )

        assert reconciliation.state == "already_promoted"
        assert reconciliation.transcript_cursor == tail.staged.pointer.transcript_end_cursor + 1
        assert tool.calls == 0
        assert tail.provider.requests == []

    asyncio.run(run())


@pytest.mark.parametrize(
    "case",
    [
        "ordinary-evidence",
        "missing-resume-anchor",
        "conflicting-pause-id",
        "invalid-idempotency-key",
        "conflicting-started-arguments",
        "type-distinct-started-arguments",
        "duplicate-started-event",
        "resume-anchor-after-lifecycle",
        "missing-pause-origin",
        "forged-pause-origin",
        "denied-executed-result",
        "terminal-without-start",
    ],
)
def test_model_boundary_rejects_invalid_receiptless_pause_provenance(
    case: str,
) -> None:
    async def run() -> None:
        tail = await _receiptless_pause_tail(
            pause_kind="approval",
            session_id=f"model-recovery-invalid-pause-{case}",
            tool_arguments={"value": 1} if case == "type-distinct-started-arguments" else None,
        )
        interruption_event = tail.interruption_event
        resume_event = tail.resume_event
        started_event = tail.started_events[0]
        terminal_event = tail.terminal_events[0]
        events = [interruption_event, resume_event, started_event, terminal_event]
        if case == "ordinary-evidence":
            events = [
                event.model_copy(
                    update={
                        "payload": {
                            key: value
                            for key, value in event.payload.items()
                            if key != "approval_id"
                        }
                    },
                    deep=True,
                )
                for event in events
                if event.type != EventType.SESSION_INTERRUPTED
            ]
        elif case == "missing-resume-anchor":
            events = [interruption_event, started_event, terminal_event]
        elif case == "conflicting-pause-id":
            terminal_event = terminal_event.model_copy(
                update={
                    "payload": {
                        **terminal_event.payload,
                        "approval_id": tail.pause_id + "-other",
                    }
                },
                deep=True,
            )
            events[-1] = terminal_event
        elif case == "invalid-idempotency-key":
            terminal_event = terminal_event.model_copy(
                update={
                    "payload": {
                        **terminal_event.payload,
                        "idempotency_key": "invalid-pause-idempotency-key",
                    }
                },
                deep=True,
            )
            events[-1] = terminal_event
        elif case == "conflicting-started-arguments":
            started_event = started_event.model_copy(
                update={
                    "payload": {
                        **started_event.payload,
                        "arguments": {"value": "different external effect"},
                    }
                },
                deep=True,
            )
            events[2] = started_event
        elif case == "type-distinct-started-arguments":
            started_event = started_event.model_copy(
                update={
                    "payload": {
                        **started_event.payload,
                        "arguments": {"value": True},
                    }
                },
                deep=True,
            )
            events[2] = started_event
        elif case == "duplicate-started-event":
            events.insert(
                3,
                started_event.model_copy(
                    update={"id": f"{started_event.id}:duplicate"},
                    deep=True,
                ),
            )
        elif case == "resume-anchor-after-lifecycle":
            events = [interruption_event, started_event, terminal_event, resume_event]
        elif case == "missing-pause-origin":
            events = [resume_event, started_event, terminal_event]
        elif case == "forged-pause-origin":
            forged_approval = {
                **interruption_event.payload["approval"],
                "tool_name": "different-tool",
            }
            interruption_event = interruption_event.model_copy(
                update={
                    "payload": {
                        **interruption_event.payload,
                        "approval": forged_approval,
                    }
                },
                deep=True,
            )
            events[0] = interruption_event
        elif case == "denied-executed-result":
            resume_event = resume_event.model_copy(
                update={
                    "payload": {
                        **resume_event.payload,
                        "decision": "deny",
                    }
                },
                deep=True,
            )
            events[1] = resume_event
        elif case == "terminal-without-start":
            events = [interruption_event, resume_event, terminal_event]
        else:  # pragma: no cover - parametrization is exhaustive
            raise AssertionError(case)

        await tail.store.append_events(tail.staged.session.id, events)
        await tail.store.append_transcript_messages(
            tail.staged.session.id,
            [tail.tool_result_message],
        )
        app = _register_runtime(tail.store, tail.provider)

        with pytest.raises(RuntimeError):
            await app._model_completion_recovery.reconcile_model_completion_boundary(
                tail.promoted_session
            )

        assert tail.provider.requests == []

    asyncio.run(run())


@pytest.mark.parametrize(
    "case",
    [
        "missing-pause-origin",
        "denied-executed-result",
        "terminal-without-start",
    ],
)
def test_incomplete_recovery_rejects_invalid_receiptless_pause_provenance(
    case: str,
) -> None:
    async def run() -> None:
        tail = await _receiptless_pause_tail(
            pause_kind="approval",
            session_id=f"incomplete-model-recovery-invalid-pause-{case}",
        )
        resume_event = tail.resume_event
        events = [
            tail.interruption_event,
            resume_event,
            *tail.started_events,
            *tail.terminal_events,
        ]
        if case == "missing-pause-origin":
            events.pop(0)
        elif case == "denied-executed-result":
            resume_event = resume_event.model_copy(
                update={
                    "payload": {
                        **resume_event.payload,
                        "decision": "deny",
                    }
                },
                deep=True,
            )
            events[1] = resume_event
        elif case == "terminal-without-start":
            events = [
                tail.interruption_event,
                resume_event,
                *tail.terminal_events,
            ]
        else:  # pragma: no cover - parametrization is exhaustive
            raise AssertionError(case)

        await tail.store.append_events(tail.staged.session.id, events)
        await tail.store.append_transcript_messages(
            tail.staged.session.id,
            [tail.tool_result_message],
        )
        await tail.store.release_run_fence(tail.staged.session.id)
        tool = _NeverExecutedTool()
        app = _register_runtime(tail.store, tail.provider, tool=tool)

        with pytest.raises(RuntimeError):
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=tail.staged.session.id)
            )

        assert tool.calls == 0
        assert tail.provider.requests == []

    asyncio.run(run())


def test_model_boundary_accepts_exact_published_tool_round() -> None:
    async def run() -> None:
        store = InMemorySessionStore()
        provider = _RecordingProvider()
        staged = await _stage_completed_model_boundary(
            store,
            session_id="model-recovery-receipted-tool-tail",
            provider_name=provider.name,
            with_tool_call=True,
        )
        promoted = await store.promote_model_completion_stage(
            staged.session.id,
            stage_id=staged.stage.stage_id,
            expected_run_epoch=staged.session.run_epoch,
        )
        checkpoint = await store.load_checkpoint(staged.session.id)
        pending_round = pending_round_reader.pending_tool_round_from_checkpoint(checkpoint)
        assert pending_round is not None
        pending_call = pending_round.tool_calls[0]
        identity = pending_rounds.pending_tool_round_identity(pending_round).payload()
        idempotency_key = tool_execution.tool_idempotency_key(
            session_id=staged.session.id,
            tool_round_id=pending_round.tool_round_id,
            tool_call_id=pending_call.tool_call_id,
        )
        lifecycle_events = [
            Event(
                type=EventType.TOOL_CALL_STARTED,
                session_id=staged.session.id,
                interaction_id=staged.completion_event.interaction_id,
                agent_name=pending_round.agent_name,
                tool_name=pending_call.tool_name,
                payload={
                    **identity,
                    "tool_call_id": pending_call.tool_call_id,
                    "idempotency_key": idempotency_key,
                    "arguments": pending_call.arguments,
                },
            ),
            Event(
                type=EventType.TOOL_CALL_COMPLETED,
                session_id=staged.session.id,
                interaction_id=staged.completion_event.interaction_id,
                agent_name=pending_round.agent_name,
                tool_name=pending_call.tool_name,
                payload={
                    **identity,
                    "tool_call_id": pending_call.tool_call_id,
                    "idempotency_key": idempotency_key,
                    "result": ToolResult(content="durably published result").model_dump(
                        mode="json"
                    ),
                },
            ),
        ]
        await store.append_events(staged.session.id, lifecycle_events)
        prepared = tool_round_publication.prepare_tool_round_publication(
            session_id=staged.session.id,
            pending_round=pending_round,
            source_checkpoint=checkpoint,
            durable_events=lifecycle_events,
            expected_statuses={SessionStatus.RUNNING},
            expected_run_epoch=staged.session.run_epoch,
            expected_transcript_cursor=staged.pointer.transcript_end_cursor,
        )
        await tool_round_publication.publish_tool_round_publication(
            prepared,
            session_store=store,
            event_writer=RuntimeEventWriter(
                session_store=store,
                budget_store=InMemoryBudgetStore(),
                event_sinks=[],
            ),
        )
        app = _register_runtime(store, provider)

        reconciliation = await app._model_completion_recovery.reconcile_model_completion_boundary(
            promoted.session
        )

        assert reconciliation.state == "already_promoted"
        assert reconciliation.transcript_cursor == staged.pointer.transcript_end_cursor + 1
        assert provider.requests == []

    asyncio.run(run())


def test_incomplete_recovery_replays_lost_promotion_acknowledgement_exactly() -> None:
    async def run():
        store = _PromotionAcknowledgementLostStore()
        provider = _RecordingProvider()
        staged = await _stage_completed_model_boundary(
            store,
            session_id="model-recovery-promotion-ack-loss",
            provider_name=provider.name,
        )
        await store.release_run_fence(staged.session.id)
        app = _register_runtime(store, provider)

        await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=staged.session.id)
        )
        return store, provider, staged

    store, provider, staged = asyncio.run(run())
    session_id = staged.session.id
    transcript = asyncio.run(store.load_transcript(session_id))
    durable_events = asyncio.run(store.load_events(session_id))

    assert store.lost_acknowledgement is True
    assert store.promotion_calls == 2
    assert provider.requests == []
    assert transcript == [staged.user_message, staged.assistant_message]
    assert [event for event in durable_events if event.type == EventType.MODEL_COMPLETED] == [
        staged.completion_event
    ]
    assert asyncio.run(store.load_active_model_completion_stage(session_id)) is None
    assert (
        asyncio.run(
            store.load_runtime_publication_receipt(
                session_id,
                staged.stage.logical_step_id,
            )
        )
        is not None
    )


def test_recovery_plan_requires_explicit_model_terminal_disposition() -> None:
    async def run() -> None:
        store = InMemorySessionStore()
        provider = _RecordingProvider()

        async def seed_crashed_stage() -> None:
            await _stage_in_flight_model_boundary(
                store,
                session_id="model-recovery-plan-explicit-disposition",
                provider_name=provider.name,
                dispatched=True,
                reservation_ids=(),
            )

        await asyncio.create_task(seed_crashed_stage())
        app = _register_runtime(store, provider)
        plan = await app.plan_recovery(
            RecoveryPlanRequest(
                selection=RecoveryPlanSelection(
                    session_ids=("model-recovery-plan-explicit-disposition",)
                )
            )
        )
        item = plan.items[0]

        assert item.active_model_stage is not None
        assert item.active_model_stage.dispatched is True
        assert RecoveryBlockerCode.MODEL_EFFECT_OUTCOME_UNKNOWN in {
            blocker.code for blocker in item.blockers
        }
        assert RecoveryPlanAction.AUTOMATIC_REPAIR not in item.allowed_actions
        assert RecoveryPlanAction.MODEL_MARK_INTERRUPTED in item.allowed_actions

        receipt = await app.execute_recovery(
            RecoveryExecutionRequest(
                plan=plan,
                execution_id="model-terminal-disposition",
                decisions=(
                    RecoveryDecision(
                        item_id=item.item_id,
                        action=RecoveryPlanAction.MODEL_MARK_INTERRUPTED,
                    ),
                ),
            )
        )

        assert receipt.items[0].status is RecoveryItemExecutionStatus.EXECUTED
        assert receipt.items[0].final_session_status is SessionStatus.INTERRUPTED
        assert await store.load_active_model_completion_stage(item.session_id) is None
        assert provider.requests == []

    asyncio.run(run())
