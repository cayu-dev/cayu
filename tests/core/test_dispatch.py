from __future__ import annotations

import asyncio
import base64
import os
import sqlite3
import threading
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import Any, NamedTuple
from uuid import uuid4

import pytest
from pydantic import SecretStr
from tests.core._execution_profile_fixtures import (
    admit_test_invocation,
    checkpoint_with_rebound_test_invocation_profile,
    runtime_interaction_started_event,
)

from cayu._exception_groups import exception_cause, iter_exception_tree
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.approvals.tools import PendingToolCallApproval, ResolutionActor, ResolutionActorSource
from cayu.build_provenance import current_runtime_build_provenance
from cayu.configuration import CayuConfig, RunCeiling, RunDefaults
from cayu.context.structured_output import NativeStructuredOutputUnsupported, StructuredOutputSpec
from cayu.events import (
    Event,
    EventType,
    event_with_runtime_envelope_authority,
    event_with_runtime_generated_id,
    event_with_runtime_payload_authority,
)
from cayu.messages import Message, ProviderStatePart, TextPart
from cayu.observability.hooks import RuntimeHook, RuntimeHookContext
from cayu.providers.base import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.runtime import _execution_profile_continuation as execution_profile_continuation
from cayu.runtime._diagnostics import ExceptionDiagnostic, exception_diagnostic
from cayu.runtime._durable_worker_loop import DurableWorkerMetrics
from cayu.runtime._model_completion_contracts import ModelCompletionBoundaryReconciliation
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.execution_profiles import (
    ACTIVE_INVOCATION_EXECUTION_PROFILE_CHECKPOINT_KEY,
    ExecutionProfileAdoptionIntent,
    ExecutionProfileAuthorityDecision,
    ExecutionProfileComponentClass,
    ExecutionProfileDecision,
    ExecutionProfileDecisionKind,
    ExecutionProfilePolicy,
    ExecutionProfilePolicyAction,
    ExecutionProfilePolicyRequest,
    ExecutionProfilePolicyResult,
    active_invocation_execution_profile_from_checkpoint,
    active_invocation_execution_profile_is_released,
    build_execution_profile_identity,
    changed_execution_profile_components,
    checkpoint_with_active_invocation_execution_profile,
    execution_profile_decision_payload,
    execution_profile_from_session_metadata,
    execution_profile_with_component,
)
from cayu.runtime.public_authority import (
    PublicAuthorityAliasCodec,
    PublicAuthorityAliasKeyring,
)
from cayu.sessions import _pending_tool_round as pending_rounds
from cayu.sessions._checkpoint_preservation import _invocation_lifecycle_authority_mutation_scope
from cayu.sessions._execution_profile_rules import SessionModelTransition
from cayu.sessions._model_failover import ModelTarget
from cayu.sessions._terminal_evidence import (
    QueuedDispatchTerminalReceipt,
    _checkpoint_with_session_run_operation,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.forks import (
    ForkSourceSnapshot,
    fork_source_state_sha256,
    session_fork_profile_relationship,
    validate_profiled_fork_evidence,
)
from cayu.sessions.invocation import (
    InvocationOrigin,
    InvocationOriginTrust,
    SessionExecutionSource,
    SessionInvocation,
    SessionInvocationBinding,
    TaskExecutionSource,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import Session, SessionIdentity, SessionStatus, SessionStatusConflict
from cayu.sessions.recovery import IncompleteSessionRecoveryAction
from cayu.sessions.requests import (
    ForkSessionRequest,
    ResumeRequest,
    RunRequest,
    _fork_initial_invocation_request_sha256,
)
from cayu.sessions.transcript_input import session_input_messages_sha256
from cayu.sessions.transcript_queries import fork_source_transcript_sha256
from cayu.storage.sqlite import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks.cancellation import _task_cancellation_requested
from cayu.tasks.creation import TaskCreate, task_create_with_runtime_invocation
from cayu.tasks.dispatch import (
    _STALLED_RECOVERED_ACTIONS,
    DispatchHandle,
    DispatchRequest,
    DispatchStatus,
    TaskStoreDispatcher,
    _dispatch_status_after_event,
    _DispatchLeaseAuthority,
    _new_queued_dispatch_envelope,
    _queued_dispatch_task_id,
    _QueuedDispatchAuthorityRejected,
    _QueuedDispatchEnvelope,
    _QueuedDispatchSettlement,
    _QueuedDispatchSettlementState,
    copy_dispatch_request,
)
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import Task, TaskClaimLost, TaskStatus
from cayu.tasks.store import TaskStore
from cayu.tasks.terminalization import TaskTerminalizationRequest, TaskTerminalKind
from cayu.tools.base import Tool, ToolContext, ToolResult, ToolSpec
from cayu.tools.exposure import ToolCapabilityCeiling
from cayu.tools.grants import TargetedToolGrant
from cayu.vaults.redaction import REDACTED_SECRET, SecretRedactor
from cayu.workspaces.observation_recovery import (
    workspace_observation_recovery_rejected,
)

_DISPATCH_TASK_TYPE = "cayu.dispatch"
_TEST_DISPATCH_ROOTS: dict[str, str] = {}
_TEST_DISPATCH_SESSION_INSTANCES: dict[str, str] = {}


def test_dispatch_worker_rejects_missing_cancellation_reconciliation_before_claim() -> None:
    class UnsupportedCancellationStore(InMemoryTaskStore):
        supports_task_cancellation_reconciliation = False

    async def scenario() -> None:
        store = UnsupportedCancellationStore()
        dispatcher = TaskStoreDispatcher(store)
        app = CayuApp(task_store=store, enable_logging=False)
        created = await store.create_task(
            TaskCreate(task_id="unsupported-dispatch", type=_DISPATCH_TASK_TYPE)
        )

        with pytest.raises(
            NotImplementedError,
            match="cancellation reconciliation before they can claim work",
        ):
            await dispatcher.process_next(app, worker_id="unsupported-dispatch-worker")
        assert await store.load_task(created.id) == created

    asyncio.run(scenario())


def test_dispatch_owner_lost_reconciliation_uses_store_owned_time() -> None:
    async def scenario() -> None:
        now = {"value": datetime(2026, 1, 1, tzinfo=UTC)}
        store = InMemoryTaskStore(ownership_clock=lambda: now["value"])
        dispatcher = TaskStoreDispatcher(store)
        created = await store.create_task(
            TaskCreate(task_id="store-time-dispatch", type=_DISPATCH_TASK_TYPE)
        )
        claimed = await store.claim_task(
            "store-time-dispatch-worker",
            TaskQuery(type=_DISPATCH_TASK_TYPE),
            lease_seconds=5,
        )
        assert claimed is not None
        requested = await store.cancel_task(created.id, {"code": "dispatch_cancelled"})
        assert requested.lease_expires_at is not None
        now["value"] = requested.lease_expires_at + timedelta(seconds=1)

        await dispatcher._settle_dispatch_cancellation_after_quiescence(
            created.id,
            "store-time-dispatch-worker",
            claim_generation=claimed.claim_generation,
        )
        terminal = await store.load_task(created.id)
        assert terminal is not None
        assert terminal.status is TaskStatus.CANCELLED
        assert terminal.status_payload is not None
        reconciliation = terminal.status_payload["cancellation_reconciliation"]
        assert datetime.fromisoformat(reconciliation["reconciliation_requested_at"]) == (
            requested.lease_expires_at
        )

    asyncio.run(scenario())


class FakeProvider(ModelProvider):
    name = "fake"

    def __init__(self, events: list[list[ModelStreamEvent]]) -> None:
        self.event_batches = events
        self.requests: list[ModelRequest] = []

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:dispatch:fake-provider",
            behavior_version="1",
            implementation_version="1",
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        batch_index = len(self.requests)
        self.requests.append(request)
        if batch_index >= len(self.event_batches):
            raise AssertionError(f"No fake provider event batch for request {batch_index}")
        for event in self.event_batches[batch_index]:
            yield event


class NativeStructuredOutputFakeProvider(FakeProvider):
    supports_native_structured_output = True


class ModelAwareOptionsFakeProvider(FakeProvider):
    def request_fingerprint_options(self, request: ModelRequest) -> dict[str, Any]:
        return {"test": {"effective_model": request.model}}


class PortableMessageRejectingFakeProvider(FakeProvider):
    def preflight_portable_messages(
        self,
        *,
        model: str,
        messages: list[Message],
        tools: list[dict[str, Any]],
    ) -> None:
        del model, messages, tools
        raise ValueError("Target provider cannot render the portable transcript.")


class ProfileTool(Tool):
    def __init__(self, name: str) -> None:
        self.spec = ToolSpec(
            name=name,
            description="Profile-bound dispatch test tool.",
            input_schema={"type": "object", "properties": {}},
            effect="none",
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name=f"tests:dispatch:profile-tool:{name}",
                behavior_version="1",
                implementation_version="1",
            ),
        )
        super().__init__()
        self.calls = 0

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        del ctx, args
        self.calls += 1
        return ToolResult(content="ok")


class Harness(NamedTuple):
    app: CayuApp
    store: InMemorySessionStore | SQLiteSessionStore
    tasks: TaskStore
    provider: FakeProvider
    dispatcher: TaskStoreDispatcher


class _SecretFreeDispatchRuntime:
    """Test runtime implementing the mandatory durable-dispatch boundary."""

    lifecycle_state = "open"

    @staticmethod
    async def _run_worker_step(step):
        return await step()

    @staticmethod
    def redact_dispatch_request(request: DispatchRequest) -> DispatchRequest:
        return copy_dispatch_request(request)

    @staticmethod
    def redact_json(value: Any) -> Any:
        return SecretRedactor().redact_json(value)

    @staticmethod
    def redact_exception_diagnostic(
        error: BaseException,
        *,
        empty_message: str,
        nonportable_message: str,
    ) -> ExceptionDiagnostic:
        return exception_diagnostic(
            error,
            empty_message=empty_message,
            nonportable_message=nonportable_message,
        )

    @staticmethod
    async def session_invocation_for_dispatch(session_id: str) -> SessionInvocationBinding:
        return SessionInvocationBinding(
            id=session_id,
            session_instance_id=_TEST_DISPATCH_SESSION_INSTANCES.setdefault(
                session_id,
                str(uuid4()),
            ),
            invocation=SessionInvocation(
                origin=InvocationOrigin(trust=InvocationOriginTrust.UNATTRIBUTED),
                root_invocation_id=_TEST_DISPATCH_ROOTS.setdefault(
                    session_id,
                    str(uuid4()),
                ),
                root_session_id=session_id,
                source=SessionExecutionSource.SDK_RUN,
            ),
        )

    async def _prepare_queued_dispatch(
        self,
        request: DispatchRequest,
        *,
        queue_task_id: str,
    ) -> _QueuedDispatchEnvelope:
        return _test_dispatch_envelope(request, queue_task_id=queue_task_id)

    async def _dispatch_queued(
        self,
        envelope: _QueuedDispatchEnvelope,
    ) -> AsyncIterator[Event]:
        status = DispatchStatus.SUBMITTED
        async for event in self.dispatch_inline(envelope.request):
            status = _dispatch_status_after_event(event, fallback=status)
            yield event
        if status is not DispatchStatus.SUBMITTED:
            self._test_terminal_status = status

    async def _queued_dispatch_requests_match(
        self,
        existing: DispatchRequest,
        candidate: DispatchRequest,
    ) -> bool:
        return existing == candidate

    async def _queued_dispatch_settlement_state(
        self,
        envelope: _QueuedDispatchEnvelope,
    ) -> _QueuedDispatchSettlement:
        del envelope
        terminal_status = getattr(self, "_test_terminal_status", None)
        if terminal_status is None:
            return _QueuedDispatchSettlement(_QueuedDispatchSettlementState.NOT_ADMITTED)
        return _QueuedDispatchSettlement(
            _QueuedDispatchSettlementState.TERMINAL_EVIDENCE_DURABLE,
            terminal_status=terminal_status,
        )

    async def _list_queued_dispatch_terminal_receipts(self, query):
        del query
        return []

    async def _acknowledge_queued_dispatch(
        self,
        envelope: _QueuedDispatchEnvelope,
        *,
        dispatch_status: DispatchStatus,
        receipt=None,
    ) -> None:
        del envelope, dispatch_status, receipt


def _batch(text: str) -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.text_delta(text),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]


def _build(
    batches: list[list[ModelStreamEvent]],
    *,
    task_store: TaskStore | None = None,
    task_type: str = _DISPATCH_TASK_TYPE,
    recover_stalled_sessions_after_seconds: int | None = None,
    secret_redactor: SecretRedactor | None = None,
    session_store: InMemorySessionStore | SQLiteSessionStore | None = None,
    runtime_hooks: list[RuntimeHook] | None = None,
    config: CayuConfig | None = None,
) -> Harness:
    store = InMemorySessionStore() if session_store is None else session_store
    tasks = task_store if task_store is not None else InMemoryTaskStore()
    provider = FakeProvider(batches)
    dispatcher = TaskStoreDispatcher(
        tasks,
        task_type=task_type,
        recover_stalled_sessions_after_seconds=recover_stalled_sessions_after_seconds,
    )
    app = CayuApp(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        enable_logging=False,
        secret_redactor=secret_redactor,
        runtime_hooks=[] if runtime_hooks is None else runtime_hooks,
        config=config,
    )
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))
    return Harness(app, store, tasks, provider, dispatcher)


def _configured_app(
    *,
    session_store,
    task_store,
    dispatcher: TaskStoreDispatcher,
    provider: ModelProvider,
    tools: list[Tool] | None = None,
) -> CayuApp:
    app = CayuApp(
        session_store=session_store,
        task_store=task_store,
        dispatcher=dispatcher,
        enable_logging=False,
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[] if tools is None else tools,
    )
    return app


def _create_resumable_session(app: CayuApp, session_id: str) -> None:
    async def run() -> None:
        async for _ in app.run(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "first request")],
            )
        ):
            pass

    asyncio.run(run())


def _dispatch_request(session_id: str, dispatch_id: str) -> DispatchRequest:
    return DispatchRequest(
        session_id=session_id,
        dispatch_id=dispatch_id,
        messages=[Message.text("user", "queued work")],
    )


def _test_dispatch_envelope(
    request: DispatchRequest,
    *,
    queue_task_id: str,
) -> _QueuedDispatchEnvelope:
    profile = build_execution_profile_identity(
        runtime_name="test",
        runtime_version="1",
        provider_name="fake",
        model="fake-model",
        durable_system_prompt=None,
        direct_tools=(),
        tool_catalogue_revision=f"sha256:{'c' * 64}",
    )
    return _new_queued_dispatch_envelope(
        queue_task_id=queue_task_id,
        request=request,
        session_instance_fingerprint="1" * 64,
        source_profile=profile,
        required_profile=profile,
    )


def test_submit_enqueues_pending_task_without_running() -> None:
    # Only the initial run consumes a batch; the dispatch must NOT run on submit.
    h = _build([_batch("first answer")])
    _create_resumable_session(h.app, "sess_submit")

    handle = asyncio.run(h.app.dispatch(_dispatch_request("sess_submit", "d_submit")))

    assert handle.status == DispatchStatus.SUBMITTED
    assert handle.backend == "task_store"
    assert handle.dispatch_id == "d_submit"
    # Not run yet: the provider only saw the initial request.
    assert len(h.provider.requests) == 1

    # The work was persisted as a claimable (session-unbound) PENDING dispatch task that
    # carries the serialized request; the target session_id rides in the payload.
    task = asyncio.run(h.tasks.load_task(handle.metadata["queue_task_id"]))
    assert task is not None
    assert task.type == _DISPATCH_TASK_TYPE
    assert task.status == TaskStatus.PENDING
    assert task.session_id is None
    assert task.input["dispatch"]["request"]["session_id"] == "sess_submit"
    assert task.input["dispatch"]["request"]["dispatch_id"] == "d_submit"
    assert "operation_kind" not in task.input["dispatch"]
    assert "prepared_subagent" not in task.input["dispatch"]
    assert (
        task.input["dispatch"]["required_profile"]["fingerprint"]
        == (handle.metadata["required_execution_profile_fingerprint"])
    )
    session = asyncio.run(h.store.load("sess_submit"))
    assert session is not None
    assert task.invocation.origin == session.invocation.origin
    assert task.invocation.root_invocation_id == session.invocation.root_invocation_id
    assert task.invocation.root_session_id == session.invocation.root_session_id
    assert task.invocation.source is TaskExecutionSource.TASK_DISPATCH


def test_exact_session_fork_admits_first_invocation_through_ordinary_dispatch() -> None:
    h = _build([_batch("source answer"), _batch("child answer")])
    source_session_id = "sess_independent_fork_source"
    child_session_id = "sess_independent_fork_child"
    initial_dispatch_id = "dispatch_independent_fork_child"
    _create_resumable_session(h.app, source_session_id)

    async def scenario() -> tuple[ForkSourceSnapshot, DispatchHandle, DispatchHandle | None]:
        source = await h.app.snapshot_fork_source(source_session_id)
        invocation = ResumeRequest(
            session_id=child_session_id,
            messages=[Message.text("user", "run independent child")],
            metadata={"application_branch": "child-a"},
            max_steps=3,
        )
        fork = ForkSessionRequest(
            source_session_id=source_session_id,
            session_id=child_session_id,
            expected_source=source,
            initial_invocation=invocation,
            initial_dispatch_id=initial_dispatch_id,
            metadata={"application_branch": "child-a"},
        )
        fork_events = [event async for event in h.app.fork_session(fork)]
        assert [event.type for event in fork_events] == [EventType.SESSION_FORKED]
        assert fork_events[0].payload["source_run_epoch"] == source.run_epoch
        assert fork_events[0].payload["source_instance_fingerprint"] == (
            source.source_instance_fingerprint
        )
        assert fork_events[0].payload["source_transcript_cursor"] == (source.transcript_cursor)
        assert fork_events[0].payload["source_transcript_sha256"] == (source.transcript_sha256)
        assert fork_events[0].payload["source_checkpoint_sha256"] == (source.checkpoint_sha256)
        assert fork_events[0].payload["source_execution_profile_fingerprint"] == (
            source.execution_profile_fingerprint
        )
        assert fork_events[0].payload["initial_dispatch_id"] == initial_dispatch_id
        request = DispatchRequest(
            session_id=child_session_id,
            dispatch_id=initial_dispatch_id,
            messages=invocation.messages,
            metadata=invocation.metadata,
            max_steps=invocation.max_steps,
        )
        submitted = await h.app.dispatch(request)
        replayed = await h.app.dispatch(request)
        assert replayed.metadata["queue_task_id"] == submitted.metadata["queue_task_id"]
        assert (
            replayed.metadata["dispatch_operation_id"]
            == (submitted.metadata["dispatch_operation_id"])
        )
        assert replayed.metadata["idempotent_submission"] is True
        assert len(h.provider.requests) == 1
        task = await h.tasks.load_task(submitted.metadata["queue_task_id"])
        assert task is not None
        assert task.type == h.dispatcher.exact_fork_task_type
        assert task.input["dispatch"]["schema_version"] == 4
        assert task.input["dispatch"]["exact_fork_source_state_sha256"] == (
            fork_source_state_sha256(source)
        )
        envelope = _QueuedDispatchEnvelope.model_validate(task.input["dispatch"])
        for mismatched_commitment in (None, "0" * 64):
            mismatched_envelope = _new_queued_dispatch_envelope(
                queue_task_id=envelope.queue_task_id,
                request=envelope.request,
                session_instance_fingerprint=envelope.session_instance_fingerprint,
                source_profile=envelope.source_profile,
                required_profile=envelope.required_profile,
                exact_fork_source_state_sha256=mismatched_commitment,
            )
            with pytest.raises(
                _QueuedDispatchAuthorityRejected,
                match="protocol conflicts with its target fork relationship",
            ):
                await h.app._queued_dispatch_settlement_state(mismatched_envelope)
        mismatched_dispatch_envelope = _new_queued_dispatch_envelope(
            queue_task_id=envelope.queue_task_id,
            request=envelope.request.model_copy(
                update={"dispatch_id": "dispatch_independent_fork_alternate"},
                deep=True,
            ),
            session_instance_fingerprint=envelope.session_instance_fingerprint,
            source_profile=envelope.source_profile,
            required_profile=envelope.required_profile,
            exact_fork_source_state_sha256=envelope.exact_fork_source_state_sha256,
        )
        with pytest.raises(
            _QueuedDispatchAuthorityRejected,
            match="identity conflicts with the target fork's first invocation",
        ):
            await h.app._queued_dispatch_settlement_state(mismatched_dispatch_envelope)
        assert (
            await h.tasks.claim_task(
                "revision-40-worker",
                TaskQuery(type=_DISPATCH_TASK_TYPE),
                lease_seconds=300,
            )
            is None
        )
        completed = await h.dispatcher.process_next(
            h.app,
            worker_id="worker_independent_fork_child",
        )
        return source, submitted, completed

    source, submitted, completed = asyncio.run(scenario())

    assert source.source_session_id == source_session_id
    assert source.status is SessionStatus.COMPLETED
    assert submitted.status is DispatchStatus.SUBMITTED
    assert completed is not None
    assert completed.status is DispatchStatus.COMPLETED
    assert len(h.provider.requests) == 2
    child = asyncio.run(h.store.load(child_session_id))
    assert child is not None
    assert child.parent_session_id == source_session_id
    assert child.causal_budget_id == source.causal_budget_id
    assert child.status is SessionStatus.COMPLETED
    assert child.run_epoch > 0
    assert child.metadata["cayu:fork_source_snapshot"] == source.model_dump(mode="json")
    relationship = session_fork_profile_relationship(child)
    assert relationship is not None
    assert relationship.schema_version == 2
    assert relationship.source_state_sha256 == fork_source_state_sha256(source)
    assert relationship.initial_dispatch_id == initial_dispatch_id
    assert (
        child.metadata["cayu:fork_execution_profile"]["source_state_sha256"]
        == relationship.source_state_sha256
    )


# A step ceiling below the invocation's own value, and a token ceiling over omitted limits.
@pytest.mark.parametrize("ceiling", [RunCeiling(max_steps=2), RunCeiling(max_tool_calls=5)])
def test_exact_fork_first_invocation_above_the_run_ceiling_runs_capped(ceiling) -> None:
    h = _build(
        [_batch("source answer"), _batch("child answer")],
        config=CayuConfig(run=RunDefaults(ceiling=ceiling)),
    )
    _create_resumable_session(h.app, "sess_ceiling_source")

    async def scenario() -> DispatchHandle | None:
        source = await h.app.snapshot_fork_source("sess_ceiling_source")
        invocation = ResumeRequest(
            session_id="sess_ceiling_child",
            messages=[Message.text("user", "run child")],
            max_steps=50,
        )
        fork = ForkSessionRequest(
            source_session_id="sess_ceiling_source",
            session_id="sess_ceiling_child",
            expected_source=source,
            initial_invocation=invocation,
            initial_dispatch_id="dispatch_ceiling_child",
        )
        async for _ in h.app.fork_session(fork):
            pass
        # The caller dispatches what it asked for; both sides are capped the same way.
        await h.app.dispatch(
            DispatchRequest(
                session_id="sess_ceiling_child",
                dispatch_id="dispatch_ceiling_child",
                messages=invocation.messages,
                max_steps=50,
            )
        )
        return await h.dispatcher.process_next(h.app, worker_id="worker_ceiling")

    completed = asyncio.run(scenario())
    assert completed is not None and completed.status is DispatchStatus.COMPLETED


def test_fork_rejects_malformed_egress_transition_before_child_publication() -> None:
    h = _build([_batch("source answer")])
    source_session_id = "sess_malformed_egress_fork_source"
    child_session_id = "sess_malformed_egress_fork_child"
    _create_resumable_session(h.app, source_session_id)

    async def scenario() -> None:
        await h.store.checkpoint(
            source_session_id,
            {"cayu:egress_authority_transition": {}},
        )

        with pytest.raises(RuntimeError, match="egress authority transition is malformed"):
            await h.app.snapshot_fork_source(source_session_id)
        with pytest.raises(RuntimeError, match="egress authority transition is malformed"):
            async for _ in h.app.fork_session(
                ForkSessionRequest(
                    source_session_id=source_session_id,
                    session_id=child_session_id,
                )
            ):
                pass

        assert await h.store.load(child_session_id) is None

    asyncio.run(scenario())


def test_exact_fork_atomically_rejects_egress_transition_after_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("source answer")])
    source_session_id = "sess_atomic_egress_fork_source"
    child_session_id = "sess_atomic_egress_fork_child"
    _create_resumable_session(h.app, source_session_id)

    async def scenario() -> None:
        source = await h.app.snapshot_fork_source(source_session_id)
        create_profiled_fork = h.store.create_profiled_fork

        async def add_egress_transition_then_create_fork(**kwargs):
            await h.store.checkpoint(
                source_session_id,
                {"cayu:egress_authority_transition": {}},
            )
            return await create_profiled_fork(**kwargs)

        monkeypatch.setattr(
            h.store,
            "create_profiled_fork",
            add_egress_transition_then_create_fork,
        )
        with pytest.raises(RuntimeError, match="egress authority transition is malformed"):
            async for _ in h.app.fork_session(
                ForkSessionRequest(
                    source_session_id=source_session_id,
                    session_id=child_session_id,
                    expected_source=source,
                )
            ):
                pass

        assert await h.store.load(child_session_id) is None

    asyncio.run(scenario())


def test_exact_session_fork_preserves_retained_transcript_authority(tmp_path) -> None:
    store = SQLiteSessionStore(tmp_path / "retained-exact-fork.sqlite")
    h = _build([_batch("template answer")], session_store=store)

    async def scenario() -> None:
        async for _ in h.app.run(
            RunRequest(
                agent_name="assistant",
                session_id="sess_retained_exact_template",
                messages=[Message.text("user", "establish runtime identity")],
            )
        ):
            pass
        template = await store.load("sess_retained_exact_template")
        assert template is not None
        execution_profile = execution_profile_from_session_metadata(template.metadata)
        assert execution_profile is not None

        source = await store.create(
            RunRequest(
                agent_name="assistant",
                session_id="sess_retained_exact_source",
                messages=[],
                tool_capability_ceiling=ToolCapabilityCeiling(tool_names=()),
            ),
            identity=SessionIdentity(
                provider_name="fake",
                model="fake-model",
                runtime_name=template.runtime_name,
                runtime_version=template.runtime_version,
                runtime_build_provenance=template.runtime_build_provenance,
                execution_profile=execution_profile,
            ),
        )
        await store.append_transcript_messages(
            source.id,
            [Message.text("user", f"retained-{index}") for index in range(5)],
        )
        source = await store.update_status(source.id, SessionStatus.COMPLETED)
        assert await store.compact_transcript(source.id, keep_last=2) == 3

        retained = await store.load_transcript_snapshot(source.id)
        assert retained.cursor == 5
        assert [record.index for record in retained.records] == [3, 4]
        snapshot = await h.app.snapshot_fork_source(source.id)
        assert snapshot.transcript_sha256 == fork_source_transcript_sha256(retained)

        events = [
            event
            async for event in h.app.fork_session(
                ForkSessionRequest(
                    source_session_id=source.id,
                    session_id="sess_retained_exact_child",
                    expected_source=snapshot,
                )
            )
        ]
        assert [event.type for event in events] == [EventType.SESSION_FORKED]
        child_transcript = await store.load_transcript("sess_retained_exact_child")
        assert [message.content[0].text for message in child_transcript] == [
            "retained-3",
            "retained-4",
        ]

        await store.append_transcript_messages(
            source.id,
            [Message.text("user", "retained-5")],
        )
        with pytest.raises(ValueError, match="atomic copy validation"):
            async for _ in h.app.fork_session(
                ForkSessionRequest(
                    source_session_id=source.id,
                    session_id="sess_stale_retained_exact_child",
                    expected_source=snapshot,
                )
            ):
                pass
        assert await store.load("sess_stale_retained_exact_child") is None

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(store.close())


def test_fork_source_state_commitment_excludes_redacted_authority_identifiers() -> None:
    snapshot = ForkSourceSnapshot(
        source_session_id="private-source-alpha",
        source_instance_fingerprint="1" * 64,
        status=SessionStatus.COMPLETED,
        run_epoch=3,
        transcript_cursor=7,
        transcript_sha256="2" * 64,
        checkpoint_sha256="3" * 64,
        execution_profile_fingerprint="4" * 64,
        causal_budget_id="private-budget-alpha",
    )
    different_authority = snapshot.model_copy(
        update={
            "source_session_id": "private-source-bravo",
            "causal_budget_id": "private-budget-bravo",
        },
        deep=True,
    )

    assert fork_source_state_sha256(snapshot) == fork_source_state_sha256(different_authority)
    assert fork_source_state_sha256(snapshot) != fork_source_state_sha256(
        snapshot.model_copy(update={"run_epoch": snapshot.run_epoch + 1}, deep=True)
    )


def test_ordinary_fork_profile_metadata_preserves_schema_v1_shape() -> None:
    h = _build([_batch("source answer")])
    source_session_id = "sess_ordinary_profile_shape_source"
    child_session_id = "sess_ordinary_profile_shape_child"
    _create_resumable_session(h.app, source_session_id)

    async def scenario() -> Session:
        async for _ in h.app.fork_session(
            ForkSessionRequest(
                source_session_id=source_session_id,
                session_id=child_session_id,
            )
        ):
            pass
        child = await h.store.load(child_session_id)
        assert child is not None
        return child

    child = asyncio.run(scenario())
    relationship = session_fork_profile_relationship(child)

    assert relationship is not None
    assert relationship.schema_version == 1
    assert relationship.source_state_sha256 is None
    assert "source_state_sha256" not in child.metadata["cayu:fork_execution_profile"]
    assert (
        child.metadata["cayu:fork_execution_profile"]["source_environment_allocation_owners"] == []
    )


@pytest.mark.parametrize(
    "field_name",
    [
        "source_environment_allocation_owners",
        "source_instance_fingerprint",
        "source_run_epoch",
        "source_transcript_cursor",
        "source_transcript_sha256",
        "source_checkpoint_sha256",
        "source_execution_profile_fingerprint",
    ],
)
def test_profiled_fork_evidence_binds_exact_source_event_to_child_metadata(
    field_name: str,
) -> None:
    h = _build([_batch("source answer")])
    source_session_id = f"sess_exact_evidence_source_{field_name}"
    child_session_id = f"sess_exact_evidence_child_{field_name}"
    _create_resumable_session(h.app, source_session_id)

    async def scenario() -> tuple[Session, list[Event]]:
        source = await h.app.snapshot_fork_source(source_session_id)
        async for _ in h.app.fork_session(
            ForkSessionRequest(
                source_session_id=source_session_id,
                session_id=child_session_id,
                expected_source=source,
            )
        ):
            pass
        child = await h.store.load(child_session_id)
        records = await h.store.query_events(EventQuery(session_id=child_session_id))
        assert child is not None
        return child, [record.event for record in records]

    child, events = asyncio.run(scenario())
    relationship = session_fork_profile_relationship(child)
    fork_event_index = next(
        index for index, event in enumerate(events) if event.type is EventType.SESSION_FORKED
    )
    fork_event = events[fork_event_index]
    tampered_payload = dict(fork_event.payload)
    original = tampered_payload[field_name]
    tampered_payload[field_name] = (
        original + 1 if type(original) is int else (("0" if original != "0" * 64 else "1") * 64)
    )
    events[fork_event_index] = fork_event.model_copy(
        update={"payload": tampered_payload},
        deep=True,
    )

    with pytest.raises(
        ValueError,
        match="exact-source evidence conflicts with child metadata",
    ):
        validate_profiled_fork_evidence(
            fork=child,
            relationship=relationship,
            events=events,
        )


def test_profiled_fork_evidence_requires_complete_exact_source_event() -> None:
    h = _build([_batch("source answer")])
    source_session_id = "sess_exact_evidence_complete_source"
    child_session_id = "sess_exact_evidence_complete_child"
    _create_resumable_session(h.app, source_session_id)

    async def scenario() -> tuple[Session, list[Event]]:
        source = await h.app.snapshot_fork_source(source_session_id)
        async for _ in h.app.fork_session(
            ForkSessionRequest(
                source_session_id=source_session_id,
                session_id=child_session_id,
                expected_source=source,
            )
        ):
            pass
        child = await h.store.load(child_session_id)
        records = await h.store.query_events(EventQuery(session_id=child_session_id))
        assert child is not None
        return child, [record.event for record in records]

    child, events = asyncio.run(scenario())
    relationship = session_fork_profile_relationship(child)
    fork_event_index = next(
        index for index, event in enumerate(events) if event.type is EventType.SESSION_FORKED
    )
    fork_event = events[fork_event_index]
    incomplete_payload = dict(fork_event.payload)
    incomplete_payload.pop("source_checkpoint_sha256")
    events[fork_event_index] = fork_event.model_copy(
        update={"payload": incomplete_payload},
        deep=True,
    )

    with pytest.raises(
        ValueError,
        match="exact-source evidence conflicts with child metadata",
    ):
        validate_profiled_fork_evidence(
            fork=child,
            relationship=relationship,
            events=events,
        )


@pytest.mark.parametrize(
    ("snapshot_field", "event_field"),
    (
        ("source_instance_fingerprint", "source_instance_fingerprint"),
        ("transcript_cursor", "source_transcript_cursor"),
        ("transcript_sha256", "source_transcript_sha256"),
        ("checkpoint_sha256", "source_checkpoint_sha256"),
    ),
)
def test_profiled_fork_evidence_rejects_correlated_exact_source_tampering(
    snapshot_field: str,
    event_field: str,
) -> None:
    h = _build([_batch("source answer")])
    source_session_id = f"sess_correlated_evidence_source_{snapshot_field}"
    child_session_id = f"sess_correlated_evidence_child_{snapshot_field}"
    _create_resumable_session(h.app, source_session_id)

    async def scenario() -> tuple[Session, list[Event]]:
        source = await h.app.snapshot_fork_source(source_session_id)
        async for _ in h.app.fork_session(
            ForkSessionRequest(
                source_session_id=source_session_id,
                session_id=child_session_id,
                expected_source=source,
            )
        ):
            pass
        child = await h.store.load(child_session_id)
        records = await h.store.query_events(EventQuery(session_id=child_session_id))
        assert child is not None
        return child, [record.event for record in records]

    child, events = asyncio.run(scenario())
    metadata = dict(child.metadata)
    source_snapshot = dict(metadata["cayu:fork_source_snapshot"])
    original = source_snapshot[snapshot_field]
    replacement = (
        original + 1 if type(original) is int else ("0" if original != "0" * 64 else "1") * 64
    )
    source_snapshot[snapshot_field] = replacement
    metadata["cayu:fork_source_snapshot"] = source_snapshot
    child = child.model_copy(update={"metadata": metadata}, deep=True)
    relationship = session_fork_profile_relationship(child)
    assert relationship is not None

    fork_event_index = next(
        index for index, event in enumerate(events) if event.type is EventType.SESSION_FORKED
    )
    fork_event = events[fork_event_index]
    tampered_payload = dict(fork_event.payload)
    tampered_payload[event_field] = replacement
    events[fork_event_index] = fork_event.model_copy(
        update={"payload": tampered_payload},
        deep=True,
    )

    with pytest.raises(
        ValueError,
        match="exact-source evidence conflicts with child metadata",
    ):
        validate_profiled_fork_evidence(
            fork=child,
            relationship=relationship,
            events=events,
        )


def test_exact_fork_replay_rejects_correlated_persisted_snapshot_rewrite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("source answer")])
    source_session_id = "sess_correlated_replay_source"
    child_session_id = "sess_correlated_replay_child"
    _create_resumable_session(h.app, source_session_id)

    async def scenario() -> None:
        source = await h.app.snapshot_fork_source(source_session_id)
        request = ForkSessionRequest(
            source_session_id=source_session_id,
            session_id=child_session_id,
            expected_source=source,
        )
        async for _ in h.app.fork_session(request):
            pass
        child = await h.store.load(child_session_id)
        assert child is not None

        metadata = dict(child.metadata)
        source_snapshot_document = dict(metadata["cayu:fork_source_snapshot"])
        source_snapshot_document["source_instance_fingerprint"] = "0" * 64
        metadata["cayu:fork_source_snapshot"] = source_snapshot_document
        relationship_document = dict(metadata["cayu:fork_execution_profile"])
        relationship_document["source_state_sha256"] = fork_source_state_sha256(
            ForkSourceSnapshot.model_validate(source_snapshot_document)
        )
        metadata["cayu:fork_execution_profile"] = relationship_document
        tampered_child = child.model_copy(update={"metadata": metadata}, deep=True)
        original_load = h.store.load

        async def load_with_correlated_rewrite(session_id: str) -> Session | None:
            if session_id == child_session_id:
                return tampered_child.model_copy(deep=True)
            return await original_load(session_id)

        monkeypatch.setattr(h.store, "load", load_with_correlated_rewrite)

        with pytest.raises(
            RuntimeError,
            match="conflicts with the exact profiled request",
        ):
            async for _ in h.app.fork_session(request):
                pass

    asyncio.run(scenario())


def test_exact_session_fork_preserves_initial_digest_under_secret_collision() -> None:
    source_session_id = "sess_initial_digest_collision_source"
    child_session_id = "sess_initial_digest_collision_child"
    initial = ResumeRequest(
        session_id=child_session_id,
        messages=[Message.text("user", "run the declared child")],
    )
    request_sha256 = _fork_initial_invocation_request_sha256(initial)
    h = _build(
        [_batch("source answer")],
        secret_redactor=SecretRedactor(request_sha256[:12]),
    )
    _create_resumable_session(h.app, source_session_id)

    async def scenario() -> tuple[list[Event], Session]:
        source = await h.app.snapshot_fork_source(source_session_id)
        events = [
            event
            async for event in h.app.fork_session(
                ForkSessionRequest(
                    source_session_id=source_session_id,
                    session_id=child_session_id,
                    expected_source=source,
                    initial_invocation=initial,
                    initial_dispatch_id="dispatch_initial_digest_collision",
                )
            )
        ]
        child = await h.store.load(child_session_id)
        assert child is not None
        return events, child

    events, child = asyncio.run(scenario())

    assert [event.type for event in events] == [EventType.SESSION_FORKED]
    relationship = session_fork_profile_relationship(child)
    assert relationship is not None
    assert relationship.initial_invocation_request_sha256 == request_sha256


def test_fork_initial_invocation_requires_exact_dispatch_authority() -> None:
    initial = ResumeRequest(
        session_id="fork-initial-authority-child",
        messages=[Message.text("user", "run child")],
    )

    with pytest.raises(ValueError, match="must be supplied together"):
        ForkSessionRequest(
            source_session_id="fork-initial-authority-source",
            session_id=initial.session_id,
            initial_invocation=initial,
        )
    with pytest.raises(ValueError, match="must be supplied together"):
        ForkSessionRequest(
            source_session_id="fork-initial-authority-source",
            session_id=initial.session_id,
            initial_dispatch_id="fork-initial-authority-dispatch",
        )
    with pytest.raises(ValueError, match="exact expected_source"):
        ForkSessionRequest(
            source_session_id="fork-initial-authority-source",
            session_id=initial.session_id,
            initial_invocation=initial,
            initial_dispatch_id="fork-initial-authority-dispatch",
        )


@pytest.mark.parametrize(
    ("task_worker_id", "task_handoff_id"),
    [
        ("fork-initial-worker", None),
        ("fork-initial-worker", "fork-initial-handoff"),
    ],
)
def test_fork_initial_invocation_rejects_task_continuation_authority(
    task_worker_id: str,
    task_handoff_id: str | None,
) -> None:
    source = ForkSourceSnapshot(
        source_session_id="fork-task-authority-source",
        source_instance_fingerprint="1" * 64,
        status=SessionStatus.COMPLETED,
        run_epoch=1,
        transcript_cursor=2,
        transcript_sha256="2" * 64,
        checkpoint_sha256="3" * 64,
        execution_profile_fingerprint="4" * 64,
        causal_budget_id="fork-task-authority-source",
    )

    with pytest.raises(ValueError, match="cannot contain task continuation authority"):
        ForkSessionRequest(
            source_session_id=source.source_session_id,
            session_id="fork-task-authority-child",
            expected_source=source,
            initial_invocation=ResumeRequest(
                session_id="fork-task-authority-child",
                task_worker_id=task_worker_id,
                task_handoff_id=task_handoff_id,
                messages=[Message.text("user", "run child")],
            ),
            initial_dispatch_id="fork-task-authority-dispatch",
        )


def test_fork_boundary_rejects_unvalidated_task_continuation_authority_before_publication() -> None:
    h = _build([_batch("source answer")])
    source_session_id = "sess_unvalidated_fork_task_authority_source"
    child_session_id = "sess_unvalidated_fork_task_authority_child"
    _create_resumable_session(h.app, source_session_id)

    async def scenario() -> None:
        source = await h.app.snapshot_fork_source(source_session_id)
        malformed = ForkSessionRequest.model_construct(
            source_session_id=source_session_id,
            session_id=child_session_id,
            expected_source=source,
            initial_invocation=ResumeRequest(
                session_id=child_session_id,
                task_worker_id="unvalidated-fork-worker",
                task_handoff_id="unvalidated-fork-handoff",
                messages=[Message.text("user", "run child")],
            ),
            initial_dispatch_id="unvalidated-fork-dispatch",
        )

        with pytest.raises(ValueError, match="cannot contain task continuation authority"):
            async for _ in h.app.fork_session(malformed):
                pass

        assert await h.store.load(child_session_id) is None

    asyncio.run(scenario())


def test_exact_session_fork_rejects_a_different_first_invocation_before_admission() -> None:
    h = _build([_batch("source answer"), _batch("child answer")])
    source_session_id = "sess_frozen_invocation_source"
    child_session_id = "sess_frozen_invocation_child"
    initial_dispatch_id = "dispatch_exact_frozen_invocation"
    _create_resumable_session(h.app, source_session_id)

    async def scenario() -> tuple[DispatchHandle, DispatchHandle | None]:
        source = await h.app.snapshot_fork_source(source_session_id)
        initial = ResumeRequest(
            session_id=child_session_id,
            messages=[Message.text("user", "execute the declared first invocation")],
        )
        async for _ in h.app.fork_session(
            ForkSessionRequest(
                source_session_id=source_session_id,
                session_id=child_session_id,
                expected_source=source,
                initial_invocation=initial,
                initial_dispatch_id=initial_dispatch_id,
            )
        ):
            pass

        with pytest.raises(SessionRunFenced, match="exact durable dispatch"):
            async for _ in h.app.resume(
                ResumeRequest(
                    session_id=child_session_id,
                    messages=initial.messages,
                )
            ):
                pass

        mismatched_dispatch = DispatchRequest(
            session_id=child_session_id,
            dispatch_id="dispatch_mismatched_frozen_invocation",
            messages=initial.messages,
        )
        mismatched_queue_task_id = _queued_dispatch_task_id(
            mismatched_dispatch,
            task_type=_DISPATCH_TASK_TYPE,
        )
        with pytest.raises(SessionRunFenced, match="dispatch identity does not match"):
            await h.app.dispatch(mismatched_dispatch)
        assert await h.tasks.load_task(mismatched_queue_task_id) is None

        wrong_request = DispatchRequest(
            session_id=child_session_id,
            dispatch_id=initial_dispatch_id,
            messages=[Message.text("user", "execute a different invocation")],
        )
        expected_queue_task_id = _queued_dispatch_task_id(
            wrong_request,
            task_type=_DISPATCH_TASK_TYPE,
        )
        with pytest.raises(SessionRunFenced, match="first invocation does not match"):
            await h.app.dispatch(wrong_request)
        assert await h.tasks.load_task(expected_queue_task_id) is None

        unstarted_child = await h.store.load(child_session_id)
        assert unstarted_child is not None
        assert unstarted_child.run_epoch == 0

        submitted = await h.app.dispatch(
            DispatchRequest(
                session_id=child_session_id,
                dispatch_id=initial_dispatch_id,
                messages=initial.messages,
            )
        )
        completed = await h.dispatcher.process_next(
            h.app,
            worker_id="worker_exact_frozen_invocation",
        )
        return submitted, completed

    submitted, completed = asyncio.run(scenario())

    assert submitted.status is DispatchStatus.SUBMITTED
    assert completed is not None
    assert completed.status is DispatchStatus.COMPLETED
    assert len(h.provider.requests) == 2


def test_exact_fork_first_dispatch_is_single_owner_under_concurrent_submission() -> None:
    h = _build(
        [
            _batch("source answer"),
            _batch("first child answer"),
            _batch("later child answer"),
        ]
    )
    source_session_id = "sess_single_dispatch_source"
    child_session_id = "sess_single_dispatch_child"
    initial_dispatch_id = "dispatch_single_dispatch_child"
    _create_resumable_session(h.app, source_session_id)

    async def scenario() -> tuple[DispatchHandle, DispatchHandle, DispatchHandle | None]:
        source = await h.app.snapshot_fork_source(source_session_id)
        initial = ResumeRequest(
            session_id=child_session_id,
            messages=[Message.text("user", "execute once")],
        )
        async for _ in h.app.fork_session(
            ForkSessionRequest(
                source_session_id=source_session_id,
                session_id=child_session_id,
                expected_source=source,
                initial_invocation=initial,
                initial_dispatch_id=initial_dispatch_id,
            )
        ):
            pass

        exact = DispatchRequest(
            session_id=child_session_id,
            dispatch_id=initial_dispatch_id,
            messages=initial.messages,
        )
        alternate = exact.model_copy(
            update={"dispatch_id": "dispatch_single_dispatch_alternate"},
            deep=True,
        )
        admitted, rejected = await asyncio.gather(
            h.app.dispatch(exact),
            h.app.dispatch(alternate),
            return_exceptions=True,
        )
        assert isinstance(admitted, DispatchHandle)
        assert isinstance(rejected, SessionRunFenced)
        assert "dispatch identity does not match" in str(rejected)
        alternate_task_id = _queued_dispatch_task_id(
            alternate,
            task_type=_DISPATCH_TASK_TYPE,
        )
        assert await h.tasks.load_task(alternate_task_id) is None

        with pytest.raises(SessionRunFenced, match="exact durable dispatch"):
            async for _ in h.app.dispatch_inline(exact):
                pass

        replay_a, replay_b = await asyncio.gather(
            h.app.dispatch(exact),
            h.app.dispatch(exact),
        )
        assert replay_a.metadata["queue_task_id"] == admitted.metadata["queue_task_id"]
        assert replay_b.metadata["queue_task_id"] == admitted.metadata["queue_task_id"]

        first = await h.dispatcher.process_next(h.app, worker_id="worker-single-dispatch")
        assert first is not None
        assert first.status is DispatchStatus.COMPLETED

        later_request = DispatchRequest(
            session_id=child_session_id,
            dispatch_id="dispatch_single_dispatch_later",
            messages=[Message.text("user", "execute later interaction")],
        )
        later_submitted = await h.app.dispatch(later_request)
        later = await h.dispatcher.process_next(
            h.app,
            worker_id="worker-single-dispatch-later",
        )
        return admitted, later_submitted, later

    admitted, later_submitted, later = asyncio.run(scenario())

    assert admitted.status is DispatchStatus.SUBMITTED
    assert later_submitted.status is DispatchStatus.SUBMITTED
    assert later is not None
    assert later.status is DispatchStatus.COMPLETED
    assert len(h.provider.requests) == 3


@pytest.mark.parametrize(
    ("requested_causal_budget_id", "expected_alias_field"),
    (
        (None, ".session_id."),
        ("legacy-secret-budget", ".causal_budget_id."),
    ),
)
def test_fork_source_snapshot_aliases_secret_causal_budget_and_round_trips(
    requested_causal_budget_id: str | None,
    expected_alias_field: str,
) -> None:
    h = _build([_batch("source answer")])
    private_source_session_id = "legacy-source-secret-session"
    private_causal_budget_id = requested_causal_budget_id or private_source_session_id
    child_session_id = "fork-private-budget-child"

    async def scenario() -> tuple[ForkSourceSnapshot, list[Event], Session]:
        async for _ in h.app.run(
            RunRequest(
                agent_name="assistant",
                session_id=private_source_session_id,
                causal_budget_id=requested_causal_budget_id,
                messages=[Message.text("user", "establish a safe source")],
            )
        ):
            pass

        public_app = CayuApp(
            session_store=h.store,
            task_store=h.tasks,
            dispatcher=h.dispatcher,
            secret_redactor=SecretRedactor("secret"),
            enable_logging=False,
        )
        public_app.register_provider(h.provider, default=True)
        public_app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        public_source_session_id = public_app.project_session_id_for_exposure(
            private_source_session_id
        )
        snapshot = await public_app.snapshot_fork_source(public_source_session_id)
        events = [
            event
            async for event in public_app.fork_session(
                ForkSessionRequest(
                    source_session_id=public_source_session_id,
                    session_id=child_session_id,
                    expected_source=snapshot,
                )
            )
        ]
        child = await h.store.load(child_session_id)
        assert child is not None
        # The child records the source's settings as its own, never the source's record.
        child_configuration = (await h.store.load_checkpoint(child_session_id) or {})[
            "invocation_configuration"
        ]
        assert child_configuration["session_id"] == child.id
        assert child_configuration["session_instance_id"] == child.instance_id
        return snapshot, events, child

    snapshot, events, child = asyncio.run(scenario())

    assert snapshot.source_session_id != private_source_session_id
    assert snapshot.causal_budget_id != private_causal_budget_id
    assert expected_alias_field in snapshot.causal_budget_id
    if requested_causal_budget_id is None:
        assert snapshot.causal_budget_id == snapshot.source_session_id
    snapshot_json = snapshot.model_dump_json()
    assert private_source_session_id not in snapshot_json
    assert private_causal_budget_id not in snapshot_json
    assert [event.type for event in events] == [EventType.SESSION_FORKED]
    assert all(private_source_session_id not in event.model_dump_json() for event in events)
    assert all(private_causal_budget_id not in event.model_dump_json() for event in events)
    assert child.parent_session_id == private_source_session_id
    assert child.causal_budget_id == private_causal_budget_id


def test_exact_session_fork_fails_closed_after_source_advances() -> None:
    h = _build([_batch("checkpoint 14"), _batch("checkpoint 15")])
    source_session_id = "sess_stale_fork_source"
    _create_resumable_session(h.app, source_session_id)

    async def scenario() -> None:
        source = await h.app.snapshot_fork_source(source_session_id)
        async for _ in h.app.resume(
            ResumeRequest(
                session_id=source_session_id,
                messages=[Message.text("user", "advance trunk")],
            )
        ):
            pass
        with pytest.raises(SessionRunFenced, match="exact snapshot"):
            async for _ in h.app.fork_session(
                ForkSessionRequest(
                    source_session_id=source_session_id,
                    session_id="sess_stale_fork_child",
                    expected_source=source,
                )
            ):
                pass

    asyncio.run(scenario())
    assert asyncio.run(h.store.load("sess_stale_fork_child")) is None


def test_exact_session_fork_atomically_fences_source_incarnation_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("source answer")])
    source_session_id = "sess_atomic_incarnation_fork_source"
    child_session_id = "sess_atomic_incarnation_fork_child"
    _create_resumable_session(h.app, source_session_id)

    async def scenario() -> None:
        source = await h.app.snapshot_fork_source(source_session_id)
        create_profiled_fork = h.store.create_profiled_fork

        async def change_incarnation_then_create_fork(**kwargs):
            async with h.store._lock:
                current = h.store._sessions[source_session_id]
                h.store._sessions[source_session_id] = current.model_copy(
                    update={"instance_id": str(uuid4())}
                )
            return await create_profiled_fork(**kwargs)

        monkeypatch.setattr(
            h.store,
            "create_profiled_fork",
            change_incarnation_then_create_fork,
        )
        with pytest.raises(SessionRunFenced, match="session incarnation changed"):
            async for _ in h.app.fork_session(
                ForkSessionRequest(
                    source_session_id=source_session_id,
                    session_id=child_session_id,
                    expected_source=source,
                )
            ):
                pass

    asyncio.run(scenario())
    assert asyncio.run(h.store.load(child_session_id)) is None


def test_fork_dispatch_preserves_tool_ceiling_and_interaction_grants() -> None:
    store = InMemorySessionStore()
    tasks = InMemoryTaskStore()
    dispatcher = TaskStoreDispatcher(tasks)
    provider = FakeProvider([_batch("source answer"), _batch("child answer")])
    tool = ProfileTool("profile_tool")
    app = CayuApp(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        enable_logging=False,
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        targeted_tool_mode="call_tool",
        tools=[tool],
    )

    async def scenario() -> tuple[DispatchHandle, DispatchHandle | None, str]:
        source_session_id = "sess_fork_dispatch_controls_source"
        child_session_id = "sess_fork_dispatch_controls_child"
        async for _ in app.run(
            RunRequest(
                agent_name="assistant",
                session_id=source_session_id,
                messages=[Message.text("user", "establish checkpoint")],
            )
        ):
            pass
        source = await app.snapshot_fork_source(source_session_id)
        ceiling = ToolCapabilityCeiling(tool_names=(tool.spec.name,))
        grants = (
            TargetedToolGrant(
                request_id="fork-dispatch-profile-tool",
                tool_id="cayu:profile_tool",
            ),
        )
        initial = ResumeRequest(
            session_id=child_session_id,
            messages=[Message.text("user", "use the bounded child profile")],
            tool_capability_ceiling=ceiling,
            tool_grants=grants,
        )
        async for _ in app.fork_session(
            ForkSessionRequest(
                source_session_id=source_session_id,
                session_id=child_session_id,
                expected_source=source,
                initial_invocation=initial,
                initial_dispatch_id="dispatch_fork_controls",
            )
        ):
            pass
        submitted = await app.dispatch(
            DispatchRequest(
                session_id=child_session_id,
                dispatch_id="dispatch_fork_controls",
                messages=initial.messages,
                tool_capability_ceiling=initial.tool_capability_ceiling,
                tool_grants=initial.tool_grants,
            )
        )
        assert (
            await tasks.claim_task(
                "revision-40-worker",
                TaskQuery(type=_DISPATCH_TASK_TYPE),
                lease_seconds=300,
            )
            is None
        )
        completed = await dispatcher.process_next(
            app,
            worker_id="worker_fork_dispatch_controls",
        )
        return submitted, completed, child_session_id

    submitted, completed, child_session_id = asyncio.run(scenario())

    assert submitted.status is DispatchStatus.SUBMITTED
    assert completed is not None
    assert completed.status is DispatchStatus.COMPLETED
    queued = asyncio.run(tasks.load_task(submitted.metadata["queue_task_id"]))
    assert queued is not None
    assert queued.type == dispatcher.exact_fork_task_type
    assert queued.input["dispatch"]["schema_version"] == 4
    persisted_request = queued.input["dispatch"]["request"]
    assert persisted_request["tool_capability_ceiling"]["tool_names"] == ["profile_tool"]
    assert persisted_request["tool_grants"][0]["request_id"] == ("fork-dispatch-profile-tool")
    grants = asyncio.run(store.list_targeted_tool_grants(child_session_id))
    assert len(grants) == 1
    assert grants[0].request_id == "fork-dispatch-profile-tool"


def test_queued_dispatch_preserves_authorized_profile_adoption() -> None:
    class AdoptProfilePolicy(ExecutionProfilePolicy):
        @property
        def identity(self) -> str:
            return "test:dispatch-profile-adoption:v1"

        async def decide(
            self,
            request: ExecutionProfilePolicyRequest,
        ) -> ExecutionProfilePolicyResult:
            assert request.intent is not None
            assert request.intent.idempotency_key == "dispatch-upgraded-model"
            return ExecutionProfilePolicyResult(
                action=ExecutionProfilePolicyAction.ADOPT,
                reason="The application authorized this child profile.",
            )

    store = InMemorySessionStore()
    tasks = InMemoryTaskStore()
    dispatcher = TaskStoreDispatcher(tasks)
    provider = FakeProvider([_batch("initial"), _batch("upgraded")])
    app = CayuApp(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        execution_profile_policy=AdoptProfilePolicy(),
        enable_logging=False,
    )
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))

    async def scenario() -> tuple[DispatchHandle, DispatchHandle | None]:
        session_id = "sess_dispatch_profile_adoption"
        async for _ in app.run(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "initial")],
            )
        ):
            pass
        submitted = await app.dispatch(
            DispatchRequest(
                session_id=session_id,
                dispatch_id="dispatch_profile_adoption",
                messages=[Message.text("user", "use upgraded model")],
                target=ModelTarget(provider_name="fake", model="upgraded-model"),
                profile_adoption=ExecutionProfileAdoptionIntent(
                    idempotency_key="dispatch-upgraded-model",
                    reason="Use the application-approved model.",
                    requested_by=ResolutionActor(
                        subject="test-caller",
                        source=ResolutionActorSource.REQUEST,
                    ),
                ),
            )
        )
        completed = await dispatcher.process_next(
            app,
            worker_id="worker_dispatch_profile_adoption",
        )
        return submitted, completed

    submitted, completed = asyncio.run(scenario())

    assert submitted.status is DispatchStatus.SUBMITTED
    assert completed is not None
    assert completed.status is DispatchStatus.COMPLETED
    assert provider.requests[-1].model == "upgraded-model"
    task = asyncio.run(tasks.load_task(submitted.metadata["queue_task_id"]))
    assert task is not None
    assert task.type == dispatcher.invocation_control_task_type
    assert task.input["dispatch"]["schema_version"] == 3
    assert task.input["dispatch"]["request"]["profile_adoption"]["idempotency_key"] == (
        "dispatch-upgraded-model"
    )
    with pytest.raises(ValueError, match="schema version conflicts"):
        _QueuedDispatchEnvelope.model_validate({**task.input["dispatch"], "schema_version": 2})


@pytest.mark.parametrize("controlled_first", [False, True])
def test_dispatch_idempotency_spans_protocol_namespaces(controlled_first: bool) -> None:
    h = _build([_batch("initial"), _batch("queued")])
    session_id = f"sess_protocol_idempotency_{controlled_first}"
    dispatch_id = f"dispatch_protocol_idempotency_{controlled_first}"
    _create_resumable_session(h.app, session_id)
    compatible = DispatchRequest(
        session_id=session_id,
        dispatch_id=dispatch_id,
        messages=[Message.text("user", "run one durable invocation")],
    )
    controlled = compatible.model_copy(
        update={"tool_capability_ceiling": ToolCapabilityCeiling(tool_names=())},
        deep=True,
    )
    first_request, conflicting_request = (
        (controlled, compatible) if controlled_first else (compatible, controlled)
    )

    async def scenario() -> tuple[DispatchHandle, DispatchHandle | None, list[Task]]:
        submitted = await h.app.dispatch(first_request)
        with pytest.raises(RuntimeError, match="conflicts with the queued dispatch authority"):
            await h.app.dispatch(conflicting_request)
        completed = await h.dispatcher.process_next(
            h.app,
            worker_id=f"worker_protocol_idempotency_{controlled_first}",
        )
        return submitted, completed, await h.tasks.list_tasks(TaskQuery())

    submitted, completed, tasks = asyncio.run(scenario())

    assert _queued_dispatch_task_id(
        compatible,
        task_type=h.dispatcher.task_type,
    ) == _queued_dispatch_task_id(
        controlled,
        task_type=h.dispatcher.invocation_control_task_type,
    )
    assert len(tasks) == 1
    assert tasks[0].id == submitted.metadata["queue_task_id"]
    assert completed is not None
    assert completed.status is DispatchStatus.COMPLETED
    assert len(h.provider.requests) == 2


def test_worker_accepts_revision_40_resume_envelope_without_new_default_fields() -> None:
    h = _build([_batch("first answer"), _batch("queued answer")])
    session_id = "sess_prior_revision_40_envelope"
    _create_resumable_session(h.app, session_id)

    async def scenario() -> tuple[DispatchHandle | None, Task]:
        request = _dispatch_request(session_id, "d_prior_revision_40_envelope")
        queue_task_id = _queued_dispatch_task_id(request, task_type=_DISPATCH_TASK_TYPE)
        envelope = await h.app._prepare_queued_dispatch(
            request,
            queue_task_id=queue_task_id,
        )
        persisted = envelope.model_dump(mode="json")
        persisted.pop("operation_kind")
        persisted.pop("prepared_subagent")
        persisted.pop("exact_fork_source_state_sha256")
        for field_name in (
            "tool_capability_ceiling",
            "tool_grants",
            "profile_adoption",
        ):
            persisted["request"].pop(field_name)
        binding = await h.app.session_invocation_for_dispatch(session_id)
        await h.tasks.create_task(
            task_create_with_runtime_invocation(
                TaskCreate(
                    task_id=queue_task_id,
                    type=_DISPATCH_TASK_TYPE,
                    parent_task_id=request.task_id,
                    input={"dispatch": persisted},
                ),
                source=TaskExecutionSource.TASK_DISPATCH,
                session_invocation=binding,
            )
        )
        handle = await h.dispatcher.process_next(
            h.app,
            worker_id="worker_prior_revision_40_envelope",
        )
        task = await h.tasks.load_task(queue_task_id)
        assert task is not None
        return handle, task

    handle, task = asyncio.run(scenario())

    assert handle is not None
    assert handle.status is DispatchStatus.COMPLETED
    assert task.status is TaskStatus.COMPLETED
    assert len(h.provider.requests) == 2


def test_submit_redacts_workload_secrets_before_durable_dispatch_write() -> None:
    secret = "dispatch-boundary-canary"
    replacement_secret = "dispatch-boundary-replacement-canary"
    h = _build(
        [_batch("first answer")],
        secret_redactor=SecretRedactor([secret, replacement_secret]),
    )
    _create_resumable_session(h.app, "sess_dispatch_redaction")
    request = DispatchRequest(
        session_id="sess_dispatch_redaction",
        dispatch_id="d_redacted",
        messages=[Message.text("user", f"queued {secret}")],
        metadata={"note": f"metadata {secret}"},
    )

    handle = asyncio.run(h.app.dispatch(request))
    task = asyncio.run(h.tasks.load_task(handle.metadata["queue_task_id"]))

    assert task is not None
    serialized = str(task.input)
    assert secret not in serialized
    assert REDACTED_SECRET in serialized

    replacement = request.model_copy(
        update={
            "messages": [Message.text("user", f"queued {replacement_secret}")],
            "metadata": {"note": f"metadata {replacement_secret}"},
        }
    )
    replayed = asyncio.run(h.app.dispatch(replacement))
    assert replayed.metadata["queue_task_id"] == handle.metadata["queue_task_id"]
    assert replayed.metadata["idempotent_submission"] is True


def test_exact_submit_retry_reuses_one_profile_bound_queue_task() -> None:
    h = _build([_batch("initial"), _batch("queued")])
    _create_resumable_session(h.app, "sess_submit_retry")
    request = _dispatch_request("sess_submit_retry", "d_submit_retry")

    first = asyncio.run(h.app.dispatch(request))
    second = asyncio.run(h.app.dispatch(request))

    assert second.metadata["queue_task_id"] == first.metadata["queue_task_id"]
    assert second.metadata["dispatch_operation_id"] == first.metadata["dispatch_operation_id"]
    assert second.metadata["idempotent_submission"] is True
    tasks = asyncio.run(h.tasks.list_tasks(TaskQuery(type=_DISPATCH_TASK_TYPE)))
    assert len(tasks) == 1
    persisted = tasks[0].input["dispatch"]
    assert persisted["schema_version"] == 2
    assert not {
        "tool_capability_ceiling",
        "tool_grants",
        "profile_adoption",
    }.intersection(persisted["request"])

    result = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_submit_retry"))
    assert result is not None
    assert result.status is DispatchStatus.COMPLETED
    assert len(h.provider.requests) == 2


def test_queued_dispatch_operation_identity_binds_source_and_governed_profiles() -> None:
    request = _dispatch_request("sess_profile_tuple", "d_profile_tuple")
    source_profile = build_execution_profile_identity(
        runtime_name="test",
        runtime_version="1",
        provider_name="fake",
        model="source-model",
        durable_system_prompt=None,
        direct_tools=(),
        tool_catalogue_revision=f"sha256:{'c' * 64}",
    )
    required_profile = build_execution_profile_identity(
        runtime_name="test",
        runtime_version="1",
        provider_name="fake",
        model="governed-model",
        durable_system_prompt=None,
        direct_tools=(),
        tool_catalogue_revision=f"sha256:{'c' * 64}",
    )
    envelope = _new_queued_dispatch_envelope(
        queue_task_id="queue-profile-tuple",
        request=request,
        session_instance_fingerprint="2" * 64,
        source_profile=source_profile,
        required_profile=required_profile,
    )
    assert envelope.schema_version == 2
    old_schema = envelope.model_dump(mode="json")
    old_schema["schema_version"] = 1
    with pytest.raises(ValueError, match="schema_version"):
        _QueuedDispatchEnvelope.model_validate(old_schema)

    tampered = envelope.model_dump(mode="json")
    tampered["source_profile"] = required_profile.model_dump(mode="json")

    with pytest.raises(ValueError, match="conflicts with its authority tuple"):
        _QueuedDispatchEnvelope.model_validate(tampered)


def test_submit_retry_survives_public_session_alias_rotation_without_private_digest() -> None:
    def key(byte: int) -> SecretStr:
        encoded = base64.urlsafe_b64encode(bytes([byte]) * 32).decode("ascii").rstrip("=")
        return SecretStr(encoded)

    codec = PublicAuthorityAliasCodec(
        PublicAuthorityAliasKeyring(
            active_key_id="new",
            keys={"old": key(1), "new": key(2)},
        )
    )
    store = InMemorySessionStore(public_authority_alias_codec=codec)
    h = _build(
        [_batch("initial"), _batch("queued")],
        session_store=store,
    )
    private_session_id = "short-private-session-id"
    _create_resumable_session(h.app, private_session_id)
    new_alias, old_alias = codec.aliases(private_session_id, field_name="session_id")
    dispatch_id = "d_alias_rotation_retry"

    first = asyncio.run(h.app.dispatch(_dispatch_request(old_alias, dispatch_id)))
    second = asyncio.run(h.app.dispatch(_dispatch_request(new_alias, dispatch_id)))

    assert second.metadata["queue_task_id"] == first.metadata["queue_task_id"]
    assert second.metadata["dispatch_operation_id"] == first.metadata["dispatch_operation_id"]
    assert second.metadata["idempotent_submission"] is True
    task = asyncio.run(h.tasks.load_task(first.metadata["queue_task_id"]))
    assert task is not None
    serialized = str(task.input)
    assert private_session_id not in serialized
    assert "resolved_session_id_sha256" not in serialized
    assert sha256(private_session_id.encode("utf-8")).hexdigest() not in serialized
    result = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_alias_rotation"))
    assert result is not None
    assert result.status is DispatchStatus.COMPLETED
    assert len(h.provider.requests) == 2


def test_reused_dispatch_id_with_different_session_fails_closed() -> None:
    h = _build([_batch("first"), _batch("second")])
    _create_resumable_session(h.app, "sess_dispatch_identity_a")
    _create_resumable_session(h.app, "sess_dispatch_identity_b")
    dispatch_id = "d_cross_session_conflict"
    first = asyncio.run(h.app.dispatch(_dispatch_request("sess_dispatch_identity_a", dispatch_id)))

    with pytest.raises(RuntimeError, match="conflicts with the queued dispatch authority"):
        asyncio.run(h.app.dispatch(_dispatch_request("sess_dispatch_identity_b", dispatch_id)))

    tasks = asyncio.run(h.tasks.list_tasks(TaskQuery(type=_DISPATCH_TASK_TYPE)))
    assert [task.id for task in tasks] == [first.metadata["queue_task_id"]]


def test_queued_dispatch_rejects_recreated_session_with_same_id_and_profile() -> None:
    h = _build([_batch("original"), _batch("replacement")])
    session_id = "sess_recreated_queued_target"
    _create_resumable_session(h.app, session_id)
    original = asyncio.run(h.store.load(session_id))
    assert original is not None
    submitted = asyncio.run(
        h.app.dispatch(_dispatch_request(session_id, "d_recreated_queued_target"))
    )

    asyncio.run(h.store.delete_session(session_id))
    _create_resumable_session(h.app, session_id)
    replacement = asyncio.run(h.store.load(session_id))
    assert replacement is not None
    assert replacement.invocation.root_invocation_id != (original.invocation.root_invocation_id)
    assert execution_profile_from_session_metadata(replacement.metadata) == (
        execution_profile_from_session_metadata(original.metadata)
    )
    with pytest.raises(RuntimeError, match="target session instance changed"):
        asyncio.run(h.app.dispatch(_dispatch_request(session_id, "d_recreated_queued_target")))

    result = asyncio.run(
        h.dispatcher.process_next(h.app, worker_id="worker_recreated_queued_target")
    )
    task = asyncio.run(h.tasks.load_task(submitted.metadata["queue_task_id"]))

    assert result is not None
    assert result.status is DispatchStatus.FAILED
    assert task is not None
    assert task.status is TaskStatus.FAILED
    assert task.error is not None
    assert task.error["error"] == "Queued dispatch target session instance changed."
    assert task.error["dispatch_operation_id"] == submitted.metadata["dispatch_operation_id"]
    assert (
        task.error["session_instance_fingerprint"]
        == submitted.metadata["session_instance_fingerprint"]
    )
    assert (
        task.error["source_execution_profile_fingerprint"]
        == submitted.metadata["source_execution_profile_fingerprint"]
    )
    assert (
        task.error["required_execution_profile_fingerprint"]
        == submitted.metadata["required_execution_profile_fingerprint"]
    )
    assert len(h.provider.requests) == 2


def test_terminal_dispatch_retry_rejects_recreated_session_instance() -> None:
    h = _build([_batch("original"), _batch("queued"), _batch("replacement")])
    session_id = "sess_recreated_terminal_dispatch_target"
    request = _dispatch_request(session_id, "d_recreated_terminal_dispatch_target")
    _create_resumable_session(h.app, session_id)
    submitted = asyncio.run(h.app.dispatch(request))
    completed = asyncio.run(
        h.dispatcher.process_next(
            h.app,
            worker_id="worker_recreated_terminal_dispatch_target",
        )
    )
    assert completed is not None
    assert completed.status is DispatchStatus.COMPLETED
    task = asyncio.run(h.tasks.load_task(submitted.metadata["queue_task_id"]))
    assert task is not None
    assert task.status is TaskStatus.COMPLETED

    asyncio.run(h.store.delete_session(session_id))
    _create_resumable_session(h.app, session_id)

    with pytest.raises(RuntimeError, match="target session instance changed"):
        asyncio.run(h.app.dispatch(request))

    assert len(h.provider.requests) == 3


def test_exact_submit_retry_reuses_original_envelope_after_model_target_adoption() -> None:
    h = _build([_batch("initial"), _batch("queued")])
    _create_resumable_session(h.app, "sess_submit_target_retry")
    session = asyncio.run(h.store.load("sess_submit_target_retry"))
    assert session is not None
    baseline_profile = execution_profile_from_session_metadata(session.metadata)
    request = _dispatch_request("sess_submit_target_retry", "d_submit_target_retry").model_copy(
        update={"target": ModelTarget(provider_name="fake", model="upgraded-model")},
        deep=True,
    )

    first = asyncio.run(h.app.dispatch(request))
    queued_task = asyncio.run(h.tasks.load_task(first.metadata["queue_task_id"]))
    assert queued_task is not None
    envelope = _QueuedDispatchEnvelope.model_validate(queued_task.input["dispatch"])
    assert envelope.source_profile == baseline_profile
    assert envelope.required_profile != envelope.source_profile
    assert first.metadata["source_execution_profile_fingerprint"] == baseline_profile.fingerprint
    assert (
        first.metadata["required_execution_profile_fingerprint"]
        == envelope.required_profile.fingerprint
    )
    completed = asyncio.run(
        h.dispatcher.process_next(h.app, worker_id="worker_submit_target_retry")
    )
    second = asyncio.run(h.app.dispatch(request))

    assert completed is not None
    assert completed.status is DispatchStatus.COMPLETED
    assert second.metadata["queue_task_id"] == first.metadata["queue_task_id"]
    assert second.metadata["dispatch_operation_id"] == first.metadata["dispatch_operation_id"]
    assert second.metadata["idempotent_submission"] is True
    tasks = asyncio.run(h.tasks.list_tasks(TaskQuery(type=_DISPATCH_TASK_TYPE)))
    assert len(tasks) == 1


def test_sqlite_target_adoption_redelivery_accepts_governed_profile(tmp_path) -> None:
    async def scenario() -> tuple[DispatchStatus, TaskStatus, list[dict], str, str]:
        session_path = tmp_path / "target-recovery-sessions.sqlite"
        task_path = tmp_path / "target-recovery-tasks.sqlite"
        sessions = SQLiteSessionStore(session_path)
        tasks = SQLiteTaskStore(task_path)
        dispatcher = TaskStoreDispatcher(tasks, task_type=_DISPATCH_TASK_TYPE)
        producer_tool = ProfileTool("profile_tool")
        producer = _configured_app(
            session_store=sessions,
            task_store=tasks,
            dispatcher=dispatcher,
            provider=FakeProvider([_batch("initial")]),
            tools=[producer_tool],
        )
        session_id = "sess_target_recovery"
        interaction_id = "interaction_target_recovery"
        try:
            async for _ in producer.run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "initial")],
                )
            ):
                pass
            request = _dispatch_request(session_id, "d_target_recovery").model_copy(
                update={"target": ModelTarget(provider_name="fake", model="upgraded-model")},
                deep=True,
            )
            submitted = await producer.dispatch(request)
            queued_task = await tasks.load_task(submitted.metadata["queue_task_id"])
            session = await sessions.load(session_id)
            checkpoint = await sessions.load_checkpoint(session_id)
            assert queued_task is not None
            assert session is not None
            active_profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
            assert active_profile is not None
            envelope = _QueuedDispatchEnvelope.model_validate(queued_task.input["dispatch"])
            assert envelope.source_profile != envelope.required_profile

            pending_round = pending_rounds.PendingToolRound(
                model_step_id=f"mstep_{'1' * 32}",
                model_attempt_id=f"matt_{'2' * 32}",
                tool_round_id=f"tround_{'3' * 32}",
                agent_name="assistant",
                execution_profile_fingerprint=envelope.required_profile.fingerprint,
                tool_calls=[
                    PendingToolCallApproval(
                        tool_call_id="call-target-recovery",
                        tool_name="profile_tool",
                        arguments={},
                    )
                ],
            )
            changed = changed_execution_profile_components(
                active_profile.profile,
                envelope.required_profile,
            )
            actor = ResolutionActor(
                subject="dispatch-target-adoption-fixture",
                source=ResolutionActorSource.REQUEST,
            )
            decision_fields = {
                "kind": ExecutionProfileDecisionKind.ADOPTED,
                "expected_profile": active_profile.profile,
                "candidate_profile": envelope.required_profile,
                "changed_component_classes": changed,
                "policy_identity": "tests:dispatch-target-adoption:v1",
                "policy_reason": "Stage an admitted target profile before restart.",
                "authority_decision": ExecutionProfileAuthorityDecision.AUTHORIZED,
                "idempotency_identity": "dispatch-target-adoption",
                "adoption_request_fingerprint": "a" * 64,
                "actor": actor,
                "reason": "Exercise queued target recovery after durable admission.",
            }
            decision = ExecutionProfileDecision(
                **decision_fields,
                event=event_with_runtime_envelope_authority(
                    Event(
                        type=EventType.SESSION_EXECUTION_PROFILE_DECIDED,
                        session_id=session_id,
                        agent_name="assistant",
                        payload=execution_profile_decision_payload(**decision_fields),
                    ),
                    "session_id",
                ),
            )

            def stage_pending_recovery(_session, current):
                updated = dict(current or {})
                updated.pop("last_model_step_publication", None)
                updated[pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY] = (
                    pending_round.model_dump(mode="json")
                )
                return updated

            interaction_started = runtime_interaction_started_event(
                producer,
                session_id=session_id,
                interaction_id=interaction_id,
                agent_name="assistant",
            )
            source_transcript = await sessions.load_transcript(session_id)
            target = ModelTarget(provider_name="fake", model="upgraded-model")
            model_transition_event = event_with_runtime_payload_authority(
                event_with_runtime_envelope_authority(
                    event_with_runtime_generated_id(
                        Event(
                            id=str(uuid4()),
                            type=EventType.SESSION_MODEL_SWITCHED,
                            session_id=session_id,
                            interaction_id=interaction_id,
                            timestamp=interaction_started.timestamp,
                            agent_name="assistant",
                            payload={
                                "source_provider_name": session.provider_name,
                                "source_model": session.model,
                                "target_provider_name": target.provider_name,
                                "target_model": target.model,
                                "provider_changed": False,
                                "model_changed": True,
                                "provider_state_parts_dropped": 0,
                                "thinking_parts_dropped": 0,
                                "source_transcript_cursor": len(source_transcript),
                                "cache_state_dropped": True,
                                "full_transcript_projection": True,
                            },
                        )
                    ),
                    "session_id",
                    "interaction_id",
                ),
                "source_provider_name",
                "source_model",
                "target_provider_name",
                "target_model",
            )
            await admit_test_invocation(
                sessions,
                session_id,
                interaction_started_event=interaction_started,
                model_transition=SessionModelTransition(
                    target=target,
                    event=model_transition_event,
                    source_transcript_digest=session_input_messages_sha256(source_transcript),
                    source_transcript_cursor=len(source_transcript),
                ),
                target_profile=envelope.required_profile,
                execution_profile_decision=decision,
                checkpoint_transform=stage_pending_recovery,
            )
            interaction_records = await sessions.query_events(
                EventQuery(
                    session_id=session_id,
                    interaction_id=interaction_id,
                    event_type=EventType.INTERACTION_STARTED,
                    limit=1,
                )
            )
            assert len(interaction_records) == 1
        finally:
            await sessions.close()
            await tasks.close()

        # Model/profile admission committed before the worker disappeared. Reopen the
        # persistent stores from the resulting recovery checkpoint, with no live owner.
        connection = sqlite3.connect(session_path)
        try:
            connection.execute(
                "UPDATE cayu_sessions SET status = ?, model = ? WHERE id = ?",
                (SessionStatus.INTERRUPTED.value, "upgraded-model", session_id),
            )
            connection.commit()
        finally:
            connection.close()

        restarted_sessions = SQLiteSessionStore(session_path)
        restarted_tasks = SQLiteTaskStore(task_path)
        restarted_dispatcher = TaskStoreDispatcher(
            restarted_tasks,
            task_type=_DISPATCH_TASK_TYPE,
            recover_stalled_sessions_after_seconds=0,
        )
        worker_tool = ProfileTool("profile_tool")
        worker_provider = FakeProvider([_batch("recovered")])
        worker = _configured_app(
            session_store=restarted_sessions,
            task_store=restarted_tasks,
            dispatcher=restarted_dispatcher,
            provider=worker_provider,
            tools=[worker_tool],
        )
        try:
            result = await restarted_dispatcher.process_next(
                worker,
                worker_id="worker_target_recovery",
            )
            assert result is not None
            assert result.status is DispatchStatus.SUBMITTED
            assert result.metadata["requeued"] is True
            assert result.metadata["recovered_session"] is True
            terminal_task = await restarted_tasks.load_task(submitted.metadata["queue_task_id"])
            assert terminal_task is not None
            terminal_events = await restarted_sessions.load_events(session_id)
            failed_payloads = [
                event.payload for event in terminal_events if event.type == EventType.SESSION_FAILED
            ]
            return (
                result.status,
                terminal_task.status,
                failed_payloads,
                envelope.source_profile.fingerprint,
                envelope.required_profile.fingerprint,
            )
        finally:
            await restarted_sessions.close()
            await restarted_tasks.close()

    status, task_status, failed_payloads, source_fingerprint, required_fingerprint = asyncio.run(
        scenario()
    )

    assert status is DispatchStatus.SUBMITTED
    assert task_status is TaskStatus.PENDING
    assert failed_payloads == []
    assert source_fingerprint != required_fingerprint


def test_submit_reconciles_queue_publication_acknowledgement_loss() -> None:
    class CommitThenRaiseCreateStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        async def create_task(self, request: TaskCreate):
            await super().create_task(request)
            raise ConnectionError("queue publication acknowledgement lost")

    tasks = CommitThenRaiseCreateStore()
    h = _build([_batch("initial")], task_store=tasks)
    _create_resumable_session(h.app, "sess_submit_ack_loss")

    submitted = asyncio.run(
        h.app.dispatch(_dispatch_request("sess_submit_ack_loss", "d_submit_ack_loss"))
    )

    assert submitted.metadata["idempotent_submission"] is True
    task = asyncio.run(tasks.load_task(submitted.metadata["queue_task_id"]))
    assert task is not None
    assert task.status is TaskStatus.PENDING


def test_submit_reconciles_terminal_peer_after_duplicate_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class PeerTerminalThenRaiseStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        on_created = None

        async def create_task(self, request: TaskCreate):
            await super().create_task(request)
            assert self.on_created is not None
            await self.on_created()
            raise ConnectionError("duplicate queue publication")

    tasks = PeerTerminalThenRaiseStore()
    h = _build(
        [_batch("initial"), _batch("queued")],
        task_store=tasks,
    )
    session_id = "sess_duplicate_terminal_publication"
    _create_resumable_session(h.app, session_id)
    original_acknowledge = h.app._acknowledge_queued_dispatch

    async def scenario() -> tuple[DispatchHandle, Task, dict[str, Any] | None, int]:
        acknowledgement_calls = 0

        async def lose_first_acknowledgement(
            envelope: _QueuedDispatchEnvelope,
            *,
            dispatch_status: DispatchStatus,
            receipt: QueuedDispatchTerminalReceipt | None = None,
        ) -> None:
            nonlocal acknowledgement_calls
            acknowledgement_calls += 1
            if acknowledgement_calls == 1:
                raise ConnectionError("peer terminal acknowledgement lost")
            await original_acknowledge(
                envelope,
                dispatch_status=dispatch_status,
                receipt=receipt,
            )

        monkeypatch.setattr(
            h.app,
            "_acknowledge_queued_dispatch",
            lose_first_acknowledgement,
        )

        async def terminalize_peer() -> None:
            with pytest.raises(ConnectionError, match="peer terminal acknowledgement lost"):
                await h.dispatcher.process_next(h.app, worker_id="publication_peer")

        tasks.on_created = terminalize_peer
        submitted = await h.app.dispatch(
            _dispatch_request(session_id, "d_duplicate_terminal_publication")
        )
        terminal_task = await tasks.load_task(submitted.metadata["queue_task_id"])
        assert terminal_task is not None
        return (
            submitted,
            terminal_task,
            await h.store.load_checkpoint(session_id),
            acknowledgement_calls,
        )

    submitted, terminal_task, checkpoint, acknowledgement_calls = asyncio.run(scenario())

    assert submitted.metadata["idempotent_submission"] is True
    assert terminal_task.status is TaskStatus.COMPLETED
    assert checkpoint is None or "queued_dispatch_terminal_receipts" not in checkpoint
    assert acknowledgement_calls == 2
    assert len(h.provider.requests) == 2


def test_submit_rejects_protocol_minimal_runtime_before_persisting_secret_input() -> None:
    secret = "protocol-minimal-dispatch-input-secret"
    tasks = InMemoryTaskStore()
    dispatcher = TaskStoreDispatcher(tasks)

    class ProtocolMinimalRuntime:
        async def dispatch_inline(self, request: DispatchRequest) -> AsyncIterator[Event]:
            del request
            if False:
                yield

    request = DispatchRequest(
        session_id="sess_protocol_minimal",
        dispatch_id="d_protocol_minimal",
        messages=[Message.text("user", secret)],
    )

    with pytest.raises(TypeError, match="redact_dispatch_request"):
        asyncio.run(dispatcher.submit(ProtocolMinimalRuntime(), request))

    assert asyncio.run(tasks.list_tasks(TaskQuery(type=_DISPATCH_TASK_TYPE))) == []


def test_worker_rejects_protocol_minimal_runtime_before_persisting_secret_failure() -> None:
    secret = "protocol-minimal-dispatch-failure-secret"
    tasks = InMemoryTaskStore()
    dispatcher = TaskStoreDispatcher(tasks)

    class ProtocolMinimalRuntime:
        @staticmethod
        def redact_dispatch_request(request: DispatchRequest) -> DispatchRequest:
            return copy_dispatch_request(request)

        @staticmethod
        def redact_json(value: Any) -> Any:
            return value

        async def dispatch_inline(self, request: DispatchRequest) -> AsyncIterator[Event]:
            del request
            if False:
                yield
            raise RuntimeError(secret)

    task = asyncio.run(
        tasks.create_task(
            TaskCreate(
                type=_DISPATCH_TASK_TYPE,
                input={
                    "dispatch": _dispatch_request(
                        "sess_protocol_minimal_failure",
                        "d_protocol_minimal_failure",
                    ).model_dump(mode="json")
                },
            )
        )
    )

    with pytest.raises(TypeError, match="redact_exception_diagnostic"):
        asyncio.run(dispatcher.process_next(ProtocolMinimalRuntime(), worker_id="worker_a"))

    persisted = asyncio.run(tasks.load_task(task.id))
    assert persisted is not None
    assert persisted.status is TaskStatus.PENDING
    assert secret not in str(persisted)


def test_submit_rejects_secret_bearing_structured_output_without_changing_schema() -> None:
    secret = "dispatch-schema-canary"
    h = _build(
        [_batch("first answer")],
        secret_redactor=SecretRedactor(secret),
    )
    _create_resumable_session(h.app, "sess_dispatch_schema")
    request = DispatchRequest(
        session_id="sess_dispatch_schema",
        dispatch_id="d_schema",
        messages=[Message.text("user", "queued work")],
        structured_output=StructuredOutputSpec(
            json_schema={
                "type": "object",
                "properties": {"answer": {"const": secret}},
                "required": ["answer"],
            }
        ),
    )

    with pytest.raises(ValueError, match="changing execution semantics"):
        asyncio.run(h.app.dispatch(request))

    assert len(h.provider.requests) == 1


def test_submit_rejects_unsupported_native_output_before_queue_publication() -> None:
    h = _build([_batch("first answer"), _batch("valid queued answer")])
    session_id = "sess_dispatch_native_preflight"
    _create_resumable_session(h.app, session_id)
    native_request = DispatchRequest(
        session_id=session_id,
        dispatch_id="d_native_preflight",
        messages=[Message.text("user", "queued native work")],
        structured_output=StructuredOutputSpec(
            json_schema={"type": "object"},
            strategy="native",
        ),
    )

    with pytest.raises(NativeStructuredOutputUnsupported):
        asyncio.run(h.app.dispatch(native_request))

    assert asyncio.run(h.tasks.list_tasks(TaskQuery(type=_DISPATCH_TASK_TYPE))) == []
    submitted = asyncio.run(
        h.app.dispatch(_dispatch_request(session_id, "d_after_native_preflight"))
    )
    completed = asyncio.run(
        h.dispatcher.process_next(h.app, worker_id="worker_after_native_preflight")
    )
    queued_task = asyncio.run(h.tasks.load_task(submitted.metadata["queue_task_id"]))

    assert completed is not None
    assert completed.status is DispatchStatus.COMPLETED
    assert queued_task is not None
    assert queued_task.status is TaskStatus.COMPLETED
    assert len(h.provider.requests) == 2


def test_worker_permanently_rejects_unsupported_native_output_without_fifo_starvation() -> None:
    store = InMemorySessionStore()
    tasks = InMemoryTaskStore()
    dispatcher = TaskStoreDispatcher(tasks)
    producer_provider = NativeStructuredOutputFakeProvider([_batch("initial answer")])
    producer = _configured_app(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        provider=producer_provider,
    )
    session_id = "sess_dispatch_native_worker_rejection"
    _create_resumable_session(producer, session_id)
    native_submission = asyncio.run(
        producer.dispatch(
            DispatchRequest(
                session_id=session_id,
                dispatch_id="d_native_worker_rejection",
                messages=[Message.text("user", "queued native work")],
                structured_output=StructuredOutputSpec(
                    json_schema={"type": "object"},
                    strategy="native",
                ),
            )
        )
    )
    valid_submission = asyncio.run(
        producer.dispatch(_dispatch_request(session_id, "d_after_native_worker_rejection"))
    )
    worker_provider = FakeProvider([_batch("valid queued answer")])
    worker = _configured_app(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        provider=worker_provider,
    )

    rejected = asyncio.run(dispatcher.process_next(worker, worker_id="worker_native_rejection"))
    completed = asyncio.run(dispatcher.process_next(worker, worker_id="worker_after_rejection"))
    rejected_task = asyncio.run(tasks.load_task(native_submission.metadata["queue_task_id"]))
    completed_task = asyncio.run(tasks.load_task(valid_submission.metadata["queue_task_id"]))

    assert rejected is not None
    assert rejected.status is DispatchStatus.FAILED
    assert rejected_task is not None
    assert rejected_task.status is TaskStatus.FAILED
    assert rejected_task.error is not None
    assert (
        rejected_task.error["required_execution_profile_fingerprint"]
        == (native_submission.metadata["required_execution_profile_fingerprint"])
    )
    assert completed is not None
    assert completed.dispatch_id == "d_after_native_worker_rejection"
    assert completed.status is DispatchStatus.COMPLETED
    assert completed_task is not None
    assert completed_task.status is TaskStatus.COMPLETED
    assert len(producer_provider.requests) == 1
    assert len(worker_provider.requests) == 1


def test_worker_permanently_rejects_target_portability_without_fifo_starvation() -> None:
    store = InMemorySessionStore()
    tasks = InMemoryTaskStore()
    dispatcher = TaskStoreDispatcher(tasks)
    producer_provider = FakeProvider([_batch("initial answer")])
    producer = _configured_app(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        provider=producer_provider,
    )
    session_id = "sess_dispatch_target_portability_rejection"
    _create_resumable_session(producer, session_id)
    invalid_submission = asyncio.run(
        producer.dispatch(
            _dispatch_request(session_id, "d_target_portability_rejection").model_copy(
                update={"target": ModelTarget(provider_name="fake", model="upgraded-model")},
                deep=True,
            )
        )
    )
    valid_submission = asyncio.run(
        producer.dispatch(_dispatch_request(session_id, "d_after_target_portability_rejection"))
    )
    worker_provider = PortableMessageRejectingFakeProvider([_batch("valid queued answer")])
    worker = _configured_app(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        provider=worker_provider,
    )

    rejected = asyncio.run(
        dispatcher.process_next(worker, worker_id="worker_target_portability_rejection")
    )
    completed = asyncio.run(
        dispatcher.process_next(worker, worker_id="worker_after_portability_rejection")
    )
    rejected_task = asyncio.run(tasks.load_task(invalid_submission.metadata["queue_task_id"]))
    completed_task = asyncio.run(tasks.load_task(valid_submission.metadata["queue_task_id"]))

    assert rejected is not None
    assert rejected.status is DispatchStatus.FAILED
    assert rejected_task is not None
    assert rejected_task.status is TaskStatus.FAILED
    assert rejected_task.error is not None
    assert (
        rejected_task.error["required_execution_profile_fingerprint"]
        == (invalid_submission.metadata["required_execution_profile_fingerprint"])
    )
    assert completed is not None
    assert completed.dispatch_id == "d_after_target_portability_rejection"
    assert completed.status is DispatchStatus.COMPLETED
    assert completed_task is not None
    assert completed_task.status is TaskStatus.COMPLETED
    assert len(producer_provider.requests) == 1
    assert len(worker_provider.requests) == 1


def test_worker_rejects_nonportable_target_request_without_fifo_starvation() -> None:
    store = InMemorySessionStore()
    tasks = InMemoryTaskStore()
    dispatcher = TaskStoreDispatcher(tasks)
    producer_provider = FakeProvider([_batch("initial answer")])
    producer = _configured_app(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        provider=producer_provider,
    )
    session_id = "sess_dispatch_nonportable_target_request"
    _create_resumable_session(producer, session_id)
    invalid_submission = asyncio.run(
        producer.dispatch(
            DispatchRequest(
                session_id=session_id,
                dispatch_id="d_nonportable_target_request",
                messages=[
                    Message(
                        role="assistant",
                        content=(
                            TextPart(text="caller-supplied assistant state"),
                            ProviderStatePart(
                                provider="fake",
                                state={"type": "response_ref", "id": "untrusted"},
                            ),
                        ),
                    )
                ],
                target=ModelTarget(provider_name="fake", model="upgraded-model"),
            )
        )
    )
    valid_submission = asyncio.run(
        producer.dispatch(_dispatch_request(session_id, "d_after_nonportable_target_request"))
    )
    worker_provider = FakeProvider([_batch("valid queued answer")])
    worker = _configured_app(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        provider=worker_provider,
    )

    rejected = asyncio.run(
        dispatcher.process_next(worker, worker_id="worker_nonportable_target_request")
    )
    completed = asyncio.run(
        dispatcher.process_next(worker, worker_id="worker_after_nonportable_target_request")
    )
    rejected_task = asyncio.run(tasks.load_task(invalid_submission.metadata["queue_task_id"]))
    completed_task = asyncio.run(tasks.load_task(valid_submission.metadata["queue_task_id"]))

    assert rejected is not None
    assert rejected.status is DispatchStatus.FAILED
    assert rejected_task is not None
    assert rejected_task.status is TaskStatus.FAILED
    assert rejected_task.error is not None
    assert (
        rejected_task.error["required_execution_profile_fingerprint"]
        == invalid_submission.metadata["required_execution_profile_fingerprint"]
    )
    assert completed is not None
    assert completed.dispatch_id == "d_after_nonportable_target_request"
    assert completed.status is DispatchStatus.COMPLETED
    assert completed_task is not None
    assert completed_task.status is TaskStatus.COMPLETED
    assert len(producer_provider.requests) == 1
    assert len(worker_provider.requests) == 1


def test_inline_dispatch_rejects_secret_bearing_structured_output_before_session_claim() -> None:
    secret = "inline-dispatch-schema-canary"
    h = _build(
        [_batch("first answer")],
        secret_redactor=SecretRedactor(secret),
    )
    session_id = "sess_inline_dispatch_schema"
    _create_resumable_session(h.app, session_id)

    async def scenario() -> None:
        with pytest.raises(ValueError, match="workload secret"):
            async for _ in h.app.dispatch_inline(
                DispatchRequest(
                    session_id=session_id,
                    dispatch_id="d_inline_schema",
                    messages=[Message.text("user", "queued work")],
                    structured_output=StructuredOutputSpec(
                        json_schema={"type": "string", "const": secret},
                    ),
                )
            ):
                pass

    asyncio.run(scenario())
    session = asyncio.run(h.store.load(session_id))

    assert session is not None
    assert session.status is SessionStatus.COMPLETED
    assert len(h.provider.requests) == 1


def test_process_next_does_not_persist_unclassified_runtime_failure(monkeypatch) -> None:
    secret = "dispatch-failure-canary"
    h = _build(
        [_batch("first answer"), _batch("dispatch answer")],
        secret_redactor=SecretRedactor(secret),
    )
    _create_resumable_session(h.app, "sess_dispatch_failure")
    handle = asyncio.run(h.app.dispatch(_dispatch_request("sess_dispatch_failure", "d_failure")))
    original_dispatch = h.app._dispatch_queued

    async def fail_dispatch(envelope):
        del envelope
        if False:
            yield
        raise RuntimeError(f"dispatch failed with {secret}")

    monkeypatch.setattr(h.app, "_dispatch_queued", fail_dispatch)
    with pytest.raises(RuntimeError, match="dispatch failed"):
        asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_a"))
    task = asyncio.run(h.tasks.load_task(handle.metadata["queue_task_id"]))

    assert task is not None
    assert task.status == TaskStatus.PENDING
    assert task.error is None
    assert secret not in str(task.model_dump(mode="json"))

    monkeypatch.setattr(h.app, "_dispatch_queued", original_dispatch)
    completed = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_b"))
    assert completed is not None
    assert completed.status is DispatchStatus.COMPLETED
    assert len(h.provider.requests) == 2


def test_failure_redaction_preserves_exact_dispatch_terminal_authority() -> None:
    tasks = InMemoryTaskStore()
    dispatcher = TaskStoreDispatcher(tasks)
    redactor = SecretRedactor(DispatchStatus.FAILED.value)

    class RedactingFailureRuntime(_SecretFreeDispatchRuntime):
        @staticmethod
        def redact_json(value: Any) -> Any:
            return redactor.redact_json(value)

        async def dispatch_inline(self, request: DispatchRequest) -> AsyncIterator[Event]:
            del request
            self._test_failure_durable = True
            if False:
                yield
            raise RuntimeError("worker failed before session admission")

        async def _queued_dispatch_settlement_state(
            self,
            envelope: _QueuedDispatchEnvelope,
        ) -> _QueuedDispatchSettlement:
            del envelope
            if not getattr(self, "_test_failure_durable", False):
                return _QueuedDispatchSettlement(_QueuedDispatchSettlementState.NOT_ADMITTED)
            return _QueuedDispatchSettlement(
                _QueuedDispatchSettlementState.TERMINAL_EVIDENCE_DURABLE,
                terminal_status=DispatchStatus.FAILED,
            )

    async def scenario() -> tuple[DispatchHandle, Task, DispatchHandle]:
        runtime = RedactingFailureRuntime()
        request = _dispatch_request("sess_redacted_authority", "d_redacted_authority")
        submitted = await dispatcher.submit(runtime, request)
        result = await dispatcher.process_next(runtime, worker_id="worker_redacted_authority")
        assert result is not None
        task = await tasks.load_task(submitted.metadata["queue_task_id"])
        assert task is not None
        replayed = await dispatcher.submit(runtime, request)
        return result, task, replayed

    result, task, replayed = asyncio.run(scenario())

    assert result.status is DispatchStatus.FAILED
    assert task.status is TaskStatus.FAILED
    assert task.error is not None
    assert task.error["status"] == DispatchStatus.FAILED.value
    assert task.error["dispatch_operation_id"] == result.metadata["dispatch_operation_id"]
    assert task.error["error"] == f"worker {REDACTED_SECRET} before session admission"
    assert replayed.metadata["idempotent_submission"] is True


def test_stalled_recovery_log_redacts_workload_secret(
    monkeypatch,
    caplog,
) -> None:
    secret = "dispatch-recovery-log-canary"
    h = _build(
        [_batch("first answer")],
        recover_stalled_sessions_after_seconds=0,
        secret_redactor=SecretRedactor(secret),
    )
    _create_resumable_session(h.app, "sess_dispatch_recovery_log")
    asyncio.run(h.app.dispatch(_dispatch_request("sess_dispatch_recovery_log", "d_recovery_log")))
    asyncio.run(
        h.store.transition_status(
            "sess_dispatch_recovery_log",
            from_statuses={SessionStatus.COMPLETED},
            to_status=SessionStatus.RUNNING,
        )
    )

    async def fail_recovery(request):
        del request
        raise RuntimeError(f"recovery failed with {secret}")

    monkeypatch.setattr(h.app, "recover_incomplete_session", fail_recovery)
    with caplog.at_level("WARNING", logger="cayu.tasks.dispatch"):
        result = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_recovery"))

    assert result is not None
    assert result.metadata.get("requeued") is True
    assert secret not in caplog.text
    assert REDACTED_SECRET in caplog.text


def test_permanent_workspace_recovery_rejection_settles_across_restart(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> tuple[DispatchStatus, TaskStatus, object, int]:
        session_path = tmp_path / "permanent-recovery-sessions.sqlite"
        task_path = tmp_path / "permanent-recovery-tasks.sqlite"
        producer_sessions = SQLiteSessionStore(session_path)
        producer_tasks = SQLiteTaskStore(task_path)
        producer_dispatcher = TaskStoreDispatcher(
            producer_tasks,
            recover_stalled_sessions_after_seconds=0,
        )
        producer = _configured_app(
            session_store=producer_sessions,
            task_store=producer_tasks,
            dispatcher=producer_dispatcher,
            provider=FakeProvider([_batch("initial")]),
        )
        session_id = "sess_permanent_workspace_recovery_rejection"
        try:
            async for _ in producer.run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "initial")],
                )
            ):
                pass
            submitted = await producer.dispatch(
                _dispatch_request(
                    session_id,
                    "d_permanent_workspace_recovery_rejection",
                )
            )
            await producer_sessions.transition_status(
                session_id,
                from_statuses={SessionStatus.COMPLETED},
                to_status=SessionStatus.RUNNING,
            )
        finally:
            await producer_sessions.close()
            await producer_tasks.close()

        worker_sessions = SQLiteSessionStore(session_path)
        worker_tasks = SQLiteTaskStore(task_path)
        worker_dispatcher = TaskStoreDispatcher(
            worker_tasks,
            recover_stalled_sessions_after_seconds=0,
        )
        worker_provider = FakeProvider([])
        worker = _configured_app(
            session_store=worker_sessions,
            task_store=worker_tasks,
            dispatcher=worker_dispatcher,
            provider=worker_provider,
        )

        async def reject_recovery(request):
            del request
            raise workspace_observation_recovery_rejected(
                "Workspace observation conflicts with its pending tool round."
            )

        monkeypatch.setattr(worker, "recover_incomplete_session", reject_recovery)
        try:
            result = await worker_dispatcher.process_next(
                worker,
                worker_id="permanent-recovery-worker",
            )
            assert result is not None
            terminal_task = await worker_tasks.load_task(submitted.metadata["queue_task_id"])
            assert terminal_task is not None
        finally:
            await worker_sessions.close()
            await worker_tasks.close()

        restarted_sessions = SQLiteSessionStore(session_path)
        restarted_tasks = SQLiteTaskStore(task_path)
        restarted_dispatcher = TaskStoreDispatcher(restarted_tasks)
        restarted_provider = FakeProvider([])
        restarted = _configured_app(
            session_store=restarted_sessions,
            task_store=restarted_tasks,
            dispatcher=restarted_dispatcher,
            provider=restarted_provider,
        )
        try:
            replay = await restarted_dispatcher.process_next(
                restarted,
                worker_id="permanent-recovery-restarted-worker",
            )
            persisted_task = await restarted_tasks.load_task(submitted.metadata["queue_task_id"])
            assert persisted_task is not None
            return (
                result.status,
                persisted_task.status,
                replay,
                len(restarted_provider.requests),
            )
        finally:
            await restarted_sessions.close()
            await restarted_tasks.close()

    status, task_status, replay, provider_requests = asyncio.run(scenario())

    assert status is DispatchStatus.FAILED
    assert task_status is TaskStatus.FAILED
    assert replay is None
    assert provider_requests == 0


def test_process_next_claims_runs_and_completes() -> None:
    h = _build([_batch("first answer"), _batch("dispatch answer")])
    _create_resumable_session(h.app, "sess_run")
    handle = asyncio.run(h.app.dispatch(_dispatch_request("sess_run", "d_run")))

    result = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_a"))

    assert result is not None
    assert result.status == DispatchStatus.COMPLETED
    assert result.dispatch_id == "d_run"
    # The dispatched run actually executed (second provider request).
    assert len(h.provider.requests) == 2
    # The queue task is completed and the session ran to completion.
    task = asyncio.run(h.tasks.load_task(handle.metadata["queue_task_id"]))
    assert task is not None
    assert task.status == TaskStatus.COMPLETED
    session = asyncio.run(h.store.load("sess_run"))
    assert session is not None
    assert session.status == SessionStatus.COMPLETED


def test_transient_session_provenance_read_releases_valid_dispatch_for_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("first answer"), _batch("dispatch answer")])
    session_id = "sess_transient_dispatch_provenance"
    _create_resumable_session(h.app, session_id)
    submitted = asyncio.run(
        h.app.dispatch(_dispatch_request(session_id, "d_transient_dispatch_provenance"))
    )
    original_loader = h.app.session_invocation_for_dispatch
    attempts = 0

    async def fail_once(candidate_session_id: str) -> SessionInvocationBinding:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionError("temporary invocation provenance read failure")
        return await original_loader(candidate_session_id)

    monkeypatch.setattr(h.app, "session_invocation_for_dispatch", fail_once)

    with pytest.raises(ConnectionError, match="temporary invocation provenance"):
        asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_transient_a"))

    pending = asyncio.run(h.tasks.load_task(submitted.metadata["queue_task_id"]))
    assert pending is not None
    assert pending.status is TaskStatus.PENDING
    assert pending.worker_id is None
    assert len(h.provider.requests) == 1

    completed = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_transient_b"))
    assert completed is not None
    assert completed.status is DispatchStatus.COMPLETED
    assert len(h.provider.requests) == 2


def test_transient_settlement_read_releases_valid_dispatch_for_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("first answer"), _batch("dispatch answer")])
    session_id = "sess_transient_dispatch_settlement"
    _create_resumable_session(h.app, session_id)
    submitted = asyncio.run(
        h.app.dispatch(_dispatch_request(session_id, "d_transient_dispatch_settlement"))
    )
    original_loader = h.app._queued_dispatch_coordinator._load_terminal_event
    attempts = 0

    async def fail_once(*, private_session_id: str, envelope: _QueuedDispatchEnvelope):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionError("temporary terminal evidence read failure")
        return await original_loader(
            private_session_id=private_session_id,
            envelope=envelope,
        )

    monkeypatch.setattr(h.app._queued_dispatch_coordinator, "_load_terminal_event", fail_once)

    with pytest.raises(ConnectionError, match="temporary terminal evidence"):
        asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_settlement_a"))

    pending = asyncio.run(h.tasks.load_task(submitted.metadata["queue_task_id"]))
    assert pending is not None
    assert pending.status is TaskStatus.PENDING
    assert pending.worker_id is None
    assert len(h.provider.requests) == 1

    completed = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_settlement_b"))
    assert completed is not None
    assert completed.status is DispatchStatus.COMPLETED
    assert len(h.provider.requests) == 2


def test_worker_missing_required_agent_leaves_dispatch_to_another() -> None:
    store = InMemorySessionStore()
    tasks = InMemoryTaskStore()
    dispatcher = TaskStoreDispatcher(tasks)
    producer = _configured_app(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        provider=FakeProvider([_batch("initial")]),
    )
    worker_provider = FakeProvider([])
    worker = CayuApp(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        enable_logging=False,
    )
    worker.register_provider(worker_provider, default=True)

    session_id = "sess_dispatch_missing_worker_agent"
    _create_resumable_session(producer, session_id)
    submitted = asyncio.run(
        producer.dispatch(_dispatch_request(session_id, "d_dispatch_missing_worker_agent"))
    )

    left = asyncio.run(dispatcher.process_next(worker, worker_id="worker_missing_agent"))
    task = asyncio.run(tasks.load_task(submitted.metadata["queue_task_id"]))

    assert left is not None
    assert left.status is DispatchStatus.SUBMITTED
    assert left.metadata["requeued"] is True
    assert task is not None
    assert task.status is TaskStatus.PENDING
    assert task.error is None
    assert "Agent not registered: assistant" in task.status_reason
    assert worker_provider.requests == []
    assert (
        asyncio.run(dispatcher.process_next(worker, worker_id="worker_missing_agent_retry")) is None
    )


def test_operator_cancellation_wins_permanent_authority_rejection() -> None:
    class CancelBeforeAuthorityRejectionStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        async def terminalize_task(self, request: TaskTerminalizationRequest):
            if request.kind is TaskTerminalKind.FAILED:
                await super().cancel_task(
                    request.task_id,
                    {"reason": "operator cancelled queued work"},
                )
            return await super().terminalize_task(request)

    store = InMemorySessionStore()
    tasks = CancelBeforeAuthorityRejectionStore()
    dispatcher = TaskStoreDispatcher(tasks)
    producer = _configured_app(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        provider=FakeProvider([_batch("initial")]),
    )
    worker_provider = FakeProvider([])
    worker = CayuApp(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        enable_logging=False,
    )
    worker.register_provider(worker_provider, default=True)

    # Fails what this worker lacks, as with a task store that can't pass over it.
    dispatcher._held._store_passes_over = False
    session_id = "sess_operator_cancel_authority_rejection"
    _create_resumable_session(producer, session_id)
    submitted = asyncio.run(
        producer.dispatch(
            _dispatch_request(
                session_id,
                "d_operator_cancel_authority_rejection",
            )
        )
    )

    result = asyncio.run(
        dispatcher.process_next(worker, worker_id="worker_missing_agent_cancelled")
    )
    task = asyncio.run(tasks.load_task(submitted.metadata["queue_task_id"]))

    assert result is not None
    assert result.status is DispatchStatus.CANCELLED
    assert result.metadata["reclaimed"] is True
    assert task is not None
    assert task.status is TaskStatus.CANCELLED
    assert task.error == {"reason": "operator cancelled queued work"}
    assert worker_provider.requests == []


def test_conflicting_terminal_receipt_fails_dispatch_terminally() -> None:
    h = _build([_batch("initial")])
    session_id = "sess_dispatch_conflicting_receipt"
    _create_resumable_session(h.app, session_id)
    submitted = asyncio.run(
        h.app.dispatch(_dispatch_request(session_id, "d_dispatch_conflicting_receipt"))
    )
    task = asyncio.run(h.tasks.load_task(submitted.metadata["queue_task_id"]))
    assert task is not None
    envelope = _QueuedDispatchEnvelope.model_validate(task.input["dispatch"])

    async def install_conflicting_receipt() -> None:
        def update(_session, checkpoint):
            updated = {} if checkpoint is None else dict(checkpoint)
            updated["queued_dispatch_terminal_receipts"] = {
                "version": 1,
                "receipts": {
                    envelope.dispatch_operation_id: {
                        "queue_task_id": "conflicting-queue-task",
                        "terminal_event_id": envelope.terminal_event_id,
                        "run_epoch": 1,
                    }
                },
            }
            return updated

        await h.store.transform_checkpoint(session_id, update)

    asyncio.run(install_conflicting_receipt())
    rejected = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_conflicting_receipt"))
    failed = asyncio.run(h.tasks.load_task(envelope.queue_task_id))

    assert rejected is not None
    assert rejected.status is DispatchStatus.FAILED
    assert failed is not None
    assert failed.status is TaskStatus.FAILED
    assert failed.error is not None
    assert failed.error["error"] == "Queued dispatch terminal receipt identity conflicts."


def test_worker_process_cannot_substitute_changed_queued_profile() -> None:
    store = InMemorySessionStore()
    tasks = InMemoryTaskStore()
    dispatcher = TaskStoreDispatcher(tasks)
    producer_provider = FakeProvider([_batch("initial")])
    producer = _configured_app(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        provider=producer_provider,
        tools=[ProfileTool("original_tool")],
    )
    worker_provider = FakeProvider([])
    worker = _configured_app(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        provider=worker_provider,
        tools=[ProfileTool("replacement_tool")],
    )

    _create_resumable_session(producer, "sess_profile_drift")
    submitted = asyncio.run(
        producer.dispatch(_dispatch_request("sess_profile_drift", "d_profile_drift"))
    )
    result = asyncio.run(dispatcher.process_next(worker, worker_id="worker_changed"))

    assert result is not None
    assert result.status is DispatchStatus.SUBMITTED
    assert worker_provider.requests == []
    task = asyncio.run(tasks.load_task(submitted.metadata["queue_task_id"]))
    assert task is not None
    assert task.status is TaskStatus.PENDING
    assert task.error is None
    assert "Another execution profile (changed: " in task.status_reason
    session = asyncio.run(store.load("sess_profile_drift"))
    assert session is not None
    assert session.status is SessionStatus.COMPLETED


def test_profile_rejection_diagnostic_does_not_persist_private_session_authority() -> None:
    def key(byte: int) -> SecretStr:
        encoded = base64.urlsafe_b64encode(bytes([byte]) * 32).decode("ascii").rstrip("=")
        return SecretStr(encoded)

    codec = PublicAuthorityAliasCodec(
        PublicAuthorityAliasKeyring(
            active_key_id="active",
            keys={"active": key(7)},
        )
    )
    store = InMemorySessionStore(public_authority_alias_codec=codec)
    tasks = InMemoryTaskStore()
    dispatcher = TaskStoreDispatcher(tasks)
    producer = _configured_app(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        provider=FakeProvider([_batch("initial")]),
        tools=[ProfileTool("original_tool")],
    )
    worker_provider = FakeProvider([])
    worker = _configured_app(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        provider=worker_provider,
        tools=[ProfileTool("replacement_tool")],
    )
    private_session_id = "private-profile-rejection-canary"
    _create_resumable_session(producer, private_session_id)
    public_session_id = codec.aliases(private_session_id, field_name="session_id")[0]
    submitted = asyncio.run(
        producer.dispatch(_dispatch_request(public_session_id, "d_private_profile_rejection"))
    )

    result = asyncio.run(dispatcher.process_next(worker, worker_id="worker_changed_alias"))
    waiting = asyncio.run(tasks.load_task(submitted.metadata["queue_task_id"]))
    assert result is not None
    assert result.metadata["requeued"] is True
    assert waiting is not None and "Another execution profile" in waiting.status_reason
    assert private_session_id not in waiting.status_reason

    # As with a task store that can't pass over it.
    dispatcher = TaskStoreDispatcher(tasks)
    dispatcher._held._store_passes_over = False
    result = asyncio.run(dispatcher.process_next(worker, worker_id="worker_changed_alias"))

    assert result is not None
    assert result.status is DispatchStatus.FAILED
    assert worker_provider.requests == []
    task = asyncio.run(tasks.load_task(submitted.metadata["queue_task_id"]))
    assert task is not None
    assert task.status is TaskStatus.FAILED
    assert task.error is not None
    assert task.error["error_type"] == "ExecutionProfileMismatchError"
    assert task.error["error"] == (
        "Queued dispatch execution profile did not match its durable requirement."
    )
    assert private_session_id not in str(task.error)


def test_separate_worker_process_executes_exact_queued_profile() -> None:
    store = InMemorySessionStore()
    tasks = InMemoryTaskStore()
    dispatcher = TaskStoreDispatcher(tasks)
    producer = _configured_app(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        provider=FakeProvider([_batch("initial")]),
        tools=[ProfileTool("stable_tool")],
    )
    worker_provider = FakeProvider([_batch("queued")])
    worker = _configured_app(
        session_store=store,
        task_store=tasks,
        dispatcher=dispatcher,
        provider=worker_provider,
        tools=[ProfileTool("stable_tool")],
    )

    _create_resumable_session(producer, "sess_profile_exact")
    submitted = asyncio.run(
        producer.dispatch(_dispatch_request("sess_profile_exact", "d_profile_exact"))
    )
    result = asyncio.run(dispatcher.process_next(worker, worker_id="worker_exact"))

    assert result is not None
    assert result.status is DispatchStatus.COMPLETED
    assert len(worker_provider.requests) == 1
    assert (
        result.metadata["required_execution_profile_fingerprint"]
        == (submitted.metadata["required_execution_profile_fingerprint"])
    )


def test_queued_model_target_binds_target_effective_request_policy() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        tasks = InMemoryTaskStore()
        dispatcher = TaskStoreDispatcher(tasks)
        provider = ModelAwareOptionsFakeProvider([_batch("initial")])
        app = _configured_app(
            session_store=store,
            task_store=tasks,
            dispatcher=dispatcher,
            provider=provider,
        )
        session_id = "sess_queued_target_effective_options"
        async for _ in app.run(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "initial")],
            )
        ):
            pass

        submitted = await app.dispatch(
            DispatchRequest(
                session_id=session_id,
                dispatch_id="d_queued_target_effective_options",
                messages=[Message.text("user", "switch model")],
                target=ModelTarget(provider_name="fake", model="upgraded-model"),
            )
        )
        task = await tasks.load_task(submitted.metadata["queue_task_id"])
        assert task is not None
        envelope = _QueuedDispatchEnvelope.model_validate(task.input["dispatch"])
        component_class = ExecutionProfileComponentClass.PROVIDER_REQUEST_POLICY
        assert envelope.required_profile.component(component_class) != (
            envelope.source_profile.component(component_class)
        )

        result = await dispatcher.process_next(app, worker_id="worker_target_options")

        assert result is not None
        assert result.status is DispatchStatus.FAILED
        assert len(provider.requests) == 1
        decisions = await store.query_events(
            EventQuery(
                session_id=session_id,
                event_type=EventType.SESSION_EXECUTION_PROFILE_REJECTED,
            )
        )
        assert len(decisions) == 1
        assert decisions[0].event.payload["changed_component_classes"] == [
            ExecutionProfileComponentClass.PROVIDER_REQUEST_POLICY.value,
            ExecutionProfileComponentClass.PROVIDER_TARGET.value,
        ]

    asyncio.run(scenario())


def test_queued_dispatch_preserves_compatible_active_profile_after_release(
    monkeypatch,
) -> None:
    class CompatibleProfilePolicy(ExecutionProfilePolicy):
        def __init__(self) -> None:
            self.requests: list[ExecutionProfilePolicyRequest] = []

        @property
        def identity(self) -> str:
            return "test:dispatch-compatible-profile:v1"

        async def decide(
            self,
            request: ExecutionProfilePolicyRequest,
        ) -> ExecutionProfilePolicyResult:
            self.requests.append(request)
            return ExecutionProfilePolicyResult(
                action=ExecutionProfilePolicyAction.COMPATIBLE_REUSE,
                reason="The worker supports this runtime transition.",
            )

    class BlockingFirstProvider(FakeProvider):
        name = "fake"

        def __init__(self) -> None:
            self.requests: list[ModelRequest] = []
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
            request_index = len(self.requests)
            self.requests.append(request)
            if request_index == 0:
                self.started.set()
                await self.release.wait()
            for event in _batch(f"answer-{request_index}"):
                yield event

    async def scenario() -> None:
        store = InMemorySessionStore()
        tasks = InMemoryTaskStore()
        dispatcher = TaskStoreDispatcher(tasks)
        monkeypatch.setattr(
            execution_profile_continuation, "_runtime_version", lambda: "old-runtime"
        )
        producer = _configured_app(
            session_store=store,
            task_store=tasks,
            dispatcher=dispatcher,
            provider=FakeProvider([_batch("initial")]),
        )
        session_id = "sess_queued_compatible_active_profile"
        async for _ in producer.run(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "initial")],
            )
        ):
            pass
        session = await store.load(session_id)
        assert session is not None
        baseline_profile = execution_profile_from_session_metadata(session.metadata)

        monkeypatch.setattr(
            execution_profile_continuation, "_runtime_version", lambda: "new-runtime"
        )
        policy = CompatibleProfilePolicy()
        provider = BlockingFirstProvider()
        worker = CayuApp(
            session_store=store,
            task_store=tasks,
            dispatcher=dispatcher,
            execution_profile_policy=policy,
            enable_logging=False,
        )
        worker.register_provider(provider, default=True)
        worker.register_agent(AgentSpec(name="assistant", model="fake-model"))

        async def run_active_invocation() -> list[Event]:
            return [
                event
                async for event in worker.resume(
                    ResumeRequest(
                        session_id=session_id,
                        messages=[Message.text("user", "active compatible invocation")],
                    )
                )
            ]

        active_run = asyncio.create_task(run_active_invocation())
        await asyncio.wait_for(provider.started.wait(), timeout=10)
        active_checkpoint = await store.load_checkpoint(session_id)
        active_profile = active_invocation_execution_profile_from_checkpoint(active_checkpoint)
        assert active_profile is not None
        submitted = await worker.dispatch(
            _dispatch_request(session_id, "d_compatible_active_profile")
        )
        assert (
            submitted.metadata["required_execution_profile_fingerprint"]
            == active_profile.profile.fingerprint
        )
        assert (
            submitted.metadata["required_execution_profile_fingerprint"]
            != baseline_profile.fingerprint
        )

        busy = await dispatcher.process_next(worker, worker_id="worker_busy")
        assert busy is not None
        assert busy.status is DispatchStatus.SUBMITTED
        assert busy.metadata["requeued"] is True
        assert len(provider.requests) == 1

        provider.release.set()
        await active_run

        completed = await dispatcher.process_next(worker, worker_id="worker_after_release")
        assert completed is not None
        assert completed.status is DispatchStatus.COMPLETED
        assert len(provider.requests) == 2
        assert len(policy.requests) == 2

    asyncio.run(scenario())


def test_queue_preparation_preserves_released_profile_for_pending_tool_recovery() -> None:
    h = _build([_batch("initial")])
    session_id = "sess_released_pending_profile"
    _create_resumable_session(h.app, session_id)
    session = asyncio.run(h.store.load(session_id))
    assert session is not None
    another_process = build_execution_profile_identity(
        runtime_name="cayu",
        runtime_version="queued-recovery-profile",
        runtime_build_provenance=current_runtime_build_provenance(),
        provider_name="fake",
        model="fake-model",
        durable_system_prompt=None,
        direct_tools=(),
        tool_catalogue_revision=f"sha256:{'c' * 64}",
    )
    # The turn runs in a process with other tools, and with the settings the dispatch asks for.
    recovery_profile = execution_profile_with_component(
        execution_profile_from_session_metadata(session.metadata),
        another_process.component(ExecutionProfileComponentClass.DIRECT_TOOLS),
    )
    pending_round = pending_rounds.PendingToolRound(
        model_step_id=f"mstep_{'1' * 32}",
        model_attempt_id=f"matt_{'2' * 32}",
        tool_round_id=f"tround_{'3' * 32}",
        agent_name="assistant",
        execution_profile_fingerprint=recovery_profile.fingerprint,
        tool_calls=[
            PendingToolCallApproval(
                tool_call_id="call-pending-profile",
                tool_name="profile_tool",
                arguments={},
            )
        ],
    )

    async def scenario() -> tuple[_QueuedDispatchEnvelope, _QueuedDispatchEnvelope, str]:
        session = await h.store.load(session_id)
        checkpoint = await h.store.load_checkpoint(session_id)
        assert session is not None
        active_profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
        assert active_profile is not None
        assert active_profile.run_epoch == session.run_epoch - 1
        baseline_profile = execution_profile_from_session_metadata(session.metadata)

        def add_pending_recovery(_session, current):
            updated = checkpoint_with_active_invocation_execution_profile(
                current,
                session_id=session.id,
                interaction_id=active_profile.interaction_id,
                run_epoch=active_profile.run_epoch,
                profile=recovery_profile,
                expected=active_profile,
            )
            updated[pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY] = pending_round.model_dump(
                mode="json"
            )
            return updated

        # This profile-selection fixture deliberately stages a released
        # recovery snapshot without executing a runtime admission.
        with _invocation_lifecycle_authority_mutation_scope():
            await h.store.transform_checkpoint(session_id, add_pending_recovery)
        await h.store.update_status(session_id, SessionStatus.INTERRUPTED)
        recovery_envelope = await h.app._prepare_queued_dispatch(
            _dispatch_request(session_id, "d_released_pending_profile"),
            queue_task_id="queue-released-pending-profile",
        )

        def finish_recovery(_session, current):
            assert current is not None
            updated = dict(current)
            updated.pop(pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY)
            return updated

        await h.store.transform_checkpoint(session_id, finish_recovery)
        ordinary_envelope = await h.app._prepare_queued_dispatch(
            _dispatch_request(session_id, "d_released_clean_profile"),
            queue_task_id="queue-released-clean-profile",
        )
        return recovery_envelope, ordinary_envelope, baseline_profile.fingerprint

    recovery_envelope, ordinary_envelope, baseline_fingerprint = asyncio.run(scenario())

    assert recovery_envelope.required_profile == recovery_profile
    assert ordinary_envelope.required_profile.fingerprint == baseline_fingerprint
    assert ordinary_envelope.required_profile != recovery_profile


def test_redelivery_replays_old_terminal_dispatch_during_newer_profile_ownership() -> None:
    class LoseFirstTerminalClaimStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        def __init__(self) -> None:
            super().__init__()
            self.lose_first_terminal = True

        async def terminalize_task(self, request: TaskTerminalizationRequest):
            if self.lose_first_terminal:
                self.lose_first_terminal = False
                raise TaskClaimLost("simulated lease loss before task terminalization")
            return await super().terminalize_task(request)

    tasks = LoseFirstTerminalClaimStore()
    h = _build(
        [_batch("initial"), _batch("queued")],
        task_store=tasks,
    )
    _create_resumable_session(h.app, "sess_dispatch_redelivery")
    submitted = asyncio.run(
        h.app.dispatch(_dispatch_request("sess_dispatch_redelivery", "d_dispatch_redelivery"))
    )

    first = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_a"))
    assert first is not None
    assert first.metadata["reclaimed"] is True
    assert len(h.provider.requests) == 2

    async def bind_newer_profile_ownership() -> None:
        session = await h.store.load("sess_dispatch_redelivery")
        checkpoint = await h.store.load_checkpoint("sess_dispatch_redelivery")
        assert session is not None
        released_profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
        assert released_profile is not None
        receipts = checkpoint["queued_dispatch_terminal_receipts"]["receipts"]
        terminal_run_epoch = next(iter(receipts.values()))["run_epoch"]
        assert session.run_epoch > terminal_run_epoch
        await admit_test_invocation(
            h.store,
            session.id,
            interaction_started_event=runtime_interaction_started_event(
                h.app,
                session_id=session.id,
                interaction_id="interaction_newer_dispatch_owner",
                agent_name="assistant",
            ),
        )

    asyncio.run(bind_newer_profile_ownership())
    claimed_for_release = asyncio.run(tasks.load_task(submitted.metadata["queue_task_id"]))
    assert claimed_for_release is not None
    asyncio.run(
        tasks.release_task(
            submitted.metadata["queue_task_id"],
            "worker_a",
            lease_expires_at=claimed_for_release.lease_expires_at,
        )
    )

    replayed = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_b"))

    assert replayed is not None
    assert replayed.status is DispatchStatus.COMPLETED
    assert len(h.provider.requests) == 2
    task = asyncio.run(tasks.load_task(submitted.metadata["queue_task_id"]))
    assert task is not None
    assert task.status is TaskStatus.COMPLETED


def test_sqlite_pruning_retains_terminal_evidence_until_queue_acknowledgement(
    tmp_path,
) -> None:
    class LoseFirstTerminalClaimStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        def __init__(self) -> None:
            super().__init__()
            self.lose_first_terminal = True

        async def terminalize_task(self, request: TaskTerminalizationRequest):
            if self.lose_first_terminal:
                self.lose_first_terminal = False
                raise TaskClaimLost("simulated lease loss before task terminalization")
            return await super().terminalize_task(request)

    sessions = SQLiteSessionStore(tmp_path / "queued-terminal-retention.sqlite")
    tasks = LoseFirstTerminalClaimStore()
    h = _build(
        [_batch("initial"), _batch("queued")],
        task_store=tasks,
        session_store=sessions,
    )
    session_id = "sess_queued_terminal_retention"
    try:
        _create_resumable_session(h.app, session_id)
        submitted = asyncio.run(
            h.app.dispatch(_dispatch_request(session_id, "d_queued_terminal_retention"))
        )
        task_id = submitted.metadata["queue_task_id"]
        envelope_task = asyncio.run(tasks.load_task(task_id))
        assert envelope_task is not None
        envelope = _QueuedDispatchEnvelope.model_validate(envelope_task.input["dispatch"])

        first = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_retention_a"))
        assert first is not None
        assert first.metadata["reclaimed"] is True
        checkpoint = asyncio.run(sessions.load_checkpoint(session_id))
        assert checkpoint is not None
        assert checkpoint["queued_dispatch_terminal_receipts"]["receipts"] == {
            envelope.dispatch_operation_id: {
                "queue_task_id": envelope.queue_task_id,
                "terminal_event_id": envelope.terminal_event_id,
                "run_epoch": 3,
            }
        }
        with pytest.raises(ValueError, match="queued dispatch terminal acknowledgement"):
            asyncio.run(sessions.delete_session(session_id))
        exact_source = asyncio.run(h.app.snapshot_fork_source(session_id))

        async def fork_from_exact_source(child_session_id: str) -> None:
            async for _ in h.app.fork_session(
                ForkSessionRequest(
                    source_session_id=session_id,
                    session_id=child_session_id,
                    copy_checkpoint=True,
                    expected_source=exact_source,
                )
            ):
                pass

        retained_receipt_child_id = "sess_queued_terminal_retention_child"
        asyncio.run(fork_from_exact_source(retained_receipt_child_id))
        child_checkpoint = asyncio.run(sessions.load_checkpoint(retained_receipt_child_id))
        assert (
            child_checkpoint is None or "queued_dispatch_terminal_receipts" not in child_checkpoint
        )

        cutoff = datetime.now(UTC) + timedelta(seconds=1)
        asyncio.run(sessions.prune_events(before=cutoff, session_id=session_id))
        retained = asyncio.run(
            sessions.query_events(
                EventQuery(
                    session_id=session_id,
                    event_id=envelope.terminal_event_id,
                    limit=1,
                )
            )
        )
        assert [record.event.id for record in retained] == [envelope.terminal_event_id]

        claimed_for_release = asyncio.run(tasks.load_task(task_id))
        assert claimed_for_release is not None
        asyncio.run(
            tasks.release_task(
                task_id,
                "worker_retention_a",
                lease_expires_at=claimed_for_release.lease_expires_at,
            )
        )
        replayed = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_retention_b"))
        assert replayed is not None
        assert replayed.status is DispatchStatus.COMPLETED
        assert len(h.provider.requests) == 2
        checkpoint = asyncio.run(sessions.load_checkpoint(session_id))
        assert checkpoint is None or "queued_dispatch_terminal_receipts" not in checkpoint

        # Queue acknowledgement only retires source-owned replay evidence, so the
        # same exact authority remains valid for a later independent sibling.
        post_ack_child_id = "sess_queued_terminal_retention_post_ack_child"
        asyncio.run(fork_from_exact_source(post_ack_child_id))
        post_ack_checkpoint = asyncio.run(sessions.load_checkpoint(post_ack_child_id))
        assert (
            post_ack_checkpoint is None
            or "queued_dispatch_terminal_receipts" not in post_ack_checkpoint
        )
    finally:
        asyncio.run(sessions.close())


@pytest.mark.parametrize("retention_phase", ("run_operation", "queue_receipt"))
def test_sqlite_pruning_uses_queued_terminal_retention_markers(
    tmp_path,
    retention_phase: str,
) -> None:
    sessions = SQLiteSessionStore(tmp_path / f"queued-prune-{retention_phase}.sqlite")
    session_id = f"sess_queued_prune_{retention_phase}"
    operation_id = f"operation-{retention_phase}"
    terminal_event_id = f"terminal-{retention_phase}"

    async def scenario() -> None:
        await sessions.create(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[],
            ),
            identity=SessionIdentity(
                provider_name="fake",
                model="fake-model",
                runtime_name="cayu",
            ),
        )
        terminal_event = Event(
            id=terminal_event_id,
            type=EventType.SESSION_COMPLETED,
            session_id=session_id,
            timestamp=datetime.now(UTC) - timedelta(hours=1),
        )
        await sessions.append_events(session_id, [terminal_event])
        delivery_claim = await sessions.claim_persisted_event_side_effect(
            session_id=session_id,
            event_id=terminal_event_id,
        )
        assert delivery_claim is not None
        await sessions.mark_persisted_event_side_effect_delivered(delivery_claim)
        marker = (
            {
                "session_run_operation": {
                    "version": 1,
                    "operation_id": operation_id,
                    "run_epoch": 1,
                    "terminal_event_id": terminal_event_id,
                    "queue_task_id": f"queue-{retention_phase}",
                }
            }
            if retention_phase == "run_operation"
            else {
                "queued_dispatch_terminal_receipts": {
                    "version": 1,
                    "receipts": {
                        operation_id: {
                            "queue_task_id": f"queue-{retention_phase}",
                            "terminal_event_id": terminal_event_id,
                            "run_epoch": 1,
                        }
                    },
                }
            }
        )
        await sessions.checkpoint(session_id, marker)
        handoffs = await sessions.list_queued_dispatch_terminal_receipts()
        assert [handoff.model_dump(mode="json") for handoff in handoffs] == [
            {
                "session_id": session_id,
                "queue_task_id": f"queue-{retention_phase}",
                "operation_id": operation_id,
                "terminal_event_id": terminal_event_id,
            }
        ]
        cutoff = datetime.now(UTC)

        assert await sessions.prune_events(before=cutoff, session_id=session_id) == 0
        retained = await sessions.query_events(
            EventQuery(
                session_id=session_id,
                event_id=terminal_event_id,
                limit=1,
            )
        )
        assert [record.event.id for record in retained] == [terminal_event_id]

        await sessions.checkpoint(session_id, {})
        assert await sessions.prune_events(before=cutoff, session_id=session_id) == 1
        assert (
            await sessions.query_events(
                EventQuery(
                    session_id=session_id,
                    event_id=terminal_event_id,
                    limit=1,
                )
            )
            == []
        )

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(sessions.close())


def test_terminal_redelivery_settles_independently_of_a_newer_active_invocation() -> None:
    class LoseFirstTerminalClaimStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        def __init__(self) -> None:
            super().__init__()
            self.lose_first_terminal = True

        async def terminalize_task(self, request: TaskTerminalizationRequest):
            if self.lose_first_terminal:
                self.lose_first_terminal = False
                raise TaskClaimLost("simulated lease loss before task terminalization")
            return await super().terminalize_task(request)

    tasks = LoseFirstTerminalClaimStore()
    h = _build(
        [_batch("initial"), _batch("queued")],
        task_store=tasks,
    )
    _create_resumable_session(h.app, "sess_dispatch_newer_epoch")
    submitted = asyncio.run(
        h.app.dispatch(_dispatch_request("sess_dispatch_newer_epoch", "d_newer_epoch"))
    )
    first = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_old"))
    assert first is not None
    assert first.metadata["reclaimed"] is True
    claimed_for_release = asyncio.run(tasks.load_task(submitted.metadata["queue_task_id"]))
    assert claimed_for_release is not None
    asyncio.run(
        tasks.release_task(
            submitted.metadata["queue_task_id"],
            "worker_old",
            lease_expires_at=claimed_for_release.lease_expires_at,
        )
    )

    interaction_id = "interaction_after_queued_terminal"
    asyncio.run(
        admit_test_invocation(
            h.store,
            "sess_dispatch_newer_epoch",
            interaction_started_event=runtime_interaction_started_event(
                h.app,
                session_id="sess_dispatch_newer_epoch",
                interaction_id=interaction_id,
                agent_name="assistant",
            ),
            interaction_source_messages=[],
        )
    )

    replay = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_new"))

    assert replay is not None
    assert replay.status is DispatchStatus.COMPLETED
    assert replay.metadata.get("requeued") is None
    assert len(h.provider.requests) == 2
    task = asyncio.run(tasks.load_task(submitted.metadata["queue_task_id"]))
    assert task is not None
    assert task.status is TaskStatus.COMPLETED


def test_worker_cancellation_settles_without_provider_redispatch() -> None:
    class BlockingProvider(FakeProvider):
        name = "fake"

        def __init__(self) -> None:
            self.requests: list[ModelRequest] = []
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
            self.requests.append(request)
            self.started.set()
            await self.release.wait()
            if False:
                yield ModelStreamEvent.completed({"finish_reason": "stop"})

    async def scenario() -> tuple[asyncio.Task, DispatchHandle | None, int, TaskStatus]:
        store = InMemorySessionStore()
        tasks = InMemoryTaskStore()
        dispatcher = TaskStoreDispatcher(tasks)
        producer = _configured_app(
            session_store=store,
            task_store=tasks,
            dispatcher=dispatcher,
            provider=FakeProvider([_batch("initial")]),
        )
        async for _ in producer.run(
            RunRequest(
                agent_name="assistant",
                session_id="sess_cancelled_dispatch",
                messages=[Message.text("user", "initial")],
            )
        ):
            pass
        submitted = await producer.dispatch(
            _dispatch_request("sess_cancelled_dispatch", "d_cancelled_dispatch")
        )
        blocking_provider = BlockingProvider()
        worker = _configured_app(
            session_store=store,
            task_store=tasks,
            dispatcher=dispatcher,
            provider=blocking_provider,
        )
        processing = asyncio.create_task(
            dispatcher.process_next(worker, worker_id="worker_cancelled")
        )
        provider_started = asyncio.create_task(blocking_provider.started.wait())
        done, _pending = await asyncio.wait(
            {processing, provider_started},
            timeout=10,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if processing in done:
            processing.result()
        assert provider_started in done
        assert provider_started.result() is True
        processing.cancel("worker shutdown")
        await asyncio.sleep(0)
        assert processing.done() is False
        blocking_provider.release.set()
        with pytest.raises(asyncio.CancelledError, match="worker shutdown"):
            await processing
        replayed = await dispatcher.process_next(worker, worker_id="worker_restarted")
        task = await tasks.load_task(submitted.metadata["queue_task_id"])
        assert task is not None
        return processing, replayed, len(blocking_provider.requests), task.status

    processing, replayed, provider_calls, task_status = asyncio.run(scenario())

    assert processing.cancelling() == 1
    assert processing.cancelled() is True
    assert replayed is None
    assert provider_calls == 1
    assert task_status is TaskStatus.CANCELLED


def test_dispatch_lease_supervisor_preserves_cleanup_failure_on_caller_cancel() -> None:
    async def scenario() -> tuple[asyncio.Task[Any], RuntimeError, list[BaseException]]:
        operation_started = asyncio.Event()
        cleanup_failure = RuntimeError("dispatch cleanup failed")

        async def operation() -> None:
            operation_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                raise cleanup_failure

        async def heartbeat_forever() -> None:
            await asyncio.Event().wait()

        heartbeat = asyncio.create_task(heartbeat_forever())
        owner = asyncio.create_task(
            TaskStoreDispatcher._await_with_task_lease(operation(), heartbeat)
        )
        await operation_started.wait()
        owner.cancel("dispatcher shutdown")
        with pytest.raises(asyncio.CancelledError, match="dispatcher shutdown") as cancellation:
            await owner
        heartbeat.cancel()
        await asyncio.gather(heartbeat, return_exceptions=True)
        cause = exception_cause(cancellation.value)
        assert cause is not None
        return owner, cleanup_failure, list(iter_exception_tree(cause))

    owner, cleanup_failure, failures = asyncio.run(scenario())

    assert owner.cancelling() == 1
    assert owner.cancelled() is True
    assert sum(candidate is cleanup_failure for candidate in failures) == 1


def test_dispatch_lease_supervisor_preserves_fatal_cleanup_over_lease_loss() -> None:
    async def scenario() -> tuple[GeneratorExit, TaskClaimLost, list[BaseException]]:
        operation_started = asyncio.Event()
        release_heartbeat = asyncio.Event()
        release_operation = asyncio.Event()
        fatal_cleanup = GeneratorExit("dispatch cleanup aborted")
        lease_failure = TaskClaimLost("dispatch lease lost")

        async def operation() -> None:
            operation_started.set()
            await release_operation.wait()
            raise fatal_cleanup

        async def heartbeat() -> None:
            await release_heartbeat.wait()
            raise lease_failure

        heartbeat_task = asyncio.create_task(heartbeat())
        owner = asyncio.create_task(
            TaskStoreDispatcher._await_with_task_lease(operation(), heartbeat_task)
        )
        await operation_started.wait()
        release_heartbeat.set()
        await asyncio.sleep(0)
        release_operation.set()
        with pytest.raises(GeneratorExit, match="dispatch cleanup aborted") as fatal:
            await owner
        cause = exception_cause(fatal.value)
        assert cause is not None
        return fatal_cleanup, lease_failure, [fatal.value, *iter_exception_tree(cause)]

    fatal_cleanup, lease_failure, failures = asyncio.run(scenario())

    assert sum(candidate is fatal_cleanup for candidate in failures) == 1
    assert sum(candidate is lease_failure for candidate in failures) == 1


def test_dispatch_lease_loss_wins_simultaneous_operation_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        lease_failure = TaskClaimLost("dispatch lease lost")

        async def complete_both(tasks, *, return_when):
            assert return_when is asyncio.FIRST_COMPLETED
            await asyncio.gather(*tasks, return_exceptions=True)
            return set(tasks), set()

        async def heartbeat() -> None:
            raise lease_failure

        monkeypatch.setattr(asyncio, "wait", complete_both)
        heartbeat_task = asyncio.create_task(heartbeat())
        operation = asyncio.get_running_loop().create_future()
        operation.set_result("completed")

        with pytest.raises(TaskClaimLost) as raised:
            await TaskStoreDispatcher._await_with_task_lease(operation, heartbeat_task)
        assert raised.value is lease_failure

    asyncio.run(scenario())


def test_dispatch_cancellation_fence_rejects_reused_worker_lease_generation() -> None:
    async def scenario() -> None:
        ownership_now = [datetime(2026, 1, 1, tzinfo=UTC)]
        tasks = InMemoryTaskStore(ownership_clock=lambda: ownership_now[0])
        await tasks.create_task(TaskCreate(task_id="same-worker-dispatch", type="dispatch"))
        stale = await tasks.claim_task("shared-worker", lease_seconds=1)
        assert stale is not None
        assert stale.lease_expires_at is not None
        stale_authority = _DispatchLeaseAuthority(stale.lease_expires_at, stale.claim_generation)

        ownership_now[0] += timedelta(seconds=1)
        assert [task.id for task in await tasks.reclaim_expired()] == [stale.id]
        successor = await tasks.claim_task("shared-worker", lease_seconds=30)
        assert successor is not None
        assert successor.lease_expires_at != stale.lease_expires_at

        dispatcher = TaskStoreDispatcher(tasks)
        with pytest.raises(TaskClaimLost, match="expected claim generation"):
            await dispatcher._request_dispatch_cancellation_fence(
                stale,
                "shared-worker",
                {"code": "stale-dispatch-cancelled"},
                lease_authority=stale_authority,
            )

        assert await tasks.load_task(successor.id) == successor

    asyncio.run(scenario())


def test_dispatch_late_renewal_cannot_authorize_successor_lease() -> None:
    async def scenario() -> None:
        ownership_now = [datetime(2026, 1, 1, tzinfo=UTC)]
        tasks = InMemoryTaskStore(ownership_clock=lambda: ownership_now[0])
        await tasks.create_task(TaskCreate(task_id="late-renewal-successor", type="dispatch"))
        stale = await tasks.claim_task("shared-worker", lease_seconds=1)
        assert stale is not None
        assert stale.lease_expires_at is not None
        authority = _DispatchLeaseAuthority(stale.lease_expires_at, stale.claim_generation)
        # A renewal commits; its acknowledgement never reaches the authority.
        await tasks.heartbeat(
            stale.id,
            "shared-worker",
            claim_generation=stale.claim_generation,
            extend_seconds=2,
        )
        ownership_now[0] += timedelta(seconds=3)
        assert [task.id for task in await tasks.reclaim_expired()] == [stale.id]
        successor = await tasks.claim_task("shared-worker", lease_seconds=30)
        assert successor is not None

        dispatcher = TaskStoreDispatcher(tasks)
        with pytest.raises(TaskClaimLost, match="expected claim generation"):
            await dispatcher._request_dispatch_cancellation_fence(
                stale,
                "shared-worker",
                {"code": "stale-dispatch-cancelled"},
                lease_authority=authority,
            )

        assert authority.claim_generation != successor.claim_generation
        assert await tasks.load_task(successor.id) == successor

    asyncio.run(scenario())


@pytest.mark.parametrize("request_race", [False, True])
@pytest.mark.parametrize("superseded", [False, True])
def test_dispatch_unacknowledged_renewal_does_not_block_cancellation_fence(
    request_race: bool,
    superseded: bool,
) -> None:
    async def scenario() -> None:
        ownership_now = [datetime(2026, 1, 1, tzinfo=UTC)]

        class RacingStore(InMemoryTaskStore):
            return_stale = False

            async def load_task(self, task_id: str) -> Task | None:
                if self.return_stale:
                    self.return_stale = False
                    return stale
                return await super().load_task(task_id)

        tasks = RacingStore(ownership_clock=lambda: ownership_now[0])
        await tasks.create_task(TaskCreate(task_id="stalled-renewal", type="dispatch"))
        stale = await tasks.claim_task("shared-worker", lease_seconds=1)
        assert stale is not None and stale.lease_expires_at is not None
        authority = _DispatchLeaseAuthority(stale.lease_expires_at, stale.claim_generation)
        # The renewal commits but its acknowledgement is lost: the authority
        # still holds the claim's first lease, and that no longer matters.
        await tasks.heartbeat(
            stale.id,
            "shared-worker",
            claim_generation=stale.claim_generation,
            extend_seconds=2,
        )
        successor = None
        if superseded:
            ownership_now[0] += timedelta(seconds=3)
            await tasks.reclaim_expired()
            successor = await tasks.claim_task("shared-worker", lease_seconds=30)
            assert successor is not None
        tasks.return_stale = request_race
        dispatcher = TaskStoreDispatcher(tasks)
        if superseded:
            with pytest.raises(TaskClaimLost, match="claim generation"):
                await dispatcher._request_dispatch_cancellation_fence(
                    stale,
                    "shared-worker",
                    {"code": "stalled-renewal"},
                    lease_authority=authority,
                )
            assert await tasks.load_task(stale.id) == successor
        else:
            requested = await dispatcher._request_dispatch_cancellation_fence(
                stale,
                "shared-worker",
                {"code": "stalled-renewal"},
                lease_authority=authority,
            )
            assert requested is not None
            assert requested.claim_generation == stale.claim_generation
            assert requested.status is TaskStatus.CLAIMED
            assert _task_cancellation_requested(requested)
            assert await tasks.load_task(stale.id) == requested
        assert authority.lease_expires_at == stale.lease_expires_at
        assert not authority.lock.locked()

    asyncio.run(scenario())


def test_dispatch_lease_loss_drains_cancellation_opaque_thread() -> None:
    async def scenario() -> None:
        thread_started = threading.Event()
        release_thread = threading.Event()
        lease_failure = TaskClaimLost("dispatch lease lost")

        def opaque_work() -> None:
            thread_started.set()
            release_thread.wait()

        async def heartbeat() -> None:
            raise lease_failure

        heartbeat_task = asyncio.create_task(heartbeat())
        owner = asyncio.create_task(
            TaskStoreDispatcher._await_with_task_lease(
                asyncio.to_thread(opaque_work),
                heartbeat_task,
            )
        )
        assert await asyncio.to_thread(thread_started.wait, 1)
        await asyncio.sleep(0)
        assert owner.done() is False

        release_thread.set()
        with pytest.raises(TaskClaimLost) as raised:
            await owner
        assert raised.value is lease_failure

    asyncio.run(scenario())


def test_dispatch_lease_loss_drains_thread_before_redelivering_caller_cancellation() -> None:
    async def scenario() -> tuple[asyncio.Task[Any], TaskClaimLost, list[BaseException]]:
        thread_started = threading.Event()
        release_thread = threading.Event()
        lease_failure = TaskClaimLost("dispatch lease lost")

        def opaque_work() -> None:
            thread_started.set()
            release_thread.wait()

        async def heartbeat() -> None:
            raise lease_failure

        heartbeat_task = asyncio.create_task(heartbeat())
        owner = asyncio.create_task(
            TaskStoreDispatcher._await_with_task_lease(
                asyncio.to_thread(opaque_work),
                heartbeat_task,
            )
        )
        assert await asyncio.to_thread(thread_started.wait, 1)
        owner.cancel("worker shutdown")
        await asyncio.sleep(0)
        assert owner.done() is False

        release_thread.set()
        with pytest.raises(asyncio.CancelledError, match="worker shutdown") as cancellation:
            await owner
        cause = exception_cause(cancellation.value)
        assert cause is not None
        return owner, lease_failure, list(iter_exception_tree(cause))

    owner, lease_failure, failures = asyncio.run(scenario())

    assert owner.cancelling() == 1
    assert owner.cancelled() is True
    assert sum(candidate is lease_failure for candidate in failures) == 1


def test_live_dispatcher_stops_before_replacement_after_heartbeat_stalls() -> None:
    class BlockingHeartbeatStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        def __init__(self) -> None:
            super().__init__()
            self.heartbeat_started = asyncio.Event()
            self.release_heartbeat = asyncio.Event()

        async def heartbeat(
            self,
            task_id,
            worker_id,
            *,
            claim_generation=None,
            extend_seconds=300,
        ):
            if worker_id == "stale-dispatch-worker":
                self.heartbeat_started.set()
                await self.release_heartbeat.wait()
            return await super().heartbeat(
                task_id,
                worker_id,
                claim_generation=claim_generation,
                extend_seconds=extend_seconds,
            )

    class ReplacementAwareRuntime(_SecretFreeDispatchRuntime):
        def __init__(self) -> None:
            self.dispatches = 0
            self.first_started = asyncio.Event()
            self.first_stopped = asyncio.Event()
            self.release_first = asyncio.Event()

        async def dispatch_inline(
            self,
            request: DispatchRequest,
        ) -> AsyncIterator[Event]:
            del request
            if False:
                yield Event(type=EventType.SESSION_COMPLETED, session_id="unreachable")

        async def _dispatch_queued(
            self,
            envelope: _QueuedDispatchEnvelope,
        ) -> AsyncIterator[Event]:
            del envelope
            dispatch_index = self.dispatches
            self.dispatches += 1
            if dispatch_index == 0:
                self.first_started.set()
                try:
                    await self.release_first.wait()
                finally:
                    self.first_stopped.set()
                return
            if not self.first_stopped.is_set():
                raise AssertionError("Replacement dispatched before the stale owner stopped.")
            self._test_terminal_status = DispatchStatus.COMPLETED
            if False:
                yield Event(type=EventType.SESSION_COMPLETED, session_id="unreachable")

    async def scenario() -> None:
        tasks = BlockingHeartbeatStore()
        dispatcher = TaskStoreDispatcher(tasks, lease_seconds=1)
        runtime = ReplacementAwareRuntime()
        submitted = await dispatcher.submit(
            runtime,
            _dispatch_request(
                "sess_live_dispatch_heartbeat_loss",
                "d_live_dispatch_heartbeat_loss",
            ),
        )
        stale = asyncio.create_task(
            dispatcher.process_next(runtime, worker_id="stale-dispatch-worker")
        )
        await asyncio.wait_for(runtime.first_started.wait(), timeout=10)
        await asyncio.wait_for(tasks.heartbeat_started.wait(), timeout=10)
        await asyncio.sleep(1.05)
        assert stale.done() is False
        assert runtime.first_stopped.is_set() is False
        await tasks.reclaim_expired(query=TaskQuery(type=_DISPATCH_TASK_TYPE))
        replacement = await dispatcher.process_next(
            runtime,
            worker_id="replacement-dispatch-worker",
        )
        assert replacement is None
        assert runtime.dispatches == 1

        runtime.release_first.set()
        await asyncio.wait_for(runtime.first_stopped.wait(), timeout=2)
        stale_result = await stale
        assert stale_result is not None
        assert stale_result.status is DispatchStatus.CANCELLED
        assert stale_result.metadata["reclaimed"] is True
        assert runtime.dispatches == 1
        task = await tasks.load_task(submitted.metadata["queue_task_id"])
        assert task is not None
        assert task.status is TaskStatus.CANCELLED

        tasks.release_heartbeat.set()
        await asyncio.sleep(0)

    asyncio.run(scenario())


def test_cancelled_live_dispatcher_fences_opaque_work_before_replacement() -> None:
    lease_failure = TaskClaimLost("dispatch lease lost during cancellation drain")

    class BlockingCancellationStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        def __init__(self) -> None:
            super().__init__()
            self.fence_started = asyncio.Event()
            self.release_fence = asyncio.Event()
            self.heartbeat_started = asyncio.Event()
            self.release_heartbeat = asyncio.Event()

        async def request_claimed_task_cancellation(
            self,
            task_id,
            worker_id,
            lease_expires_at=None,
            error=None,
            *,
            claim_generation=None,
        ):
            self.fence_started.set()
            await self.release_fence.wait()
            return await super().request_claimed_task_cancellation(
                task_id,
                worker_id,
                lease_expires_at,
                error,
                claim_generation=claim_generation,
            )

        async def heartbeat(
            self,
            task_id,
            worker_id,
            *,
            claim_generation=None,
            extend_seconds=300,
        ):
            del task_id, worker_id, claim_generation, extend_seconds
            self.heartbeat_started.set()
            await self.release_heartbeat.wait()
            raise lease_failure

    class OpaqueDispatchRuntime(_SecretFreeDispatchRuntime):
        def __init__(self) -> None:
            self.dispatches = 0
            self.thread_started = threading.Event()
            self.release_thread = threading.Event()

        async def dispatch_inline(
            self,
            request: DispatchRequest,
        ) -> AsyncIterator[Event]:
            del request
            if False:
                yield Event(type=EventType.SESSION_COMPLETED, session_id="unreachable")

        async def _dispatch_queued(
            self,
            envelope: _QueuedDispatchEnvelope,
        ) -> AsyncIterator[Event]:
            del envelope
            self.dispatches += 1

            def opaque_work() -> None:
                self.thread_started.set()
                self.release_thread.wait()

            await asyncio.to_thread(opaque_work)
            if False:
                yield Event(type=EventType.SESSION_COMPLETED, session_id="unreachable")

    async def scenario() -> None:
        tasks = BlockingCancellationStore()
        dispatcher = TaskStoreDispatcher(tasks, lease_seconds=1)
        runtime = OpaqueDispatchRuntime()
        submitted = await dispatcher.submit(
            runtime,
            _dispatch_request(
                "sess_cancelled_opaque_dispatch",
                "d_cancelled_opaque_dispatch",
            ),
        )
        processing = asyncio.create_task(
            dispatcher.process_next(runtime, worker_id="cancelled-dispatch-worker")
        )
        try:
            assert await asyncio.to_thread(runtime.thread_started.wait, 1)
            await asyncio.wait_for(tasks.heartbeat_started.wait(), timeout=10)

            processing.cancel("dispatcher shutdown")
            await asyncio.wait_for(tasks.fence_started.wait(), timeout=10)
            # The owned shield temporarily consumes the request while it establishes
            # the durable fence.  It restores the request before redelivery below.
            assert processing.cancelling() == 0
            assert processing.done() is False

            await asyncio.sleep(1.05)
            assert await tasks.reclaim_expired(query=TaskQuery(type=_DISPATCH_TASK_TYPE)) == []
            draining = await tasks.load_task(submitted.metadata["queue_task_id"])
            assert draining is not None
            assert draining.worker_id == "cancelled-dispatch-worker"
            assert draining.status_reason == "cancellation_requested"
            assert (
                await dispatcher.process_next(
                    runtime,
                    worker_id="replacement-dispatch-worker",
                )
                is None
            )
            assert runtime.dispatches == 1

            tasks.release_fence.set()
            tasks.release_heartbeat.set()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert processing.done() is False
            assert await tasks.reclaim_expired(query=TaskQuery(type=_DISPATCH_TASK_TYPE)) == []
            assert (
                await dispatcher.process_next(
                    runtime,
                    worker_id="replacement-dispatch-worker",
                )
                is None
            )
            assert runtime.dispatches == 1

            runtime.release_thread.set()
            with pytest.raises(
                asyncio.CancelledError,
                match="dispatcher shutdown",
            ) as cancellation:
                await processing
            cause = exception_cause(cancellation.value)
            assert cause is not None
            lease_failures = [
                candidate
                for candidate in iter_exception_tree(cause)
                if isinstance(candidate, TaskClaimLost)
            ]
            assert len(lease_failures) == 1
            assert "last positively known lease deadline" in str(lease_failures[0])
            assert processing.cancelling() == 1
            assert processing.cancelled()
            terminal = await tasks.load_task(submitted.metadata["queue_task_id"])
            assert terminal is not None
            assert terminal.status is TaskStatus.CANCELLED
            assert runtime.dispatches == 1
        finally:
            tasks.release_fence.set()
            tasks.release_heartbeat.set()
            runtime.release_thread.set()
            if not processing.done():
                processing.cancel()
            await asyncio.gather(processing, return_exceptions=True)

    asyncio.run(scenario())


def test_sqlite_restart_preserves_queued_profile_and_executes_once(tmp_path) -> None:
    async def scenario() -> tuple[DispatchStatus, int, TaskStatus]:
        session_path = tmp_path / "dispatch-sessions.sqlite"
        task_path = tmp_path / "dispatch-tasks.sqlite"
        producer_sessions = SQLiteSessionStore(session_path)
        producer_tasks = SQLiteTaskStore(task_path)
        producer_dispatcher = TaskStoreDispatcher(producer_tasks)
        producer = _configured_app(
            session_store=producer_sessions,
            task_store=producer_tasks,
            dispatcher=producer_dispatcher,
            provider=FakeProvider([_batch("initial")]),
            tools=[ProfileTool("stable_tool")],
        )
        try:
            async for _ in producer.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="sess_sqlite_profile_dispatch",
                    messages=[Message.text("user", "initial")],
                )
            ):
                pass
            submitted = await producer.dispatch(
                _dispatch_request(
                    "sess_sqlite_profile_dispatch",
                    "d_sqlite_profile_dispatch",
                )
            )
        finally:
            await producer_sessions.close()
            await producer_tasks.close()

        worker_sessions = SQLiteSessionStore(session_path)
        worker_tasks = SQLiteTaskStore(task_path)
        worker_dispatcher = TaskStoreDispatcher(worker_tasks)
        worker_provider = FakeProvider([_batch("queued")])
        worker = _configured_app(
            session_store=worker_sessions,
            task_store=worker_tasks,
            dispatcher=worker_dispatcher,
            provider=worker_provider,
            tools=[ProfileTool("stable_tool")],
        )
        try:
            result = await worker_dispatcher.process_next(
                worker,
                worker_id="sqlite-worker",
            )
            assert result is not None
            task = await worker_tasks.load_task(submitted.metadata["queue_task_id"])
            assert task is not None
            return result.status, len(worker_provider.requests), task.status
        finally:
            await worker_sessions.close()
            await worker_tasks.close()

    status, provider_calls, task_status = asyncio.run(scenario())

    assert status is DispatchStatus.COMPLETED
    assert provider_calls == 1
    assert task_status is TaskStatus.COMPLETED


def test_process_next_reconciles_terminalization_acknowledgement_loss() -> None:
    class CommitThenRaiseStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        def __init__(self) -> None:
            super().__init__()
            self.terminalize_calls = 0

        async def terminalize_task(self, request: TaskTerminalizationRequest):
            self.terminalize_calls += 1
            await super().terminalize_task(request)
            raise ConnectionError("acknowledgement lost")

    tasks = CommitThenRaiseStore()
    h = _build(
        [_batch("first answer"), _batch("dispatch answer")],
        task_store=tasks,
    )
    _create_resumable_session(h.app, "sess_ack_loss")
    handle = asyncio.run(h.app.dispatch(_dispatch_request("sess_ack_loss", "d_ack_loss")))

    result = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_a"))

    assert result is not None
    assert result.status is DispatchStatus.COMPLETED
    assert tasks.terminalize_calls == 1
    task = asyncio.run(tasks.load_task(handle.metadata["queue_task_id"]))
    assert task is not None
    assert task.status is TaskStatus.COMPLETED


@pytest.mark.parametrize("reclaim_after_read", [False, True])
def test_expiry_before_dispatch_terminal_write_settles_before_redelivery(
    reclaim_after_read: bool,
) -> None:
    now = datetime.now(UTC)

    class ExpireBeforeTerminalWrite(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True
        reclaim_on_read = False

        async def terminalize_task(self, request: TaskTerminalizationRequest):
            nonlocal now
            if request.kind is TaskTerminalKind.COMPLETED:
                claimed = await self.load_task(request.task_id)
                assert claimed is not None and claimed.started_at is not None
                assert claimed.lease_expires_at is not None
                now = claimed.lease_expires_at + timedelta(seconds=1)
                self.reclaim_on_read = reclaim_after_read
            return await super().terminalize_task(request)

        async def load_task(self, task_id: str) -> Task | None:
            snapshot = await super().load_task(task_id)
            if self.reclaim_on_read:
                # The lost writer sees its original generation even though
                # reclaim publishes the fence before it can act on that read.
                self.reclaim_on_read = False
                await self.reclaim_expired()
                fenced = await super().load_task(task_id)
                assert fenced is not None and _task_cancellation_requested(fenced)
            return snapshot

    tasks = ExpireBeforeTerminalWrite(ownership_clock=lambda: now)
    h = _build([_batch("initial"), _batch("done")], task_store=tasks)
    session_id = "sess_dispatch_terminal_expiry"
    _create_resumable_session(h.app, session_id)

    async def scenario() -> None:
        try:
            submitted = await h.app.dispatch(_dispatch_request(session_id, "terminal-expiry"))
            handle = await h.dispatcher.process_next(h.app, worker_id="owner")
            assert handle is not None and handle.status is DispatchStatus.CANCELLED
            assert handle.metadata["reclaimed"] is True
            task = await tasks.load_task(submitted.metadata["queue_task_id"])
            assert task is not None and task.status is TaskStatus.CANCELLED
            assert task.error == {"code": "task_worker_lease_expired_after_dispatch"}
            checkpoint = await h.store.load_checkpoint(session_id)
            assert checkpoint is None or "queued_dispatch_terminal_receipts" not in checkpoint

            await tasks.reclaim_expired()
            replacement = TaskStoreDispatcher(tasks)
            assert await replacement.process_next(h.app, worker_id="other") is None
            assert len(h.provider.requests) == 2
        finally:
            await h.app.aclose()

    asyncio.run(scenario())


def test_dispatch_cancellation_reconciles_task_terminal_commit() -> None:
    class CommitThenBlockStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        def __init__(self) -> None:
            super().__init__()
            self.terminal_committed = asyncio.Event()
            self.terminalize_calls = 0

        async def terminalize_task(self, request: TaskTerminalizationRequest):
            self.terminalize_calls += 1
            terminal_task = await super().terminalize_task(request)
            self.terminal_committed.set()
            await asyncio.Event().wait()
            return terminal_task

    tasks = CommitThenBlockStore()
    h = _build(
        [_batch("first answer"), _batch("dispatch answer")],
        task_store=tasks,
    )
    session_id = "sess_cancel_after_task_terminal_commit"
    _create_resumable_session(h.app, session_id)
    submitted = asyncio.run(
        h.app.dispatch(
            _dispatch_request(
                session_id,
                "d_cancel_after_task_terminal_commit",
            )
        )
    )
    task_id = submitted.metadata["queue_task_id"]

    async def scenario() -> None:
        worker = asyncio.create_task(
            h.dispatcher.process_next(
                h.app,
                worker_id="worker_cancel_after_task_terminal_commit",
            )
        )
        await tasks.terminal_committed.wait()
        terminal_task = await tasks.load_task(task_id)
        assert terminal_task is not None
        assert terminal_task.status is TaskStatus.COMPLETED

        worker.cancel("cancel after task terminal commit")
        assert worker.cancelling() == 1
        with pytest.raises(asyncio.CancelledError) as raised:
            await worker
        assert raised.value.args == ("cancel after task terminal commit",)
        assert worker.cancelled()

        checkpoint = await h.store.load_checkpoint(session_id)
        assert checkpoint is None or "queued_dispatch_terminal_receipts" not in checkpoint

        retried_result = await h.dispatcher.process_next(
            h.app,
            worker_id="worker_reconcile_cancelled_terminal_commit",
        )
        assert retried_result is None
        assert tasks.terminalize_calls == 1
        checkpoint = await h.store.load_checkpoint(session_id)
        assert checkpoint is None or "queued_dispatch_terminal_receipts" not in checkpoint

    asyncio.run(scenario())
    assert len(h.provider.requests) == 2


def test_same_dispatcher_reconciles_load_failure_after_task_terminal_commit() -> None:
    class FailPostCommitLoadOnceStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        def __init__(self) -> None:
            super().__init__()
            self.fail_post_commit_load = False
            self.terminalize_calls = 0

        async def terminalize_task(self, request: TaskTerminalizationRequest):
            self.terminalize_calls += 1
            terminal_task = await super().terminalize_task(request)
            self.fail_post_commit_load = True
            return terminal_task

        async def load_task(self, task_id: str):
            if self.fail_post_commit_load:
                self.fail_post_commit_load = False
                raise ConnectionError("post-commit task load unavailable")
            return await super().load_task(task_id)

    tasks = FailPostCommitLoadOnceStore()
    h = _build(
        [_batch("first answer"), _batch("dispatch answer")],
        task_store=tasks,
    )
    session_id = "sess_load_failure_after_task_terminal_commit"
    _create_resumable_session(h.app, session_id)
    submitted = asyncio.run(
        h.app.dispatch(
            _dispatch_request(
                session_id,
                "d_load_failure_after_task_terminal_commit",
            )
        )
    )
    task_id = submitted.metadata["queue_task_id"]

    async def scenario() -> None:
        with pytest.raises(ConnectionError, match="post-commit task load unavailable"):
            await h.dispatcher.process_next(
                h.app,
                worker_id="worker_fail_post_commit_load",
            )

        terminal_task = await tasks.load_task(task_id)
        assert terminal_task is not None
        assert terminal_task.status is TaskStatus.COMPLETED
        checkpoint = await h.store.load_checkpoint(session_id)
        assert checkpoint is not None
        assert "queued_dispatch_terminal_receipts" in checkpoint

        retried_result = await h.dispatcher.process_next(
            h.app,
            worker_id="worker_reconcile_post_commit_load",
        )
        assert retried_result is None
        assert tasks.terminalize_calls == 1
        checkpoint = await h.store.load_checkpoint(session_id)
        assert checkpoint is None or "queued_dispatch_terminal_receipts" not in checkpoint

    asyncio.run(scenario())
    assert len(h.provider.requests) == 2


def test_process_next_rejects_peer_terminalization_without_exact_dispatch_evidence() -> None:
    class PeerWinningStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        async def terminalize_task(self, request: TaskTerminalizationRequest):
            await super().complete_task(
                request.task_id,
                {"winner": "peer"},
                worker_id=request.worker_id,
                claim_generation=request.claim_generation,
            )
            return await super().terminalize_task(request)

    tasks = PeerWinningStore()
    h = _build(
        [_batch("first answer"), _batch("dispatch answer")],
        task_store=tasks,
    )
    _create_resumable_session(h.app, "sess_peer_winner")
    handle = asyncio.run(h.app.dispatch(_dispatch_request("sess_peer_winner", "d_peer_winner")))

    with pytest.raises(RuntimeError, match="conflicting dispatch authority"):
        asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_a"))

    task = asyncio.run(tasks.load_task(handle.metadata["queue_task_id"]))
    assert task is not None
    assert task.status is TaskStatus.COMPLETED
    assert task.result == {"winner": "peer"}
    checkpoint = asyncio.run(h.store.load_checkpoint("sess_peer_winner"))
    assert checkpoint is not None
    assert "queued_dispatch_terminal_receipts" in checkpoint


def test_terminal_session_status_without_exact_event_keeps_queue_task_reclaimable() -> None:
    class RejectFirstQueuedTerminalEventStore(InMemorySessionStore):
        invocation_lifecycle_command_version = 1

        def __init__(self) -> None:
            super().__init__()
            self.blocked_event_id: str | None = None

        async def append_event(self, session_id: str, event: Event) -> None:
            if event.id == self.blocked_event_id:
                raise ConnectionError("terminal event was not committed")
            await super().append_event(session_id, event)

    sessions = RejectFirstQueuedTerminalEventStore()
    h = _build(
        [_batch("first answer"), _batch("dispatch answer")],
        session_store=sessions,
        recover_stalled_sessions_after_seconds=0,
    )
    session_id = "sess_missing_queued_terminal_event"
    _create_resumable_session(h.app, session_id)
    submitted = asyncio.run(
        h.app.dispatch(_dispatch_request(session_id, "d_missing_queued_terminal_event"))
    )
    task_id = submitted.metadata["queue_task_id"]
    task = asyncio.run(h.tasks.load_task(task_id))
    assert task is not None
    envelope = _QueuedDispatchEnvelope.model_validate(task.input["dispatch"])
    sessions.blocked_event_id = envelope.terminal_event_id

    first = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_a"))

    assert first is not None
    assert first.status is DispatchStatus.SUBMITTED
    assert first.metadata["requeued"] is True
    task = asyncio.run(h.tasks.load_task(task_id))
    assert task is not None
    assert task.status is TaskStatus.PENDING
    records = asyncio.run(
        h.store.query_events(
            EventQuery(
                session_id=session_id,
                event_id=envelope.terminal_event_id,
                limit=1,
            )
        )
    )
    if not records:
        checkpoint = asyncio.run(h.store.load_checkpoint(session_id))
        assert checkpoint is not None
        assert checkpoint["session_run_operation"]["operation_id"] == (
            envelope.dispatch_operation_id
        )

    sessions.blocked_event_id = None
    second = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_b"))

    assert second is not None
    if second.status is DispatchStatus.SUBMITTED:
        second = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_c"))
        assert second is not None
    assert second.status in {
        DispatchStatus.COMPLETED,
        DispatchStatus.FAILED,
        DispatchStatus.INTERRUPTED,
    }
    task = asyncio.run(h.tasks.load_task(task_id))
    assert task is not None
    assert task.status in {TaskStatus.COMPLETED, TaskStatus.FAILED}
    records = asyncio.run(
        h.store.query_events(
            EventQuery(
                session_id=session_id,
                event_id=envelope.terminal_event_id,
                limit=1,
            )
        )
    )
    assert [record.event.id for record in records] == [envelope.terminal_event_id]
    assert len(h.provider.requests) == 2


def test_same_dispatcher_acknowledges_terminal_task_after_cancelled_session_ack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("first answer"), _batch("dispatch answer")])
    session_id = "sess_cancelled_queue_ack"
    _create_resumable_session(h.app, session_id)
    submitted = asyncio.run(h.app.dispatch(_dispatch_request(session_id, "d_cancelled_queue_ack")))
    task_id = submitted.metadata["queue_task_id"]
    original_acknowledge = h.app._acknowledge_queued_dispatch

    async def scenario() -> None:
        acknowledgement_started = asyncio.Event()
        acknowledgement_release = asyncio.Event()

        async def block_acknowledgement(
            envelope: _QueuedDispatchEnvelope,
            *,
            dispatch_status: DispatchStatus,
        ) -> None:
            del envelope, dispatch_status
            acknowledgement_started.set()
            await acknowledgement_release.wait()

        monkeypatch.setattr(
            h.app,
            "_acknowledge_queued_dispatch",
            block_acknowledgement,
        )
        worker = asyncio.create_task(
            h.dispatcher.process_next(h.app, worker_id="worker_cancelled_ack")
        )
        await acknowledgement_started.wait()
        terminal_task = await h.tasks.load_task(task_id)
        assert terminal_task is not None
        assert terminal_task.status is TaskStatus.COMPLETED
        worker.cancel()
        await asyncio.sleep(0)
        assert worker.done() is False
        acknowledgement_release.set()
        with pytest.raises(asyncio.CancelledError):
            await worker

        checkpoint = await h.store.load_checkpoint(session_id)
        assert checkpoint is not None
        assert "queued_dispatch_terminal_receipts" in checkpoint

        monkeypatch.setattr(
            h.app,
            "_acknowledge_queued_dispatch",
            original_acknowledge,
        )
        retried_result = await h.dispatcher.process_next(
            h.app,
            worker_id="worker_retried_ack",
        )
        assert retried_result is None
        checkpoint = await h.store.load_checkpoint(session_id)
        assert checkpoint is None or "queued_dispatch_terminal_receipts" not in checkpoint

    asyncio.run(scenario())


def test_operator_cancellation_wins_terminal_race_and_restart_acknowledges_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("first answer"), _batch("dispatch answer")])
    session_id = "sess_operator_cancel_terminal_race"
    _create_resumable_session(h.app, session_id)
    submitted = asyncio.run(
        h.app.dispatch(_dispatch_request(session_id, "d_operator_cancel_terminal_race"))
    )
    task_id = submitted.metadata["queue_task_id"]
    original_commit = h.dispatcher._commit_task_terminal
    original_acknowledge = h.app._acknowledge_queued_dispatch

    async def scenario() -> None:
        terminal_commit_started = asyncio.Event()
        allow_terminal_commit = asyncio.Event()
        acknowledgement_calls = 0

        async def block_terminal_commit(
            *,
            task_id: str,
            worker_id: str,
            lease_authority: Any,
            kind: TaskTerminalKind,
            payload: dict[str, Any],
        ) -> bool:
            terminal_commit_started.set()
            await allow_terminal_commit.wait()
            return await original_commit(
                task_id=task_id,
                worker_id=worker_id,
                lease_authority=lease_authority,
                kind=kind,
                payload=payload,
            )

        async def lose_first_acknowledgement(
            envelope: _QueuedDispatchEnvelope,
            *,
            dispatch_status: DispatchStatus,
            receipt: QueuedDispatchTerminalReceipt | None = None,
        ) -> None:
            nonlocal acknowledgement_calls
            acknowledgement_calls += 1
            if acknowledgement_calls == 1:
                raise ConnectionError("cancelled task acknowledgement lost")
            await original_acknowledge(
                envelope,
                dispatch_status=dispatch_status,
                receipt=receipt,
            )

        monkeypatch.setattr(h.dispatcher, "_commit_task_terminal", block_terminal_commit)
        monkeypatch.setattr(
            h.app,
            "_acknowledge_queued_dispatch",
            lose_first_acknowledgement,
        )
        processing = asyncio.create_task(
            h.dispatcher.process_next(h.app, worker_id="worker_operator_cancel")
        )
        await terminal_commit_started.wait()
        cancelled = await h.tasks.cancel_task(
            task_id,
            {"reason": "operator cancelled queued work"},
        )
        assert cancelled.status is TaskStatus.CLAIMED
        assert cancelled.status_reason == "cancellation_requested"
        assert cancelled.worker_id == "worker_operator_cancel"
        allow_terminal_commit.set()
        with pytest.raises(ConnectionError, match="cancelled task acknowledgement lost"):
            await processing

        checkpoint = await h.store.load_checkpoint(session_id)
        assert checkpoint is not None
        assert "queued_dispatch_terminal_receipts" in checkpoint

        reconciled = await h.dispatcher.process_next(
            h.app,
            worker_id="worker_operator_cancel_restarted",
        )
        assert reconciled is None
        authoritative_task = await h.tasks.load_task(task_id)
        assert authoritative_task is not None
        assert authoritative_task.status is TaskStatus.CANCELLED
        assert authoritative_task.error == {"reason": "operator cancelled queued work"}
        checkpoint = await h.store.load_checkpoint(session_id)
        assert checkpoint is None or "queued_dispatch_terminal_receipts" not in checkpoint
        assert acknowledgement_calls == 2

    asyncio.run(scenario())
    assert len(h.provider.requests) == 2


def test_cancelled_queue_task_retains_terminal_receipt_until_hooks_release_profile() -> None:
    class BlockingTerminalHook(RuntimeHook):
        def __init__(self) -> None:
            self.block = False
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def after_session_completed(self, context: RuntimeHookContext) -> None:
            del context
            if not self.block:
                return
            self.started.set()
            await self.release.wait()

    hook = BlockingTerminalHook()
    h = _build(
        [_batch("first answer"), _batch("dispatch answer")],
        runtime_hooks=[hook],
    )
    session_id = "sess_cancelled_queue_terminal_hook"

    async def scenario() -> None:
        async for _ in h.app.run(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "first request")],
            )
        ):
            pass
        submitted = await h.app.dispatch(
            _dispatch_request(session_id, "d_cancelled_queue_terminal_hook")
        )
        task_id = submitted.metadata["queue_task_id"]
        hook.block = True
        processing = asyncio.create_task(
            h.dispatcher.process_next(h.app, worker_id="worker_blocked_terminal_hook")
        )
        await hook.started.wait()

        checkpoint = await h.store.load_checkpoint(session_id)
        assert checkpoint is not None
        assert "queued_dispatch_terminal_receipts" in checkpoint
        active_profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
        session = await h.store.load(session_id)
        assert active_profile is not None
        assert session is not None
        assert not active_invocation_execution_profile_is_released(
            active_profile,
            session_id=session.id,
            run_epoch=session.run_epoch,
        )

        cancelled = await h.tasks.cancel_task(
            task_id,
            {"reason": "operator cancelled during terminal hook"},
        )
        assert cancelled.status is TaskStatus.CLAIMED
        assert cancelled.status_reason == "cancellation_requested"
        assert cancelled.worker_id == "worker_blocked_terminal_hook"
        restarted_dispatcher = TaskStoreDispatcher(h.tasks, task_type=_DISPATCH_TASK_TYPE)
        assert (
            await restarted_dispatcher.process_next(
                h.app,
                worker_id="worker_restart_during_terminal_hook",
            )
            is None
        )
        checkpoint = await h.store.load_checkpoint(session_id)
        assert checkpoint is not None
        assert "queued_dispatch_terminal_receipts" in checkpoint

        hook.release.set()
        completed = await processing
        assert completed is not None
        assert completed.status is DispatchStatus.CANCELLED
        assert (
            await restarted_dispatcher.process_next(
                h.app,
                worker_id="worker_reconcile_after_terminal_hook",
            )
            is None
        )
        checkpoint = await h.store.load_checkpoint(session_id)
        assert checkpoint is None or "queued_dispatch_terminal_receipts" not in checkpoint

    asyncio.run(scenario())
    assert len(h.provider.requests) == 2


def test_same_dispatcher_retries_transient_terminal_acknowledgement_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("first answer"), _batch("dispatch answer")])
    session_id = "sess_transient_queue_ack"
    _create_resumable_session(h.app, session_id)
    submitted = asyncio.run(h.app.dispatch(_dispatch_request(session_id, "d_transient_queue_ack")))
    original_acknowledge = h.app._acknowledge_queued_dispatch

    async def scenario() -> None:
        acknowledgement_calls = 0

        async def fail_once(
            envelope: _QueuedDispatchEnvelope,
            *,
            dispatch_status: DispatchStatus,
            receipt: QueuedDispatchTerminalReceipt | None = None,
        ) -> None:
            nonlocal acknowledgement_calls
            acknowledgement_calls += 1
            if acknowledgement_calls == 1:
                raise ConnectionError("terminal acknowledgement unavailable")
            await original_acknowledge(
                envelope,
                dispatch_status=dispatch_status,
                receipt=receipt,
            )

        monkeypatch.setattr(h.app, "_acknowledge_queued_dispatch", fail_once)
        with pytest.raises(ConnectionError, match="terminal acknowledgement unavailable"):
            await h.dispatcher.process_next(h.app, worker_id="worker_transient_ack")

        terminal_task = await h.tasks.load_task(submitted.metadata["queue_task_id"])
        assert terminal_task is not None
        assert terminal_task.status is TaskStatus.COMPLETED
        checkpoint = await h.store.load_checkpoint(session_id)
        assert checkpoint is not None
        assert "queued_dispatch_terminal_receipts" in checkpoint

        retried_result = await h.dispatcher.process_next(
            h.app,
            worker_id="worker_transient_ack_retry",
        )
        assert retried_result is None
        assert acknowledgement_calls == 2
        checkpoint = await h.store.load_checkpoint(session_id)
        assert checkpoint is None or "queued_dispatch_terminal_receipts" not in checkpoint

    asyncio.run(scenario())
    assert len(h.provider.requests) == 2


def test_restart_acknowledges_old_receipt_while_newer_invocation_is_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BlockingThirdProvider(ModelProvider):
        name = "fake"

        def __init__(self) -> None:
            self.requests: list[ModelRequest] = []
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
            request_index = len(self.requests)
            self.requests.append(request)
            if request_index == 2:
                self.started.set()
                await self.release.wait()
            for event in _batch(f"answer-{request_index}"):
                yield event

    async def scenario() -> None:
        sessions = InMemorySessionStore()
        tasks = InMemoryTaskStore()
        dispatcher = TaskStoreDispatcher(tasks, task_type=_DISPATCH_TASK_TYPE)
        provider = BlockingThirdProvider()
        app = _configured_app(
            session_store=sessions,
            task_store=tasks,
            dispatcher=dispatcher,
            provider=provider,
        )
        session_id = "sess_old_receipt_new_invocation"
        async for _ in app.run(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "initial")],
            )
        ):
            pass
        submitted = await app.dispatch(
            _dispatch_request(session_id, "d_old_receipt_new_invocation")
        )
        original_acknowledge = app._acknowledge_queued_dispatch

        async def lose_acknowledgement(
            envelope: _QueuedDispatchEnvelope,
            *,
            dispatch_status: DispatchStatus,
            receipt: QueuedDispatchTerminalReceipt | None = None,
        ) -> None:
            del envelope, dispatch_status, receipt
            raise ConnectionError("terminal acknowledgement lost")

        monkeypatch.setattr(app, "_acknowledge_queued_dispatch", lose_acknowledgement)
        with pytest.raises(ConnectionError, match="terminal acknowledgement lost"):
            await dispatcher.process_next(app, worker_id="worker_old_receipt")
        monkeypatch.setattr(app, "_acknowledge_queued_dispatch", original_acknowledge)

        terminal_task = await tasks.load_task(submitted.metadata["queue_task_id"])
        assert terminal_task is not None
        assert terminal_task.status is TaskStatus.COMPLETED
        retained_checkpoint = await sessions.load_checkpoint(session_id)
        assert retained_checkpoint is not None
        receipts = retained_checkpoint["queued_dispatch_terminal_receipts"]["receipts"]
        retained_run_epoch = next(iter(receipts.values()))["run_epoch"]

        async def run_active_invocation() -> list[Event]:
            return [
                event
                async for event in app.resume(
                    ResumeRequest(
                        session_id=session_id,
                        messages=[Message.text("user", "newer invocation")],
                    )
                )
            ]

        active_run = asyncio.create_task(run_active_invocation())
        await provider.started.wait()
        active_session = await sessions.load(session_id)
        active_checkpoint = await sessions.load_checkpoint(session_id)
        active_profile = active_invocation_execution_profile_from_checkpoint(active_checkpoint)
        assert active_session is not None
        assert active_profile is not None
        assert active_profile.run_epoch > retained_run_epoch
        assert not active_invocation_execution_profile_is_released(
            active_profile,
            session_id=session_id,
            run_epoch=active_session.run_epoch,
        )

        restarted_dispatcher = TaskStoreDispatcher(tasks, task_type=_DISPATCH_TASK_TYPE)
        assert (
            await restarted_dispatcher.process_next(
                app,
                worker_id="worker_ack_old_receipt",
            )
            is None
        )
        acknowledged_checkpoint = await sessions.load_checkpoint(session_id)
        assert acknowledged_checkpoint is not None
        assert "queued_dispatch_terminal_receipts" not in acknowledged_checkpoint
        assert not active_run.done()

        provider.release.set()
        await active_run
        assert len(provider.requests) == 3

    asyncio.run(scenario())


def test_exact_terminal_submit_retry_ignores_newer_invocation_ownership() -> None:
    class BlockingThirdProvider(ModelProvider):
        name = "fake"

        def __init__(self) -> None:
            self.requests: list[ModelRequest] = []
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
            request_index = len(self.requests)
            self.requests.append(request)
            if request_index == 2:
                self.started.set()
                await self.release.wait()
            for event in _batch(f"answer-{request_index}"):
                yield event

    async def scenario() -> None:
        sessions = InMemorySessionStore()
        tasks = InMemoryTaskStore()
        dispatcher = TaskStoreDispatcher(tasks, task_type=_DISPATCH_TASK_TYPE)
        provider = BlockingThirdProvider()
        app = _configured_app(
            session_store=sessions,
            task_store=tasks,
            dispatcher=dispatcher,
            provider=provider,
        )
        session_id = "sess_terminal_retry_newer_invocation"
        async for _ in app.run(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "initial")],
            )
        ):
            pass
        request = _dispatch_request(session_id, "d_terminal_retry_newer_invocation")
        submitted = await app.dispatch(request)
        completed = await dispatcher.process_next(app, worker_id="worker_original")
        assert completed is not None
        assert completed.status is DispatchStatus.COMPLETED
        settled_checkpoint = await sessions.load_checkpoint(session_id)
        assert settled_checkpoint is not None
        assert "session_run_operation" not in settled_checkpoint
        assert "queued_dispatch_terminal_receipts" not in settled_checkpoint

        async def run_active_invocation() -> list[Event]:
            return [
                event
                async for event in app.resume(
                    ResumeRequest(
                        session_id=session_id,
                        messages=[Message.text("user", "newer invocation")],
                    )
                )
            ]

        active_run = asyncio.create_task(run_active_invocation())
        await provider.started.wait()
        active_session = await sessions.load(session_id)
        active_checkpoint = await sessions.load_checkpoint(session_id)
        active_profile = active_invocation_execution_profile_from_checkpoint(active_checkpoint)
        assert active_session is not None
        assert active_profile is not None
        assert not active_invocation_execution_profile_is_released(
            active_profile,
            session_id=session_id,
            run_epoch=active_session.run_epoch,
        )

        retried = await app.dispatch(request)
        assert retried.metadata["queue_task_id"] == submitted.metadata["queue_task_id"]
        assert retried.metadata["idempotent_submission"] is True
        assert not active_run.done()
        assert len(provider.requests) == 3

        provider.release.set()
        await active_run

    asyncio.run(scenario())


def test_restart_retains_terminal_receipt_when_invocation_profile_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("first answer"), _batch("dispatch answer")])
    session_id = "sess_missing_terminal_profile"
    _create_resumable_session(h.app, session_id)
    submitted = asyncio.run(
        h.app.dispatch(_dispatch_request(session_id, "d_missing_terminal_profile"))
    )

    async def scenario() -> None:
        async def lose_acknowledgement(
            envelope: _QueuedDispatchEnvelope,
            *,
            dispatch_status: DispatchStatus,
            receipt: QueuedDispatchTerminalReceipt | None = None,
        ) -> None:
            del envelope, dispatch_status, receipt
            raise ConnectionError("terminal acknowledgement lost")

        monkeypatch.setattr(
            h.app,
            "_acknowledge_queued_dispatch",
            lose_acknowledgement,
        )
        with pytest.raises(ConnectionError, match="terminal acknowledgement lost"):
            await h.dispatcher.process_next(h.app, worker_id="worker_missing_terminal_profile")

        def remove_profile(_session, checkpoint):
            assert checkpoint is not None
            updated = dict(checkpoint)
            updated.pop(ACTIVE_INVOCATION_EXECUTION_PROFILE_CHECKPOINT_KEY, None)
            return updated

        await h.store.transform_checkpoint(session_id, remove_profile)
        restarted_dispatcher = TaskStoreDispatcher(h.tasks, task_type=_DISPATCH_TASK_TYPE)
        assert (
            await restarted_dispatcher.process_next(
                h.app,
                worker_id="worker_restart_missing_terminal_profile",
            )
            is None
        )
        task = await h.tasks.load_task(submitted.metadata["queue_task_id"])
        assert task is not None
        assert task.status is TaskStatus.COMPLETED
        checkpoint = await h.store.load_checkpoint(session_id)
        assert checkpoint is not None
        assert "queued_dispatch_terminal_receipts" in checkpoint

    asyncio.run(scenario())
    assert len(h.provider.requests) == 2


def test_receipt_reconciliation_leaves_another_task_types_receipt_to_its_owner(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Dispatchers with their own task types may share one session and task store.
    h = _build([_batch("first answer"), _batch("dispatch answer")], task_type="tenant-a.dispatch")
    session_id = "sess_shared_store_receipt"
    _create_resumable_session(h.app, session_id)
    submitted = asyncio.run(h.app.dispatch(_dispatch_request(session_id, "d_shared_store_receipt")))

    async def scenario() -> None:
        original_acknowledge = h.app._acknowledge_queued_dispatch

        async def lose_acknowledgement(
            envelope: _QueuedDispatchEnvelope,
            *,
            dispatch_status: DispatchStatus,
            receipt: QueuedDispatchTerminalReceipt | None = None,
        ) -> None:
            del envelope, dispatch_status, receipt
            raise ConnectionError("terminal acknowledgement lost")

        monkeypatch.setattr(h.app, "_acknowledge_queued_dispatch", lose_acknowledgement)
        with pytest.raises(ConnectionError, match="terminal acknowledgement lost"):
            await h.dispatcher.process_next(h.app, worker_id="worker_tenant_a")
        monkeypatch.setattr(h.app, "_acknowledge_queued_dispatch", original_acknowledge)
        task = await h.tasks.load_task(submitted.metadata["queue_task_id"])
        assert task is not None
        assert task.status is TaskStatus.COMPLETED

        other = TaskStoreDispatcher(h.tasks, task_type="tenant-b.dispatch")
        with caplog.at_level("WARNING", logger="cayu.tasks.dispatch"):
            for attempt in range(3):
                assert await other.process_next(h.app, worker_id=f"worker_b_{attempt}") is None
        assert [record.getMessage() for record in caplog.records] == []
        retained = await h.store.load_checkpoint(session_id)
        assert retained is not None
        assert "queued_dispatch_terminal_receipts" in retained

        owner = TaskStoreDispatcher(h.tasks, task_type="tenant-a.dispatch")
        assert await owner.process_next(h.app, worker_id="worker_tenant_a_restarted") is None
        settled = await h.store.load_checkpoint(session_id)
        assert settled is None or "queued_dispatch_terminal_receipts" not in settled

    asyncio.run(scenario())


def test_receipt_reconciliation_reports_an_unsettleable_receipt_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tasks = InMemoryTaskStore()
    dispatcher = TaskStoreDispatcher(tasks, task_type=_DISPATCH_TASK_TYPE)

    class UnsettleableReceiptRuntime(_SecretFreeDispatchRuntime):
        def __init__(self) -> None:
            self.receipts: list[QueuedDispatchTerminalReceipt] = []
            self.listed = 0

        async def _list_queued_dispatch_terminal_receipts(self, query):
            del query
            self.listed += 1
            return list(self.receipts)

    runtime = UnsettleableReceiptRuntime()
    request = _dispatch_request("sess_unsettleable_receipt", "d_unsettleable_receipt")

    async def scenario() -> list[bool]:
        submitted = await dispatcher.submit(runtime, request)
        task_id = submitted.metadata["queue_task_id"]
        claimed = await tasks.claim_task(
            "worker_unsettleable_receipt",
            TaskQuery(type=_DISPATCH_TASK_TYPE),
            lease_seconds=300,
        )
        assert claimed is not None
        await tasks.fail_task(
            task_id,
            {"error": "dispatch failed"},
            worker_id=claimed.worker_id,
            lease_expires_at=claimed.lease_expires_at,
        )
        runtime.receipts = [
            # The task under this id carries another operation.
            QueuedDispatchTerminalReceipt(
                session_id=request.session_id,
                queue_task_id=task_id,
                operation_id="a" * 64,
                terminal_event_id="terminal_conflicting_receipt",
            ),
            QueuedDispatchTerminalReceipt(
                session_id=request.session_id,
                queue_task_id="cayu-dispatch-missing",
                operation_id="b" * 64,
                terminal_event_id="terminal_missing_task",
            ),
        ]
        return [await dispatcher._reconcile_terminal_acknowledgements(runtime) for _ in range(3)]

    with caplog.at_level("WARNING", logger="cayu.tasks.dispatch"):
        settled = asyncio.run(scenario())

    assert settled == [True, True, True]
    assert runtime.listed == 3
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 2
    assert sum("conflicts with its session receipt" in message for message in messages) == 1
    assert (
        sum("disappeared before terminal acknowledgement" in message for message in messages) == 1
    )


def test_paginated_reconciliation_remembers_unresolved_earlier_page() -> None:
    tasks = InMemoryTaskStore()
    dispatcher = TaskStoreDispatcher(tasks)

    class PaginatedReceiptRuntime(_SecretFreeDispatchRuntime):
        def __init__(self) -> None:
            self.receipts: list[QueuedDispatchTerminalReceipt] = []
            self.fail_operation_id: str | None = None
            self.failed_once = False

        async def _list_queued_dispatch_terminal_receipts(
            self,
            query,
        ) -> list[QueuedDispatchTerminalReceipt]:
            cursor = (
                None
                if query.after_session_id is None
                else (query.after_session_id, query.after_operation_id)
            )
            return [
                receipt
                for receipt in self.receipts
                if cursor is None or (receipt.session_id, receipt.operation_id) > cursor
            ][: query.limit]

        async def _acknowledge_queued_dispatch(
            self,
            envelope: _QueuedDispatchEnvelope,
            *,
            dispatch_status: DispatchStatus,
            receipt: QueuedDispatchTerminalReceipt | None = None,
        ) -> None:
            del envelope, dispatch_status
            assert receipt is not None
            if receipt.operation_id == self.fail_operation_id and not self.failed_once:
                self.failed_once = True
                raise ConnectionError("early-page acknowledgement unavailable")
            self.receipts = [
                candidate
                for candidate in self.receipts
                if (candidate.session_id, candidate.operation_id)
                != (receipt.session_id, receipt.operation_id)
            ]

    async def scenario() -> tuple[int, int, int]:
        runtime = PaginatedReceiptRuntime()
        for index in range(1000):
            request = _dispatch_request(
                f"sess_receipt_{index:04d}",
                f"d_receipt_{index:04d}",
            )
            submitted = await dispatcher.submit(runtime, request)
            task_id = submitted.metadata["queue_task_id"]
            claimed = await tasks.claim_task(
                f"worker_receipt_{index:04d}",
                TaskQuery(type=_DISPATCH_TASK_TYPE),
                lease_seconds=300,
            )
            assert claimed is not None
            assert claimed.id == task_id
            envelope = _QueuedDispatchEnvelope.model_validate(claimed.input["dispatch"])
            await tasks.complete_task(
                task_id,
                {
                    "status": DispatchStatus.COMPLETED.value,
                    "dispatch_operation_id": envelope.dispatch_operation_id,
                    "session_instance_fingerprint": (envelope.session_instance_fingerprint),
                    "source_execution_profile_fingerprint": (envelope.source_profile.fingerprint),
                    "required_execution_profile_fingerprint": (
                        envelope.required_profile.fingerprint
                    ),
                },
                worker_id=claimed.worker_id,
                lease_expires_at=claimed.lease_expires_at,
            )
            runtime.receipts.append(
                QueuedDispatchTerminalReceipt(
                    session_id=request.session_id,
                    queue_task_id=task_id,
                    operation_id=envelope.dispatch_operation_id,
                    terminal_event_id=envelope.terminal_event_id,
                )
            )
        runtime.receipts.sort(key=lambda receipt: (receipt.session_id, receipt.operation_id))
        runtime.fail_operation_id = runtime.receipts[0].operation_id

        assert await dispatcher.process_next(runtime, worker_id="sweep_one") is None
        after_first_sweep = len(runtime.receipts)
        assert await dispatcher.process_next(runtime, worker_id="sweep_two") is None
        after_cycle_end = len(runtime.receipts)
        assert await dispatcher.process_next(runtime, worker_id="sweep_three") is None
        return after_first_sweep, after_cycle_end, len(runtime.receipts)

    after_first_sweep, after_cycle_end, after_retry = asyncio.run(scenario())

    assert after_first_sweep == 1
    assert after_cycle_end == 1
    assert after_retry == 0


def test_receipt_reconciliation_does_not_serialize_mutated_store_record(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    recwarn: pytest.WarningsRecorder,
) -> None:
    canary = "mutated-receipt-diagnostic-canary"

    class Canary:
        def __repr__(self) -> str:
            return canary

        def __str__(self) -> str:
            return canary

    class MutatedReceiptRuntime(_SecretFreeDispatchRuntime):
        async def _list_queued_dispatch_terminal_receipts(self, query):
            del query
            receipt = QueuedDispatchTerminalReceipt(
                session_id="sess_mutated_receipt",
                queue_task_id="queue_mutated_receipt",
                operation_id="operation_mutated_receipt",
                terminal_event_id="terminal_mutated_receipt",
            )
            object.__setattr__(receipt, "queue_task_id", Canary())
            return [receipt]

    dispatcher = TaskStoreDispatcher(InMemoryTaskStore(), task_type=_DISPATCH_TASK_TYPE)
    with caplog.at_level("WARNING"):
        assert (
            asyncio.run(
                dispatcher.process_next(
                    MutatedReceiptRuntime(),
                    worker_id="worker_mutated_receipt",
                )
            )
            is None
        )

    captured = capsys.readouterr()
    assert canary not in caplog.text
    assert canary not in captured.out
    assert canary not in captured.err
    assert all(canary not in str(record.message) for record in recwarn)


def test_queue_terminalization_uses_exact_session_event_status() -> None:
    tasks = InMemoryTaskStore()
    dispatcher = TaskStoreDispatcher(tasks, task_type=_DISPATCH_TASK_TYPE)
    runtime = _SecretFreeDispatchRuntime()
    runtime._test_terminal_status = DispatchStatus.COMPLETED
    request = _dispatch_request("sess_terminal_status", "d_terminal_status")

    async def scenario() -> tuple[DispatchHandle, Task]:
        submitted = await dispatcher.submit(runtime, request)
        task_id = submitted.metadata["queue_task_id"]
        claimed = await tasks.claim_task(
            "worker_terminal_status",
            TaskQuery(type=_DISPATCH_TASK_TYPE),
            lease_seconds=300,
        )
        assert claimed is not None
        assert claimed.lease_expires_at is not None
        envelope = _QueuedDispatchEnvelope.model_validate(claimed.input["dispatch"])
        handle = await dispatcher._terminalize(
            runtime,
            claimed,
            "worker_terminal_status",
            request,
            DispatchStatus.FAILED,
            {
                "status": DispatchStatus.FAILED.value,
                "dispatch_operation_id": envelope.dispatch_operation_id,
                "session_instance_fingerprint": envelope.session_instance_fingerprint,
                "source_execution_profile_fingerprint": (envelope.source_profile.fingerprint),
                "required_execution_profile_fingerprint": (envelope.required_profile.fingerprint),
                "error": "failure after the session terminal event",
            },
            envelope=envelope,
            lease_authority=_DispatchLeaseAuthority(
                claimed.lease_expires_at, claimed.claim_generation
            ),
        )
        terminal_task = await tasks.load_task(task_id)
        assert terminal_task is not None
        return handle, terminal_task

    handle, terminal_task = asyncio.run(scenario())

    assert handle.status is DispatchStatus.COMPLETED
    assert terminal_task.status is TaskStatus.COMPLETED
    assert terminal_task.result is not None
    assert terminal_task.result["status"] == DispatchStatus.COMPLETED.value
    assert terminal_task.result["error"] == "failure after the session terminal event"


def test_queue_acknowledgement_rejects_task_status_conflicting_with_terminal_event() -> None:
    h = _build([_batch("first answer")])
    session_id = "sess_terminal_status_conflict"
    _create_resumable_session(h.app, session_id)
    submitted = asyncio.run(
        h.app.dispatch(_dispatch_request(session_id, "d_terminal_status_conflict"))
    )

    async def scenario() -> None:
        task = await h.tasks.load_task(submitted.metadata["queue_task_id"])
        assert task is not None
        envelope = _QueuedDispatchEnvelope.model_validate(task.input["dispatch"])

        def stage_queued_run(current_session, checkpoint):
            active_profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
            assert active_profile is not None
            updated = _checkpoint_with_session_run_operation(
                checkpoint=checkpoint,
                current_session=current_session,
                operation_id=envelope.dispatch_operation_id,
                terminal_event_id=envelope.terminal_event_id,
                queue_task_id=envelope.queue_task_id,
            )
            return checkpoint_with_active_invocation_execution_profile(
                updated,
                session_id=current_session.id,
                interaction_id="interaction_terminal_status_conflict",
                run_epoch=current_session.run_epoch + 1,
                profile=envelope.required_profile,
                expected=active_profile,
            )

        await admit_test_invocation(
            h.store,
            session_id,
            checkpoint_transform=stage_queued_run,
            interaction_started_event=runtime_interaction_started_event(
                h.app,
                session_id=session_id,
                interaction_id="interaction_terminal_status_conflict",
                agent_name="assistant",
            ),
        )
        await h.store.update_status(session_id, SessionStatus.COMPLETED)
        await h.store.append_event(
            session_id,
            Event(
                id=envelope.terminal_event_id,
                type=EventType.SESSION_COMPLETED,
                session_id=session_id,
                payload={"session_run_operation_id": envelope.dispatch_operation_id},
            ),
        )
        await h.store.release_run_fence(session_id)

        with pytest.raises(
            RuntimeError,
            match="task status conflicts with its exact terminal event",
        ):
            await h.app._acknowledge_queued_dispatch(
                envelope,
                dispatch_status=DispatchStatus.FAILED,
            )
        checkpoint = await h.store.load_checkpoint(session_id)
        assert checkpoint is not None
        assert checkpoint["session_run_operation"]["operation_id"] == (
            envelope.dispatch_operation_id
        )

    asyncio.run(scenario())


def test_provider_pending_status_ack_loss_retains_queued_dispatch_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class LoseInterruptedStatusAcknowledgement(InMemorySessionStore):
        invocation_lifecycle_command_version = 1
        lose_next_interrupted_ack = False

        async def update_status(self, session_id: str, status: SessionStatus):
            updated = await super().update_status(session_id, status)
            if self.lose_next_interrupted_ack and status is SessionStatus.INTERRUPTED:
                self.lose_next_interrupted_ack = False
                raise ConnectionError("interrupted status acknowledgement lost after commit")
            return updated

    store = LoseInterruptedStatusAcknowledgement()
    h = _build(
        [_batch("first answer"), _batch("unused queued answer")],
        session_store=store,
    )
    session_id = "sess_provider_pending_status_ack_loss"
    _create_resumable_session(h.app, session_id)
    submitted = asyncio.run(
        h.app.dispatch(_dispatch_request(session_id, "d_provider_pending_status_ack_loss"))
    )

    async def scenario() -> None:
        task = await h.tasks.load_task(submitted.metadata["queue_task_id"])
        assert task is not None
        envelope = _QueuedDispatchEnvelope.model_validate(task.input["dispatch"])

        async def pending_provider_operation(session, **kwargs):
            del kwargs
            return ModelCompletionBoundaryReconciliation(
                state="provider_operation_pending",
                session=session,
            )

        monkeypatch.setattr(
            h.app._session_engine._model_completion_recovery,
            "reconcile_model_completion_boundary",
            pending_provider_operation,
        )
        store.lose_next_interrupted_ack = True
        handle = await h.dispatcher.process_next(
            h.app,
            worker_id="worker_provider_pending_ack_loss",
        )

        assert handle is not None
        assert handle.status is DispatchStatus.SUBMITTED
        assert handle.metadata["requeued"] is True
        terminal_task = await h.tasks.load_task(envelope.queue_task_id)
        assert terminal_task is not None
        assert terminal_task.status is TaskStatus.PENDING
        checkpoint = await store.load_checkpoint(session_id)
        assert checkpoint is not None
        interrupted = await store.load(session_id)
        assert interrupted is not None
        run_operation = checkpoint["session_run_operation"]
        assert run_operation["version"] == 1
        assert run_operation["operation_id"] == envelope.dispatch_operation_id
        assert run_operation["terminal_event_id"] == envelope.terminal_event_id
        assert run_operation["queue_task_id"] == envelope.queue_task_id
        assert run_operation["run_epoch"] <= interrupted.run_epoch
        assert interrupted.status is SessionStatus.INTERRUPTED

    asyncio.run(scenario())


def test_sqlite_restart_repairs_terminal_task_session_acknowledgement(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        session_path = tmp_path / "dispatch-ack-sessions.sqlite"
        task_path = tmp_path / "dispatch-ack-tasks.sqlite"
        sessions = SQLiteSessionStore(session_path)
        tasks = SQLiteTaskStore(task_path)
        dispatcher = TaskStoreDispatcher(tasks, task_type=_DISPATCH_TASK_TYPE)
        app = _configured_app(
            session_store=sessions,
            task_store=tasks,
            dispatcher=dispatcher,
            provider=FakeProvider([_batch("initial"), _batch("queued")]),
        )
        session_id = "sess_sqlite_cancelled_queue_ack"
        acknowledgement_started = asyncio.Event()
        acknowledgement_release = asyncio.Event()

        async def block_acknowledgement(
            envelope: _QueuedDispatchEnvelope,
            *,
            dispatch_status: DispatchStatus,
        ) -> None:
            del envelope, dispatch_status
            acknowledgement_started.set()
            await acknowledgement_release.wait()

        try:
            async for _ in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "initial")],
                )
            ):
                pass
            submitted = await app.dispatch(
                _dispatch_request(session_id, "d_sqlite_cancelled_queue_ack")
            )
            task_id = submitted.metadata["queue_task_id"]
            monkeypatch.setattr(
                app,
                "_acknowledge_queued_dispatch",
                block_acknowledgement,
            )
            processing = asyncio.create_task(
                dispatcher.process_next(app, worker_id="sqlite_cancelled_ack")
            )
            await acknowledgement_started.wait()
            terminal_task = await tasks.load_task(task_id)
            assert terminal_task is not None
            assert terminal_task.status is TaskStatus.COMPLETED
            processing.cancel()
            await asyncio.sleep(0)
            assert processing.done() is False
            acknowledgement_release.set()
            with pytest.raises(asyncio.CancelledError):
                await processing
            checkpoint = await sessions.load_checkpoint(session_id)
            assert checkpoint is not None
            assert "queued_dispatch_terminal_receipts" in checkpoint
        finally:
            await sessions.close()
            await tasks.close()

        restarted_sessions = SQLiteSessionStore(session_path)
        restarted_tasks = SQLiteTaskStore(task_path)
        restarted_dispatcher = TaskStoreDispatcher(
            restarted_tasks,
            task_type=_DISPATCH_TASK_TYPE,
        )
        restarted_provider = FakeProvider([])
        restarted_app = _configured_app(
            session_store=restarted_sessions,
            task_store=restarted_tasks,
            dispatcher=restarted_dispatcher,
            provider=restarted_provider,
        )
        try:
            restarted_result = await restarted_dispatcher.process_next(
                restarted_app,
                worker_id="sqlite_restarted_ack",
            )
            assert restarted_result is None
            checkpoint = await restarted_sessions.load_checkpoint(session_id)
            assert checkpoint is None or "queued_dispatch_terminal_receipts" not in checkpoint
            assert restarted_provider.requests == []
        finally:
            await restarted_sessions.close()
            await restarted_tasks.close()

    asyncio.run(scenario())


def test_process_next_returns_none_when_queue_empty() -> None:
    h = _build([_batch("first answer")])
    _create_resumable_session(h.app, "sess_empty")
    assert asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_a")) is None


def test_busy_session_requeues_dispatch_task() -> None:
    # A second dispatch for a session another worker is already running must be requeued,
    # not failed — the per-session serialization is preserved without losing the work.
    h = _build([_batch("first answer")])
    _create_resumable_session(h.app, "sess_busy")
    handle = asyncio.run(h.app.dispatch(_dispatch_request("sess_busy", "d_busy")))
    # Simulate another worker already running the session.
    asyncio.run(
        h.store.transition_status(
            "sess_busy",
            from_statuses={SessionStatus.COMPLETED},
            to_status=SessionStatus.RUNNING,
        )
    )

    result = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_a"))

    assert result is not None
    assert result.status == DispatchStatus.SUBMITTED
    assert result.metadata.get("requeued") is True
    # The dispatched run never started, and the task is back to PENDING for a later retry.
    assert len(h.provider.requests) == 1
    task = asyncio.run(h.tasks.load_task(handle.metadata["queue_task_id"]))
    assert task is not None
    assert task.status == TaskStatus.PENDING


def test_busy_session_conflict_leaves_fresh_session_alone() -> None:
    # A conflicting session with recent store activity looks live (another worker is
    # really running it), so the dispatcher must requeue without recovering it.
    h = _build([_batch("first answer")])
    _create_resumable_session(h.app, "sess_fresh_conflict")
    asyncio.run(h.app.dispatch(_dispatch_request("sess_fresh_conflict", "d_fresh")))
    asyncio.run(
        h.store.transition_status(
            "sess_fresh_conflict",
            from_statuses={SessionStatus.COMPLETED},
            to_status=SessionStatus.RUNNING,
        )
    )

    result = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_a"))

    assert result is not None
    assert result.metadata.get("requeued") is True
    assert "recovered_session" not in result.metadata
    session = asyncio.run(h.store.load("sess_fresh_conflict"))
    assert session is not None
    assert session.status == SessionStatus.RUNNING  # untouched


def test_busy_session_with_old_status_timestamp_but_recent_progress_is_not_recovered() -> None:
    h = _build(
        [_batch("first answer")],
        recover_stalled_sessions_after_seconds=60,
    )
    _create_resumable_session(h.app, "sess_recent_progress")
    asyncio.run(h.app.dispatch(_dispatch_request("sess_recent_progress", "d_recent_progress")))
    asyncio.run(
        h.store.transition_status(
            "sess_recent_progress",
            from_statuses={SessionStatus.COMPLETED},
            to_status=SessionStatus.RUNNING,
        )
    )

    async def age_status_then_record_progress() -> None:
        old = datetime.now(UTC) - timedelta(hours=1)
        async with h.store._lock:
            session = h.store._sessions["sess_recent_progress"]
            h.store._sessions[session.id] = session.model_copy(
                update={"updated_at": old, "last_activity_at": old}
            )
        await h.store.checkpoint("sess_recent_progress", {"step": 2})

    asyncio.run(age_status_then_record_progress())
    before = asyncio.run(h.store.load("sess_recent_progress"))
    assert before is not None
    assert before.updated_at < datetime.now(UTC) - timedelta(minutes=30)
    assert before.last_activity_at > datetime.now(UTC) - timedelta(seconds=5)

    result = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_a"))

    assert result is not None
    assert result.metadata.get("requeued") is True
    assert "recovered_session" not in result.metadata
    after = asyncio.run(h.store.load("sess_recent_progress"))
    assert after is not None
    assert after.status == SessionStatus.RUNNING


def test_conflict_after_worker_crash_recovers_stalled_session_and_reruns() -> None:
    # A worker crashed mid-run: its queue task was reclaimed, but the session row is
    # stranded RUNNING, so every re-claim conflicts. With the recovery horizon elapsed
    # (0 here), the dispatcher must recover the session and requeue, and the next
    # claim must run the dispatch to completion instead of conflict-spinning forever.
    h = _build(
        [_batch("first answer"), _batch("dispatch answer")],
        recover_stalled_sessions_after_seconds=0,
    )
    _create_resumable_session(h.app, "sess_crash")
    handle = asyncio.run(h.app.dispatch(_dispatch_request("sess_crash", "d_crash")))
    # Simulate the crash: the session is stuck RUNNING with no live run anywhere.
    interaction_id = "interaction_dispatch_worker_crash"
    asyncio.run(
        admit_test_invocation(
            h.store,
            "sess_crash",
            interaction_started_event=runtime_interaction_started_event(
                h.app,
                session_id="sess_crash",
                interaction_id=interaction_id,
                agent_name="assistant",
            ),
            interaction_source_messages=[],
        )
    )

    first = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_b"))

    assert first is not None
    assert first.status == DispatchStatus.SUBMITTED
    assert first.metadata.get("requeued") is True
    assert first.metadata.get("recovered_session") is True
    # The stranded session was finalized to a resumable status, not left RUNNING.
    session = asyncio.run(h.store.load("sess_crash"))
    assert session is not None
    assert session.status == SessionStatus.INTERRUPTED
    recovery_events = asyncio.run(h.store.load_events("sess_crash"))
    fenced = next(event for event in recovery_events if event.type == EventType.SESSION_RUN_FENCED)
    assert fenced.payload["previous_run_epoch"] == 3
    assert fenced.payload["run_epoch"] == 4

    second = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_b"))

    assert second is not None
    assert second.status == DispatchStatus.COMPLETED
    assert len(h.provider.requests) == 2
    task = asyncio.run(h.tasks.load_task(handle.metadata["queue_task_id"]))
    assert task is not None
    assert task.status == TaskStatus.COMPLETED
    session = asyncio.run(h.store.load("sess_crash"))
    assert session is not None
    assert session.status == SessionStatus.COMPLETED


def test_crashed_queued_run_recovery_preserves_terminal_identity_and_does_not_redispatch() -> None:
    h = _build(
        [_batch("initial")],
        recover_stalled_sessions_after_seconds=0,
    )
    _create_resumable_session(h.app, "sess_queued_crash")
    submitted = asyncio.run(
        h.app.dispatch(_dispatch_request("sess_queued_crash", "d_queued_crash"))
    )
    task = asyncio.run(h.tasks.load_task(submitted.metadata["queue_task_id"]))
    assert task is not None
    envelope = _QueuedDispatchEnvelope.model_validate(task.input["dispatch"])
    interaction_id = "interaction_queued_dispatch_crash"

    def claim_crashed_queued_run(session, checkpoint):
        profiled = checkpoint_with_rebound_test_invocation_profile(
            session,
            checkpoint,
            interaction_id=interaction_id,
        )
        return _checkpoint_with_session_run_operation(
            checkpoint=profiled,
            current_session=session,
            operation_id=envelope.dispatch_operation_id,
            terminal_event_id=envelope.terminal_event_id,
            queue_task_id=envelope.queue_task_id,
        )

    asyncio.run(
        admit_test_invocation(
            h.store,
            "sess_queued_crash",
            checkpoint_transform=claim_crashed_queued_run,
            interaction_started_event=runtime_interaction_started_event(
                h.app,
                session_id="sess_queued_crash",
                interaction_id=interaction_id,
                agent_name="assistant",
            ),
            interaction_source_messages=[],
        )
    )

    recovered = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_recovery"))
    replayed = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_replay"))

    assert recovered is not None
    assert recovered.status is DispatchStatus.SUBMITTED
    assert recovered.metadata["requeued"] is True
    assert recovered.metadata["recovered_session"] is True
    assert replayed is not None
    assert replayed.status is DispatchStatus.INTERRUPTED
    assert len(h.provider.requests) == 1
    events = asyncio.run(h.store.load_events("sess_queued_crash"))
    recovered_terminal = next(event for event in events if event.id == envelope.terminal_event_id)
    assert recovered_terminal.payload["session_run_operation_id"] == envelope.dispatch_operation_id
    completed_task = asyncio.run(h.tasks.load_task(submitted.metadata["queue_task_id"]))
    assert completed_task is not None
    assert completed_task.status is TaskStatus.COMPLETED


@pytest.mark.parametrize(
    "action",
    [
        IncompleteSessionRecoveryAction.REPAIRED_PROVIDER_OPERATION_RESOLUTION,
        IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT,
        IncompleteSessionRecoveryAction.PENDING_SUBAGENT,
    ],
)
def test_stalled_dispatch_recovery_recognizes_retained_recovery_actions(action) -> None:
    assert action in _STALLED_RECOVERED_ACTIONS


def test_recover_stalled_sessions_after_seconds_must_be_non_negative() -> None:
    with pytest.raises(ValueError, match="recover_stalled_sessions_after_seconds"):
        TaskStoreDispatcher(InMemoryTaskStore(), recover_stalled_sessions_after_seconds=-1)


@pytest.mark.parametrize(
    "task_type",
    [
        "acme.dispatch.prepared-subagent.v1",
        "acme.dispatch.prepared-subagent.v2",
        "acme.dispatch.invocation-controls.v3",
        "acme.dispatch.exact-fork.v4",
    ],
)
def test_dispatch_protocol_task_type_suffixes_are_reserved(task_type: str) -> None:
    with pytest.raises(ValueError, match="reserved dispatch protocol suffix"):
        TaskStoreDispatcher(
            InMemoryTaskStore(),
            task_type=task_type,
        )


def test_missing_session_is_rejected_before_queue_publication() -> None:
    h = _build([_batch("first answer")])
    with pytest.raises(KeyError, match="Session not found"):
        asyncio.run(h.app.dispatch(_dispatch_request("sess_missing", "d_missing")))

    assert asyncio.run(h.tasks.list_tasks(TaskQuery(type=_DISPATCH_TASK_TYPE))) == []


def test_unprofiled_session_is_rejected_before_queue_publication() -> None:
    h = _build([])

    async def scenario() -> None:
        await h.store.create(
            RunRequest(
                agent_name="assistant",
                session_id="sess_unprofiled_dispatch",
                messages=[],
            ),
            identity=SessionIdentity(
                provider_name="fake",
                model="fake-model",
                runtime_name="cayu",
            ),
        )
        with pytest.raises(ValueError, match="no durable execution-profile"):
            await h.app.dispatch(
                _dispatch_request("sess_unprofiled_dispatch", "d_unprofiled_dispatch")
            )

    asyncio.run(scenario())
    assert asyncio.run(h.tasks.list_tasks(TaskQuery(type=_DISPATCH_TASK_TYPE))) == []


def test_worker_rejects_mutated_queued_request_before_dispatch() -> None:
    h = _build([_batch("initial")])
    _create_resumable_session(h.app, "sess_mutated_envelope")

    async def scenario():
        queue_task_id = "mutated-envelope-task"
        envelope = await h.app._prepare_queued_dispatch(
            _dispatch_request("sess_mutated_envelope", "d_mutated_envelope"),
            queue_task_id=queue_task_id,
        )
        payload = envelope.model_dump(mode="json")
        payload["request"]["max_steps"] = 17
        await h.tasks.create_task(
            TaskCreate(
                task_id=queue_task_id,
                type=_DISPATCH_TASK_TYPE,
                input={"dispatch": payload},
            )
        )
        result = await h.dispatcher.process_next(h.app, worker_id="worker_mutated")
        return result, await h.tasks.load_task(queue_task_id)

    result, task = asyncio.run(scenario())

    assert result is None
    assert task is not None
    assert task.status is TaskStatus.FAILED
    assert len(h.provider.requests) == 1


@pytest.mark.parametrize(
    ("field_name", "field_value"),
    (
        ("session_id", "unexpected-task-session"),
        ("parent_task_id", "unexpected-parent-task"),
    ),
)
def test_worker_rejects_claimed_task_row_that_conflicts_with_envelope(
    field_name: str,
    field_value: str,
) -> None:
    class ConflictingClaimTaskStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        async def claim_task(self, *args, **kwargs):
            task = await super().claim_task(*args, **kwargs)
            if task is None:
                return None
            return task.model_copy(update={field_name: field_value}, deep=True)

    tasks = ConflictingClaimTaskStore()
    h = _build([_batch("initial")], task_store=tasks)
    _create_resumable_session(h.app, "sess_claimed_row_conflict")
    submitted = asyncio.run(
        h.app.dispatch(
            _dispatch_request(
                "sess_claimed_row_conflict",
                f"d_claimed_row_conflict_{field_name}",
            )
        )
    )

    result = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_row_conflict"))

    assert result is None
    task = asyncio.run(tasks.load_task(submitted.metadata["queue_task_id"]))
    assert task is not None
    assert task.status is TaskStatus.FAILED
    assert len(h.provider.requests) == 1


def test_in_band_run_failure_marks_dispatch_task_failed() -> None:
    # The session exists, but the dispatched run fails mid-stream (the provider has no batch
    # for it, so the run emits a SESSION_FAILED event rather than raising). The queue task
    # must be recorded FAILED — not COMPLETED — so failure queries and retries can see it.
    h = _build([_batch("first answer")])  # no batch for the dispatched run
    _create_resumable_session(h.app, "sess_inband")
    handle = asyncio.run(h.app.dispatch(_dispatch_request("sess_inband", "d_inband")))

    result = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_a"))

    assert result is not None
    assert result.status == DispatchStatus.FAILED
    task = asyncio.run(h.tasks.load_task(handle.metadata["queue_task_id"]))
    assert task is not None
    assert task.status == TaskStatus.FAILED


def test_invalid_request_payload_fails_task_terminally() -> None:
    # A claimed task whose request payload no longer validates (e.g. an older serialization
    # after a schema change) must be failed terminally, not left to be reclaimed forever.
    h = _build([_batch("first answer")])
    task = asyncio.run(
        h.tasks.create_task(
            TaskCreate(type=_DISPATCH_TASK_TYPE, input={"dispatch": {"bad": "data"}})
        )
    )

    result = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_a"))

    assert result is None
    failed = asyncio.run(h.tasks.load_task(task.id))
    assert failed is not None
    assert failed.status == TaskStatus.FAILED


def test_process_next_rejects_a_non_dispatch_task_with_a_valid_payload() -> None:
    h = _build([_batch("first answer"), _batch("must not execute")])
    _create_resumable_session(h.app, "sess_wrong_source")
    request = _dispatch_request("sess_wrong_source", "d_wrong_source")
    task = asyncio.run(
        h.tasks.create_task(
            TaskCreate(
                type=_DISPATCH_TASK_TYPE,
                input={"request": request.model_dump(mode="json")},
            )
        )
    )

    result = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_a"))

    assert result is None
    failed = asyncio.run(h.tasks.load_task(task.id))
    assert failed is not None
    assert failed.status is TaskStatus.FAILED
    assert len(h.provider.requests) == 1


def test_process_next_rejects_authenticated_dispatch_provenance_with_profile_evidence() -> None:
    h = _build(
        [
            _batch("first answer"),
            _batch("second answer"),
            _batch("must not execute"),
        ]
    )
    _create_resumable_session(h.app, "sess_dispatch_source")
    _create_resumable_session(h.app, "sess_dispatch_target")
    source_binding = asyncio.run(h.app.session_invocation_for_dispatch("sess_dispatch_source"))
    request = _dispatch_request("sess_dispatch_target", "d_wrong_tree")
    queue_task_id = _queued_dispatch_task_id(request, task_type=_DISPATCH_TASK_TYPE)
    envelope = asyncio.run(h.app._prepare_queued_dispatch(request, queue_task_id=queue_task_id))
    task = asyncio.run(
        h.tasks.create_task(
            task_create_with_runtime_invocation(
                TaskCreate(
                    task_id=queue_task_id,
                    type=_DISPATCH_TASK_TYPE,
                    input={"dispatch": envelope.model_dump(mode="json")},
                ),
                source=TaskExecutionSource.TASK_DISPATCH,
                session_invocation=source_binding,
            )
        )
    )

    result = asyncio.run(h.dispatcher.process_next(h.app, worker_id="worker_a"))

    assert result is not None
    assert result.status is DispatchStatus.FAILED
    assert result.metadata["dispatch_operation_id"] == envelope.dispatch_operation_id
    assert result.metadata["session_instance_fingerprint"] == (
        envelope.session_instance_fingerprint
    )
    assert result.metadata["source_execution_profile_fingerprint"] == (
        envelope.source_profile.fingerprint
    )
    assert result.metadata["required_execution_profile_fingerprint"] == (
        envelope.required_profile.fingerprint
    )
    failed = asyncio.run(h.tasks.load_task(task.id))
    assert failed is not None
    assert failed.status is TaskStatus.FAILED
    assert failed.error is not None
    assert failed.error["dispatch_operation_id"] == envelope.dispatch_operation_id
    assert failed.error["session_instance_fingerprint"] == (envelope.session_instance_fingerprint)
    assert failed.error["source_execution_profile_fingerprint"] == (
        envelope.source_profile.fingerprint
    )
    assert failed.error["required_execution_profile_fingerprint"] == (
        envelope.required_profile.fingerprint
    )
    assert len(h.provider.requests) == 2


def test_submit_rejects_loop_policies() -> None:
    # loop_policies are process-local callables that cannot survive serialization; queuing a
    # dispatch that carries them must fail loudly rather than silently drop them.
    from cayu.runtime.loop_policies import LoopPolicy

    class _NoopPolicy(LoopPolicy):
        pass

    h = _build([_batch("first answer")])
    _create_resumable_session(h.app, "sess_lp")
    request = DispatchRequest(
        session_id="sess_lp",
        dispatch_id="d_lp",
        messages=[Message.text("user", "queued work")],
        loop_policies=(_NoopPolicy(),),
    )
    with pytest.raises(ValueError, match="loop_policies"):
        asyncio.run(h.app.dispatch(request))


def test_durable_request_redaction_rejects_loop_policies_for_custom_dispatchers() -> None:
    from cayu.runtime.loop_policies import LoopPolicy

    class _NoopPolicy(LoopPolicy):
        pass

    h = _build([_batch("first answer")])
    request = DispatchRequest(
        session_id="sess_custom_dispatch_policy",
        dispatch_id="d_custom_policy",
        messages=[Message.text("user", "queued work")],
        loop_policies=(_NoopPolicy(),),
    )

    with pytest.raises(ValueError, match="loop_policies"):
        h.app.redact_dispatch_request(request)


def test_reclaimed_dispatch_is_reprocessable() -> None:
    h = _build([_batch("first answer"), _batch("dispatch answer")])
    _create_resumable_session(h.app, "sess_reclaim")

    async def scenario() -> None:
        handle = await h.app.dispatch(_dispatch_request("sess_reclaim", "d_reclaim"))
        queue_task_id = handle.metadata["queue_task_id"]
        # A worker claims it with a short lease, then "dies" without completing.
        await h.tasks.claim_task(
            "dead_worker", TaskQuery(type=_DISPATCH_TASK_TYPE), lease_seconds=1
        )
        assert await h.dispatcher.process_next(h.app, worker_id="live_worker") is None

        await asyncio.sleep(1.05)
        reclaimed = await h.tasks.reclaim_expired(query=TaskQuery(type=_DISPATCH_TASK_TYPE))
        assert [task.id for task in reclaimed] == [queue_task_id]

        result = await h.dispatcher.process_next(h.app, worker_id="live_worker")
        assert result is not None
        assert result.status == DispatchStatus.COMPLETED

    asyncio.run(scenario())


def test_run_worker_drains_queue_until_stopped() -> None:
    h = _build([_batch("a0"), _batch("b0"), _batch("a1"), _batch("b1")])
    _create_resumable_session(h.app, "sess_w_a")
    _create_resumable_session(h.app, "sess_w_b")

    async def scenario() -> None:
        h_a = await h.app.dispatch(_dispatch_request("sess_w_a", "d_w_a"))
        h_b = await h.app.dispatch(_dispatch_request("sess_w_b", "d_w_b"))
        stop = asyncio.Event()
        worker = asyncio.create_task(
            h.dispatcher.run_worker(h.app, worker_id="worker_a", stop=stop, poll_interval_s=0.01)
        )
        try:
            async with asyncio.timeout(30):
                while True:
                    t_a = await h.tasks.load_task(h_a.metadata["queue_task_id"])
                    t_b = await h.tasks.load_task(h_b.metadata["queue_task_id"])
                    if (
                        t_a is not None
                        and t_b is not None
                        and t_a.status == TaskStatus.COMPLETED
                        and t_b.status == TaskStatus.COMPLETED
                    ):
                        break
                    await asyncio.sleep(0.01)
        finally:
            stop.set()
            await worker

    asyncio.run(scenario())


def test_run_worker_wakes_for_matching_submission_before_long_poll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("first answer"), _batch("dispatch answer")])
    _create_resumable_session(h.app, "sess_wake")
    original_process_next = h.dispatcher.process_next

    async def scenario() -> None:
        idle = asyncio.Event()
        processed = asyncio.Event()

        async def observe_process_next(runtime, *, worker_id):
            handle = await original_process_next(runtime, worker_id=worker_id)
            if handle is None:
                idle.set()
            else:
                processed.set()
            return handle

        monkeypatch.setattr(h.dispatcher, "process_next", observe_process_next)
        stop = asyncio.Event()
        worker = asyncio.create_task(
            h.dispatcher.run_worker(
                h.app,
                worker_id="wake-worker",
                stop=stop,
                poll_interval_s=10.0,
                reconcile_terminal_receipts=False,
                reclaim_expired_leases=False,
            )
        )
        try:
            await asyncio.wait_for(idle.wait(), timeout=1)
            assert h.tasks._task_admission_wakeup_broker.subscriber_count == 1
            started_at = asyncio.get_running_loop().time()
            handle = await h.app.dispatch(_dispatch_request("sess_wake", "d_wake"))
            async with asyncio.timeout(0.5):
                while True:
                    task = await h.tasks.load_task(handle.metadata["queue_task_id"])
                    if task is not None and task.status is not TaskStatus.PENDING:
                        break
                    await asyncio.sleep(0)
            assert asyncio.get_running_loop().time() - started_at < 0.5
            await asyncio.wait_for(processed.wait(), timeout=5)
            task = await h.tasks.load_task(handle.metadata["queue_task_id"])
            assert task is not None and task.status is TaskStatus.COMPLETED
        finally:
            stop.set()
            await asyncio.wait_for(worker, timeout=1)

    asyncio.run(scenario())


def test_run_worker_hint_audits_full_dispatch_namespace_union(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("first answer"), _batch("dispatch answer")])
    _create_resumable_session(h.app, "metrics-hint-union")
    stop = asyncio.Event()
    first_empty_claim = asyncio.Event()
    metrics = DurableWorkerMetrics()
    claim_types: list[str | None] = []
    original_claim = h.tasks.claim_task

    async def observe_claim(worker_id, query=None, *, lease_seconds=300):
        claimed = await original_claim(
            worker_id,
            query,
            lease_seconds=lease_seconds,
        )
        claim_types.append(None if query is None else query.type)
        if claimed is None:
            first_empty_claim.set()
        else:
            stop.set()
        return claimed

    monkeypatch.setattr(h.tasks, "claim_task", observe_claim)

    async def scenario() -> None:
        worker = asyncio.create_task(
            h.dispatcher.run_worker(
                h.app,
                worker_id="metrics-hint-union-worker",
                stop=stop,
                poll_interval_s=10.0,
                minimum_idle_delay_s=1.0,
                maximum_idle_delay_s=1.0,
                metrics=metrics,
                reconcile_terminal_receipts=False,
                reclaim_expired_leases=False,
            )
        )
        await asyncio.wait_for(first_empty_claim.wait(), timeout=10)
        handle = await h.app.dispatch(
            _dispatch_request("metrics-hint-union", "metrics-hint-union-dispatch")
        )
        await asyncio.wait_for(worker, timeout=15)
        task = await h.tasks.load_task(handle.metadata["queue_task_id"])
        assert task is not None and task.status is TaskStatus.COMPLETED

    asyncio.run(scenario())
    assert claim_types == list(h.dispatcher._claim_task_types())
    snapshot = metrics.snapshot()
    assert snapshot.claim_attempts == len(claim_types)
    assert snapshot.empty_claims == len(claim_types) - 1
    assert snapshot.successful_claims == 1
    assert snapshot.wake_hints_received == 1
    assert snapshot.wake_hints_accepted == 1
    assert snapshot.wake_hints_ignored == 0
    assert snapshot.wake_hints_followed_by_successful_claims == 1


def test_run_worker_samples_event_loop_lag_into_its_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    import cayu.runtime._durable_worker_loop as worker_loop_module
    from cayu.observability.event_loop_lag import EventLoopLagMonitor

    monitors: list[EventLoopLagMonitor] = []

    def fast_monitor(**options: object) -> EventLoopLagMonitor:
        monitor = EventLoopLagMonitor(interval_s=0.01, warning_threshold_s=None, **options)
        monitors.append(monitor)
        return monitor

    monkeypatch.setattr(worker_loop_module, "EventLoopLagMonitor", fast_monitor)
    h = _build([_batch("unused")])
    stop = asyncio.Event()
    metrics = DurableWorkerMetrics()

    async def scenario() -> None:
        worker = asyncio.create_task(
            h.dispatcher.run_worker(
                h.app,
                worker_id="lag-dispatch-worker",
                stop=stop,
                metrics=metrics,
                reconcile_terminal_receipts=False,
                reclaim_expired_leases=False,
            )
        )
        await asyncio.sleep(0.03)
        time.sleep(0.1)
        await asyncio.sleep(0.03)
        stop.set()
        await asyncio.wait_for(worker, timeout=5)

    asyncio.run(scenario())
    assert len(monitors) == 1
    assert not monitors[0].running
    # It warns only while the worker runs dispatched sessions.
    assert monitors[0]._active_sessions == metrics.active_handler_count
    snapshot = metrics.snapshot()
    assert snapshot.event_loop_lag_samples >= 2
    assert snapshot.event_loop_lag_max_s >= 0.05


def test_run_worker_keeps_polling_after_a_metrics_mismatch() -> None:
    h = _build([])
    metrics = DurableWorkerMetrics()
    stop = asyncio.Event()

    async def run(worker_id: str, metrics: DurableWorkerMetrics) -> None:
        await h.dispatcher.run_worker(
            h.app, worker_id=worker_id, stop=stop, metrics=metrics, poll_interval_s=0.02
        )

    async def scenario() -> None:
        worker = asyncio.create_task(run("live", metrics))
        try:
            async with asyncio.timeout(5):
                while not metrics.snapshot().empty_claims:
                    await asyncio.sleep(0.01)
                with pytest.raises(ValueError, match="share one metrics instance"):
                    await run("rejected", DurableWorkerMetrics())
                # The next empty poll hands off the turn. It must come back to the live worker.
                before = metrics.snapshot().empty_claims
                while metrics.snapshot().empty_claims < before + 2:
                    await asyncio.sleep(0.01)
        finally:
            stop.set()
            await worker
            await h.app.aclose()
        assert h.tasks._durable_worker_poller_groups == {}

    asyncio.run(scenario())


def test_hundred_idle_dispatch_workers_meet_claim_operation_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("unused")])
    empty_claim = asyncio.Event()
    claim_calls = 0
    metrics = DurableWorkerMetrics(configured_handler_capacity=100)
    original_claim = h.tasks.claim_task
    schedule_reads = 0
    group_scans = 0
    original_group_scan = h.tasks.list_task_group_reconciliation_candidates

    async def observe_group_scan(**kwargs):
        nonlocal group_scans
        assert metrics.snapshot().active_pollers == 1
        group_scans += 1
        # A real persistent-store await allows the other workers to enter.
        await asyncio.sleep(0)
        return await original_group_scan(**kwargs)

    monkeypatch.setattr(h.tasks, "list_task_group_reconciliation_candidates", observe_group_scan)
    original_schedule_wakeup = h.tasks.next_task_schedule_wakeup

    async def observe_schedule(query=None):
        nonlocal schedule_reads
        schedule_reads += 1
        return await original_schedule_wakeup(query)

    monkeypatch.setattr(h.tasks, "next_task_schedule_wakeup", observe_schedule)

    async def count_claims(worker_id, query=None, *, lease_seconds=300):
        nonlocal claim_calls
        claim_calls += 1
        claimed = await original_claim(
            worker_id,
            query,
            lease_seconds=lease_seconds,
        )
        if claimed is None:
            empty_claim.set()
        return claimed

    monkeypatch.setattr(h.tasks, "claim_task", count_claims)

    async def scenario() -> None:
        stop = asyncio.Event()
        workers = [
            asyncio.create_task(
                h.dispatcher.run_worker(
                    h.app,
                    worker_id=f"pooled-dispatch-worker-{index}",
                    stop=stop,
                    poll_interval_s=0.5,
                    minimum_idle_delay_s=0.01,
                    maximum_idle_delay_s=0.05,
                    idle_jitter_ratio=0.0,
                    metrics=metrics,
                    reconcile_terminal_receipts=False,
                    reclaim_expired_leases=False,
                )
            )
            for index in range(100)
        ]
        try:
            async with asyncio.timeout(1):
                while h.tasks._task_admission_wakeup_broker.subscriber_count != 100:
                    await asyncio.sleep(0)
            await asyncio.wait_for(empty_claim.wait(), timeout=1)
            await asyncio.sleep(0.15)
            assert 2 <= claim_calls <= 10
            idle_snapshot = metrics.snapshot()
            assert 0 < group_scans <= idle_snapshot.claim_attempts + idle_snapshot.active_pollers
            assert 0 < schedule_reads <= claim_calls * len(h.dispatcher._claim_task_types())
        finally:
            stop.set()
            await asyncio.gather(*workers)

        assert h.tasks._task_admission_wakeup_broker.subscriber_count == 0
        groups = h.tasks._durable_worker_poller_groups
        assert groups == {}

    asyncio.run(scenario())
    snapshot = metrics.snapshot()
    assert snapshot.configured_handler_capacity == 100
    assert snapshot.maximum_active_pollers == 1
    assert snapshot.claim_attempts == claim_calls
    assert group_scans <= snapshot.claim_attempts
    assert snapshot.empty_claims == claim_calls


def test_dispatcher_instances_share_claim_namespace_rotation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("first answer"), _batch("dispatch answer")])
    session_id = "sess_shared_dispatch_namespace_rotation"
    _create_resumable_session(h.app, session_id)
    submitted = asyncio.run(
        h.app.dispatch(_dispatch_request(session_id, "d_shared_dispatch_namespace_rotation"))
    )
    dispatchers = [TaskStoreDispatcher(h.tasks, task_type=_DISPATCH_TASK_TYPE) for _ in range(4)]
    release_claim = asyncio.Event()
    task_claimed = asyncio.Event()
    stop = asyncio.Event()
    metrics = DurableWorkerMetrics(configured_handler_capacity=len(dispatchers))
    claim_types: list[str | None] = []
    original_claim = h.tasks.claim_task

    async def observe_claim(worker_id, query=None, *, lease_seconds=300):
        await release_claim.wait()
        candidate = await original_claim(
            worker_id,
            query,
            lease_seconds=lease_seconds,
        )
        claim_types.append(None if query is None else query.type)
        if candidate is not None:
            task_claimed.set()
            stop.set()
        return candidate

    monkeypatch.setattr(h.tasks, "claim_task", observe_claim)

    async def scenario() -> None:
        workers = [
            asyncio.create_task(
                dispatcher.run_worker(
                    h.app,
                    worker_id=f"shared-rotation-worker-{index}",
                    stop=stop,
                    poll_interval_s=0.08,
                    minimum_idle_delay_s=0.01,
                    maximum_idle_delay_s=0.02,
                    idle_jitter_ratio=0.0,
                    metrics=metrics,
                    reconcile_terminal_receipts=False,
                    reclaim_expired_leases=False,
                )
            )
            for index, dispatcher in enumerate(dispatchers)
        ]
        try:
            async with asyncio.timeout(1):
                while h.tasks._task_admission_wakeup_broker.subscriber_count != len(dispatchers):
                    await asyncio.sleep(0)
            release_claim.set()
            await asyncio.wait_for(task_claimed.wait(), timeout=10)
        finally:
            stop.set()
            release_claim.set()
            await asyncio.gather(*workers)
        task = await h.tasks.load_task(submitted.metadata["queue_task_id"])
        assert task is not None and task.status is TaskStatus.COMPLETED

    asyncio.run(scenario())
    assert claim_types == list(dispatchers[0]._claim_task_types())
    snapshot = metrics.snapshot()
    assert snapshot.maximum_active_pollers == 1
    assert snapshot.claim_attempts == len(claim_types)
    assert snapshot.empty_claims == len(claim_types) - 1
    assert snapshot.successful_claims == 1


@pytest.mark.parametrize("cancel", [False, True])
def test_run_worker_maintenance_failure_does_not_count_as_claim(
    monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    h = _build([_batch("unused")])
    metrics = DurableWorkerMetrics()
    entered = asyncio.Event()
    release = asyncio.Event()
    stop = asyncio.Event()
    claim_calls = 0
    original_claim = h.tasks.claim_task
    original_scan = h.tasks.list_task_group_reconciliation_candidates

    async def fail_scan(**kwargs):
        entered.set()
        await release.wait()
        stop.set()
        raise RuntimeError("maintenance unavailable")

    async def observe_claim(*args, **kwargs):
        nonlocal claim_calls
        claim_calls += 1
        result = await original_claim(*args, **kwargs)
        stop.set()
        return result

    monkeypatch.setattr(h.tasks, "list_task_group_reconciliation_candidates", fail_scan)
    monkeypatch.setattr(h.tasks, "claim_task", observe_claim)

    async def run_worker():
        return await h.dispatcher.run_worker(
            h.app,
            worker_id="maintenance-metrics",
            stop=stop,
            poll_interval_s=0.01,
            metrics=metrics,
            reclaim_expired_leases=False,
            reconcile_terminal_receipts=False,
        )

    async def scenario() -> None:
        worker = asyncio.create_task(run_worker())
        try:
            await asyncio.wait_for(entered.wait(), 5)
            assert metrics.snapshot().active_pollers == 1
            if cancel:
                worker.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await worker
                assert worker.cancelling() == 1
                assert worker.cancelled()
            else:
                release.set()
                assert await worker is None
            snapshot = metrics.snapshot()
            assert snapshot.active_pollers == 0
            assert snapshot.claim_attempts == claim_calls == 0
            assert snapshot.failed_claims == snapshot.cancelled_claims == 0
            assert snapshot.store_failures == int(not cancel)

            monkeypatch.setattr(h.tasks, "list_task_group_reconciliation_candidates", original_scan)
            stop.clear()
            assert await asyncio.wait_for(run_worker(), 5) is None
            snapshot = metrics.snapshot()
            assert snapshot.claim_attempts == snapshot.empty_claims == claim_calls == 1
        finally:
            stop.set()
            release.set()
            await asyncio.gather(worker, return_exceptions=True)

    asyncio.run(scenario())


def test_run_worker_metrics_count_each_reclaim_store_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("unused")])
    stop = asyncio.Event()
    metrics = DurableWorkerMetrics()
    expected_failures = len(h.dispatcher._claim_task_types())
    reclaim_failures = 0

    async def fail_reclaim(*, query=None, max_reclaims=100):
        del query, max_reclaims
        nonlocal reclaim_failures
        reclaim_failures += 1
        if reclaim_failures == expected_failures:
            stop.set()
        raise RuntimeError("reclaim store unavailable")

    monkeypatch.setattr(h.tasks, "reclaim_expired", fail_reclaim)

    async def scenario() -> None:
        await h.dispatcher.run_worker(
            h.app,
            worker_id="reclaim-failure-metrics-worker",
            stop=stop,
            poll_interval_s=1.0,
            metrics=metrics,
            reconcile_terminal_receipts=False,
            reclaim_expired_leases=True,
        )

    asyncio.run(scenario())
    snapshot = metrics.snapshot()
    assert reclaim_failures == expected_failures
    assert snapshot.store_failures == expected_failures
    assert snapshot.reclaim_operations == 1


def test_run_worker_metrics_count_reconciliation_store_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("first answer"), _batch("dispatch answer")])
    session_id = "sess_reconciliation_failure_metrics"
    _create_resumable_session(h.app, session_id)
    asyncio.run(h.app.dispatch(_dispatch_request(session_id, "d_reconciliation_failure_metrics")))
    stop = asyncio.Event()
    metrics = DurableWorkerMetrics()
    acknowledgement_attempts = 0

    async def fail_acknowledgement(
        envelope: _QueuedDispatchEnvelope,
        *,
        dispatch_status: DispatchStatus,
        receipt: QueuedDispatchTerminalReceipt | None = None,
    ) -> None:
        del envelope, dispatch_status, receipt
        nonlocal acknowledgement_attempts
        acknowledgement_attempts += 1
        if acknowledgement_attempts == 2:
            stop.set()
        raise ConnectionError("terminal acknowledgement unavailable")

    monkeypatch.setattr(h.app, "_acknowledge_queued_dispatch", fail_acknowledgement)

    async def scenario() -> None:
        with pytest.raises(ConnectionError, match="terminal acknowledgement unavailable"):
            await h.dispatcher.process_next(
                h.app,
                worker_id="reconciliation-failure-producer",
            )
        await h.dispatcher.run_worker(
            h.app,
            worker_id="reconciliation-failure-metrics-worker",
            stop=stop,
            poll_interval_s=1.0,
            metrics=metrics,
            reconcile_terminal_receipts=True,
            reclaim_expired_leases=False,
        )

    asyncio.run(scenario())
    snapshot = metrics.snapshot()
    assert acknowledgement_attempts == 2
    assert snapshot.store_failures == 1
    assert snapshot.recovery_operations == 1


def test_run_worker_does_not_count_an_empty_claim_as_an_active_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("unused")])
    claim_started = asyncio.Event()
    release_claim = asyncio.Event()
    metrics = DurableWorkerMetrics()
    original_claim = h.tasks.claim_task

    async def block_empty_claim(worker_id, query=None, *, lease_seconds=300):
        claim_started.set()
        await release_claim.wait()
        return await original_claim(worker_id, query, lease_seconds=lease_seconds)

    monkeypatch.setattr(h.tasks, "claim_task", block_empty_claim)

    async def scenario() -> None:
        stop = asyncio.Event()
        worker = asyncio.create_task(
            h.dispatcher.run_worker(
                h.app,
                worker_id="metrics-worker",
                stop=stop,
                poll_interval_s=1.0,
                metrics=metrics,
                reconcile_terminal_receipts=False,
                reclaim_expired_leases=False,
            )
        )
        await asyncio.wait_for(claim_started.wait(), timeout=10)
        snapshot = metrics.snapshot()
        assert snapshot.active_handlers == 0
        assert snapshot.active_pollers == 1
        release_claim.set()
        stop.set()
        await asyncio.wait_for(worker, timeout=1)

    asyncio.run(scenario())
    assert metrics.snapshot().active_handlers == 0


def test_run_worker_counts_only_claimed_dispatch_execution_as_an_active_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("first answer"), _batch("dispatch answer")])
    _create_resumable_session(h.app, "metrics-active-handler")
    dispatch_started = asyncio.Event()
    release_dispatch = asyncio.Event()
    metrics = DurableWorkerMetrics()
    original_dispatch = h.app._dispatch_queued

    async def block_dispatch(envelope):
        dispatch_started.set()
        await release_dispatch.wait()
        async for event in original_dispatch(envelope):
            yield event

    monkeypatch.setattr(h.app, "_dispatch_queued", block_dispatch)

    async def scenario() -> None:
        await h.app.dispatch(_dispatch_request("metrics-active-handler", "metrics-dispatch"))
        stop = asyncio.Event()
        worker = asyncio.create_task(
            h.dispatcher.run_worker(
                h.app,
                worker_id="metrics-worker",
                stop=stop,
                poll_interval_s=1.0,
                metrics=metrics,
                reconcile_terminal_receipts=False,
                reclaim_expired_leases=False,
            )
        )
        await asyncio.wait_for(dispatch_started.wait(), timeout=10)
        snapshot = metrics.snapshot()
        assert snapshot.active_handlers == 1
        assert snapshot.active_pollers == 0
        assert snapshot.maximum_active_handlers == 1
        assert snapshot.maximum_active_pollers == 1
        assert snapshot.admission_to_claim_latency_samples == 1
        stop.set()
        release_dispatch.set()
        await asyncio.wait_for(worker, timeout=5)

    asyncio.run(scenario())
    assert metrics.snapshot().active_handlers == 0


@pytest.mark.parametrize(
    (
        "reconcile_terminal_receipts",
        "reclaim_expired_leases",
        "expects_reconciliation",
        "expects_reclaim",
    ),
    (
        (False, False, False, False),
        (True, False, True, False),
        (False, True, False, True),
    ),
)
def test_run_worker_elects_reconciliation_and_reclaim_roles_independently(
    monkeypatch: pytest.MonkeyPatch,
    reconcile_terminal_receipts: bool,
    reclaim_expired_leases: bool,
    expects_reconciliation: bool,
    expects_reclaim: bool,
) -> None:
    h = _build([_batch("unused")])
    reclaim_calls = 0
    reconciliation_calls = 0
    original_reclaim = h.tasks.reclaim_expired
    original_reconcile = h.dispatcher._reconcile_terminal_acknowledgements

    async def count_reclaims(*, query=None, max_reclaims=100):
        nonlocal reclaim_calls
        reclaim_calls += 1
        return await original_reclaim(query=query, max_reclaims=max_reclaims)

    monkeypatch.setattr(h.tasks, "reclaim_expired", count_reclaims)

    async def count_reconciliations(runtime):
        nonlocal reconciliation_calls
        reconciliation_calls += 1
        return await original_reconcile(runtime)

    monkeypatch.setattr(
        h.dispatcher,
        "_reconcile_terminal_acknowledgements",
        count_reconciliations,
    )

    async def scenario() -> None:
        stop = asyncio.Event()
        worker = asyncio.create_task(
            h.dispatcher.run_worker(
                h.app,
                worker_id="role-worker",
                stop=stop,
                poll_interval_s=0.01,
                reconcile_terminal_receipts=reconcile_terminal_receipts,
                reconciliation_every_s=0.01,
                reclaim_expired_leases=reclaim_expired_leases,
                reclaim_every_s=0.01,
            )
        )
        await asyncio.sleep(0.05)
        stop.set()
        await worker

    asyncio.run(scenario())
    assert (reconciliation_calls > 0) is expects_reconciliation
    assert (reclaim_calls > 0) is expects_reclaim


def test_run_worker_recovery_cadence_can_wake_before_claim_poll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("unused")])
    two_reconciliations = asyncio.Event()
    reconciliation_calls = 0

    async def count_reconciliations(_runtime) -> bool:
        nonlocal reconciliation_calls
        reconciliation_calls += 1
        if reconciliation_calls == 2:
            two_reconciliations.set()
        return True

    monkeypatch.setattr(
        h.dispatcher,
        "_reconcile_terminal_acknowledgements",
        count_reconciliations,
    )

    async def scenario() -> None:
        stop = asyncio.Event()
        worker = asyncio.create_task(
            h.dispatcher.run_worker(
                h.app,
                worker_id="cadence-worker",
                stop=stop,
                poll_interval_s=10.0,
                reconcile_terminal_receipts=True,
                reconciliation_every_s=0.02,
                reclaim_expired_leases=False,
            )
        )
        await asyncio.wait_for(two_reconciliations.wait(), timeout=0.5)
        stop.set()
        await worker

    asyncio.run(scenario())
    assert reconciliation_calls == 2


def test_run_worker_preserves_process_next_override_signature() -> None:
    h = _build([_batch("unused")])
    stop = asyncio.Event()
    call_times: list[float] = []

    class OverrideDispatcher(TaskStoreDispatcher):
        calls = 0

        async def process_next(self, runtime, *, worker_id):
            del runtime, worker_id
            self.calls += 1
            call_times.append(asyncio.get_running_loop().time())
            if self.calls == 2:
                stop.set()
            return None

    dispatcher = OverrideDispatcher(h.tasks)

    async def scenario() -> None:
        await dispatcher.run_worker(
            h.app,
            worker_id="override-worker",
            stop=stop,
            poll_interval_s=0.05,
            minimum_idle_delay_s=0.05,
            maximum_idle_delay_s=0.05,
            idle_jitter_ratio=0.0,
            reconcile_terminal_receipts=False,
            reclaim_expired_leases=False,
        )

    asyncio.run(scenario())
    assert dispatcher.calls == 2
    assert call_times[1] - call_times[0] >= 0.04


def test_run_worker_warns_on_lag_alone_when_process_next_is_overridden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cayu.runtime._durable_worker_loop as worker_loop_module
    from cayu.observability.event_loop_lag import EventLoopLagMonitor

    monitors: list[EventLoopLagMonitor] = []

    def recording_monitor(**options: object) -> EventLoopLagMonitor:
        monitor = EventLoopLagMonitor(**options)
        monitors.append(monitor)
        return monitor

    monkeypatch.setattr(worker_loop_module, "EventLoopLagMonitor", recording_monitor)
    h = _build([_batch("unused")])
    stop = asyncio.Event()

    class OverrideDispatcher(TaskStoreDispatcher):
        async def process_next(self, runtime, *, worker_id):
            del runtime, worker_id
            stop.set()
            return None

    async def scenario() -> None:
        await OverrideDispatcher(h.tasks).run_worker(
            h.app,
            worker_id="override-lag-worker",
            stop=stop,
            reconcile_terminal_receipts=False,
            reclaim_expired_leases=False,
        )

    asyncio.run(scenario())
    # The override's handlers are never counted, so a count would always read 0
    # and silence the warning; the monitor counts no sessions instead.
    assert len(monitors) == 1
    assert monitors[0]._active_sessions is None


def test_run_worker_demand_gates_process_next_overrides() -> None:
    h = _build([_batch("unused")])
    stop = asyncio.Event()

    class OverrideDispatcher(TaskStoreDispatcher):
        calls = 0
        active_calls = 0
        maximum_active_calls = 0

        async def process_next(self, runtime, *, worker_id):
            del runtime, worker_id
            self.calls += 1
            self.active_calls += 1
            self.maximum_active_calls = max(
                self.maximum_active_calls,
                self.active_calls,
            )
            try:
                if self.calls == 4:
                    stop.set()
                await asyncio.sleep(0.01)
                return None
            finally:
                self.active_calls -= 1

    dispatcher = OverrideDispatcher(h.tasks)

    async def scenario() -> None:
        workers = [
            asyncio.create_task(
                dispatcher.run_worker(
                    h.app,
                    worker_id=f"override-worker-{index}",
                    stop=stop,
                    poll_interval_s=0.01,
                    minimum_idle_delay_s=0.01,
                    maximum_idle_delay_s=0.01,
                    idle_jitter_ratio=0.0,
                    reconcile_terminal_receipts=False,
                    reclaim_expired_leases=False,
                )
            )
            for index in range(2)
        ]
        await asyncio.wait_for(asyncio.gather(*workers), timeout=1.0)

    asyncio.run(scenario())
    assert dispatcher.calls == 4
    assert dispatcher.maximum_active_calls == 1


def test_run_worker_suppression_is_scoped_to_its_dispatcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _build([_batch("unused")])
    stop = asyncio.Event()
    nested_reconciliation_calls = 0

    async def count_nested_reconciliations(_runtime) -> bool:
        nonlocal nested_reconciliation_calls
        nested_reconciliation_calls += 1
        return True

    monkeypatch.setattr(
        h.dispatcher,
        "_reconcile_terminal_acknowledgements",
        count_nested_reconciliations,
    )

    class ComposedDispatcher(TaskStoreDispatcher):
        async def process_next(self, runtime, *, worker_id):
            try:
                return await h.dispatcher.process_next(runtime, worker_id=worker_id)
            finally:
                stop.set()

    dispatcher = ComposedDispatcher(h.tasks)

    async def scenario() -> None:
        await dispatcher.run_worker(
            h.app,
            worker_id="composed-worker",
            stop=stop,
            poll_interval_s=0.01,
            reconcile_terminal_receipts=False,
            reclaim_expired_leases=False,
        )

    asyncio.run(scenario())
    assert nested_reconciliation_calls == 1


@pytest.mark.parametrize(
    ("overrides", "error_type", "match"),
    (
        ({"poll_interval_s": float("nan")}, ValueError, "poll_interval_s"),
        ({"minimum_idle_delay_s": 0.0}, ValueError, "minimum_idle_delay_s"),
        (
            {"poll_interval_s": 0.08, "minimum_idle_delay_s": 0.03},
            ValueError,
            "namespace count",
        ),
        ({"maximum_idle_delay_s": 2.0}, ValueError, "maximum_idle_delay_s"),
        ({"idle_backoff_multiplier": 0.5}, ValueError, "backoff_multiplier"),
        ({"idle_jitter_ratio": 1.1}, ValueError, "jitter_ratio"),
        (
            {"reconcile_terminal_receipts": 1},
            TypeError,
            "reconcile_terminal_receipts",
        ),
        ({"reconciliation_every_s": 0.0}, ValueError, "reconciliation_every_s"),
        ({"reclaim_expired_leases": 1}, TypeError, "reclaim_expired_leases"),
        ({"reclaim_every_s": float("inf")}, ValueError, "reclaim_every_s"),
    ),
)
def test_run_worker_validates_recovery_economics(
    overrides: dict[str, Any],
    error_type: type[Exception],
    match: str,
) -> None:
    h = _build([_batch("unused")])

    async def scenario() -> None:
        stop = asyncio.Event()
        stop.set()
        with pytest.raises(error_type, match=match):
            await h.dispatcher.run_worker(
                h.app,
                worker_id="validation-worker",
                stop=stop,
                **overrides,
            )

    asyncio.run(scenario())


def test_concurrent_terminal_reconciliation_is_single_flight() -> None:
    h = _build([_batch("first answer")])

    async def scenario() -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        call_count = 0

        async def reconcile_owned(runtime) -> bool:
            nonlocal call_count
            del runtime
            call_count += 1
            started.set()
            await release.wait()
            return True

        h.dispatcher._reconcile_terminal_acknowledgements_owned = reconcile_owned
        first = asyncio.create_task(h.dispatcher._reconcile_terminal_acknowledgements(h.app))
        await started.wait()
        waiters = [
            asyncio.create_task(h.dispatcher._reconcile_terminal_acknowledgements(h.app))
            for _ in range(99)
        ]
        await asyncio.sleep(0)
        release.set()

        results = await asyncio.gather(first, *waiters)

        assert results == [True] * 100
        assert call_count == 1

    asyncio.run(scenario())


def test_new_terminal_reconciliation_generation_gets_follow_up_sweep() -> None:
    h = _build([_batch("first answer")])

    async def scenario() -> None:
        first_sweep_started = asyncio.Event()
        release_first_sweep = asyncio.Event()
        swept_generations: list[int] = []

        async def reconcile_owned(runtime) -> bool:
            del runtime
            swept_generations.append(h.dispatcher._terminal_receipt_reconciliation_generation)
            if len(swept_generations) == 1:
                first_sweep_started.set()
                await release_first_sweep.wait()
            return True

        h.dispatcher._reconcile_terminal_acknowledgements_owned = reconcile_owned
        first = asyncio.create_task(h.dispatcher.process_next(h.app, worker_id="first"))
        await first_sweep_started.wait()
        h.dispatcher._arm_terminal_receipt_reconciliation()
        late = asyncio.create_task(h.dispatcher.process_next(h.app, worker_id="late"))
        await asyncio.sleep(0)
        release_first_sweep.set()

        assert await asyncio.gather(first, late) == [None, None]
        assert swept_generations == [0, 1]
        assert h.dispatcher._startup_terminal_receipt_reconciliation_pending is False

    asyncio.run(scenario())


def test_lease_seconds_must_be_positive() -> None:
    with pytest.raises(ValueError, match="lease_seconds must be a positive integer"):
        TaskStoreDispatcher(InMemoryTaskStore(), lease_seconds=0)


def test_terminal_update_requires_owning_worker() -> None:
    # A worker that does not own the task's active lease cannot terminalize it.
    h = _build([_batch("first answer")])

    async def scenario() -> None:
        task = await h.tasks.create_task(TaskCreate(type=_DISPATCH_TASK_TYPE))
        claimed = await h.tasks.claim_task(
            "worker_a",
            TaskQuery(type=_DISPATCH_TASK_TYPE),
            lease_seconds=300,
        )
        assert claimed is not None

        with pytest.raises(ValueError, match="does not own"):
            await h.tasks.complete_task(
                task.id,
                {"ok": True},
                worker_id="worker_b",
                lease_expires_at=claimed.lease_expires_at,
            )
        with pytest.raises(ValueError, match="does not own"):
            await h.tasks.fail_task(
                task.id,
                {"err": True},
                worker_id="worker_b",
                lease_expires_at=claimed.lease_expires_at,
            )

        done = await h.tasks.complete_task(
            task.id,
            {"ok": True},
            worker_id="worker_a",
            lease_expires_at=claimed.lease_expires_at,
        )
        assert done.status == TaskStatus.COMPLETED

    asyncio.run(scenario())


def test_terminalize_does_not_clobber_a_reclaimed_task() -> None:
    # If a worker lost its lease and the task was reclaimed by another worker, the original
    # worker's terminal write must be rejected and leave the reclaimer's record untouched.
    h = _build([_batch("first answer")])

    async def scenario() -> None:
        task = await h.tasks.create_task(
            TaskCreate(type=_DISPATCH_TASK_TYPE, input={"dispatch": {"x": 1}})
        )
        # The task is now owned by worker_b (stands in for a reclaim by another worker).
        claimed = await h.tasks.claim_task(
            "worker_b",
            TaskQuery(type=_DISPATCH_TASK_TYPE),
            lease_seconds=300,
        )
        assert claimed is not None
        assert claimed.lease_expires_at is not None
        request = _dispatch_request("sess_reclaimed", "d_reclaimed")
        envelope = _test_dispatch_envelope(request, queue_task_id=task.id)

        handle = await h.dispatcher._terminalize(
            _SecretFreeDispatchRuntime(),
            task,
            "worker_a",
            request,
            DispatchStatus.COMPLETED,
            {"status": "completed"},
            envelope=envelope,
            lease_authority=_DispatchLeaseAuthority(
                claimed.lease_expires_at, claimed.claim_generation
            ),
        )

        assert handle.metadata.get("reclaimed") is True
        reloaded = await h.tasks.load_task(task.id)
        assert reloaded is not None
        assert reloaded.status == TaskStatus.CLAIMED  # not clobbered to COMPLETED
        assert reloaded.worker_id == "worker_b"  # still the reclaimer's

    asyncio.run(scenario())


def test_malformed_dispatch_claim_loss_returns_without_clobbering_new_owner() -> None:
    class ReclaimBeforeMalformedFailureStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        async def terminalize_task(self, request: TaskTerminalizationRequest):
            if request.worker_id is not None:
                current = await self.load_task(request.task_id)
                assert current is not None
                await super().release_task(
                    request.task_id,
                    request.worker_id,
                    lease_expires_at=current.lease_expires_at,
                )
                reclaimed = await super().claim_task("worker_b", lease_seconds=300)
                assert reclaimed is not None
                assert reclaimed.id == request.task_id
            return await super().terminalize_task(request)

    tasks = ReclaimBeforeMalformedFailureStore()
    dispatcher = TaskStoreDispatcher(tasks)

    class UnusedRuntime(_SecretFreeDispatchRuntime):
        async def dispatch_inline(self, request: DispatchRequest) -> AsyncIterator[Event]:
            del request
            if False:
                yield

    async def scenario():
        task = await tasks.create_task(
            TaskCreate(
                type=_DISPATCH_TASK_TYPE,
                input={"dispatch": "not-an-object"},
            )
        )
        result = await dispatcher.process_next(UnusedRuntime(), worker_id="worker_a")
        return result, await tasks.load_task(task.id)

    result, task = asyncio.run(scenario())

    assert result is None
    assert task is not None
    assert task.status is TaskStatus.CLAIMED
    assert task.worker_id == "worker_b"


def test_conflict_requeue_returns_reclaimed_handle_when_control_plane_wins() -> None:
    tasks = InMemoryTaskStore()
    dispatcher = TaskStoreDispatcher(tasks)
    request = _dispatch_request("sess_conflict_claim_lost", "d_conflict_claim_lost")

    async def scenario():
        class SubmitRuntime(_SecretFreeDispatchRuntime):
            async def dispatch_inline(
                self,
                request: DispatchRequest,
            ) -> AsyncIterator[Event]:
                del request
                if False:
                    yield

        submitted = await dispatcher.submit(SubmitRuntime(), request)
        task_id = submitted.metadata["queue_task_id"]

        class TerminalizingConflictRuntime(_SecretFreeDispatchRuntime):
            async def dispatch_inline(
                self,
                request: DispatchRequest,
            ) -> AsyncIterator[Event]:
                del request
                await tasks.complete_task(task_id, {"winner": "control-plane"})
                if False:
                    yield
                raise SessionStatusConflict("session already running")

        result = await dispatcher.process_next(
            TerminalizingConflictRuntime(),
            worker_id="worker_a",
        )
        return result, await tasks.load_task(task_id)

    result, task = asyncio.run(scenario())

    assert result is not None
    assert result.status is DispatchStatus.SUBMITTED
    assert result.metadata["reclaimed"] is True
    assert result.metadata.get("requeued") is None
    assert task is not None
    assert task.status is TaskStatus.COMPLETED
    assert task.result == {"winner": "control-plane"}


@pytest.mark.parametrize(
    ("rejected_text", "error_code"),
    [
        ("provider failure\u0000with invalid text", "nul_character"),
        ("provider failure\ud800with invalid text", "unicode_surrogate"),
    ],
)
def test_dispatch_failure_with_nonportable_text_is_terminal_and_not_reclaimed(
    rejected_text: str,
    error_code: str,
) -> None:
    tasks = InMemoryTaskStore()
    dispatcher = TaskStoreDispatcher(tasks)

    class FailingRuntime(_SecretFreeDispatchRuntime):
        async def dispatch_inline(self, request: DispatchRequest) -> AsyncIterator[Event]:
            del request
            self._test_failure_durable = True
            if False:
                yield
            raise RuntimeError(rejected_text)

        async def _queued_dispatch_settlement_state(
            self,
            envelope: _QueuedDispatchEnvelope,
        ) -> _QueuedDispatchSettlement:
            del envelope
            if not getattr(self, "_test_failure_durable", False):
                return _QueuedDispatchSettlement(_QueuedDispatchSettlementState.NOT_ADMITTED)
            return _QueuedDispatchSettlement(
                _QueuedDispatchSettlementState.TERMINAL_EVIDENCE_DURABLE,
                terminal_status=DispatchStatus.FAILED,
            )

    async def scenario():
        submitted = await dispatcher.submit(
            FailingRuntime(),
            _dispatch_request("sess_nonportable_failure", "d_nonportable_failure"),
        )
        result = await dispatcher.process_next(FailingRuntime(), worker_id="worker_a")
        task_id = submitted.metadata["queue_task_id"]
        task = await tasks.load_task(task_id)
        reclaimed = await tasks.reclaim_expired(query=TaskQuery(type=_DISPATCH_TASK_TYPE))
        second_claim = await tasks.claim_task(
            "worker_b",
            TaskQuery(type=_DISPATCH_TASK_TYPE),
            lease_seconds=300,
        )
        return result, task, reclaimed, second_claim

    result, task, reclaimed, second_claim = asyncio.run(scenario())

    assert result is not None
    assert result.status is DispatchStatus.FAILED
    assert result.metadata.get("reclaimed") is None
    assert task is not None
    assert task.status is TaskStatus.FAILED
    assert task.error is not None
    assert task.error["error"] == "Dispatch failed with a non-portable diagnostic."
    assert task.error["error_type"] == "RuntimeError"
    assert task.error["durable_value_error_code"] == error_code
    assert task.error["durable_value_error_path"] == "$"
    assert task.error["dispatch_operation_id"] == result.metadata["dispatch_operation_id"]
    assert (
        task.error["required_execution_profile_fingerprint"]
        == (result.metadata["required_execution_profile_fingerprint"])
    )
    assert reclaimed == []
    assert second_claim is None


def test_concurrent_workers_claim_distinct_dispatch_tasks(postgres_dsn: str) -> None:
    # In-memory sessions + a real PostgresTaskStore queue: two concurrent workers must
    # claim distinct dispatch tasks through the actual FOR UPDATE SKIP LOCKED path. A
    # per-process-unique task type isolates this run from any leftover rows.
    from cayu.storage.migrations import SchemaMode
    from cayu.storage.tasks_postgres import PostgresTaskStore
    from cayu.tasks._execution_settlement import TaskExecutionSettlementPending

    task_type = f"cayu.dispatch.test.{os.getpid()}"

    async def scenario() -> None:
        tasks = PostgresTaskStore(
            postgres_dsn, min_size=1, max_size=4, schema_mode=SchemaMode.CREATE
        )
        try:
            h = _build(
                [_batch("a0"), _batch("b0"), _batch("a1"), _batch("b1")],
                task_store=tasks,
                task_type=task_type,
            )
            submitted = []
            for session_id in ("sess_pg_a", "sess_pg_b"):
                async for _ in h.app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id=session_id,
                        messages=[Message.text("user", "first request")],
                    )
                ):
                    pass
                submitted.append(
                    await h.app.dispatch(_dispatch_request(session_id, f"d_{session_id}"))
                )

            async def process(worker_id: str):
                try:
                    handle = await h.dispatcher.process_next(h.app, worker_id=worker_id)
                    return None if handle is None else handle.status
                except TaskExecutionSettlementPending as pending:
                    settlement = pending.settlement
                # Loaded PostgreSQL runners can outlast the bounded observation
                # window. Join the exact acknowledgement without redispatching.
                async with asyncio.timeout(20):
                    while True:
                        try:
                            return await settlement.retry()
                        except TaskExecutionSettlementPending as pending:
                            assert pending.settlement is settlement

            results = await asyncio.gather(process("worker_a"), process("worker_b"))
            # Settlement retry returns the observed execution status, not a new
            # DispatchHandle. Read the exact queued tasks for durable identities.
            assert results == [DispatchStatus.COMPLETED, DispatchStatus.COMPLETED]
            retained = [
                await tasks.load_task(handle.metadata["queue_task_id"]) for handle in submitted
            ]
            assert all(task is not None for task in retained)
            assert len({task.id for task in retained}) == 2
            assert {task.input["dispatch"]["request"]["session_id"] for task in retained} == {
                "sess_pg_a",
                "sess_pg_b",
            }
            assert all(task.status == TaskStatus.COMPLETED for task in retained)
        finally:
            await tasks.close()

    asyncio.run(scenario())


def test_postgres_restart_preserves_queued_profile_and_executes_once(
    postgres_dsn: str,
) -> None:
    from cayu.storage.migrations import SchemaMode
    from cayu.storage.postgres import PostgresSessionStore
    from cayu.storage.tasks_postgres import PostgresTaskStore

    suffix = uuid4().hex
    session_id = f"dispatch-profile-{suffix}"
    task_type = f"cayu.dispatch.profile.{suffix}"

    async def scenario() -> tuple[DispatchStatus, int, TaskStatus]:
        producer_sessions = PostgresSessionStore(
            postgres_dsn,
            min_size=1,
            max_size=4,
            schema_mode=SchemaMode.CREATE,
        )
        producer_tasks = PostgresTaskStore(
            postgres_dsn,
            min_size=1,
            max_size=4,
            schema_mode=SchemaMode.CREATE,
        )
        producer_dispatcher = TaskStoreDispatcher(
            producer_tasks,
            task_type=task_type,
        )
        producer = _configured_app(
            session_store=producer_sessions,
            task_store=producer_tasks,
            dispatcher=producer_dispatcher,
            provider=FakeProvider([_batch("initial")]),
            tools=[ProfileTool("stable_tool")],
        )
        try:
            async for _ in producer.run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "initial")],
                )
            ):
                pass
            submitted = await producer.dispatch(_dispatch_request(session_id, f"dispatch-{suffix}"))
        finally:
            await producer_sessions.close()
            await producer_tasks.close()

        worker_sessions = PostgresSessionStore(
            postgres_dsn,
            min_size=1,
            max_size=4,
            schema_mode=SchemaMode.CREATE,
        )
        worker_tasks = PostgresTaskStore(
            postgres_dsn,
            min_size=1,
            max_size=4,
            schema_mode=SchemaMode.CREATE,
        )
        worker_dispatcher = TaskStoreDispatcher(worker_tasks, task_type=task_type)
        worker_provider = FakeProvider([_batch("queued")])
        worker = _configured_app(
            session_store=worker_sessions,
            task_store=worker_tasks,
            dispatcher=worker_dispatcher,
            provider=worker_provider,
            tools=[ProfileTool("stable_tool")],
        )
        try:
            result = await worker_dispatcher.process_next(
                worker,
                worker_id=f"worker-{suffix}",
            )
            assert result is not None
            task = await worker_tasks.load_task(submitted.metadata["queue_task_id"])
            assert task is not None
            return result.status, len(worker_provider.requests), task.status
        finally:
            await worker_sessions.close()
            await worker_tasks.close()

    status, provider_calls, task_status = asyncio.run(scenario())

    assert status is DispatchStatus.COMPLETED
    assert provider_calls == 1
    assert task_status is TaskStatus.COMPLETED


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("worker_mode", ["direct", "loop"])
@pytest.mark.parametrize("cancel_dependency", [False, True])
def test_tool_dependency_cancellation_keeps_dispatch_settleable(
    backend,
    worker_mode,
    cancel_dependency,
    tmp_path,
):
    """Child-only operation cancellation must not abandon a started claim."""

    async def scenario():
        now = datetime.now(UTC)
        stop = asyncio.Event()

        class DependencyTool(ProfileTool):
            async def run(self, ctx, args):
                self.calls += 1
                # The worker can exit after this turn; setting stop does not
                # cancel its task or any in-flight operation.
                stop.set()
                dependency = asyncio.get_running_loop().create_future()
                if cancel_dependency:
                    dependency.cancel("tool service dependency cancelled")
                else:
                    dependency.set_result("done")
                await dependency
                return ToolResult(content="done")

        tasks = (
            InMemoryTaskStore(ownership_clock=lambda: now)
            if backend == "memory"
            else SQLiteTaskStore(
                tmp_path / "tool-dependency.sqlite",
                ownership_clock=lambda: now,
            )
        )
        sessions = InMemorySessionStore()
        tool = DependencyTool("dependency")
        provider = FakeProvider(
            [
                _batch("initial"),
                [
                    ModelStreamEvent.tool_call(id="call-1", name="dependency", arguments={}),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                _batch("after tool"),
            ]
        )
        dispatcher = TaskStoreDispatcher(tasks)
        app = _configured_app(
            session_store=sessions,
            task_store=tasks,
            dispatcher=dispatcher,
            provider=provider,
            tools=[tool],
        )
        try:
            async for _ in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="tool-dependency-session",
                    messages=[Message.text("user", "initial")],
                )
            ):
                pass
            submitted = await app.dispatch(
                _dispatch_request("tool-dependency-session", "tool-dependency")
            )
            owner = asyncio.create_task(
                dispatcher.process_next(app, worker_id="tool-owner")
                if worker_mode == "direct"
                else dispatcher.run_worker(
                    app,
                    worker_id="tool-owner",
                    stop=stop,
                    poll_interval_s=0.01,
                )
            )
            outcome = (await asyncio.gather(owner, return_exceptions=True))[0]
            assert owner.cancelling() == 0  # no worker/caller cancellation
            assert tool.calls == 1
            session = await sessions.load("tool-dependency-session")
            assert session is not None
            assert session.status is (
                SessionStatus.INTERRUPTED if cancel_dependency else SessionStatus.COMPLETED
            )
            # All runtime work has ended and storage is healthy. Neither lease
            # expiry nor a replacement dispatcher should leave this row fenced.
            task_id = submitted.metadata["queue_task_id"]
            current = await tasks.load_task(task_id)
            assert current is not None
            now = (current.lease_expires_at or now) + timedelta(seconds=1)
            await tasks.reclaim_expired(query=TaskQuery(type=dispatcher.task_type))
            calls_before_replacement = len(provider.requests)
            assert (
                await TaskStoreDispatcher(tasks).process_next(
                    app,
                    worker_id="replacement",
                )
                is None
            )
            assert len(provider.requests) == calls_before_replacement
            current = await tasks.load_task(task_id)
            assert current is not None
            assert current.status in {
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
            }, (current.status, current.status_reason, repr(outcome))
        finally:
            if isinstance(tasks, SQLiteTaskStore):
                await tasks.close()

    asyncio.run(scenario())
