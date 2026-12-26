from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from tests._session_provenance import fixture_session_invocation
from tests.core._execution_profile_fixtures import create_admitted_session
from tests.core._workload_secret_support import FakeProvider, collect_events

import cayu.runtime._environment_lifecycle as environment_lifecycle_module
from cayu._exception_groups import iter_exception_tree
from cayu._workspace_mutation import WorkspaceMutationSettlementError
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.budgets.base import InMemoryBudgetStore
from cayu.configuration import CayuConfig, OperationsConfig
from cayu.environments.base import Environment, EnvironmentSpec, WorkspaceInstructions
from cayu.environments.bindings import (
    BoundWorkspace,
    SyncBinding,
    SyncBindingSourceConflictError,
    SyncTargetWorkspacePlan,
    WorkspaceBinding,
    WorkspaceSnapshot,
)
from cayu.environments.factory import (
    EnvironmentFactory,
    EnvironmentFactoryReleaseAction,
    EnvironmentFactoryRequest,
    EnvironmentFactoryResult,
    attach_environment_factory_cleanup_settlement_task,
    register_environment_factory_cleanup_retry,
)
from cayu.environments.lifecycle import (
    EnvironmentLifecycleOperation,
    EnvironmentLifecyclePhase,
    EnvironmentLifecyclePolicy,
    EnvironmentLifecycleProgress,
    EnvironmentLifecycleProgressStatus,
    current_environment_lifecycle_progress_reporter,
    environment_lifecycle_progress_from_event,
)
from cayu.events import Event, EventType
from cayu.messages import Message
from cayu.providers.base import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime._binding_cleanup import (
    BindingFinalizeFailure,
    record_binding_finalize_failures,
)
from cayu.runtime._environment_lifecycle import (
    ENVIRONMENT_FACTORY_ALLOCATION_INTENTS_CHECKPOINT_KEY,
    ENVIRONMENT_FACTORY_ALLOCATION_OWNER_CHECKPOINT_KEY,
    ENVIRONMENT_FACTORY_ALLOCATION_RECEIPTS_CHECKPOINT_KEY,
    ENVIRONMENT_FACTORY_RECONNECT_CHECKPOINT_KEY,
    EnvironmentLifecycle,
    render_initial_system_prompt,
)
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._invocation_lifecycle import InvocationContext
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import CheckpointTransform, Session, SessionIdentity, SessionStatus
from cayu.sessions.recovery import IncompleteSessionRecoveryAction, IncompleteSessionRecoveryRequest
from cayu.sessions.requests import ResumeRequest, RunRequest
from cayu.vaults import StaticVault
from cayu.workspaces.base import Workspace
from cayu.workspaces.local import LocalWorkspace

# A drain returns as soon as its work settles, so a check that work did settle
# needs no tight deadline: this budget only bounds a failing run. Measured under
# CPU load, these drains took up to ~330 ms; 2 s leaves margin for slower CI
# runners. Checks that a blocked cleanup does not settle keep short budgets.
_SETTLED_DRAIN_TIMEOUT_S = 2.0


def _preserve_session_control_state(
    checkpoint: dict[str, Any],
) -> CheckpointTransform:
    replacement = deepcopy(checkpoint)

    def transform(_session: Session, current: dict[str, Any] | None) -> dict[str, Any]:
        updated = deepcopy(replacement)
        if current is not None and "pending_session_interrupt" in current:
            updated["pending_session_interrupt"] = deepcopy(current["pending_session_interrupt"])
        return updated

    return transform


def _lifecycle(store: InMemorySessionStore) -> EnvironmentLifecycle:
    return EnvironmentLifecycle(
        session_store=store,
        event_writer=RuntimeEventWriter(
            session_store=store,
            budget_store=InMemoryBudgetStore(),
            event_sinks=(),
        ),
        checkpoint_transform=_preserve_session_control_state,
    )


def test_environment_progress_operation_identity_is_retry_stable_and_scope_bounded() -> None:
    spec = EnvironmentSpec(
        name="dynamic",
        lifecycle_policy=EnvironmentLifecyclePolicy(),
    )
    registered_environment = runtime_records.RegisteredEnvironment(
        spec=spec,
        environment=Environment(spec),
        binding_generation_id="wbind_test_generation",
    )
    lifecycle = _lifecycle(InMemorySessionStore())

    def reporter(scope: str, operation: EnvironmentLifecycleOperation) -> Any:
        resolved = lifecycle._progress_reporter(
            operation=operation,
            session_id="stable-progress-session",
            operation_scope_id=scope,
            agent_name="assistant",
            registered_environment=registered_environment,
            execution_profile=None,
            events=[],
        )
        assert resolved is not None
        return resolved

    original = reporter("interaction-1:1", EnvironmentLifecycleOperation.BINDING)
    retry = reporter("interaction-1:1", EnvironmentLifecycleOperation.BINDING)
    next_run = reporter("interaction-1:2", EnvironmentLifecycleOperation.BINDING)
    finalization = reporter("interaction-1:1", EnvironmentLifecycleOperation.FINALIZATION)

    assert original.operation_id == retry.operation_id
    assert (
        len(
            {
                original.operation_id,
                next_run.operation_id,
                finalization.operation_id,
            }
        )
        == 3
    )
    assert "stable-progress-session" not in original.operation_id
    assert "interaction-1" not in original.operation_id


def test_orphaned_environment_progress_recovery_is_exact_and_ack_loss_safe() -> None:
    class AckLossStore(InMemorySessionStore):
        fail_recovery_ack = True

        async def append_event(self, session_id: str, event: Event) -> None:
            await super().append_event(session_id, event)
            if (
                self.fail_recovery_ack
                and event.payload.get("recovery_disposition") == "orphaned_stale"
            ):
                self.fail_recovery_ack = False
                raise RuntimeError("recovery append acknowledgement lost")

    async def run() -> tuple[Event, list[Event]]:
        session_id = "orphaned-environment-progress"
        interaction_id = "interaction-before-process-loss"
        store = AckLossStore()
        await store.create(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "run")],
            ),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        observed_at = datetime(2026, 1, 2, tzinfo=UTC)
        started = EnvironmentLifecycleProgress(
            operation_id="envop_orphaned",
            binding_generation_id="wbind_orphaned",
            operation=EnvironmentLifecycleOperation.FINALIZATION,
            phase=EnvironmentLifecyclePhase.COPY_BACK_PUBLICATION,
            status=EnvironmentLifecycleProgressStatus.STARTED,
            event_index=1,
            elapsed_ms=5,
            phase_elapsed_ms=5,
            lifecycle_timeout_seconds=60.0,
            phase_timeout_seconds=30.0,
            deadline=observed_at + timedelta(seconds=30),
            last_progress_at=observed_at,
        )
        await store.append_event(
            session_id,
            Event(
                type=EventType.ENVIRONMENT_LIFECYCLE_PROGRESS,
                session_id=session_id,
                interaction_id=interaction_id,
                agent_name="assistant",
                environment_name="dynamic",
                payload=started.to_payload(),
            ),
        )
        completed_release = EnvironmentLifecycleProgress(
            operation_id="envop_later_release",
            binding_generation_id="wbind_orphaned",
            operation=EnvironmentLifecycleOperation.RELEASE,
            phase=EnvironmentLifecyclePhase.ENVIRONMENT_RELEASE,
            status=EnvironmentLifecycleProgressStatus.COMPLETED,
            event_index=1,
            elapsed_ms=1,
            phase_elapsed_ms=1,
            lifecycle_timeout_seconds=60.0,
            phase_timeout_seconds=30.0,
            deadline=observed_at + timedelta(seconds=31),
            last_progress_at=observed_at + timedelta(seconds=1),
            operation_terminal=True,
        )
        await store.append_event(
            session_id,
            Event(
                type=EventType.ENVIRONMENT_LIFECYCLE_PROGRESS,
                session_id=session_id,
                interaction_id=interaction_id,
                agent_name="assistant",
                environment_name="dynamic",
                payload=completed_release.to_payload(),
            ),
        )
        lifecycle = _lifecycle(store)
        assert await lifecycle.has_unsettled_progress(
            session_id=session_id,
            interaction_id=interaction_id,
        )
        recovered = await lifecycle.reconcile_orphaned_progress(
            session_id=session_id,
            interaction_id=interaction_id,
            observed_at=observed_at + timedelta(seconds=45),
        )
        assert len(recovered) == 1
        assert not await lifecycle.has_unsettled_progress(
            session_id=session_id,
            interaction_id=interaction_id,
        )
        assert (
            await lifecycle.reconcile_orphaned_progress(
                session_id=session_id,
                interaction_id=interaction_id,
                observed_at=observed_at + timedelta(seconds=46),
            )
            == ()
        )
        return recovered[0], await store.load_events(session_id)

    recovered, events = asyncio.run(run())
    progress = environment_lifecycle_progress_from_event(recovered)
    assert progress.operation_id == "envop_orphaned"
    assert progress.event_index == 2
    assert progress.status is EnvironmentLifecycleProgressStatus.RETAINED
    assert progress.operation_terminal is True
    assert progress.retained_owner is True
    assert progress.recovery_disposition == "orphaned_stale"
    assert len(events) == 3
    assert len({event.id for event in events}) == 3


def test_incomplete_session_recovery_reconciles_orphaned_environment_progress() -> None:
    async def run() -> tuple[Any, list[Event]]:
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(
            _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})]),
            default=True,
        )
        app.register_environment(
            Environment(
                EnvironmentSpec(
                    name="static",
                    lifecycle_policy=EnvironmentLifecyclePolicy(),
                )
            ),
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        session_id = "orphaned-environment-progress-recovery"
        request = RunRequest(
            agent_name="assistant",
            session_id=session_id,
            messages=[Message.text("user", "run")],
            environment_name="static",
        )
        prepared = await app._session_preparation.prepare_initial_run(
            request,
            admit_session=False,
        )
        assert prepared is not None
        admitted = await create_admitted_session(
            store,
            request=prepared.request,
            provider_name="fake",
            model="fake-model",
            execution_profile=prepared.execution_profile,
            interaction_id="interaction-before-process-loss",
            app=app,
        )
        interaction_id = admitted.active_invocation_profile.interaction_id
        observed_at = datetime(2026, 1, 2, tzinfo=UTC)
        started = EnvironmentLifecycleProgress(
            operation_id="envop_process_lost",
            operation=EnvironmentLifecycleOperation.FINALIZATION,
            phase=EnvironmentLifecyclePhase.FINAL_TARGET_OBSERVATION,
            status=EnvironmentLifecycleProgressStatus.STARTED,
            event_index=1,
            elapsed_ms=1,
            phase_elapsed_ms=1,
            lifecycle_timeout_seconds=60.0,
            phase_timeout_seconds=30.0,
            deadline=observed_at + timedelta(seconds=30),
            last_progress_at=observed_at,
        )
        await store.append_event(
            session_id,
            Event(
                type=EventType.ENVIRONMENT_LIFECYCLE_PROGRESS,
                session_id=session_id,
                interaction_id=interaction_id,
                agent_name="assistant",
                environment_name="static",
                payload=started.to_payload(),
            ),
        )
        recovered = await app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=session_id)
        )
        return recovered, await store.load_events(session_id)

    recovered, events = asyncio.run(run())
    assert IncompleteSessionRecoveryAction.RECONCILED_ENVIRONMENT_LIFECYCLE in recovered.actions
    lifecycle_events = [
        event for event in events if event.type == EventType.ENVIRONMENT_LIFECYCLE_PROGRESS
    ]
    assert len(lifecycle_events) == 2
    terminal = environment_lifecycle_progress_from_event(lifecycle_events[-1])
    assert terminal.operation_id == "envop_process_lost"
    assert terminal.status is EnvironmentLifecycleProgressStatus.RETAINED
    assert terminal.recovery_disposition == "orphaned_stale"


def test_cancelled_factory_settlement_retires_owner_after_quiescence() -> None:
    release_started = asyncio.Event()
    allow_release = asyncio.Event()
    quiescent_calls = 0

    async def release(_action: EnvironmentFactoryReleaseAction) -> None:
        release_started.set()
        await allow_release.wait()

    def on_quiescent() -> None:
        nonlocal quiescent_calls
        quiescent_calls += 1

    async def run() -> tuple[asyncio.Task[None], EnvironmentLifecycle]:
        original_error = RuntimeError("bind failed")
        result = EnvironmentFactoryResult(
            Environment(EnvironmentSpec(name="dynamic")),
            release=release,
            release_timeout_s=0.01,
        )
        payload = await environment_lifecycle_module._release_unclaimed_factory_result(
            result,
            action=EnvironmentFactoryReleaseAction.PRESERVE,
            original_error=original_error,
            on_quiescent=on_quiescent,
        )
        assert payload["completed"] is False
        settlement = environment_lifecycle_module.environment_factory_cleanup_settlement_task(
            original_error
        )
        assert settlement is not None
        await release_started.wait()
        lifecycle = object.__new__(EnvironmentLifecycle)
        lifecycle._deferred_factory_cleanup_tasks = {"settled-session": settlement}
        lifecycle._pending_environment_owner_admissions = {"settled-session"}
        settlement.cancel("stop waiting for cleanup")
        allow_release.set()
        await settlement
        lifecycle._harvest_deferred_factory_cleanups()
        return settlement, lifecycle

    settlement, lifecycle = asyncio.run(run())

    assert not settlement.cancelled()
    assert settlement.cancelling() == 0
    assert quiescent_calls == 1
    assert lifecycle._deferred_factory_cleanup_tasks == {}
    assert lifecycle._pending_environment_owner_admissions == set()


def test_cancelled_factory_settlement_preserves_cleanup_failure() -> None:
    release_started = asyncio.Event()
    allow_release = asyncio.Event()
    quiescent_calls = 0

    async def release(_action: EnvironmentFactoryReleaseAction) -> None:
        release_started.set()
        await allow_release.wait()
        raise RuntimeError("release failed")

    def on_quiescent() -> None:
        nonlocal quiescent_calls
        quiescent_calls += 1

    async def run() -> asyncio.Task[None]:
        original_error = RuntimeError("bind failed")
        result = EnvironmentFactoryResult(
            Environment(EnvironmentSpec(name="dynamic")),
            release=release,
            release_timeout_s=0.01,
        )
        await environment_lifecycle_module._release_unclaimed_factory_result(
            result,
            action=EnvironmentFactoryReleaseAction.PRESERVE,
            original_error=original_error,
            on_quiescent=on_quiescent,
        )
        settlement = environment_lifecycle_module.environment_factory_cleanup_settlement_task(
            original_error
        )
        assert settlement is not None
        await release_started.wait()
        settlement.cancel("stop waiting for failed cleanup")
        allow_release.set()
        with pytest.raises(BaseExceptionGroup) as exc_info:
            await settlement
        assert (
            sum(
                isinstance(error, asyncio.CancelledError)
                for error in iter_exception_tree(exc_info.value)
            )
            == 1
        )
        assert (
            sum(
                isinstance(error, RuntimeError) and str(error) == "release failed"
                for error in iter_exception_tree(exc_info.value)
            )
            == 1
        )
        return settlement

    settlement = asyncio.run(run())

    assert not settlement.cancelled()
    assert settlement.cancelling() == 0
    assert quiescent_calls == 0


def test_factory_settlement_retries_post_release_ownership_failure() -> None:
    release_calls = 0

    class RetiringBinding(WorkspaceBinding):
        def __init__(self) -> None:
            self.abandon_calls = 0

        async def bind(self, workspace, runner, **_kwargs):  # type: ignore[no-untyped-def]
            return BoundWorkspace(workspace=workspace, runner=runner)

        async def finalize(self, bound, *, outcome=None, metadata=None):  # type: ignore[no-untyped-def]
            raise AssertionError("finalize should not run")

        def abandon(self, bound: BoundWorkspace) -> bool:
            self.abandon_calls += 1
            return self.abandon_calls > 1

    async def release(_action: EnvironmentFactoryReleaseAction) -> None:
        nonlocal release_calls
        release_calls += 1

    async def run() -> tuple[asyncio.Task[None], asyncio.Task[None], RetiringBinding]:
        binding = RetiringBinding()
        attempt = environment_lifecycle_module._EnvironmentLifecycleBindAttempt()
        await binding._bind_for_environment_lifecycle(
            None,
            None,
            session_id="retry-ownership-release",
            _attempt=attempt,
        )
        assert attempt.release_failed_reservations is not None
        original_error = RuntimeError("bind failed")
        payload = await environment_lifecycle_module._release_unclaimed_factory_result(
            EnvironmentFactoryResult(
                Environment(EnvironmentSpec(name="dynamic")),
                release=release,
            ),
            action=EnvironmentFactoryReleaseAction.PRESERVE,
            original_error=original_error,
            on_quiescent=attempt.release_failed_reservations,
        )
        assert payload["completed"] is False
        failed = environment_lifecycle_module.environment_factory_cleanup_settlement_task(
            original_error
        )
        assert failed is not None
        with pytest.raises(RuntimeError, match="could not retire a failed outer bind"):
            await failed
        lifecycle = object.__new__(EnvironmentLifecycle)
        lifecycle._deferred_factory_cleanup_tasks = {"retry-session": failed}
        lifecycle._pending_environment_owner_admissions = {"retry-session"}
        attempted_sessions: set[str] = set()
        lifecycle._retry_failed_deferred_factory_cleanups(attempted_sessions=attempted_sessions)
        replacement = lifecycle._deferred_factory_cleanup_tasks["retry-session"]
        assert replacement is not failed
        assert attempted_sessions == {"retry-session"}
        await replacement
        lifecycle._harvest_deferred_factory_cleanups()
        assert lifecycle._deferred_factory_cleanup_tasks == {}
        assert lifecycle._pending_environment_owner_admissions == set()
        return failed, replacement, binding

    failed, replacement, binding = asyncio.run(run())

    assert failed.done()
    assert replacement.done()
    assert release_calls == 1
    assert binding.abandon_calls == 2


def test_factory_settlement_retries_ownership_after_successful_delegated_cleanup() -> None:
    release_calls = 0
    cleanup_calls = 0
    ownership_calls = 0

    def cleanup_attempt() -> asyncio.Task[None]:
        async def cleanup() -> None:
            nonlocal cleanup_calls
            cleanup_calls += 1
            if cleanup_calls == 1:
                raise RuntimeError("delegated cleanup failed")

        task = asyncio.create_task(cleanup())
        register_environment_factory_cleanup_retry(task, cleanup_attempt)
        return task

    async def release(_action: EnvironmentFactoryReleaseAction) -> None:
        nonlocal release_calls
        release_calls += 1
        error = RuntimeError("release delegated cleanup")
        attach_environment_factory_cleanup_settlement_task(error, cleanup_attempt())
        raise error

    def on_quiescent() -> None:
        nonlocal ownership_calls
        ownership_calls += 1
        if ownership_calls == 1:
            raise RuntimeError("ownership retirement failed")

    async def run() -> None:
        original_error = RuntimeError("bind failed")
        payload = await environment_lifecycle_module._release_unclaimed_factory_result(
            EnvironmentFactoryResult(
                Environment(EnvironmentSpec(name="dynamic")),
                release=release,
            ),
            action=EnvironmentFactoryReleaseAction.PRESERVE,
            original_error=original_error,
            on_quiescent=on_quiescent,
        )
        assert payload["completed"] is False
        first = environment_lifecycle_module.environment_factory_cleanup_settlement_task(
            original_error
        )
        assert first is not None
        with pytest.raises(RuntimeError, match="delegated cleanup failed"):
            await first

        lifecycle = object.__new__(EnvironmentLifecycle)
        lifecycle._deferred_factory_cleanup_tasks = {"retry-session": first}
        lifecycle._pending_environment_owner_admissions = {"retry-session"}

        first_drain_attempts: set[str] = set()
        lifecycle._retry_failed_deferred_factory_cleanups(attempted_sessions=first_drain_attempts)
        second = lifecycle._deferred_factory_cleanup_tasks["retry-session"]
        with pytest.raises(RuntimeError, match="ownership retirement failed"):
            await second
        assert first_drain_attempts == {"retry-session"}
        assert lifecycle._pending_environment_owner_admissions == {"retry-session"}

        second_drain_attempts: set[str] = set()
        lifecycle._retry_failed_deferred_factory_cleanups(attempted_sessions=second_drain_attempts)
        third = lifecycle._deferred_factory_cleanup_tasks["retry-session"]
        assert third is not second
        await third
        lifecycle._harvest_deferred_factory_cleanups()
        assert second_drain_attempts == {"retry-session"}
        assert lifecycle._deferred_factory_cleanup_tasks == {}
        assert lifecycle._pending_environment_owner_admissions == set()

    asyncio.run(run())

    assert release_calls == 1
    assert cleanup_calls == 2
    assert ownership_calls == 2


class _FakeProvider(ModelProvider):
    name = "fake"

    def __init__(
        self,
        events: list[ModelStreamEvent] | list[list[ModelStreamEvent]],
    ) -> None:
        if events and isinstance(events[0], list):
            self.event_batches = events  # type: ignore[assignment]
        else:
            self.event_batches = [events]  # type: ignore[list-item]
        self.requests: list[ModelRequest] = []

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        self.requests.append(request)
        batch_index = len(self.requests) - 1
        if batch_index >= len(self.event_batches):
            raise AssertionError(f"No fake provider event batch for request {batch_index}")
        for event in self.event_batches[batch_index]:
            yield event


class _RecordingWorkspaceBinding(WorkspaceBinding):
    def __init__(self) -> None:
        self.finalize_calls: list[dict[str, Any]] = []

    async def bind(
        self,
        workspace: Workspace | None,
        runner: Any,
        *,
        session_id: str,
        agent_name: str | None = None,
        environment_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> BoundWorkspace:
        del session_id, agent_name, environment_name, metadata
        return BoundWorkspace(
            workspace=workspace,
            source_workspace=workspace,
            runner=runner,
            path="/bound",
            metadata={"binding": "recording"},
        )

    async def finalize(
        self,
        bound: BoundWorkspace,
        *,
        outcome: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> WorkspaceSnapshot | None:
        self.finalize_calls.append(
            {
                "bound": bound,
                "outcome": outcome,
                "metadata": metadata,
            }
        )
        return None


async def _collect_events(app: CayuApp, request: RunRequest) -> list[Event]:
    return [event async for event in app.run(request)]


def test_configured_environment_projects_bounded_phase_progress() -> None:
    class LifecycleRecordingBinding(WorkspaceBinding):
        async def bind(self, workspace, runner, **kwargs):  # type: ignore[no-untyped-def]
            del kwargs
            reporter = current_environment_lifecycle_progress_reporter()
            assert reporter is not None
            await reporter.report(
                EnvironmentLifecyclePhase.SOURCE_OBSERVATION,
                EnvironmentLifecycleProgressStatus.STARTED,
            )
            await reporter.report(
                EnvironmentLifecyclePhase.SOURCE_OBSERVATION,
                EnvironmentLifecycleProgressStatus.COMPLETED,
                items_completed=0,
                items_total=0,
                bytes_completed=0,
                bytes_total=0,
            )
            return BoundWorkspace(
                workspace=workspace,
                source_workspace=workspace,
                runner=runner,
                path="/bound",
            )

        async def finalize(self, bound, **kwargs):  # type: ignore[no-untyped-def]
            del bound, kwargs
            reporter = current_environment_lifecycle_progress_reporter()
            assert reporter is not None
            await reporter.report(
                EnvironmentLifecyclePhase.COPY_BACK_PUBLICATION,
                EnvironmentLifecycleProgressStatus.COMPLETED,
                items_completed=0,
                items_total=0,
                bytes_completed=0,
                bytes_total=0,
            )
            return None

    async def run() -> list[Event]:
        app = CayuApp(enable_logging=False)
        app.register_provider(
            _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})]),
            default=True,
        )
        app.register_environment(
            Environment(
                EnvironmentSpec(
                    name="local",
                    lifecycle_policy=EnvironmentLifecyclePolicy(
                        progress_min_interval_seconds=0.0,
                        max_progress_events=32,
                    ),
                ),
                binding=LifecycleRecordingBinding(),
            ),
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="environment-lifecycle-progress",
                messages=[Message.text("user", "run")],
            ),
        )
        return await app.session_store.load_events("environment-lifecycle-progress")

    events = asyncio.run(run())
    progress = [
        environment_lifecycle_progress_from_event(event)
        for event in events
        if event.type == EventType.ENVIRONMENT_LIFECYCLE_PROGRESS
    ]

    assert {item.operation for item in progress} == {
        EnvironmentLifecycleOperation.BINDING,
        EnvironmentLifecycleOperation.FINALIZATION,
        EnvironmentLifecycleOperation.RELEASE,
    }
    binding = [item for item in progress if item.operation is EnvironmentLifecycleOperation.BINDING]
    finalization = [
        item for item in progress if item.operation is EnvironmentLifecycleOperation.FINALIZATION
    ]
    release = [item for item in progress if item.operation is EnvironmentLifecycleOperation.RELEASE]
    assert [item.event_index for item in binding] == list(range(1, len(binding) + 1))
    assert [item.event_index for item in finalization] == list(range(1, len(finalization) + 1))
    assert len({item.operation_id for item in binding}) == 1
    assert len({item.operation_id for item in finalization}) == 1
    assert binding[0].operation_id != finalization[0].operation_id
    assert all("environment-lifecycle-progress" not in item.operation_id for item in progress)
    assert binding[-1].status is EnvironmentLifecycleProgressStatus.COMPLETED
    assert finalization[-1].status is EnvironmentLifecycleProgressStatus.COMPLETED
    assert release[-1].status is EnvironmentLifecycleProgressStatus.COMPLETED
    assert binding[-1].operation_terminal is True
    assert finalization[-1].operation_terminal is True
    assert release[-1].operation_terminal is True
    assert EnvironmentLifecyclePhase.SOURCE_OBSERVATION in {item.phase for item in binding}
    assert EnvironmentLifecyclePhase.EXECUTION_READY_PUBLICATION in {item.phase for item in binding}
    assert EnvironmentLifecyclePhase.COPY_BACK_PUBLICATION in {item.phase for item in finalization}
    assert all(item.binding_generation_id is not None for item in progress)
    assert len(progress) <= 64


@pytest.mark.stress
def test_100_concurrent_runtime_environment_operations_reach_typed_terminal_state() -> None:
    class YieldingBinding(WorkspaceBinding):
        async def bind(self, workspace, runner, **kwargs):  # type: ignore[no-untyped-def]
            del kwargs
            await asyncio.sleep(0)
            return BoundWorkspace(
                workspace=workspace,
                source_workspace=workspace,
                runner=runner,
                path="/virtual",
            )

        async def finalize(self, bound, **kwargs):  # type: ignore[no-untyped-def]
            del bound, kwargs
            await asyncio.sleep(0)
            return None

    async def run() -> tuple[list[list[Event]], int]:
        session_environments = [
            (
                f"concurrent-environment-lifecycle-{index}",
                f"concurrent-environment-{index}",
            )
            for index in range(100)
        ]
        provider = _FakeProvider(
            [
                [ModelStreamEvent.completed({"finish_reason": "stop"})]
                for _session_id, _environment_name in session_environments
            ]
        )
        app = CayuApp(enable_logging=False)
        app.register_provider(provider, default=True)
        for _session_id, environment_name in session_environments:
            app.register_environment(
                Environment(
                    EnvironmentSpec(
                        name=environment_name,
                        lifecycle_policy=EnvironmentLifecyclePolicy(
                            progress_min_interval_seconds=0.0,
                            max_progress_events=32,
                        ),
                    ),
                    binding=YieldingBinding(),
                ),
            )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        await asyncio.gather(
            *(
                _collect_events(
                    app,
                    RunRequest(
                        agent_name="assistant",
                        session_id=session_id,
                        messages=[Message.text("user", "run")],
                        environment_name=environment_name,
                    ),
                )
                for session_id, environment_name in session_environments
            )
        )
        return (
            await asyncio.gather(
                *(
                    app.session_store.load_events(session_id)
                    for session_id, _environment_name in session_environments
                )
            ),
            len(provider.requests),
        )

    event_groups, provider_request_count = asyncio.run(run())
    progress_groups = [
        [
            environment_lifecycle_progress_from_event(event)
            for event in events
            if event.type == EventType.ENVIRONMENT_LIFECYCLE_PROGRESS
        ]
        for events in event_groups
    ]
    assert provider_request_count == 100
    assert all(
        {item.operation for item in progress}
        == {
            EnvironmentLifecycleOperation.BINDING,
            EnvironmentLifecycleOperation.FINALIZATION,
            EnvironmentLifecycleOperation.RELEASE,
        }
        for progress in progress_groups
    )
    operations = {item.operation_id: [] for progress in progress_groups for item in progress}
    for progress in progress_groups:
        for item in progress:
            operations[item.operation_id].append(item)
    assert len(operations) == 300
    assert all(len(items) <= 32 for items in operations.values())
    assert all(items[-1].operation_terminal for items in operations.values())
    assert all(
        items[-1].status is EnvironmentLifecycleProgressStatus.COMPLETED
        for items in operations.values()
    )


def test_factory_binding_failure_projects_release_and_retained_cleanup() -> None:
    class FailingBinding(WorkspaceBinding):
        async def bind(self, workspace, runner, **kwargs):  # type: ignore[no-untyped-def]
            del workspace, runner, kwargs
            raise RuntimeError("bind failed")

        async def finalize(self, bound, **kwargs):  # type: ignore[no-untyped-def]
            del bound, kwargs
            raise AssertionError("An unbound workspace must not be finalized.")

    class BlockingReleaseFactory(EnvironmentFactory):
        def __init__(self) -> None:
            self.release_started = asyncio.Event()
            self.allow_release = asyncio.Event()

        async def create(
            self,
            request: EnvironmentFactoryRequest,
        ) -> EnvironmentFactoryResult:
            async def release(action: EnvironmentFactoryReleaseAction) -> None:
                assert action is EnvironmentFactoryReleaseAction.PRESERVE
                reporter = current_environment_lifecycle_progress_reporter()
                assert reporter is not None
                await reporter.report(
                    EnvironmentLifecyclePhase.ENVIRONMENT_RELEASE,
                    EnvironmentLifecycleProgressStatus.ADVANCED,
                    active_count=1,
                    queued_count=0,
                )
                self.release_started.set()
                await self.allow_release.wait()

            return EnvironmentFactoryResult(
                Environment(
                    EnvironmentSpec(name=request.environment_name),
                    binding=FailingBinding(),
                ),
                release=release,
                release_timeout_s=0.005,
            )

    async def run() -> tuple[list[Event], BlockingReleaseFactory, CayuApp]:
        factory = BlockingReleaseFactory()
        app = CayuApp(enable_logging=False)
        app.register_provider(
            _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})]),
            default=True,
        )
        app.register_environment_factory(
            EnvironmentSpec(
                name="dynamic",
                lifecycle_policy=EnvironmentLifecyclePolicy(progress_min_interval_seconds=0.0),
            ),
            factory,
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        events = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="environment-release-progress",
                messages=[Message.text("user", "run")],
            ),
        )
        assert factory.release_started.is_set()
        return events, factory, app

    async def scenario() -> list[Event]:
        events, factory, app = await run()
        factory.allow_release.set()
        assert await app.drain_environment_cleanups(timeout_s=1.0) is True
        return events

    events = asyncio.run(scenario())
    progress = [
        environment_lifecycle_progress_from_event(event)
        for event in events
        if event.type == EventType.ENVIRONMENT_LIFECYCLE_PROGRESS
    ]
    release = [item for item in progress if item.operation is EnvironmentLifecycleOperation.RELEASE]
    retained = [
        item
        for item in progress
        if item.operation is EnvironmentLifecycleOperation.RETAINED_CLEANUP
    ]

    assert [item.status for item in release] == [
        EnvironmentLifecycleProgressStatus.STARTED,
        EnvironmentLifecycleProgressStatus.ADVANCED,
        EnvironmentLifecycleProgressStatus.RETAINED,
    ]
    assert release[-1].operation_terminal is True
    assert release[-1].retained_owner is True
    assert [item.status for item in retained] == [
        EnvironmentLifecycleProgressStatus.STARTED,
        EnvironmentLifecycleProgressStatus.RETAINED,
    ]
    assert retained[-1].operation_terminal is True
    assert retained[-1].retained_owner is True


def test_sync_binding_projects_transfer_staging_and_explicit_no_sync_progress(tmp_path) -> None:
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    (source_root / "input.txt").write_text("safe aggregate progress")

    async def run() -> list[Event]:
        app = CayuApp(enable_logging=False)
        app.register_provider(
            _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})]),
            default=True,
        )
        app.register_environment(
            Environment(
                EnvironmentSpec(
                    name="sync",
                    lifecycle_policy=EnvironmentLifecyclePolicy(progress_min_interval_seconds=0.0),
                ),
                workspace=LocalWorkspace(source_root, workspace_id="source"),
                binding=SyncBinding(
                    target_workspace=LocalWorkspace(target_root, workspace_id="target"),
                    sync_back="never",
                ),
            ),
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        return await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="sync-environment-lifecycle-progress",
                messages=[Message.text("user", "run")],
            ),
        )

    events = asyncio.run(run())
    progress = [
        environment_lifecycle_progress_from_event(event)
        for event in events
        if event.type == EventType.ENVIRONMENT_LIFECYCLE_PROGRESS
    ]

    assert (target_root / "input.txt").read_text() == "safe aggregate progress"
    assert {
        EnvironmentLifecyclePhase.STAGING_ADMISSION,
        EnvironmentLifecyclePhase.ARCHIVE_PREPARATION,
        EnvironmentLifecyclePhase.TRANSFER,
        EnvironmentLifecyclePhase.SOURCE_OBSERVATION,
        EnvironmentLifecyclePhase.TARGET_MATERIALIZATION,
    }.issubset({item.phase for item in progress})
    no_sync = [
        item
        for item in progress
        if item.operation is EnvironmentLifecycleOperation.FINALIZATION
        and item.phase is EnvironmentLifecyclePhase.COPY_BACK_PUBLICATION
        and not item.operation_terminal
    ]
    assert len(no_sync) == 1
    assert no_sync[0].status is EnvironmentLifecycleProgressStatus.COMPLETED
    assert no_sync[0].items_completed == no_sync[0].items_total == 0
    assert no_sync[0].bytes_completed == no_sync[0].bytes_total == 0


def test_environment_phase_deadline_fails_at_adapter_progress_boundary() -> None:
    class SlowReportingBinding(WorkspaceBinding):
        async def bind(self, workspace, runner, **kwargs):  # type: ignore[no-untyped-def]
            del workspace, runner, kwargs
            reporter = current_environment_lifecycle_progress_reporter()
            assert reporter is not None
            await reporter.report(
                EnvironmentLifecyclePhase.TRANSFER,
                EnvironmentLifecycleProgressStatus.STARTED,
            )
            await asyncio.sleep(0.02)
            await reporter.report(
                EnvironmentLifecyclePhase.TRANSFER,
                EnvironmentLifecycleProgressStatus.COMPLETED,
            )
            raise AssertionError("A late binding must fail at its progress boundary.")

        async def finalize(self, bound, **kwargs):  # type: ignore[no-untyped-def]
            del bound, kwargs
            raise AssertionError("An unbound workspace must not be finalized.")

    async def run() -> tuple[list[Event], CayuApp, _FakeProvider]:
        provider = _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})])
        app = CayuApp(enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_environment(
            Environment(
                EnvironmentSpec(
                    name="slow",
                    lifecycle_policy=EnvironmentLifecyclePolicy(
                        lifecycle_timeout_seconds=10.0,
                        phase_timeout_seconds={EnvironmentLifecyclePhase.TRANSFER: 0.005},
                        progress_min_interval_seconds=0.0,
                    ),
                ),
                binding=SlowReportingBinding(),
            ),
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        events = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="environment-phase-deadline",
                messages=[Message.text("user", "run")],
            ),
        )
        return events, app, provider

    events, app, provider = asyncio.run(run())
    progress = [
        environment_lifecycle_progress_from_event(event)
        for event in events
        if event.type == EventType.ENVIRONMENT_LIFECYCLE_PROGRESS
    ]

    assert events[-1].type == EventType.SESSION_FAILED
    assert provider.requests == []
    assert progress[-1].operation is EnvironmentLifecycleOperation.BINDING
    assert progress[-1].phase is EnvironmentLifecyclePhase.TRANSFER
    assert progress[-1].status is EnvironmentLifecycleProgressStatus.DEADLINE_EXCEEDED
    assert progress[-1].operation_terminal is True
    assert app._environment_lifecycle._active_environment_setups == {}


def test_factory_phase_deadline_releases_returned_result() -> None:
    class SlowFactory(EnvironmentFactory):
        def __init__(self) -> None:
            self.release_actions: list[EnvironmentFactoryReleaseAction] = []

        async def create(
            self,
            request: EnvironmentFactoryRequest,
        ) -> EnvironmentFactoryResult:
            await asyncio.sleep(0.02)

            async def release(action: EnvironmentFactoryReleaseAction) -> None:
                self.release_actions.append(action)

            return EnvironmentFactoryResult(
                Environment(EnvironmentSpec(name=request.environment_name)),
                release=release,
            )

    async def run() -> tuple[list[Event], CayuApp, SlowFactory, _FakeProvider]:
        provider = _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})])
        factory = SlowFactory()
        app = CayuApp(enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_environment_factory(
            EnvironmentSpec(
                name="slow-factory",
                lifecycle_policy=EnvironmentLifecyclePolicy(
                    lifecycle_timeout_seconds=10.0,
                    phase_timeout_seconds={
                        EnvironmentLifecyclePhase.FACTORY_PROVISIONING: 0.005,
                    },
                    progress_min_interval_seconds=0.0,
                ),
            ),
            factory,
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        events = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="factory-result-deadline-ownership",
                messages=[Message.text("user", "run")],
            ),
        )
        return events, app, factory, provider

    events, app, factory, provider = asyncio.run(run())
    progress = [
        environment_lifecycle_progress_from_event(event)
        for event in events
        if event.type == EventType.ENVIRONMENT_LIFECYCLE_PROGRESS
    ]

    assert events[-1].type == EventType.SESSION_FAILED
    assert provider.requests == []
    assert factory.release_actions == [EnvironmentFactoryReleaseAction.DISCARD]
    assert any(
        item.operation is EnvironmentLifecycleOperation.FACTORY
        and item.phase is EnvironmentLifecyclePhase.FACTORY_PROVISIONING
        and item.status is EnvironmentLifecycleProgressStatus.DEADLINE_EXCEEDED
        for item in progress
    )
    assert app._environment_lifecycle._active_environment_setups == {}


def test_checkpoint_preserves_factory_reconnect_state_and_current_control_state() -> None:
    async def scenario() -> dict[str, Any] | None:
        session_id = "environment_checkpoint_preservation"
        store = InMemorySessionStore()
        await store.create(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "go")],
            ),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        await store.checkpoint(
            session_id,
            {
                ENVIRONMENT_FACTORY_RECONNECT_CHECKPOINT_KEY: {
                    "sandbox": {"sandbox_id": "sandbox-1"}
                },
                ENVIRONMENT_FACTORY_ALLOCATION_OWNER_CHECKPOINT_KEY: {"sandbox": session_id},
                ENVIRONMENT_FACTORY_ALLOCATION_INTENTS_CHECKPOINT_KEY: {
                    "pending": {"state": "dispatched"}
                },
                ENVIRONMENT_FACTORY_ALLOCATION_RECEIPTS_CHECKPOINT_KEY: {
                    "published": {"allocation_id": "ealloc"}
                },
                "pending_session_interrupt": {"reason": "current"},
                "stale_context": True,
            },
        )

        await _lifecycle(store).checkpoint_preserving_runtime_state(
            session_id,
            {
                "context_compaction": {"summary": "bounded"},
                "pending_session_interrupt": {"reason": "stale"},
            },
        )
        return await store.load_checkpoint(session_id)

    assert asyncio.run(scenario()) == {
        ENVIRONMENT_FACTORY_RECONNECT_CHECKPOINT_KEY: {"sandbox": {"sandbox_id": "sandbox-1"}},
        ENVIRONMENT_FACTORY_ALLOCATION_OWNER_CHECKPOINT_KEY: {
            "sandbox": "environment_checkpoint_preservation"
        },
        ENVIRONMENT_FACTORY_ALLOCATION_INTENTS_CHECKPOINT_KEY: {"pending": {"state": "dispatched"}},
        ENVIRONMENT_FACTORY_ALLOCATION_RECEIPTS_CHECKPOINT_KEY: {
            "published": {"allocation_id": "ealloc"}
        },
        "context_compaction": {"summary": "bounded"},
        "pending_session_interrupt": {"reason": "current"},
    }


def test_factory_reconnect_checkpoint_keeps_a_change_made_just_before_its_write() -> None:
    class ChangingStore(InMemorySessionStore):
        async def transform_checkpoint(self, session_id, checkpoint_transform) -> None:
            await self.checkpoint(session_id, {"context_compaction": {"summary": "newer"}})
            await super().transform_checkpoint(session_id, checkpoint_transform)

    async def scenario() -> dict[str, Any] | None:
        session_id = "factory-reconnect-checkpoint"
        store = ChangingStore()
        await store.create(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "run")],
            ),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        await store.checkpoint(session_id, {"context_compaction": {"summary": "older"}})
        await _lifecycle(store)._checkpoint_factory_reconnect_metadata(
            session_id=session_id,
            environment_name="sandbox",
            reconnect_metadata={"sandbox_id": "sandbox-1"},
            allocation_fingerprint=None,
        )
        return await store.load_checkpoint(session_id)

    assert asyncio.run(scenario()) == {
        "context_compaction": {"summary": "newer"},
        ENVIRONMENT_FACTORY_RECONNECT_CHECKPOINT_KEY: {"sandbox": {"sandbox_id": "sandbox-1"}},
        ENVIRONMENT_FACTORY_ALLOCATION_OWNER_CHECKPOINT_KEY: {
            "sandbox": "factory-reconnect-checkpoint"
        },
    }


def test_checkpoint_cancellation_does_not_redeliver_after_timeout_is_handled() -> None:
    class BlockingStore(InMemorySessionStore):
        async def transform_checkpoint(self, session_id, checkpoint_transform) -> None:
            await asyncio.Event().wait()

    async def scenario() -> None:
        session_id = "checkpoint-cancellation-delivery"
        store = BlockingStore()
        await store.create(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "run")],
            ),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0):
                await _lifecycle(store)._checkpoint_factory_reconnect_metadata(
                    session_id=session_id,
                    environment_name="sandbox",
                    reconnect_metadata={"sandbox_id": "sandbox-1"},
                    allocation_fingerprint=None,
                )
        current_task = asyncio.current_task()
        assert current_task is not None
        assert current_task.cancelling() == 0
        await asyncio.sleep(0)

    asyncio.run(scenario())


def test_checkpoint_preservation_rejects_deleting_transform() -> None:
    store = InMemorySessionStore()

    def deleting_transform(_checkpoint: dict[str, Any]) -> CheckpointTransform:
        def transform(
            _session: Session,
            _current: dict[str, Any] | None,
        ) -> None:
            return None

        return transform

    lifecycle = EnvironmentLifecycle(
        session_store=store,
        event_writer=RuntimeEventWriter(
            session_store=store,
            budget_store=InMemoryBudgetStore(),
            event_sinks=(),
        ),
        checkpoint_transform=deleting_transform,
    )
    transform = lifecycle.checkpoint_transform_preserving_runtime_state(
        {"context_compaction": {"summary": "bounded"}}
    )

    with pytest.raises(
        RuntimeError,
        match="Checkpoint preservation transform unexpectedly deleted the checkpoint",
    ):
        transform(
            Session(
                id="environment_checkpoint_deletion",
                agent_name="assistant",
                provider_name="fake",
                model="fake-model",
                invocation=fixture_session_invocation("environment_checkpoint_deletion"),
            ),
            None,
        )


def test_cancellation_during_factory_resolution_finalizes_before_fence_release() -> None:
    class OrderingStore(InMemorySessionStore):
        invocation_lifecycle_command_version = 1

        def __init__(self) -> None:
            super().__init__()
            self.lifecycle_order: list[str] = []

        async def publish_interaction_transition(
            self,
            session_id: str,
            *,
            event: Event,
            from_statuses: set[SessionStatus],
            to_status: SessionStatus,
            only_if_no_queued_messages: bool = False,
            model_completion_stage_settlement=None,
            expected_session_instance_id: str | None = None,
            expected_active_invocation_profile=None,
            expected_invocation_authority_state="active",
            expected_recovery_claim_id: str | None = None,
        ):
            result = await super().publish_interaction_transition(
                session_id,
                event=event,
                from_statuses=from_statuses,
                to_status=to_status,
                only_if_no_queued_messages=only_if_no_queued_messages,
                model_completion_stage_settlement=model_completion_stage_settlement,
                expected_session_instance_id=expected_session_instance_id,
                expected_active_invocation_profile=expected_active_invocation_profile,
                expected_invocation_authority_state=expected_invocation_authority_state,
                expected_recovery_claim_id=expected_recovery_claim_id,
            )
            if to_status == SessionStatus.INTERRUPTED:
                self.lifecycle_order.append("finalized")
            return result

        async def release_session_invocation(self, command):
            self.lifecycle_order.append("released")
            return await super().release_session_invocation(command)

    class BlockingFactory(EnvironmentFactory):
        def __init__(self) -> None:
            self.entered = asyncio.Event()

        async def create(
            self,
            request: EnvironmentFactoryRequest,
        ) -> EnvironmentFactoryResult:
            self.entered.set()
            await asyncio.Event().wait()
            raise AssertionError("Blocked factory unexpectedly resumed.")

    async def scenario() -> None:
        session_id = "sess_cancelled_pre_run_factory"
        store = OrderingStore()
        factory = BlockingFactory()
        provider = FakeProvider([])
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_environment_factory(
            EnvironmentSpec(name="dynamic"),
            factory,
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        run_task = asyncio.create_task(
            collect_events(
                app,
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "run")],
                ),
            )
        )
        await asyncio.wait_for(factory.entered.wait(), timeout=10)
        run_task.cancel("cancel pre-run factory")
        with pytest.raises(asyncio.CancelledError, match="cancel pre-run factory"):
            await run_task

        session = await store.load(session_id)
        assert session is not None
        assert session.status == SessionStatus.INTERRUPTED
        assert store.lifecycle_order == ["finalized", "released"]
        events = await store.load_events(session_id)
        interrupted = [event for event in events if event.type == EventType.SESSION_INTERRUPTED]
        assert len(interrupted) == 1
        assert interrupted[0].payload["abandoned"] is True
        assert provider.requests == []

    asyncio.run(scenario())


def test_cancelled_binding_does_not_repeat_deferred_factory_release() -> None:
    class BlockingBinding(WorkspaceBinding):
        def __init__(self) -> None:
            self.entered = asyncio.Event()

        async def bind(self, workspace, runner, **kwargs):  # type: ignore[no-untyped-def]
            del workspace, runner, kwargs
            self.entered.set()
            await asyncio.Event().wait()
            raise AssertionError("Blocked binding unexpectedly resumed.")

        async def finalize(self, bound, **kwargs):  # type: ignore[no-untyped-def]
            del bound, kwargs
            raise AssertionError("Unbound workspace must not be finalized.")

    class DeferredReleaseFactory(EnvironmentFactory):
        def __init__(self, binding: BlockingBinding) -> None:
            self.binding = binding
            self.release_calls = 0
            self.release_started = asyncio.Event()
            self.allow_release = asyncio.Event()

        async def create(
            self,
            request: EnvironmentFactoryRequest,
        ) -> EnvironmentFactoryResult:
            async def release(action: EnvironmentFactoryReleaseAction) -> None:
                assert action is EnvironmentFactoryReleaseAction.PRESERVE
                self.release_calls += 1
                self.release_started.set()
                await self.allow_release.wait()

            return EnvironmentFactoryResult(
                Environment(
                    EnvironmentSpec(name=request.environment_name),
                    binding=self.binding,
                ),
                release=release,
                release_timeout_s=0.01,
            )

    async def scenario() -> tuple[DeferredReleaseFactory, CayuApp]:
        session_id = "sess_cancelled_binding_deferred_release"
        binding = BlockingBinding()
        factory = DeferredReleaseFactory(binding)
        app = CayuApp(enable_logging=False)
        app.register_provider(FakeProvider([]), default=True)
        app.register_environment_factory(
            EnvironmentSpec(name="dynamic"),
            factory,
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        run_task = asyncio.create_task(
            collect_events(
                app,
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=[Message.text("user", "run")],
                ),
            )
        )
        await asyncio.wait_for(binding.entered.wait(), timeout=10)
        run_task.cancel("cancel during binding")
        assert run_task.cancelling() == 1
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await run_task
        assert run_task.cancelled()
        assert run_task.cancelling() == 1
        assert isinstance(exc_info.value.__cause__, TimeoutError)

        assert factory.release_started.is_set()
        assert factory.release_calls == 1
        assert session_id in app._environment_lifecycle._deferred_factory_cleanup_tasks

        factory.allow_release.set()
        assert await app.drain_environment_cleanups(timeout_s=_SETTLED_DRAIN_TIMEOUT_S) is True
        return factory, app

    factory, app = asyncio.run(scenario())
    assert factory.release_calls == 1
    assert app._environment_lifecycle._active_environment_setups == {}
    assert app._environment_lifecycle._pending_environment_owner_admissions == set()
    assert app._environment_lifecycle._deferred_factory_cleanup_tasks == {}


def test_render_initial_system_prompt_keeps_agent_and_workspace_provenance() -> None:
    rendered = render_initial_system_prompt(
        agent_system_prompt="  Be careful.  ",
        workspace_instructions=WorkspaceInstructions(
            content="  Use the repository test command.  ",
            sources=("AGENTS.md", "docs/runtime.md"),
        ),
    )

    assert rendered == (
        "[Agent instructions]\n"
        "Be careful.\n\n"
        "[Workspace instructions]\n"
        "Source: AGENTS.md, docs/runtime.md\n"
        "These instructions apply only to the active workspace. If they conflict "
        "with agent, tool, approval, sandbox, or secret policy, follow the "
        "higher-priority runtime policy.\n\n"
        "Use the repository test command."
    )


def test_environment_abort_waits_for_terminal_binding_finalize_quiescence() -> None:
    class BlockingFinalizeBinding(_RecordingWorkspaceBinding):
        def __init__(self) -> None:
            super().__init__()
            self.finalize_started = asyncio.Event()
            self.release_finalize = asyncio.Event()
            self.finalize_finished = False
            self.abandon_calls: list[BoundWorkspace] = []

        async def finalize(
            self,
            bound: BoundWorkspace,
            *,
            outcome: str | None = None,
            metadata: dict[str, Any] | None = None,
        ) -> WorkspaceSnapshot | None:
            self.finalize_started.set()
            await self.release_finalize.wait()
            self.finalize_finished = True
            return await super().finalize(bound, outcome=outcome, metadata=metadata)

        def abandon(self, bound: BoundWorkspace) -> None:
            assert self.finalize_finished
            self.abandon_calls.append(bound)

    async def run() -> tuple[list[Event], BlockingFinalizeBinding]:
        binding = BlockingFinalizeBinding()
        app = CayuApp(enable_logging=False)
        app.register_provider(
            _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})]),
            default=True,
        )
        app.register_environment(
            Environment(EnvironmentSpec(name="local"), binding=binding),
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        events_task = asyncio.create_task(
            _collect_events(
                app,
                RunRequest(
                    agent_name="assistant",
                    session_id="sess_binding_finalize_abort_race",
                    messages=[Message.text("user", "run")],
                ),
            )
        )
        await binding.finalize_started.wait()

        # `cleanup_started` is only an ownership claim. A concurrent abort must
        # leave the setup registered and must not abandon the bound workspace
        # until the terminal finalizer has actually returned.
        await app._environment_lifecycle.abort_environment_setup(
            session_id="sess_binding_finalize_abort_race",
            original_error=None,
        )
        assert binding.abandon_calls == []
        assert (
            "sess_binding_finalize_abort_race"
            in app._environment_lifecycle._active_environment_setups
        )

        binding.release_finalize.set()
        events = await events_task
        assert (
            "sess_binding_finalize_abort_race"
            not in app._environment_lifecycle._active_environment_setups
        )
        return events, binding

    events, binding = asyncio.run(run())
    assert events[-1].type == EventType.SESSION_COMPLETED
    assert len(binding.finalize_calls) == 1
    assert len(binding.abandon_calls) == 1
    assert binding.abandon_calls[0] is binding.finalize_calls[0]["bound"]


def test_lazy_environment_cleanup_sweep_rotates_failed_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RetainedCleanup:
        admission_settlement_task = None
        cleanup_ready_for_retry = (
            environment_lifecycle_module._ActiveEnvironmentSetup.cleanup_ready_for_retry
        )
        finalize_retry_failures = 0
        execution_profile = None
        invocation_context = None
        cleanup_started = True
        cleanup_finished = True
        cleanup_settlement_task = None

    async def run() -> list[str]:
        app = CayuApp(enable_logging=False)
        lifecycle = app._environment_lifecycle
        for index in range(
            environment_lifecycle_module._MAX_LAZY_ENVIRONMENT_CLEANUP_SETTLEMENTS + 1
        ):
            lifecycle._active_environment_setups[f"retained-{index}"] = RetainedCleanup()  # type: ignore[assignment]

        attempts: list[str] = []
        recoverable_session_id = (
            f"retained-{environment_lifecycle_module._MAX_LAZY_ENVIRONMENT_CLEANUP_SETTLEMENTS}"
        )

        async def settle_one(
            *,
            session_id: str,
            original_error: BaseException | None,
            allow_deferred_settlement: bool = False,
            execution_profile: Any = None,
            invocation_context: Any = None,
        ) -> None:
            del original_error
            assert allow_deferred_settlement
            attempts.append(session_id)
            if session_id == recoverable_session_id:
                del lifecycle._active_environment_setups[session_id]
                return
            raise RuntimeError("cleanup remains unavailable")

        monkeypatch.setattr(lifecycle, "abort_environment_setup", settle_one)
        await lifecycle._settle_retained_environment_cleanups()
        assert recoverable_session_id not in attempts
        await lifecycle._settle_retained_environment_cleanups()
        assert recoverable_session_id not in lifecycle._active_environment_setups
        return attempts

    attempts = asyncio.run(run())
    recoverable_session_id = (
        f"retained-{environment_lifecycle_module._MAX_LAZY_ENVIRONMENT_CLEANUP_SETTLEMENTS}"
    )
    assert recoverable_session_id in attempts


def test_lazy_environment_cleanup_does_not_await_unresolved_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RetainedCleanup:
        admission_settlement_task = None
        cleanup_ready_for_retry = (
            environment_lifecycle_module._ActiveEnvironmentSetup.cleanup_ready_for_retry
        )
        finalize_retry_failures = 0
        execution_profile = None
        invocation_context = None
        cleanup_started = True
        cleanup_finished = True
        cleanup_settlement_task = None

    async def run() -> tuple[list[str], int]:
        app = CayuApp(enable_logging=False)
        lifecycle = app._environment_lifecycle
        blocked_owner = RetainedCleanup()
        recoverable_owner = RetainedCleanup()
        lifecycle._active_environment_setups["blocked"] = blocked_owner  # type: ignore[assignment]
        lifecycle._active_environment_setups["recoverable"] = recoverable_owner  # type: ignore[assignment]
        release_blocked = asyncio.Event()
        attempts: list[str] = []

        async def settle_one(
            *,
            session_id: str,
            original_error: BaseException | None,
            allow_deferred_settlement: bool = False,
            execution_profile: Any = None,
            invocation_context: Any = None,
        ) -> None:
            del original_error, execution_profile, invocation_context
            assert allow_deferred_settlement
            attempts.append(session_id)
            if session_id == "blocked":
                await release_blocked.wait()
            del lifecycle._active_environment_setups[session_id]

        monkeypatch.setattr(lifecycle, "abort_environment_setup", settle_one)
        await asyncio.wait_for(
            lifecycle._settle_retained_environment_cleanups(),
            timeout=1,
        )
        assert "recoverable" not in lifecycle._active_environment_setups
        assert lifecycle._active_environment_setups["blocked"] is blocked_owner
        assert blocked_owner.cleanup_settlement_task is not None
        assert not blocked_owner.cleanup_settlement_task.done()
        assert attempts.count("blocked") == 1

        # Polling an already dispatched owner must neither duplicate nor cancel it.
        await lifecycle._settle_retained_environment_cleanups()
        assert attempts.count("blocked") == 1
        assert not blocked_owner.cleanup_settlement_task.done()

        release_blocked.set()
        await blocked_owner.cleanup_settlement_task
        assert "blocked" not in lifecycle._active_environment_setups
        return attempts, attempts.count("blocked")

    attempts, blocked_attempts = asyncio.run(run())
    assert attempts == ["blocked", "recoverable"]
    assert blocked_attempts == 1


def test_lazy_environment_cleanup_bounds_unresolved_settlement_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RetainedCleanup:
        admission_settlement_task = None
        cleanup_ready_for_retry = (
            environment_lifecycle_module._ActiveEnvironmentSetup.cleanup_ready_for_retry
        )
        finalize_retry_failures = 0
        execution_profile = None
        invocation_context = None
        cleanup_started = True
        cleanup_finished = True
        cleanup_settlement_task = None

    async def run() -> tuple[int, int]:
        app = CayuApp(enable_logging=False)
        lifecycle = app._environment_lifecycle
        owner_count = environment_lifecycle_module._MAX_LAZY_ENVIRONMENT_CLEANUP_SETTLEMENTS + 3
        for index in range(owner_count):
            lifecycle._active_environment_setups[f"blocked-{index}"] = RetainedCleanup()  # type: ignore[assignment]
        release = asyncio.Event()
        attempts: list[str] = []

        async def settle_one(
            *,
            session_id: str,
            original_error: BaseException | None,
            allow_deferred_settlement: bool = False,
            execution_profile: Any = None,
            invocation_context: Any = None,
        ) -> None:
            del original_error, execution_profile, invocation_context
            assert allow_deferred_settlement
            attempts.append(session_id)
            await release.wait()

        monkeypatch.setattr(lifecycle, "abort_environment_setup", settle_one)
        await lifecycle._settle_retained_environment_cleanups()
        await lifecycle._settle_retained_environment_cleanups()
        pending = sum(
            owner.cleanup_settlement_task is not None and not owner.cleanup_settlement_task.done()
            for owner in lifecycle._active_environment_setups.values()
        )
        release.set()
        await asyncio.gather(
            *(
                owner.cleanup_settlement_task
                for owner in lifecycle._active_environment_setups.values()
                if owner.cleanup_settlement_task is not None
            )
        )
        return len(attempts), pending

    attempts, pending = asyncio.run(run())
    expected = environment_lifecycle_module._MAX_LAZY_ENVIRONMENT_CLEANUP_SETTLEMENTS
    assert attempts == expected
    assert pending == expected


def test_lazy_cleanup_retries_internal_cancellation_from_prior_event_loop() -> None:
    class RetainedCleanup:
        admission_settlement_task = None
        cleanup_ready_for_retry = (
            environment_lifecycle_module._ActiveEnvironmentSetup.cleanup_ready_for_retry
        )
        finalize_retry_failures = 0
        execution_profile = None
        invocation_context = None
        cleanup_started = True
        cleanup_finished = True
        cleanup_settlement_task = None

    app = CayuApp(enable_logging=False)
    lifecycle = app._environment_lifecycle
    retained = RetainedCleanup()
    lifecycle._active_environment_setups["prior-loop"] = retained  # type: ignore[assignment]
    attempts = 0

    async def settle_one(
        *,
        session_id: str,
        original_error: BaseException | None,
        allow_deferred_settlement: bool = False,
        execution_profile: Any = None,
        invocation_context: Any = None,
    ) -> None:
        nonlocal attempts
        del original_error, execution_profile, invocation_context
        assert session_id == "prior-loop"
        assert allow_deferred_settlement
        attempts += 1
        if attempts == 1:
            await asyncio.Event().wait()
        del lifecycle._active_environment_setups[session_id]

    lifecycle.abort_environment_setup = settle_one  # type: ignore[method-assign]
    asyncio.run(lifecycle._settle_retained_environment_cleanups())
    assert retained.cleanup_settlement_task is not None
    assert retained.cleanup_settlement_task.done()

    # The next loop harvests shutdown cancellation as internal state and
    # retries the exact owner instead of cancelling this unrelated caller.
    asyncio.run(lifecycle._settle_retained_environment_cleanups())

    assert attempts == 2
    assert "prior-loop" not in lifecycle._active_environment_setups


def test_lazy_cleanup_child_cancellation_does_not_cancel_unrelated_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RetainedCleanup:
        admission_settlement_task = None
        cleanup_ready_for_retry = (
            environment_lifecycle_module._ActiveEnvironmentSetup.cleanup_ready_for_retry
        )
        finalize_retry_failures = 0
        execution_profile = None
        invocation_context = None
        cleanup_started = True
        cleanup_finished = True
        cleanup_settlement_task = None

    async def run() -> tuple[list[Event], list[Event], asyncio.Task[Any], int]:
        app = CayuApp(enable_logging=False)
        app.register_provider(
            _FakeProvider(
                [
                    [ModelStreamEvent.completed({"finish_reason": "stop"})],
                    [ModelStreamEvent.completed({"finish_reason": "stop"})],
                ]
            ),
            default=True,
        )
        app.register_environment(
            Environment(EnvironmentSpec(name="unrelated")),
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        lifecycle = app._environment_lifecycle
        retained = RetainedCleanup()
        lifecycle._active_environment_setups["cancelled-cleanup-owner"] = retained  # type: ignore[assignment]
        attempts = 0
        settlement_task: asyncio.Task[Any] | None = None
        allow_retry_completion = asyncio.Event()
        original_abort = lifecycle.abort_environment_setup

        async def settle_one(
            *,
            session_id: str,
            original_error: BaseException | None,
            allow_deferred_settlement: bool = False,
            execution_profile: Any = None,
            invocation_context: Any = None,
        ) -> None:
            nonlocal attempts, settlement_task
            if session_id != "cancelled-cleanup-owner":
                await original_abort(
                    session_id=session_id,
                    original_error=original_error,
                    allow_deferred_settlement=allow_deferred_settlement,
                    execution_profile=execution_profile,
                    invocation_context=invocation_context,
                )
                return
            assert allow_deferred_settlement
            attempts += 1
            if attempts == 1:
                current = asyncio.current_task()
                assert current is not None
                settlement_task = current
                child = asyncio.create_task(asyncio.Event().wait())
                await asyncio.sleep(0)
                child.cancel("old cleanup child cancelled")
                await child
            await allow_retry_completion.wait()
            del lifecycle._active_environment_setups[session_id]

        monkeypatch.setattr(lifecycle, "abort_environment_setup", settle_one)
        first_admission = asyncio.create_task(
            _collect_events(
                app,
                RunRequest(
                    agent_name="assistant",
                    session_id="unrelated-first",
                    messages=[Message.text("user", "continue")],
                ),
            )
        )
        first_events = await asyncio.wait_for(first_admission, timeout=10)
        assert first_events[-1].type == EventType.SESSION_COMPLETED
        assert first_admission.cancelling() == 0
        assert not first_admission.cancelled()
        assert "cancelled-cleanup-owner" in lifecycle._active_environment_setups
        assert settlement_task is not None
        assert settlement_task.done()
        assert settlement_task.cancelling() == 0
        assert not settlement_task.cancelled()
        assert attempts == 2
        retry_task = retained.cleanup_settlement_task
        assert retry_task is not None
        assert not retry_task.done()

        allow_retry_completion.set()
        second_admission = asyncio.create_task(
            _collect_events(
                app,
                RunRequest(
                    agent_name="assistant",
                    session_id="unrelated-second",
                    messages=[Message.text("user", "continue")],
                ),
            )
        )
        second_events = await asyncio.wait_for(second_admission, timeout=10)
        assert second_events[-1].type == EventType.SESSION_COMPLETED
        assert second_admission.cancelling() == 0
        assert not second_admission.cancelled()
        assert "cancelled-cleanup-owner" not in lifecycle._active_environment_setups
        return first_events, second_events, settlement_task, attempts

    first_events, second_events, settlement_task, attempts = asyncio.run(run())
    assert first_events[-1].type == EventType.SESSION_COMPLETED
    assert second_events[-1].type == EventType.SESSION_COMPLETED
    assert settlement_task.done()
    assert not settlement_task.cancelled()
    assert attempts == 2


def test_unresolved_lazy_cleanup_does_not_block_unrelated_environment_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RetainedCleanup:
        admission_settlement_task = None
        cleanup_ready_for_retry = (
            environment_lifecycle_module._ActiveEnvironmentSetup.cleanup_ready_for_retry
        )
        finalize_retry_failures = 0
        execution_profile = None
        invocation_context = None
        cleanup_started = True
        cleanup_finished = True
        cleanup_settlement_task = None

    async def run() -> tuple[list[Event], int]:
        app = CayuApp(enable_logging=False)
        app.register_provider(
            _FakeProvider([[ModelStreamEvent.completed({"finish_reason": "stop"})]]),
            default=True,
        )
        app.register_environment(
            Environment(EnvironmentSpec(name="unrelated")),
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        lifecycle = app._environment_lifecycle
        retained = RetainedCleanup()
        lifecycle._active_environment_setups["blocked-owner"] = retained  # type: ignore[assignment]
        release = asyncio.Event()
        attempts = 0
        original_abort = lifecycle.abort_environment_setup

        async def settle_one(
            *,
            session_id: str,
            original_error: BaseException | None,
            allow_deferred_settlement: bool = False,
            execution_profile: Any = None,
            invocation_context: Any = None,
        ) -> None:
            nonlocal attempts
            if session_id != "blocked-owner":
                await original_abort(
                    session_id=session_id,
                    original_error=original_error,
                    allow_deferred_settlement=allow_deferred_settlement,
                    execution_profile=execution_profile,
                    invocation_context=invocation_context,
                )
                return
            assert allow_deferred_settlement
            attempts += 1
            await release.wait()
            del lifecycle._active_environment_setups[session_id]

        monkeypatch.setattr(lifecycle, "abort_environment_setup", settle_one)
        events = await asyncio.wait_for(
            _collect_events(
                app,
                RunRequest(
                    agent_name="assistant",
                    session_id="unrelated-session",
                    messages=[Message.text("user", "continue")],
                ),
            ),
            timeout=10,
        )
        assert events[-1].type == EventType.SESSION_COMPLETED
        assert retained.cleanup_settlement_task is not None
        assert not retained.cleanup_settlement_task.done()
        assert attempts == 1

        release.set()
        await retained.cleanup_settlement_task
        return events, attempts

    events, attempts = asyncio.run(run())
    assert events[-1].type == EventType.SESSION_COMPLETED
    assert attempts == 1


def test_environment_owner_capacity_fails_before_binding_mutation() -> None:
    class RetainedOwner:
        cleanup_finished = False
        admission_settlement_task = None
        cleanup_ready_for_retry = (
            environment_lifecycle_module._ActiveEnvironmentSetup.cleanup_ready_for_retry
        )
        finalize_retry_failures = 0
        cleanup_started = False
        cleanup_settlement_task = None

    class RecordingBinding(WorkspaceBinding):
        def __init__(self) -> None:
            self.bind_calls = 0

        async def bind(self, workspace, runner, **kwargs):  # type: ignore[no-untyped-def]
            del workspace, runner, kwargs
            self.bind_calls += 1
            return BoundWorkspace()

        async def finalize(self, bound, **kwargs):  # type: ignore[no-untyped-def]
            del bound, kwargs
            return None

    async def run() -> tuple[list[Event], RecordingBinding, CayuApp]:
        binding = RecordingBinding()
        app = CayuApp(
            enable_logging=False,
            config=CayuConfig(operations=OperationsConfig(max_environment_lifecycle_owners=1)),
        )
        app.register_provider(
            _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})]),
            default=True,
        )
        app.register_environment(
            Environment(EnvironmentSpec(name="local"), binding=binding),
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        app._environment_lifecycle._active_environment_setups["retained"] = RetainedOwner()  # type: ignore[assignment]
        events = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="capacity-refused",
                messages=[Message.text("user", "run")],
            ),
        )
        return events, binding, app

    events, binding, app = asyncio.run(run())

    assert events[-1].type == EventType.SESSION_FAILED
    assert "EnvironmentCapacityError" in str(events[-1].payload)
    assert binding.bind_calls == 0
    assert app._environment_lifecycle._pending_environment_owner_admissions == set()


def test_environment_owner_capacity_deduplicates_one_transferred_session() -> None:
    class RetainedOwner:
        cleanup_finished = False
        admission_settlement_task = None
        cleanup_ready_for_retry = (
            environment_lifecycle_module._ActiveEnvironmentSetup.cleanup_ready_for_retry
        )
        finalize_retry_failures = 0
        cleanup_started = True
        cleanup_settlement_task = None

    app = CayuApp(
        enable_logging=False,
        config=CayuConfig(operations=OperationsConfig(max_environment_lifecycle_owners=2)),
    )
    lifecycle = app._environment_lifecycle
    lifecycle._active_environment_setups["transferred"] = RetainedOwner()  # type: ignore[assignment]
    lifecycle._pending_environment_owner_admissions.add("transferred")

    lifecycle._reserve_environment_owner_admission("contender")

    assert lifecycle._pending_environment_owner_admissions == {
        "transferred",
        "contender",
    }


def test_deferred_factory_failure_retains_capacity_until_cleanup_settles() -> None:
    class DeferredFailureFactory(EnvironmentFactory):
        def __init__(self) -> None:
            self.calls = 0
            self.release = asyncio.Event()

        async def create(
            self,
            request: EnvironmentFactoryRequest,
        ) -> EnvironmentFactoryResult:
            self.calls += 1
            if self.calls > 1:
                return EnvironmentFactoryResult(
                    Environment(EnvironmentSpec(name=request.environment_name))
                )

            async def settle() -> None:
                await self.release.wait()

            settlement_task = asyncio.create_task(
                settle(),
                name=f"deferred-factory-cleanup-{request.session_id}",
            )
            error = RuntimeError("factory failed with deferred cleanup")
            attach_environment_factory_cleanup_settlement_task(
                error,
                settlement_task,
            )
            raise error

    async def run() -> tuple[
        list[Event],
        list[Event],
        list[Event],
        DeferredFailureFactory,
        CayuApp,
    ]:
        factory = DeferredFailureFactory()
        app = CayuApp(
            enable_logging=False,
            config=CayuConfig(operations=OperationsConfig(max_environment_lifecycle_owners=1)),
        )
        app.register_provider(
            _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})]),
            default=True,
        )
        app.register_environment_factory(
            EnvironmentSpec(name="dynamic"),
            factory,
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        first = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="deferred-owner",
                messages=[Message.text("user", "run")],
            ),
        )
        second = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="capacity-contender",
                messages=[Message.text("user", "run")],
            ),
        )
        assert factory.calls == 1
        assert "deferred-owner" in app._environment_lifecycle._pending_environment_owner_admissions
        assert "deferred-owner" in app._environment_lifecycle._deferred_factory_cleanup_tasks

        factory.release.set()
        assert await app.drain_environment_cleanups(timeout_s=_SETTLED_DRAIN_TIMEOUT_S) is True
        with pytest.raises(RuntimeError, match="authoritative initial transcript"):
            _ = [
                event
                async for event in app.resume(
                    ResumeRequest(
                        session_id="deferred-owner",
                        messages=[Message.text("user", "continue after cleanup")],
                    )
                )
            ]
        continuation = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="deferred-owner-retry",
                messages=[Message.text("user", "retry after cleanup")],
            ),
        )
        return first, second, continuation, factory, app

    first, second, continuation, factory, app = asyncio.run(run())

    assert first[-1].type == EventType.SESSION_FAILED
    assert second[-1].type == EventType.SESSION_FAILED
    assert "EnvironmentCapacityError" in str(second[-1].payload)
    assert continuation[-1].type == EventType.SESSION_COMPLETED
    assert factory.calls == 2
    assert app._environment_lifecycle._pending_environment_owner_admissions == set()
    assert app._environment_lifecycle._deferred_factory_cleanup_tasks == {}


def test_explicit_drain_retries_same_failed_factory_cleanup_owner() -> None:
    class RecoverableCleanupFactory(EnvironmentFactory):
        def __init__(self) -> None:
            self.create_calls = 0
            self.cleanup_calls = 0
            self.allow_cleanup = False

        def cleanup_attempt(self) -> asyncio.Task[None]:
            async def cleanup() -> None:
                self.cleanup_calls += 1
                if not self.allow_cleanup:
                    raise PermissionError("provider cleanup denied")

            return asyncio.create_task(cleanup())

        async def create(
            self,
            request: EnvironmentFactoryRequest,
        ) -> EnvironmentFactoryResult:
            self.create_calls += 1
            if self.create_calls > 1:
                return EnvironmentFactoryResult(
                    Environment(EnvironmentSpec(name=request.environment_name))
                )
            cleanup_task = self.cleanup_attempt()
            register_environment_factory_cleanup_retry(
                cleanup_task,
                self.cleanup_attempt,
            )
            error = RuntimeError("factory failed with recoverable cleanup owner")
            attach_environment_factory_cleanup_settlement_task(error, cleanup_task)
            raise error

    async def run() -> tuple[
        list[Event],
        list[Event],
        list[Event],
        RecoverableCleanupFactory,
        CayuApp,
    ]:
        factory = RecoverableCleanupFactory()
        app = CayuApp(
            enable_logging=False,
            config=CayuConfig(operations=OperationsConfig(max_environment_lifecycle_owners=1)),
        )
        app.register_provider(
            _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})]),
            default=True,
        )
        app.register_environment_factory(
            EnvironmentSpec(name="dynamic"),
            factory,
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        first = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="recoverable-cleanup-owner",
                messages=[Message.text("user", "run")],
            ),
        )
        assert await app.drain_environment_cleanups(timeout_s=0.2) is False
        assert factory.cleanup_calls == 2
        assert (
            "recoverable-cleanup-owner"
            in app._environment_lifecycle._pending_environment_owner_admissions
        )

        contender = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="capacity-contender",
                messages=[Message.text("user", "run")],
            ),
        )
        factory.allow_cleanup = True
        assert await app.drain_environment_cleanups(timeout_s=_SETTLED_DRAIN_TIMEOUT_S) is True
        with pytest.raises(RuntimeError, match="authoritative initial transcript"):
            _ = [
                event
                async for event in app.resume(
                    ResumeRequest(
                        session_id="recoverable-cleanup-owner",
                        messages=[Message.text("user", "continue after recovery")],
                    )
                )
            ]
        continuation = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="recoverable-cleanup-owner-retry",
                messages=[Message.text("user", "retry after recovery")],
            ),
        )
        return first, contender, continuation, factory, app

    first, contender, continuation, factory, app = asyncio.run(run())

    assert first[-1].type == EventType.SESSION_FAILED
    assert contender[-1].type == EventType.SESSION_FAILED
    assert "EnvironmentCapacityError" in str(contender[-1].payload)
    assert continuation[-1].type == EventType.SESSION_COMPLETED
    assert factory.cleanup_calls == 3
    assert factory.create_calls == 2
    assert app._environment_lifecycle._pending_environment_owner_admissions == set()
    assert app._environment_lifecycle._deferred_factory_cleanup_tasks == {}


def test_grouped_factory_leaf_cleanups_retain_capacity_until_all_settle() -> None:
    class GroupedCleanupFactory(EnvironmentFactory):
        def __init__(self) -> None:
            self.calls = 0
            self.entered = asyncio.Event()
            self.allow_first_cleanup = asyncio.Event()
            self.allow_second_cleanup = asyncio.Event()
            self.first_cleanup_finished = asyncio.Event()

        async def create(
            self,
            request: EnvironmentFactoryRequest,
        ) -> EnvironmentFactoryResult:
            self.calls += 1
            if self.calls > 1:
                return EnvironmentFactoryResult(
                    Environment(EnvironmentSpec(name=request.environment_name))
                )
            self.entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as cancellation:

                async def settle_first() -> None:
                    await self.allow_first_cleanup.wait()
                    self.first_cleanup_finished.set()

                async def settle_second() -> None:
                    await self.allow_second_cleanup.wait()

                first_error = RuntimeError("first grouped cleanup remains active")
                attach_environment_factory_cleanup_settlement_task(
                    first_error,
                    asyncio.create_task(settle_first()),
                )
                second_error = RuntimeError("second grouped cleanup remains active")
                attach_environment_factory_cleanup_settlement_task(
                    second_error,
                    asyncio.create_task(settle_second()),
                )
                raise BaseExceptionGroup(
                    "factory cancellation cleanup",
                    [
                        first_error,
                        BaseExceptionGroup(
                            "nested cleanup",
                            [second_error, cancellation],
                        ),
                    ],
                ) from None

    async def run() -> tuple[list[Event], list[Event], GroupedCleanupFactory, CayuApp]:
        factory = GroupedCleanupFactory()
        app = CayuApp(
            enable_logging=False,
            config=CayuConfig(operations=OperationsConfig(max_environment_lifecycle_owners=1)),
        )
        app.register_provider(
            _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})]),
            default=True,
        )
        app.register_environment_factory(
            EnvironmentSpec(name="dynamic"),
            factory,
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        first_task = asyncio.create_task(
            _collect_events(
                app,
                RunRequest(
                    agent_name="assistant",
                    session_id="grouped-cleanup-owner",
                    messages=[Message.text("user", "run")],
                ),
            )
        )
        await factory.entered.wait()
        first_task.cancel("cancel grouped factory")
        with pytest.raises(BaseExceptionGroup):
            await first_task
        # The grouped failure retains the delivered request as an explicit
        # leaf without erasing the task's authenticated cancellation state.
        assert first_task.cancelling() == 1
        assert not first_task.cancelled()

        blocked_before = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="grouped-cleanup-contender-before",
                messages=[Message.text("user", "run")],
            ),
        )
        assert factory.calls == 1

        factory.allow_first_cleanup.set()
        await factory.first_cleanup_finished.wait()
        assert await app.drain_environment_cleanups(timeout_s=0.02) is False
        blocked_between = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="grouped-cleanup-contender-between",
                messages=[Message.text("user", "run")],
            ),
        )
        assert factory.calls == 1

        factory.allow_second_cleanup.set()
        assert await app.drain_environment_cleanups(timeout_s=_SETTLED_DRAIN_TIMEOUT_S) is True
        completed = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="grouped-cleanup-contender-after",
                messages=[Message.text("user", "run")],
            ),
        )
        assert completed[-1].type is EventType.SESSION_COMPLETED
        return blocked_before, blocked_between, factory, app

    blocked_before, blocked_between, factory, app = asyncio.run(run())
    assert blocked_before[-1].type is EventType.SESSION_FAILED
    assert blocked_between[-1].type is EventType.SESSION_FAILED
    assert "EnvironmentCapacityError" in str(blocked_before[-1].payload)
    assert "EnvironmentCapacityError" in str(blocked_between[-1].payload)
    assert factory.calls == 2
    assert app._environment_lifecycle._pending_environment_owner_admissions == set()
    assert app._environment_lifecycle._deferred_factory_cleanup_tasks == {}


@pytest.mark.parametrize("bind_delegate", ["direct", "create_task", "wait_for", "detached"])
@pytest.mark.parametrize("release_times_out", [False, True])
def test_failed_sync_bind_reserves_target_until_factory_release_settles(
    tmp_path,
    release_times_out: bool,
    bind_delegate: str,
) -> None:
    source_root = tmp_path / "source"
    contender_root = tmp_path / "contender"
    target_root = tmp_path / "target"
    source_root.mkdir()
    contender_root.mkdir()
    target_root.mkdir()
    (source_root / "source.txt").write_text("source", encoding="utf-8")
    (contender_root / "contender.txt").write_text("contender", encoding="utf-8")
    source = LocalWorkspace(source_root, workspace_id="source")
    contender_source = LocalWorkspace(contender_root, workspace_id="contender")
    target = LocalWorkspace(target_root, workspace_id="target")
    source_listing_started = asyncio.Event()
    allow_source_listing = asyncio.Event()

    class FailingSource(LocalWorkspace):
        async def list(self, pattern="**/*", *, limit=None):  # type: ignore[no-untyped-def]
            del pattern, limit
            source_listing_started.set()
            await allow_source_listing.wait()
            raise RuntimeError("source listing failed")

    failing_source = FailingSource(source_root, workspace_id="failing-source")
    binding_calls = 0

    class TrackingSyncBinding(SyncBinding):
        async def bind(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            nonlocal binding_calls
            binding_calls += 1
            base_bind = super().bind(*args, **kwargs)
            if bind_delegate == "create_task":
                return await asyncio.create_task(base_bind)
            if bind_delegate == "wait_for":
                return await asyncio.wait_for(base_bind, timeout=1)
            if bind_delegate == "detached":
                detached_bind = asyncio.create_task(base_bind)
                await source_listing_started.wait()
                assert not detached_bind.done()
                raise RuntimeError("override exited while delegated bind was active")
            return await base_bind

    class BlockingReleaseFactory(EnvironmentFactory):
        def __init__(self) -> None:
            self.release_started = asyncio.Event()
            self.allow_release = asyncio.Event()

        async def create(
            self,
            request: EnvironmentFactoryRequest,
        ) -> EnvironmentFactoryResult:
            def target_plan(_context):  # type: ignore[no-untyped-def]
                return SyncTargetWorkspacePlan(workspace=target)

            async def release(action: EnvironmentFactoryReleaseAction) -> None:
                assert action is EnvironmentFactoryReleaseAction.PRESERVE
                self.release_started.set()
                await self.allow_release.wait()

            return EnvironmentFactoryResult(
                Environment(
                    EnvironmentSpec(name=request.environment_name),
                    workspace=failing_source,
                    binding=TrackingSyncBinding(target_workspace_plan_factory=target_plan),
                ),
                release=release,
                release_timeout_s=0.01 if release_times_out else 1,
            )

    async def run() -> tuple[list[Event], BoundWorkspace]:
        factory = BlockingReleaseFactory()
        app = CayuApp(enable_logging=False)
        app.register_provider(
            _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})]),
            default=True,
        )
        app.register_environment_factory(
            EnvironmentSpec(name="dynamic"),
            factory,
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        failed_run = asyncio.create_task(
            _collect_events(
                app,
                RunRequest(
                    agent_name="assistant",
                    session_id="failed-sync-bind",
                    messages=[Message.text("user", "run")],
                ),
            )
        )
        await source_listing_started.wait()
        if bind_delegate == "detached":
            assert not factory.release_started.is_set()
        allow_source_listing.set()
        await factory.release_started.wait()
        events: list[Event] | None = None
        deferred_settlement: asyncio.Task[None] | None = None
        if release_times_out:
            events = await failed_run
            assert "failed-sync-bind" in (
                app._environment_lifecycle._deferred_factory_cleanup_tasks
            )
            deferred_settlement = app._environment_lifecycle._deferred_factory_cleanup_tasks[
                "failed-sync-bind"
            ]
            deferred_settlement.cancel("stop waiting for failed bind cleanup")

        contender = SyncBinding(target_workspace=target)
        with pytest.raises(ValueError, match="target workspace.*already bound"):
            await contender.bind(
                contender_source,
                None,
                session_id="blocked-contender",
            )

        factory.allow_release.set()
        if events is None:
            events = await failed_run
        else:
            assert await app.drain_environment_cleanups(timeout_s=_SETTLED_DRAIN_TIMEOUT_S) is True
            assert deferred_settlement is not None
            assert deferred_settlement.done()
            assert not deferred_settlement.cancelled()
            assert deferred_settlement.cancelling() == 0
        rebound = await contender.bind(source, None, session_id="admitted-contender")
        contender.abandon(rebound)
        return events, rebound

    events, rebound = asyncio.run(run())

    assert events[-1].type is EventType.SESSION_FAILED
    if bind_delegate == "detached":
        assert "delegated base bind both failed" in events[-1].payload["error"]
    else:
        assert events[-1].payload["error"] == "source listing failed"
    assert binding_calls == 1
    assert rebound.workspace is target


@pytest.mark.parametrize("override_mode", ["raise", "replace"])
def test_failed_sync_bind_override_after_super_retains_factory_cleanup_ownership(
    tmp_path,
    override_mode: str,
) -> None:
    source_root = tmp_path / "source"
    contender_root = tmp_path / "contender"
    target_root = tmp_path / "target"
    source_root.mkdir()
    contender_root.mkdir()
    target_root.mkdir()
    (source_root / "source.txt").write_text("source", encoding="utf-8")
    source = LocalWorkspace(source_root, workspace_id="source")
    contender_source = LocalWorkspace(contender_root, workspace_id="contender")
    target = LocalWorkspace(target_root, workspace_id="target")

    class RejectingSyncBinding(SyncBinding):
        async def bind(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            bound = await super().bind(*args, **kwargs)
            if override_mode == "raise":
                raise RuntimeError("override rejected completed bind")
            return BoundWorkspace(
                workspace=bound.workspace,
                source_workspace=bound.source_workspace,
                runner=bound.runner,
                path=bound.path,
                metadata=bound.metadata,
                snapshot=bound.snapshot,
            )

    class BlockingReleaseFactory(EnvironmentFactory):
        def __init__(self) -> None:
            self.release_started = asyncio.Event()
            self.allow_release = asyncio.Event()

        async def create(
            self,
            request: EnvironmentFactoryRequest,
        ) -> EnvironmentFactoryResult:
            async def release(action: EnvironmentFactoryReleaseAction) -> None:
                assert action is EnvironmentFactoryReleaseAction.PRESERVE
                self.release_started.set()
                await self.allow_release.wait()

            return EnvironmentFactoryResult(
                Environment(
                    EnvironmentSpec(name=request.environment_name),
                    workspace=source,
                    binding=RejectingSyncBinding(target_workspace=target),
                ),
                release=release,
            )

    async def run() -> list[Event]:
        factory = BlockingReleaseFactory()
        app = CayuApp(enable_logging=False)
        app.register_provider(
            _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})]),
            default=True,
        )
        app.register_environment_factory(
            EnvironmentSpec(name="dynamic"),
            factory,
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        failed_run = asyncio.create_task(
            _collect_events(
                app,
                RunRequest(
                    agent_name="assistant",
                    session_id=f"post-super-bind-{override_mode}",
                    messages=[Message.text("user", "run")],
                ),
            )
        )
        await factory.release_started.wait()
        contender = SyncBinding(target_workspace=target)
        with pytest.raises(ValueError, match="target workspace.*already bound"):
            await contender.bind(
                contender_source,
                None,
                session_id="blocked-contender",
            )

        factory.allow_release.set()
        events = await failed_run
        rebound = await contender.bind(
            contender_source,
            None,
            session_id="admitted-contender",
        )
        contender.abandon(rebound)
        return events

    events = asyncio.run(run())

    assert events[-1].type is EventType.SESSION_FAILED
    expected_error = (
        "override rejected completed bind"
        if override_mode == "raise"
        else "SyncBinding override returned a different admitted bind generation."
    )
    assert events[-1].payload["error"] == expected_error


def test_failed_sync_bind_does_not_repeat_terminal_factory_release(tmp_path) -> None:
    source_root = tmp_path / "source"
    contender_root = tmp_path / "contender"
    target_root = tmp_path / "target"
    source_root.mkdir()
    contender_root.mkdir()
    target_root.mkdir()
    contender_source = LocalWorkspace(contender_root, workspace_id="contender")
    target = LocalWorkspace(target_root, workspace_id="target")

    class FailingSource(LocalWorkspace):
        async def list(self, pattern="**/*", *, limit=None):  # type: ignore[no-untyped-def]
            del pattern, limit
            raise RuntimeError("source listing failed")

    failing_source = FailingSource(source_root, workspace_id="failing-source")

    class TerminalReleaseFactory(EnvironmentFactory):
        def __init__(self) -> None:
            self.release_calls = 0

        async def create(
            self,
            request: EnvironmentFactoryRequest,
        ) -> EnvironmentFactoryResult:
            def target_plan(_context):  # type: ignore[no-untyped-def]
                return SyncTargetWorkspacePlan(workspace=target)

            async def release(action: EnvironmentFactoryReleaseAction) -> None:
                assert action is EnvironmentFactoryReleaseAction.PRESERVE
                self.release_calls += 1
                raise PermissionError("factory release failed terminally")

            return EnvironmentFactoryResult(
                Environment(
                    EnvironmentSpec(name=request.environment_name),
                    workspace=failing_source,
                    binding=SyncBinding(target_workspace_plan_factory=target_plan),
                ),
                release=release,
            )

    async def run() -> tuple[list[Event], TerminalReleaseFactory, CayuApp]:
        factory = TerminalReleaseFactory()
        app = CayuApp(enable_logging=False)
        app.register_provider(
            _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})]),
            default=True,
        )
        app.register_environment_factory(
            EnvironmentSpec(name="dynamic"),
            factory,
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        events = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="terminal-release-failure",
                messages=[Message.text("user", "run")],
            ),
        )
        contender = SyncBinding(target_workspace=target)
        with pytest.raises(ValueError, match="target workspace.*already bound"):
            await contender.bind(
                contender_source,
                None,
                session_id="blocked-before-drain",
            )

        assert await app.drain_environment_cleanups(timeout_s=0.2) is False
        assert await app.drain_environment_cleanups(timeout_s=0.2) is False
        with pytest.raises(ValueError, match="target workspace.*already bound"):
            await contender.bind(
                contender_source,
                None,
                session_id="blocked-after-drain",
            )
        return events, factory, app

    events, factory, app = asyncio.run(run())

    assert events[-1].type is EventType.SESSION_FAILED
    assert factory.release_calls == 1
    assert "terminal-release-failure" in (
        app._environment_lifecycle._deferred_factory_cleanup_tasks
    )


@pytest.mark.parametrize("cancel_successor", [False, True])
def test_failed_sync_bind_retries_release_successor_without_repeating_callback(
    tmp_path,
    cancel_successor: bool,
) -> None:
    source_root = tmp_path / "source"
    contender_root = tmp_path / "contender"
    target_root = tmp_path / "target"
    source_root.mkdir()
    contender_root.mkdir()
    target_root.mkdir()
    contender_source = LocalWorkspace(contender_root, workspace_id="contender")
    target = LocalWorkspace(target_root, workspace_id="target")

    class FailingSource(LocalWorkspace):
        async def list(self, pattern="**/*", *, limit=None):  # type: ignore[no-untyped-def]
            del pattern, limit
            raise RuntimeError("source listing failed")

    failing_source = FailingSource(source_root, workspace_id="failing-source")

    class SuccessorReleaseFactory(EnvironmentFactory):
        def __init__(self) -> None:
            self.release_calls = 0
            self.cleanup_calls = 0
            self.allow_cleanup = False

        def cleanup_attempt(self) -> asyncio.Task[None]:
            async def cleanup() -> None:
                self.cleanup_calls += 1
                if not self.allow_cleanup:
                    if cancel_successor:
                        current = asyncio.current_task()
                        assert current is not None
                        current.cancel("cancel successor cleanup")
                        await asyncio.sleep(0)
                    raise PermissionError("successor cleanup failed")

            task = asyncio.create_task(cleanup())
            register_environment_factory_cleanup_retry(task, self.cleanup_attempt)
            return task

        async def create(
            self,
            request: EnvironmentFactoryRequest,
        ) -> EnvironmentFactoryResult:
            def target_plan(_context):  # type: ignore[no-untyped-def]
                return SyncTargetWorkspacePlan(workspace=target)

            async def release(action: EnvironmentFactoryReleaseAction) -> None:
                assert action is EnvironmentFactoryReleaseAction.PRESERVE
                self.release_calls += 1
                cleanup_task = self.cleanup_attempt()
                error = RuntimeError("release delegated cleanup")
                attach_environment_factory_cleanup_settlement_task(
                    error,
                    cleanup_task,
                )
                raise error

            return EnvironmentFactoryResult(
                Environment(
                    EnvironmentSpec(name=request.environment_name),
                    workspace=failing_source,
                    binding=SyncBinding(target_workspace_plan_factory=target_plan),
                ),
                release=release,
            )

    async def run() -> tuple[list[Event], SuccessorReleaseFactory, BoundWorkspace]:
        factory = SuccessorReleaseFactory()
        app = CayuApp(enable_logging=False)
        app.register_provider(
            _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})]),
            default=True,
        )
        app.register_environment_factory(
            EnvironmentSpec(name="dynamic"),
            factory,
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        run_task = asyncio.create_task(
            _collect_events(
                app,
                RunRequest(
                    agent_name="assistant",
                    session_id="retryable-release-successor",
                    messages=[Message.text("user", "run")],
                ),
            )
        )
        events = await run_task
        assert run_task.cancelling() == 0
        assert not run_task.cancelled()
        contender = SyncBinding(target_workspace=target)
        with pytest.raises(ValueError, match="target workspace.*already bound"):
            await contender.bind(
                contender_source,
                None,
                session_id="blocked-contender",
            )

        assert await app.drain_environment_cleanups(timeout_s=0.2) is False
        assert factory.release_calls == 1
        assert factory.cleanup_calls == 2

        factory.allow_cleanup = True
        assert await app.drain_environment_cleanups(timeout_s=_SETTLED_DRAIN_TIMEOUT_S) is True
        rebound = await contender.bind(
            contender_source,
            None,
            session_id="admitted-contender",
        )
        contender.abandon(rebound)
        return events, factory, rebound

    events, factory, rebound = asyncio.run(run())

    assert events[-1].type is EventType.SESSION_FAILED
    assert factory.release_calls == 1
    assert factory.cleanup_calls == 3
    assert rebound.workspace is target


@pytest.mark.parametrize(
    ("provision_fails", "bind_delegate"),
    [
        (False, "direct"),
        (False, "create_task"),
        (False, "wait_for"),
        (True, "direct"),
        (True, "create_task"),
        (True, "wait_for"),
    ],
)
def test_cancelled_sync_bind_reserves_target_until_factory_release_settles(
    tmp_path,
    provision_fails: bool,
    bind_delegate: str,
) -> None:
    source_root = tmp_path / "source"
    contender_root = tmp_path / "contender"
    target_root = tmp_path / "target"
    source_root.mkdir()
    contender_root.mkdir()
    target_root.mkdir()
    source = LocalWorkspace(source_root, workspace_id="source")
    contender_source = LocalWorkspace(contender_root, workspace_id="contender")
    target = LocalWorkspace(target_root, workspace_id="target")
    provisioning_started = asyncio.Event()
    allow_provisioning = asyncio.Event()

    class DelegatingSyncBinding(SyncBinding):
        async def bind(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            base_bind = super().bind(*args, **kwargs)
            if bind_delegate == "create_task":
                return await asyncio.create_task(base_bind)
            if bind_delegate == "wait_for":
                return await asyncio.wait_for(base_bind, timeout=1)
            return await base_bind

    class BlockingReleaseFactory(EnvironmentFactory):
        def __init__(self) -> None:
            self.release_started = asyncio.Event()
            self.allow_release = asyncio.Event()

        async def create(
            self,
            request: EnvironmentFactoryRequest,
        ) -> EnvironmentFactoryResult:
            async def provision() -> None:
                provisioning_started.set()
                await allow_provisioning.wait()
                if provision_fails:
                    raise RuntimeError("provision failed after cancellation")

            def target_plan(_context):  # type: ignore[no-untyped-def]
                return SyncTargetWorkspacePlan(
                    workspace=target,
                    provision=provision,
                )

            async def release(action: EnvironmentFactoryReleaseAction) -> None:
                assert action is EnvironmentFactoryReleaseAction.PRESERVE
                self.release_started.set()
                await self.allow_release.wait()

            return EnvironmentFactoryResult(
                Environment(
                    EnvironmentSpec(name=request.environment_name),
                    workspace=source,
                    binding=DelegatingSyncBinding(target_workspace_plan_factory=target_plan),
                ),
                release=release,
            )

    async def run() -> tuple[asyncio.Task[list[Event]], BoundWorkspace]:
        factory = BlockingReleaseFactory()
        app = CayuApp(enable_logging=False)
        app.register_provider(
            _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})]),
            default=True,
        )
        app.register_environment_factory(
            EnvironmentSpec(name="dynamic"),
            factory,
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        cancelled_run = asyncio.create_task(
            _collect_events(
                app,
                RunRequest(
                    agent_name="assistant",
                    session_id="cancelled-sync-bind",
                    messages=[Message.text("user", "run")],
                ),
            )
        )
        await provisioning_started.wait()
        cancelled_run.cancel("cancel sync bind")
        allow_provisioning.set()
        await factory.release_started.wait()
        assert not cancelled_run.done()

        contender = SyncBinding(target_workspace=target)
        with pytest.raises(ValueError, match="target workspace.*already bound"):
            await contender.bind(
                contender_source,
                None,
                session_id="blocked-contender",
            )

        factory.allow_release.set()
        if provision_fails:
            with pytest.raises(BaseExceptionGroup) as raised:
                await cancelled_run
            leaves = tuple(
                error
                for error in iter_exception_tree(raised.value)
                if not isinstance(error, BaseExceptionGroup)
            )
            assert sum(isinstance(error, asyncio.CancelledError) for error in leaves) == 1
            assert (
                sum(
                    type(error) is RuntimeError
                    and str(error) == "provision failed after cancellation"
                    for error in leaves
                )
                == 1
            )
        else:
            with pytest.raises(asyncio.CancelledError, match="cancel sync bind"):
                await cancelled_run
        assert cancelled_run.cancelling() == 1
        assert cancelled_run.cancelled() is (not provision_fails)
        rebound = await contender.bind(
            contender_source,
            None,
            session_id="admitted-contender",
        )
        contender.abandon(rebound)
        return cancelled_run, rebound

    cancelled_run, rebound = asyncio.run(run())

    assert cancelled_run.cancelled() is (not provision_fails)
    assert rebound.workspace is target


@pytest.mark.parametrize(
    "cancellation_mode",
    ["override_suppresses", "delegated_settlement"],
)
def test_sync_bind_post_success_cancellation_transfers_factory_ownership(
    tmp_path,
    cancellation_mode: str,
) -> None:
    source_root = tmp_path / "source"
    contender_root = tmp_path / "contender"
    target_root = tmp_path / "target"
    source_root.mkdir()
    contender_root.mkdir()
    target_root.mkdir()
    source = LocalWorkspace(source_root, workspace_id="source")
    contender_source = LocalWorkspace(contender_root, workspace_id="contender")
    target = LocalWorkspace(target_root, workspace_id="target")
    bind_completed = asyncio.Event()

    class PostSuccessCancellationSyncBinding(SyncBinding):
        async def bind(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            if cancellation_mode == "delegated_settlement":
                bound = await asyncio.create_task(super().bind(*args, **kwargs))
                bind_completed.set()
                current_task = asyncio.current_task()
                assert current_task is not None
                asyncio.get_running_loop().call_soon(
                    current_task.cancel,
                    "cancel during delegated settlement",
                )
                return bound
            bound = await super().bind(*args, **kwargs)
            bind_completed.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return bound

    class BlockingReleaseFactory(EnvironmentFactory):
        def __init__(self) -> None:
            self.release_started = asyncio.Event()
            self.allow_release = asyncio.Event()
            self.binding: PostSuccessCancellationSyncBinding | None = None

        async def create(
            self,
            request: EnvironmentFactoryRequest,
        ) -> EnvironmentFactoryResult:
            self.binding = PostSuccessCancellationSyncBinding(target_workspace=target)

            async def release(action: EnvironmentFactoryReleaseAction) -> None:
                assert action is EnvironmentFactoryReleaseAction.PRESERVE
                self.release_started.set()
                await self.allow_release.wait()

            return EnvironmentFactoryResult(
                Environment(
                    EnvironmentSpec(name=request.environment_name),
                    workspace=source,
                    binding=self.binding,
                ),
                release=release,
            )

    async def run() -> tuple[asyncio.Task[list[Event]], BoundWorkspace, BlockingReleaseFactory]:
        factory = BlockingReleaseFactory()
        app = CayuApp(enable_logging=False)
        app.register_provider(
            _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})]),
            default=True,
        )
        app.register_environment_factory(
            EnvironmentSpec(name="dynamic"),
            factory,
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        cancelled_run = asyncio.create_task(
            _collect_events(
                app,
                RunRequest(
                    agent_name="assistant",
                    session_id="cancelled-completed-sync-bind",
                    messages=[Message.text("user", "run")],
                ),
            )
        )
        await bind_completed.wait()
        if cancellation_mode == "override_suppresses":
            cancelled_run.cancel("cancel completed sync bind")
        await factory.release_started.wait()
        assert not cancelled_run.done()

        contender = SyncBinding(target_workspace=target)
        with pytest.raises(ValueError, match="target workspace.*already bound"):
            await contender.bind(
                contender_source,
                None,
                session_id="blocked-post-success-contender",
            )

        factory.allow_release.set()
        with pytest.raises(asyncio.CancelledError):
            await cancelled_run
        assert cancelled_run.cancelling() == 1
        assert cancelled_run.cancelled() is True
        assert factory.binding is not None
        assert factory.binding._states == {}

        rebound = await contender.bind(
            contender_source,
            None,
            session_id="admitted-post-success-contender",
        )
        contender.abandon(rebound)
        return cancelled_run, rebound, factory

    cancelled_run, rebound, factory = asyncio.run(run())

    assert cancelled_run.cancelled() is True
    assert rebound.workspace is target
    assert factory.binding is not None
    assert factory.binding._states == {}


def test_timed_out_factory_release_adopts_late_cleanup_settlement() -> None:
    class FailingBinding(WorkspaceBinding):
        async def bind(self, workspace, runner, **kwargs):  # type: ignore[no-untyped-def]
            del workspace, runner, kwargs
            raise RuntimeError("bind failed")

        async def finalize(self, bound, **kwargs):  # type: ignore[no-untyped-def]
            del bound, kwargs
            raise AssertionError("unbound workspace must not be finalized")

    class LateSettlementFactory(EnvironmentFactory):
        def __init__(self) -> None:
            self.calls = 0
            self.release_started = asyncio.Event()
            self.allow_late_failure = asyncio.Event()
            self.allow_settlement = asyncio.Event()
            self.settlement_started = asyncio.Event()

        async def create(
            self,
            request: EnvironmentFactoryRequest,
        ) -> EnvironmentFactoryResult:
            self.calls += 1

            async def release(action: EnvironmentFactoryReleaseAction) -> None:
                assert action is EnvironmentFactoryReleaseAction.PRESERVE
                self.release_started.set()
                await self.allow_late_failure.wait()

                async def settle() -> None:
                    self.settlement_started.set()
                    await self.allow_settlement.wait()

                settlement_task = asyncio.create_task(
                    settle(),
                    name=f"late-factory-cleanup-{request.session_id}",
                )
                error = RuntimeError("late release failure")
                attach_environment_factory_cleanup_settlement_task(
                    error,
                    settlement_task,
                )
                raise ExceptionGroup(
                    "late release reported grouped cleanup failure",
                    [error],
                )

            return EnvironmentFactoryResult(
                Environment(
                    EnvironmentSpec(name=request.environment_name),
                    binding=FailingBinding(),
                ),
                release=release,
                release_timeout_s=0.01,
            )

    async def run() -> tuple[list[Event], list[Event], LateSettlementFactory, CayuApp]:
        factory = LateSettlementFactory()
        app = CayuApp(
            enable_logging=False,
            config=CayuConfig(operations=OperationsConfig(max_environment_lifecycle_owners=1)),
        )
        app.register_provider(
            _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})]),
            default=True,
        )
        app.register_environment_factory(
            EnvironmentSpec(name="dynamic"),
            factory,
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        first = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="late-settlement-owner",
                messages=[Message.text("user", "run")],
            ),
        )
        assert factory.release_started.is_set()
        assert "late-settlement-owner" in (
            app._environment_lifecycle._deferred_factory_cleanup_tasks
        )
        factory.allow_late_failure.set()
        await asyncio.wait_for(factory.settlement_started.wait(), timeout=10)

        contender = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="late-settlement-contender",
                messages=[Message.text("user", "run")],
            ),
        )
        assert factory.calls == 1
        factory.allow_settlement.set()
        assert await app.drain_environment_cleanups(timeout_s=_SETTLED_DRAIN_TIMEOUT_S) is True
        return first, contender, factory, app

    first, contender, factory, app = asyncio.run(run())

    assert first[-1].type is EventType.SESSION_FAILED
    assert first[-1].payload["error"] == "bind failed"
    assert first[-1].payload["environment_factory_release"]["completed"] is False
    assert contender[-1].type is EventType.SESSION_FAILED
    assert "EnvironmentCapacityError" in str(contender[-1].payload)
    assert factory.calls == 1
    assert app._environment_lifecycle._deferred_factory_cleanup_tasks == {}
    assert app._environment_lifecycle._pending_environment_owner_admissions == set()


def test_timed_out_factory_release_retains_cyclic_cleanup_handoff() -> None:
    class FailingBinding(WorkspaceBinding):
        async def bind(self, workspace, runner, **kwargs):  # type: ignore[no-untyped-def]
            del workspace, runner, kwargs
            raise RuntimeError("bind failed")

        async def finalize(self, bound, **kwargs):  # type: ignore[no-untyped-def]
            del bound, kwargs
            raise AssertionError("unbound workspace must not be finalized")

    class CyclicReleaseFactory(EnvironmentFactory):
        def __init__(self) -> None:
            self.calls = 0
            self.release_started = asyncio.Event()
            self.allow_late_failure = asyncio.Event()

        async def create(
            self,
            request: EnvironmentFactoryRequest,
        ) -> EnvironmentFactoryResult:
            self.calls += 1

            async def release(action: EnvironmentFactoryReleaseAction) -> None:
                assert action is EnvironmentFactoryReleaseAction.PRESERVE
                self.release_started.set()
                await self.allow_late_failure.wait()
                release_task = asyncio.current_task()
                assert release_task is not None
                error = RuntimeError("late release reported a cyclic cleanup owner")
                attach_environment_factory_cleanup_settlement_task(
                    error,
                    release_task,
                )
                raise error

            return EnvironmentFactoryResult(
                Environment(
                    EnvironmentSpec(name=request.environment_name),
                    binding=FailingBinding(),
                ),
                release=release,
                release_timeout_s=0.01,
            )

    async def run() -> tuple[list[Event], list[Event], CyclicReleaseFactory, CayuApp]:
        factory = CyclicReleaseFactory()
        app = CayuApp(
            enable_logging=False,
            config=CayuConfig(operations=OperationsConfig(max_environment_lifecycle_owners=1)),
        )
        app.register_provider(
            _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})]),
            default=True,
        )
        app.register_environment_factory(
            EnvironmentSpec(name="dynamic"),
            factory,
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))

        first = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="cyclic-settlement-owner",
                messages=[Message.text("user", "run")],
            ),
        )
        assert factory.release_started.is_set()
        factory.allow_late_failure.set()
        retained = app._environment_lifecycle._deferred_factory_cleanup_tasks[
            "cyclic-settlement-owner"
        ]
        async with asyncio.timeout(0.2):
            while not retained.done():
                await asyncio.sleep(0)

        contender = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="cyclic-settlement-contender",
                messages=[Message.text("user", "run")],
            ),
        )
        return first, contender, factory, app

    first, contender, factory, app = asyncio.run(run())

    assert first[-1].type is EventType.SESSION_FAILED
    assert first[-1].payload["error"] == "bind failed"
    assert first[-1].payload["environment_factory_release"]["completed"] is False
    assert contender[-1].type is EventType.SESSION_FAILED
    assert "EnvironmentCapacityError" in str(contender[-1].payload)
    assert factory.calls == 1
    retained = app._environment_lifecycle._deferred_factory_cleanup_tasks["cyclic-settlement-owner"]
    assert retained.done()
    with pytest.raises(RuntimeError, match="cyclic cleanup owner"):
        retained.result()
    assert "cyclic-settlement-owner" in (
        app._environment_lifecycle._pending_environment_owner_admissions
    )


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_cayu_app_rejects_invalid_environment_owner_capacity(value: Any) -> None:
    with pytest.raises((TypeError, ValueError), match="max_environment_lifecycle_owners"):
        CayuApp(
            enable_logging=False,
            config=CayuConfig(operations=OperationsConfig(max_environment_lifecycle_owners=value)),
        )


def test_environment_cleanup_drain_timeout_keeps_mutation_task_owned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RetainedCleanup:
        admission_settlement_task = None
        cleanup_ready_for_retry = (
            environment_lifecycle_module._ActiveEnvironmentSetup.cleanup_ready_for_retry
        )
        finalize_retry_failures = 0
        execution_profile = None
        invocation_context = None
        cleanup_started = True
        cleanup_finished = True
        cleanup_settlement_task = None
        _environment = Environment(EnvironmentSpec(name="timeout-retained-cleanup"))
        registered_environment = runtime_records.RegisteredEnvironment(
            spec=_environment.spec,
            environment=_environment,
        )

    async def run() -> tuple[bool, asyncio.Task[Any]]:
        app = CayuApp(enable_logging=False)
        lifecycle = app._environment_lifecycle
        retained = RetainedCleanup()
        lifecycle._active_environment_setups["blocked"] = retained  # type: ignore[assignment]
        release = asyncio.Event()

        async def settle_one(**kwargs: Any) -> None:
            assert kwargs["session_id"] == "blocked"
            await release.wait()
            del lifecycle._active_environment_setups["blocked"]

        monkeypatch.setattr(lifecycle, "abort_environment_setup", settle_one)
        drained = await app.drain_environment_cleanups(timeout_s=0.01)
        task = retained.cleanup_settlement_task
        assert task is not None
        assert not task.done()
        assert task.cancelling() == 0
        release.set()
        await task
        return drained, task

    drained, task = asyncio.run(run())

    assert drained is False
    assert task.done()
    assert not task.cancelled()


def test_abandoned_started_boundary_releases_unmutated_capacity_admission() -> None:
    async def run() -> set[str]:
        app = CayuApp(
            enable_logging=False,
            config=CayuConfig(operations=OperationsConfig(max_environment_lifecycle_owners=1)),
        )
        lifecycle = app._environment_lifecycle
        lifecycle._reserve_environment_owner_admission("abandoned-before-mutation")
        await lifecycle.abort_environment_setup(
            session_id="abandoned-before-mutation",
            original_error=GeneratorExit(),
        )
        return lifecycle._pending_environment_owner_admissions

    assert asyncio.run(run()) == set()


def test_environment_cleanup_drain_cancellation_keeps_mutation_task_owned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RetainedCleanup:
        admission_settlement_task = None
        cleanup_ready_for_retry = (
            environment_lifecycle_module._ActiveEnvironmentSetup.cleanup_ready_for_retry
        )
        finalize_retry_failures = 0
        execution_profile = None
        invocation_context = None
        cleanup_started = True
        cleanup_finished = True
        cleanup_settlement_task = None
        _environment = Environment(EnvironmentSpec(name="cancelled-retained-cleanup"))
        registered_environment = runtime_records.RegisteredEnvironment(
            spec=_environment.spec,
            environment=_environment,
        )

    async def run() -> tuple[asyncio.Task[Any], asyncio.Task[Any]]:
        app = CayuApp(enable_logging=False)
        lifecycle = app._environment_lifecycle
        retained = RetainedCleanup()
        lifecycle._active_environment_setups["blocked"] = retained  # type: ignore[assignment]
        dispatched = asyncio.Event()
        release = asyncio.Event()

        async def settle_one(**kwargs: Any) -> None:
            assert kwargs["session_id"] == "blocked"
            dispatched.set()
            await release.wait()
            del lifecycle._active_environment_setups["blocked"]

        monkeypatch.setattr(lifecycle, "abort_environment_setup", settle_one)
        drain_task = asyncio.create_task(app.drain_environment_cleanups(timeout_s=10))
        await dispatched.wait()
        mutation_task = retained.cleanup_settlement_task
        assert mutation_task is not None

        drain_task.cancel("caller stopped waiting")
        with pytest.raises(asyncio.CancelledError, match="caller stopped waiting"):
            await drain_task
        assert drain_task.cancelling() == 1
        assert drain_task.cancelled()
        assert mutation_task.cancelling() == 0
        assert not mutation_task.done()

        release.set()
        await mutation_task
        return drain_task, mutation_task

    drain_task, mutation_task = asyncio.run(run())

    assert drain_task.cancelled()
    assert mutation_task.done()
    assert not mutation_task.cancelled()


def test_aborted_setup_retained_owner_retries_on_first_cleanup_sweep() -> None:
    cleanup_error = RuntimeError("initial cleanup failed")

    class RetainedOnceBinding(WorkspaceBinding):
        def __init__(self) -> None:
            self.finalize_calls = 0
            self.abandon_calls = 0

        async def bind(self, workspace, runner, **kwargs):  # type: ignore[no-untyped-def]
            raise AssertionError("bind should not run")

        async def finalize(
            self,
            bound: BoundWorkspace,
            *,
            outcome: str | None = None,
            metadata: dict[str, Any] | None = None,
        ) -> WorkspaceSnapshot | None:
            self.finalize_calls += 1
            if self.finalize_calls == 1:
                raise cleanup_error
            return None

        def abandon(self, bound: BoundWorkspace) -> bool:
            self.abandon_calls += 1
            return self.abandon_calls > 1

    async def run() -> RetainedOnceBinding:
        app = CayuApp(enable_logging=False)
        lifecycle = app._environment_lifecycle
        binding = RetainedOnceBinding()
        environment = Environment(EnvironmentSpec(name="retained"), binding=binding)
        registered_environment = runtime_records.RegisteredEnvironment(
            spec=environment.spec,
            environment=environment,
            bound_workspace=BoundWorkspace(),
        )
        lifecycle._active_environment_setups["retained-session"] = (
            environment_lifecycle_module._ActiveEnvironmentSetup(registered_environment)
        )

        with pytest.raises(BaseExceptionGroup) as exc_info:
            await lifecycle.abort_environment_setup(
                session_id="retained-session",
                original_error=RuntimeError("setup failed"),
            )
        assert cleanup_error in exc_info.value.exceptions
        retained = lifecycle._active_environment_setups["retained-session"]
        assert retained.cleanup_settlement_deferred
        assert binding.finalize_calls == 1
        assert binding.abandon_calls == 1

        await lifecycle._settle_retained_environment_cleanups()
        assert "retained-session" not in lifecycle._active_environment_setups
        return binding

    binding = asyncio.run(run())
    assert binding.finalize_calls == 2
    assert binding.abandon_calls == 2


def test_binding_settlement_error_is_not_misclassified_as_runtime_quarantine() -> None:
    collision = WorkspaceMutationSettlementError("binding-owned settlement failure")

    class CollisionBinding(WorkspaceBinding):
        async def bind(self, workspace, runner, **kwargs):  # type: ignore[no-untyped-def]
            raise AssertionError("bind should not run")

        async def finalize(
            self,
            bound: BoundWorkspace,
            *,
            outcome: str | None = None,
            metadata: dict[str, Any] | None = None,
        ) -> WorkspaceSnapshot | None:
            raise AssertionError("finalize should not run")

        def abandon(self, bound: BoundWorkspace) -> bool:
            del bound
            raise collision

    async def run() -> EnvironmentLifecycle:
        app = CayuApp(enable_logging=False)
        lifecycle = app._environment_lifecycle
        binding = CollisionBinding()
        environment = Environment(EnvironmentSpec(name="collision"), binding=binding)
        registered_environment = runtime_records.RegisteredEnvironment(
            spec=environment.spec,
            environment=environment,
            bound_workspace=BoundWorkspace(),
        )
        owner = environment_lifecycle_module._ActiveEnvironmentSetup(
            registered_environment,
            cleanup_started=True,
            cleanup_finished=True,
            cleanup_error=RuntimeError("terminal cleanup already failed"),
            cleanup_release_safe=True,
        )
        lifecycle._active_environment_setups["collision-session"] = owner

        with pytest.raises(WorkspaceMutationSettlementError) as raised:
            await lifecycle.abort_environment_setup(
                session_id="collision-session",
                original_error=None,
            )
        assert raised.value is collision
        return lifecycle

    lifecycle = asyncio.run(run())

    assert "collision-session" in lifecycle._active_environment_setups


def test_lazy_environment_cleanup_retries_fatal_only_finalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fatal_signal = GeneratorExit("binding finalization interrupted")

    class FatalOnceBinding(_RecordingWorkspaceBinding):
        def __init__(self) -> None:
            super().__init__()
            self.abandon_calls: list[BoundWorkspace] = []

        async def finalize(
            self,
            bound: BoundWorkspace,
            *,
            outcome: str | None = None,
            metadata: dict[str, Any] | None = None,
        ) -> WorkspaceSnapshot | None:
            result = await super().finalize(bound, outcome=outcome, metadata=metadata)
            if len(self.finalize_calls) == 1:
                raise fatal_signal
            return result

        def abandon(self, bound: BoundWorkspace) -> bool:
            self.abandon_calls.append(bound)
            return True

    async def run() -> tuple[FatalOnceBinding, InvocationContext]:
        binding = FatalOnceBinding()
        app = CayuApp(enable_logging=False)
        app.register_provider(
            _FakeProvider(
                [
                    [ModelStreamEvent.completed({"finish_reason": "stop"})],
                    [ModelStreamEvent.completed({"finish_reason": "stop"})],
                ]
            ),
            default=True,
        )
        app.register_environment(
            Environment(EnvironmentSpec(name="fatal-binding"), binding=binding),
            default=True,
        )
        app.register_environment(Environment(EnvironmentSpec(name="cleanup-trigger")))
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        retry_contexts: list[InvocationContext | None] = []
        original_abort = app._environment_lifecycle.abort_environment_setup

        async def capture_cleanup_retry(**kwargs: Any) -> None:
            if kwargs.get("allow_deferred_settlement"):
                retry_contexts.append(kwargs.get("invocation_context"))
            await original_abort(**kwargs)

        monkeypatch.setattr(
            app._environment_lifecycle,
            "abort_environment_setup",
            capture_cleanup_retry,
        )

        with pytest.raises(GeneratorExit, match="binding finalization interrupted"):
            await _collect_events(
                app,
                RunRequest(
                    agent_name="assistant",
                    session_id="sess_fatal_binding_cleanup",
                    messages=[Message.text("user", "run")],
                ),
            )
        assert "sess_fatal_binding_cleanup" in (
            app._environment_lifecycle._active_environment_setups
        )
        retained_owner = app._environment_lifecycle._active_environment_setups[
            "sess_fatal_binding_cleanup"
        ]
        retained_context = retained_owner.invocation_context
        assert retained_context is not None
        assert retained_context.registered_environment is retained_owner.registered_environment
        assert binding.abandon_calls == []

        events = await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="sess_fatal_binding_cleanup_trigger",
                environment_name="cleanup-trigger",
                messages=[Message.text("user", "continue")],
            ),
        )
        assert events[-1].type == EventType.SESSION_COMPLETED
        assert "sess_fatal_binding_cleanup" not in (
            app._environment_lifecycle._active_environment_setups
        )
        assert retry_contexts == [retained_context]
        return binding, retained_context

    binding, retained_context = asyncio.run(run())
    assert len(binding.finalize_calls) == 2
    assert len(binding.abandon_calls) == 1
    assert binding.abandon_calls[0] is binding.finalize_calls[0]["bound"]
    assert repr(retained_context) == "InvocationContext(<authenticated>)"


@pytest.mark.parametrize("stale", [False, True])
def test_disposal_retirement_preserves_successor_authority(stale: bool) -> None:
    async def run() -> None:
        store = InMemorySessionStore()
        session = await store.create(
            RunRequest(
                agent_name="assistant", session_id="dispose", messages=[Message.text("user", "go")]
            ),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        expected = {"reconnect_metadata": {"container_id": "old"}, "state": {"exact": "old"}}
        retained = (
            {"reconnect_metadata": {"container_id": "new"}, "state": {"exact": "new"}}
            if stale
            else expected
        )
        checkpoint = {
            environment_lifecycle_module._PENDING_ALLOCATION_DISPOSAL_KEY: {"coding": retained},
            ENVIRONMENT_FACTORY_RECONNECT_CHECKPOINT_KEY: {
                "coding": retained["reconnect_metadata"],
                "other": {"id": "keep"},
            },
            ENVIRONMENT_FACTORY_ALLOCATION_OWNER_CHECKPOINT_KEY: {
                "coding": session.id,
                "other": session.id,
            },
            "unrelated": True,
        }
        await store.checkpoint(session.id, checkpoint)
        lifecycle = _lifecycle(store)
        await lifecycle.checkpoint_preserving_runtime_state(session.id, {"unrelated": True})
        if stale:
            with pytest.raises(RuntimeError, match="exact durable marker"):
                await lifecycle._retire_disposed_allocation(
                    session.id,
                    "coding",
                    expected,
                    session_instance_id=session.instance_id,
                    run_epoch=session.run_epoch,
                )
            assert await store.load_checkpoint(session.id) == checkpoint
        else:
            await lifecycle._retire_disposed_allocation(
                session.id,
                "coding",
                expected,
                session_instance_id=session.instance_id,
                run_epoch=session.run_epoch,
            )
            retired_checkpoint = await store.load_checkpoint(session.id)
            generation = environment_lifecycle_module._retired_allocation_generation(
                retired_checkpoint, session=session, environment_name="coding"
            )
            assert generation is not None
            # Lost commit acknowledgement must preserve the successor generation too.
            await lifecycle._retire_disposed_allocation(
                session.id,
                "coding",
                expected,
                session_instance_id=session.instance_id,
                run_epoch=session.run_epoch,
            )
            assert await store.load_checkpoint(session.id) == {
                environment_lifecycle_module._ALLOCATION_GENERATIONS_KEY: {
                    "coding": {
                        "session_instance_id": session.instance_id,
                        "reconnect_metadata": expected["reconnect_metadata"],
                        "successor_generation": generation,
                    },
                },
                environment_lifecycle_module._RETIRED_ALLOCATION_DISPOSAL_KEY: {"coding": expected},
                ENVIRONMENT_FACTORY_RECONNECT_CHECKPOINT_KEY: {"other": {"id": "keep"}},
                ENVIRONMENT_FACTORY_ALLOCATION_OWNER_CHECKPOINT_KEY: {"other": session.id},
                "unrelated": True,
            }

    asyncio.run(run())


@pytest.mark.parametrize(
    ("outcome", "level", "message"),
    [
        ("cancelled", "INFO", "Session left fenced with pending environment cleanup"),
        ("failed", "WARNING", "Deferred environment run-fence release failed"),
    ],
)
def test_deferred_run_fence_release_logs_shutdown_apart_from_failure(
    caplog: pytest.LogCaptureFixture,
    outcome: str,
    level: str,
    message: str,
) -> None:
    async def scenario() -> None:
        lifecycle = environment_lifecycle_module.EnvironmentLifecycle.__new__(
            environment_lifecycle_module.EnvironmentLifecycle
        )
        lifecycle._secret_redactor = None

        async def release() -> None:
            if outcome == "failed":
                raise RuntimeError("store unavailable")
            await asyncio.Event().wait()

        task = asyncio.create_task(release())
        key = ("fenced-session", 3)
        lifecycle._deferred_run_fence_release_tasks = {key: task}
        if outcome == "cancelled":
            await asyncio.sleep(0)
            task.cancel()
        with pytest.raises((asyncio.CancelledError, RuntimeError)):
            await task
        with caplog.at_level("INFO", logger=environment_lifecycle_module.__name__):
            lifecycle._harvest_deferred_run_fence_release(key, task)
        # Either way the release task is retained so recovery owns the fenced epoch.
        assert lifecycle._deferred_run_fence_release_tasks == {key: task}

    asyncio.run(scenario())
    records = [record for record in caplog.records if message in record.getMessage()]
    assert [record.levelname for record in records] == [level]
    assert "session_id=fenced-session run_epoch=3" in records[0].getMessage()


@pytest.mark.parametrize("scope", ["static", "vault", "factory"])
@pytest.mark.parametrize("structured", [False, True])
def test_finalize_failure_diagnostics_require_static_secret_scope(scope, structured) -> None:
    secret = "private-finalization-value"
    custom_error = type(secret, (RuntimeError,), {})(f"copy-back failed for {secret}")
    cleanup_error = RuntimeError(f"cleanup failed for {secret}")
    error = custom_error
    if structured:
        error = ExceptionGroup(f"finalization failed for {secret}", [custom_error, cleanup_error])
        record_binding_finalize_failures(
            error,
            (
                BindingFinalizeFailure(phase="workspace_finalize", error=custom_error),
                BindingFinalizeFailure(phase="managed_resource_cleanup", error=cleanup_error),
            ),
            workspace_output_committed=True,
        )
    spec = EnvironmentSpec(name="finalization-diagnostics")
    registered = runtime_records.RegisteredEnvironment(
        spec=spec,
        environment=Environment(
            spec,
            vault=StaticVault({"token": secret}) if scope == "vault" else None,
        ),
        factory_backed=scope == "factory",
    )
    payload = environment_lifecycle_module._binding_finalize_error_payload(
        error,
        outcome="completed",
        redactor=environment_lifecycle_module.SecretRedactor(),
        registered_environment=registered,
    )

    assert payload["outcome"] == "completed"
    assert [failure["phase"] for failure in payload["failures"]] == (
        ["workspace_finalize", "managed_resource_cleanup"] if structured else ["workspace_finalize"]
    )
    assert payload.get("workspace_output_committed", False) is structured
    if scope == "static":
        assert payload["error"] == str(error)
        assert payload["failures"][0]["error"] == str(custom_error)
        assert payload["failures"][0]["error_type"] == secret
    else:
        assert secret not in repr(payload)
        assert payload["failures"][0]["error_type"] == "Exception"
        assert payload["error_type"] == ("ExceptionGroup" if structured else "Exception")
    if structured:
        assert payload["failures"][1]["error_type"] == "RuntimeError"


def test_dynamic_finalize_failure_preserves_source_conflict_type_without_path() -> None:
    spec = EnvironmentSpec(name="dynamic")
    registered = runtime_records.RegisteredEnvironment(
        spec=spec,
        environment=Environment(spec),
        factory_backed=True,
    )
    payload = environment_lifecycle_module._binding_finalize_error_payload(
        SyncBindingSourceConflictError("private-path.log"),
        outcome="completed",
        redactor=environment_lifecycle_module.SecretRedactor(),
        registered_environment=registered,
    )

    for diagnostic in (payload, payload["failures"][0]):
        assert diagnostic["error_type"] == "SyncBindingSourceConflictError"
        assert diagnostic["error"] == "binding finalize failed"
