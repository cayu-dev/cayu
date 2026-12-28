"""Recovery publishes a stop that was decided but never published.

The stop's decision is durable, so nothing of the run is left to execute. An app that
registers the agent without a tool the session used must therefore finish the stop
exactly as one that still has the tool.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import sqlite3
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from tests.core.test_sleep_until import _StableScriptedProvider

from cayu import (
    AgentSpec,
    CayuApp,
    EventType,
    Message,
    ResumeRequest,
    RunRequest,
    SessionStatus,
    Tool,
    ToolEffect,
    ToolResult,
    ToolSpec,
)
from cayu.environments import Environment, EnvironmentSpec, ExecutionRequirements
from cayu.environments.factory import (
    EnvironmentAllocationScope,
    EnvironmentAllocationState,
    EnvironmentFactory,
    EnvironmentFactoryResult,
)
from cayu.observability import RuntimeHook
from cayu.providers.base import ModelStreamEvent
from cayu.runners import LocalRunner
from cayu.runtime._incomplete_session_recovery import _records_stop_of_invocation
from cayu.runtime._session_finalization import SessionFinalization
from cayu.runtime._session_interruption_cleanup import SessionInterruptionCleanup
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.execution_profiles import (
    ExecutionProfileComponentClass,
    ExecutionProfileMismatchError,
    active_invocation_execution_profile_from_checkpoint,
)
from cayu.sessions._invocation_terminal_decision import (
    InvocationTerminalOutcome,
    build_invocation_terminal_decision,
    checkpoint_with_invocation_terminal_decision,
    invocation_terminal_decision_from_checkpoint,
    invocation_terminal_event_id,
)
from cayu.sessions._terminal_evidence import SESSION_RUN_OPERATION_ID_PAYLOAD_KEY
from cayu.sessions.checkpoints import INVOCATION_TERMINAL_DECISION_CHECKPOINT_KEY
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.messaging import (
    EnqueueSessionMessageRequest,
    SessionMessageDeliveryMode,
)
from cayu.sessions.pending_action_contracts import PendingActionQuery
from cayu.sessions.records import SessionIdentity
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
    RecoveryExecutionRequest,
    RecoveryItemExecutionStatus,
    RecoveryPlanAction,
    RecoveryPlanRequest,
    RecoveryPlanSelection,
    RecoveryRegistrationStatus,
)
from cayu.sessions.requests import InterruptSessionRequest
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import InMemoryTaskStore, TaskCreate
from cayu.tools import AlwaysRequireApprovalToolPolicy, SubagentTool, UserInputTool
from cayu.tools.base import ToolExecutableRequirement, ToolExecutionRequirement
from cayu.tools.subagents import SubagentExecutionMode, SubagentSpec


def _identity(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=f"tests:recorded-stop:{name}", behavior_version="1", implementation_version="1"
    )


class _Named(Tool):
    def __init__(self, name: str) -> None:
        self.spec = ToolSpec(
            name=name,
            effect=ToolEffect.NONE,
            input_schema={"type": "object"},
            max_terminal_payload_bytes=4096,
            execution_profile_identity=_identity(name),
        )

    async def run(self, ctx, args):
        return ToolResult(content="ok")


class _NeedsShell(_Named):
    """A tool that stays registered and declares what its environment must provide."""

    def __init__(self) -> None:
        super().__init__("needs_shell")
        self.spec = self.spec.model_copy(
            update={
                "execution_requirements": (
                    ToolExecutionRequirement(
                        name="shell", alternatives=(ToolExecutableRequirement(executable="sh"),)
                    ),
                )
            }
        )


_AGENT_REQUIREMENTS = ExecutionRequirements.trusted(required_executables=("sh",))


class _Factory(EnvironmentFactory):
    """Records the resources that recovery removes and the requirements it is given.

    ``deferred`` leaves a materialized resource behind. ``pending`` dispatches a
    creation that is never acknowledged. ``bound`` creates the resource, which the
    session keeps for its next turn.
    """

    execution_profile_identity = _identity("factory")

    def __init__(self, *, resource: str, root) -> None:
        self.resource = resource
        self.root = root
        self.alive = True
        self.creating = asyncio.Event()
        self.removed: list[str] = []
        self.removal_requirements: list[ExecutionRequirements] = []

    @property
    def deferred_materialization(self) -> bool:
        return self.resource == "deferred"

    def execution_admission_candidate(self, request):
        return LocalRunner(self.root).execution_admission_candidate_for(
            request.execution_requirements
        )

    def allocation_scope(self, request):
        if self.deferred_materialization:
            return None
        return EnvironmentAllocationScope(provider="tests", adapter_generation="tests.v1")

    async def create_recoverable(self, request, allocation):
        await allocation.prepare({"resource": allocation.intent.allocation_id})
        await allocation.mark_dispatched()
        if self.resource == "pending":
            self.creating.set()
            await asyncio.Event().wait()
        await allocation.acknowledge({"resource": "one"})
        return await self.create(request)

    async def create(self, request) -> EnvironmentFactoryResult:
        return EnvironmentFactoryResult(
            environment=Environment(
                EnvironmentSpec(name=request.environment_name), runner=LocalRunner(self.root)
            ),
            reconnect_metadata={"resource": "one"},
        )

    async def reap_allocation(self, request, allocation) -> None:
        if not self.alive:
            raise RuntimeError("the process that owned this allocation is gone")
        assert allocation.state is EnvironmentAllocationState.DISPATCHED
        assert await allocation.mark_reaping()
        self.removal_requirements.append(request.execution_requirements)
        self.removed.append(allocation.intent.allocation_id)
        await allocation.mark_reaped()

    async def release_deferred_materialization(self, request) -> bool:
        self.removal_requirements.append(request.execution_requirements)
        self.removed.append(request.reconnect_metadata["resource"])
        return True


class _Hook(RuntimeHook):
    execution_profile_identity = _identity("hook")

    def __init__(self) -> None:
        self.stopped: list[dict] = []

    async def after_session_interrupted(self, context) -> None:
        payload = context.terminal_event.payload
        if payload["interruption_type"] == "operator_requested" and (
            context.session.parent_session_id is None
        ):
            self.stopped.append(dict(payload))


def _respond(request):
    said = [
        part.text
        for message in request.messages
        if message.role == "user"
        for part in message.content
        if getattr(part, "text", None)
    ]
    if said[-1] == "go" or request.messages[-1].role == "tool":
        return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
    name, arguments = {
        "work": ("lookup", {}),
        "resumed": ("lookup", {}),
        "prepared": ("lookup", {}),
        "creating": ("lookup", {}),
        "approve": ("lookup", {}),
        "ask": ("ask_user", {"question": "Which?"}),
        "help": ("ask_user", {"question": "Which?"}),
        "delegate": ("subagent", {"agent": "helper", "task": "help"}),
    }[said[-1]]
    return [
        ModelStreamEvent.tool_call(id="call-1", name=name, arguments=arguments),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def _app(
    sessions,
    tasks,
    *,
    point: str,
    dropped: bool = False,
    model: str = "scripted-model",
    environment: str | None = None,
    factory: _Factory | None = None,
):
    hook = _Hook()
    app = CayuApp(
        session_store=sessions, task_store=tasks, runtime_hooks=[hook], enable_logging=False
    )
    app.register_provider(_StableScriptedProvider(response_factory=_respond), default=True)
    used: Tool = _Named("lookup")
    if point == "ask":
        used = UserInputTool()
    elif point == "delegate":
        used = SubagentTool(
            app,
            execution_profile_identity=_identity("subagent"),
            agents={
                "helper": SubagentSpec(agent_name="helper", mode=SubagentExecutionMode.FOREGROUND)
            },
        )
    app.register_agent(
        AgentSpec(name="worker", model=model),
        tools=[
            *([] if dropped else [used]),
            _Named("keep"),
            *([] if factory is None else [_NeedsShell()]),
        ],
        execution_requirements=None if factory is None else _AGENT_REQUIREMENTS,
        **({"tool_policy": AlwaysRequireApprovalToolPolicy()} if point == "approve" else {}),
    )
    if factory is not None:
        app.register_environment_factory(
            EnvironmentSpec(name="place", execution_profile_identity=_identity("place")), factory
        )
    if environment is not None:
        app.register_environment(
            Environment(
                EnvironmentSpec(name="place", execution_profile_identity=_identity(environment))
            )
        )
    app.register_agent(AgentSpec(name="helper", model="scripted-model"), tools=[UserInputTool()])
    return app, hook


def _stores(backend: str, tmp_path, request):
    if backend == "memory":
        return InMemorySessionStore(), InMemoryTaskStore()
    if backend == "sqlite":
        return (
            SQLiteSessionStore(tmp_path / "sessions.db"),
            SQLiteTaskStore(tmp_path / "tasks.db"),
        )
    from cayu.storage import PostgresSessionStore
    from cayu.storage.migrations import SchemaMode
    from cayu.storage.tasks_postgres import PostgresTaskStore

    dsn = request.getfixturevalue("postgres_dsn")
    return (
        PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE),
        PostgresTaskStore(dsn, schema_mode=SchemaMode.CREATE),
    )


async def _collect(stream) -> list:
    return [event async for event in stream]


async def _stop(
    sessions,
    tasks,
    session_id: str,
    *,
    point: str,
    linked_task: bool = True,
    lose=None,
    environment=None,
    factory: _Factory | None = None,
):
    """Stop a session at ``point``; with ``lose``, its decided stop is never published.

    ``lose`` runs once the stop's decision is durable and nothing is published yet, and
    that decision is returned.
    """

    decision = None
    app, _ = _app(sessions, tasks, point=point, environment=environment, factory=factory)
    # A resumed turn has its own run operation, which its decided stop names.
    linked_task = linked_task and point != "resumed"
    if point == "resumed":
        first = RunRequest(
            session_id=session_id, agent_name="worker", messages=[Message.text("user", "go")]
        )
        assert (await _collect(app.run(first)))[-1].type is EventType.SESSION_COMPLETED
    if linked_task:
        await tasks.create_task(TaskCreate(task_id=f"job-{session_id}", type="job"))
    between_steps = asyncio.Event()
    prepare = sessions.prepare_model_completion_stage
    mark = sessions.mark_model_completion_stage_dispatched
    steps: list[str] = []

    async def wait_on_second_step(name: str) -> None:
        steps.append(name)
        if steps.count(name) == 2:
            between_steps.set()
            await asyncio.Event().wait()

    async def prepare_or_wait(*args, **kwargs):
        if point in {"work", "resumed"}:
            await wait_on_second_step("prepare")
        return await prepare(*args, **kwargs)

    async def mark_or_wait(*args, **kwargs):
        if point == "prepared":
            await wait_on_second_step("mark")
        return await mark(*args, **kwargs)

    async def lose_publisher(*args, **kwargs):
        lose()
        raise RuntimeError("the publisher was lost")
        yield  # pragma: no cover

    messages = [Message.text("user", point)]
    run = asyncio.create_task(
        _collect(
            app.resume(ResumeRequest(session_id=session_id, messages=messages))
            if point == "resumed"
            else app.run(
                RunRequest(
                    session_id=session_id,
                    agent_name="worker",
                    environment_name="place" if environment or factory else None,
                    task_id=f"job-{session_id}" if linked_task else None,
                    messages=messages,
                )
            )
        )
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sessions, "prepare_model_completion_stage", prepare_or_wait)
        patch.setattr(sessions, "mark_model_completion_stage_dispatched", mark_or_wait)
        if point in {"work", "prepared", "resumed"}:
            await asyncio.wait_for(between_steps.wait(), 30)
        elif point == "creating":
            await asyncio.wait_for(factory.creating.wait(), 30)
        else:
            await asyncio.wait_for(run, 30)
        # A background child no worker has started: the stop cascades to it.
        await sessions.create(
            RunRequest(
                agent_name="helper",
                session_id=f"child-{session_id}",
                parent_session_id=session_id,
                messages=[Message.text("user", "help")],
                metadata={"subagent": {"mode": "background"}},
            ),
            identity=SessionIdentity(provider_name="scripted", model="scripted-model"),
        )
        stop = app.interrupt_session(
            InterruptSessionRequest(
                session_id=session_id, reason="Stop the job", metadata={"ticket": "one"}
            )
        )
        if lose is None:
            await _collect(stop)
            await asyncio.gather(run)
            assert await app.drain_background_interruptions(timeout_s=10)
        else:
            patch.setattr(SessionFinalization, "handle_session_interrupted", lose_publisher)
            patch.setattr("cayu.runtime._session_control.ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 5)
            with pytest.raises((RuntimeError, TimeoutError)):
                await _collect(stop)
            await asyncio.gather(run, return_exceptions=True)
            session = await sessions.load(session_id)
            decision = invocation_terminal_decision_from_checkpoint(
                await sessions.load_checkpoint(session_id)
            )
            assert session.status is SessionStatus.INTERRUPTING
            assert decision.outcome is InvocationTerminalOutcome.INTERRUPTED
    await app.aclose()
    return decision


async def _stop_during_model_call(sessions, tasks, session_id: str, *, stage: str) -> None:
    """Decide a stop while the first model call is ``in_flight`` or ``completed``.

    With ``closed``, the turn has already ended and only a queued message is left to
    deliver. The process dies before it publishes the stop, uses the call's answer or
    delivers that message.
    """

    app, _ = _app(sessions, tasks, point="work")
    mark = sessions.mark_model_completion_stage_dispatched
    store = type(sessions)
    deliver = store.deliver_queued_session_messages
    queued = EnqueueSessionMessageRequest(
        session_id=session_id,
        idempotency_key="next",
        content="go",
        delivery_mode=SessionMessageDeliveryMode.ON_IDLE,
    )
    stops: list[asyncio.Task] = []

    async def request_stop() -> None:
        async def stop() -> None:
            with contextlib.suppress(Exception):
                await _collect(
                    app.interrupt_session(
                        InterruptSessionRequest(session_id=session_id, reason="Stop the job")
                    )
                )

        stops.append(asyncio.create_task(stop()))
        async with asyncio.timeout(30):
            while (await sessions.load(session_id)).status is not SessionStatus.INTERRUPTING:
                await asyncio.sleep(0.01)

    async def stop_once_sent(*args, **kwargs):
        dispatched = await mark(*args, **kwargs)
        await request_stop()
        return dispatched

    async def stop_before_delivery(*args, **kwargs):
        kinds = [event.type for event in await sessions.load_events(session_id)]
        if EventType.INTERACTION_COMPLETED in kinds:
            await request_stop()
            return await deliver(*args, **kwargs)
        delivered = await deliver(*args, **kwargs)
        await app.enqueue_session_message(queued)
        return delivered

    async def lose_answer(*args, **kwargs):
        if not stops:
            await request_stop()
        raise OSError("the store is unavailable")

    async def lose_publisher(*args, **kwargs):
        raise RuntimeError("the publisher was lost")

    with pytest.MonkeyPatch.context() as patch:
        if stage == "in_flight":
            patch.setattr(sessions, "mark_model_completion_stage_dispatched", stop_once_sent)
        elif stage == "closed":
            patch.setattr(store, "deliver_queued_session_messages", stop_before_delivery)
        else:
            patch.setattr(sessions, "promote_model_completion_stage", lose_answer)
        patch.setattr(
            SessionFinalization, "prepare_terminal_event_for_atomic_transition", lose_publisher
        )
        patch.setattr("cayu.runtime._session_control.ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 5)
        with contextlib.suppress(Exception):
            await _collect(
                app.run(
                    RunRequest(
                        session_id=session_id,
                        agent_name="worker",
                        messages=[Message.text("user", "go" if stage == "closed" else "work")],
                    )
                )
            )
        await asyncio.gather(*stops)
    await app.aclose()
    active = await sessions.load_active_model_completion_stage(session_id)
    assert (active is None) if stage == "closed" else (active.stage.state == stage)
    decision = invocation_terminal_decision_from_checkpoint(
        await sessions.load_checkpoint(session_id)
    )
    assert (decision.interaction_event_id is None) is (stage == "closed")


async def _run_whose_worker_is_lost(sessions, tasks, session_id: str) -> None:
    """Leave a session ``running`` between two steps with nothing decided about it."""

    app, _ = _app(sessions, tasks, point="work")
    prepare = sessions.prepare_model_completion_stage
    prepared: list[bool] = []

    async def die_on_second_step(*args, **kwargs):
        prepared.append(True)
        if len(prepared) == 2:
            raise SystemExit("the worker died")
        return await prepare(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sessions, "prepare_model_completion_stage", die_on_second_step)
        with contextlib.suppress(SystemExit):
            await _collect(
                app.run(
                    RunRequest(
                        session_id=session_id,
                        agent_name="worker",
                        messages=[Message.text("user", "work")],
                    )
                )
            )
    await app.aclose()


_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9a-f]{32,64}")
_TIME = re.compile(r"\d{4}-\d\d-\d\dT[\d:.]+(Z|\+00:00)")


def _plain(value):
    """The same record without the identities, times and positions that differ between two runs."""

    if isinstance(value, dict):
        return {
            key: _plain(item)
            for key, item in value.items()
            if not key.endswith(("duration_ms", "_sequence"))
        }
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return _TIME.sub("<time>", _ID.sub("<id>", value)) if isinstance(value, str) else value


async def _state(app, hook, session_id: str) -> dict:
    sessions = app.session_store
    session = await sessions.load(session_id)
    task = await app.task_store.load_task(f"job-{session_id}")
    child = await sessions.load(f"child-{session_id}")
    page = await sessions.query_pending_actions(PendingActionQuery(session_id=session_id))
    return {
        "status": session.status,
        "events": [
            (event.type.value, _plain(event.payload))
            for event in await sessions.load_events(session_id)
        ],
        "hooks": _plain(hook.stopped),
        "checkpoint": _plain(await sessions.load_checkpoint(session_id)),
        "pending": ([action.kind for action in page.actions], page.issues),
        "task": None if task is None else (task.status, task.status_reason, _plain(task.error)),
        "child": child.status,
    }


async def _recover(app, session_id: str):
    result = await app.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(session_id=session_id)
    )
    assert await app.drain_background_interruptions(timeout_s=10)
    return result


async def _resume(app, session_id: str) -> object:
    """How a resume ends, or which parts of the agent it is refused for."""

    try:
        events = await _collect(
            app.resume(ResumeRequest(session_id=session_id, messages=[Message.text("user", "go")]))
        )
    except ExecutionProfileMismatchError as refused:
        return refused.changed_component_classes
    return events[-1].type


def _new_id() -> str:
    return f"stopped-{uuid4().hex}"


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("point", ["work", "prepared", "resumed", "ask", "approve", "delegate"])
def test_a_recorded_stop_recovers_the_same_without_a_tool_the_session_used(
    backend, point, tmp_path, request
) -> None:
    async def scenario() -> None:
        sessions, tasks = _stores(backend, tmp_path, request)

        async def recovered(**registered) -> tuple[dict, object]:
            session_id = _new_id()
            decision = await _stop(sessions, tasks, session_id, point=point, lose=lambda: None)
            assert (SESSION_RUN_OPERATION_ID_PAYLOAD_KEY in decision.terminal_payload) is (
                point == "resumed"
            )
            app, hook = _app(sessions, tasks, point=point, **registered)
            result = await _recover(app, session_id)
            assert result.status is SessionStatus.INTERRUPTED
            assert result.actions == (IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT,)
            stopped = [
                (event.id, event.timestamp, event.payload.get("interruption_request_id"))
                for event in await sessions.load_events(session_id)
                if event.type is EventType.SESSION_INTERRUPTED
            ]
            # The stop is published once, as the event its decision names.
            assert stopped[-1] == (
                decision.terminal_event_id,
                decision.observed_at,
                decision.interruption_request_id,
            )
            state = await _state(app, hook, session_id)
            again = await _recover(app, session_id)
            assert again.actions == (IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,)
            assert await _state(app, hook, session_id) == state
            answer = await _resume(app, session_id)
            await app.aclose()
            return state, answer

        expected, resumed = await recovered()
        [published] = expected["hooks"]
        assert published["interruption_type"] == "operator_requested"
        assert published["reason"] == "Stop the job"
        stops = [payload for kind, payload in expected["events"] if kind == "session.interrupted"]
        assert [stop["interruption_type"] for stop in stops].count("operator_requested") == 1
        assert expected["child"] is SessionStatus.INTERRUPTED
        assert "pending_session_interrupt" not in expected["checkpoint"]
        assert "pending_interruption_cascade" not in expected["checkpoint"]
        assert resumed is EventType.SESSION_COMPLETED

        # The stop its own run published answers a resume without the tool the same way.
        published_id = _new_id()
        await _stop(sessions, tasks, published_id, point=point, linked_task=False)
        app, _ = _app(sessions, tasks, point=point, dropped=True)
        refused = await _resume(app, published_id)
        await app.aclose()
        assert ExecutionProfileComponentClass.DIRECT_TOOLS in refused

        changes = [{"dropped": True}]
        if point == "work":
            changes.append({"dropped": True, "model": "another-model"})
        for registered in changes:
            state, answer = await recovered(**registered)
            assert state == expected
            assert answer == refused
        if backend != "memory":
            await sessions.close()
            await tasks.close()

    asyncio.run(asyncio.wait_for(scenario(), 120))


def _copy_stores(root) -> None:
    for name in ("sessions", "tasks"):
        source = sqlite3.connect(root / f"{name}.db")
        target = sqlite3.connect(root / f"crashed-{name}.db")
        source.backup(target)
        source.close()
        target.close()


async def _crashed_stop(tmp_path, session_id: str):
    """The stores of a process that died between deciding a stop and publishing it."""

    sessions = SQLiteSessionStore(tmp_path / "sessions.db")
    tasks = SQLiteTaskStore(tmp_path / "tasks.db")
    copied: list[bool] = []

    def die() -> None:
        if not copied:
            copied.append(True)
            _copy_stores(tmp_path)

    await _stop(sessions, tasks, session_id, point="work", linked_task=False, lose=die)
    await sessions.close()
    await tasks.close()
    return (
        # The restarted process runs after the dead one's leases expired.
        SQLiteSessionStore(
            tmp_path / "crashed-sessions.db",
            ownership_clock=lambda: datetime.now(UTC) + timedelta(hours=1),
        ),
        SQLiteTaskStore(tmp_path / "crashed-tasks.db"),
    )


@pytest.mark.parametrize("sweep", ["orphans", "startup"])
def test_a_sweep_finishes_a_crashed_stop_once_without_the_tool(sweep, tmp_path) -> None:
    async def scenario() -> None:
        session_id = _new_id()
        sessions, tasks = await _crashed_stop(tmp_path, session_id)
        app, hook = _app(sessions, tasks, point="work", dropped=True)
        if sweep == "orphans":
            [result] = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            assert result.session_id == session_id
            assert result.actions == (IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT,)
        else:
            assert (
                await app.resume_pending_interruption_cascades(interrupting_inactive_for_seconds=0)
                == 1
            )
            assert (await app.get_startup_recovery_status()).blocked_sessions == ()
        assert await app.drain_background_interruptions(timeout_s=10)
        state = await _state(app, hook, session_id)
        assert state["status"] is SessionStatus.INTERRUPTED
        assert state["child"] is SessionStatus.INTERRUPTED
        assert len(hook.stopped) == 1
        assert await app.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        assert await _state(app, hook, session_id) == state
        await app.aclose()
        await sessions.close()
        await tasks.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


def test_a_recorded_stop_waits_for_an_agent_registered_nowhere() -> None:
    async def scenario() -> None:
        sessions, tasks, session_id = InMemorySessionStore(), InMemoryTaskStore(), _new_id()
        await _stop(sessions, tasks, session_id, point="work", lose=lambda: None)
        before = await sessions.load_checkpoint(session_id)
        app = CayuApp(session_store=sessions, task_store=tasks, enable_logging=False)
        result = await _recover(app, session_id)
        assert result.actions == (IncompleteSessionRecoveryAction.SKIPPED_UNREGISTERED_AGENT,)
        assert (await sessions.load(session_id)).status is SessionStatus.INTERRUPTING
        assert await sessions.load_checkpoint(session_id) == before
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("state", ["running", "retained-round", "environment"])
def test_recovery_still_refuses_a_changed_agent_when_more_than_a_stop_is_left(
    state, monkeypatch
) -> None:
    async def leave_the_round(self, **kwargs):
        return
        yield  # pragma: no cover

    if state == "retained-round":
        # A stop closes the round before it is decided. This one left it open.
        monkeypatch.setattr(
            SessionInterruptionCleanup,
            "close_durable_pending_tool_round_after_interrupt",
            leave_the_round,
        )

    async def scenario() -> None:
        sessions, tasks, session_id = InMemorySessionStore(), InMemoryTaskStore(), _new_id()
        point = "delegate" if state == "retained-round" else "work"
        if state == "running":
            await _run_whose_worker_is_lost(sessions, tasks, session_id)
        else:
            await _stop(
                sessions,
                tasks,
                session_id,
                point=point,
                lose=lambda: None,
                environment="one" if state == "environment" else None,
            )
        assert ("pending_tool_round" in await sessions.load_checkpoint(session_id)) is (
            state == "retained-round"
        )
        status = (await sessions.load(session_id)).status
        app, hook = _app(
            sessions,
            tasks,
            point=point,
            dropped=True,
            environment="two" if state == "environment" else None,
        )
        for _ in range(2):
            with pytest.raises(ExecutionProfileMismatchError):
                await _recover(app, session_id)
        assert (await sessions.load(session_id)).status is status
        rejected = [
            event
            for event in await sessions.load_events(session_id)
            if event.type is EventType.SESSION_EXECUTION_PROFILE_REJECTED
        ]
        assert len(rejected) == 1
        assert hook.stopped == []
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("stage", ["in_flight", "completed", "closed"])
def test_a_stop_that_recovery_cannot_publish_alone_still_needs_the_profile(
    backend, stage, tmp_path, request
) -> None:
    async def scenario() -> None:
        sessions, tasks = _stores(backend, tmp_path, request)
        session_id = _new_id()
        await _stop_during_model_call(sessions, tasks, session_id, stage=stage)
        app, hook = _app(sessions, tasks, point="work", dropped=True)
        item = await _plan_item(app, session_id)
        assert item.registration.status is RecoveryRegistrationStatus.INCOMPATIBLE
        assert item.registration.reason_code == "ExecutionProfileMismatchError"
        assert item.registration.validated_execution_profile_fingerprint is None
        assert item.allowed_actions == (RecoveryPlanAction.LEAVE_INTACT,)
        before = await sessions.load(session_id)
        checkpoint = await sessions.load_checkpoint(session_id)
        for _ in range(3):
            with pytest.raises(ExecutionProfileMismatchError):
                await _recover(app, session_id)
        after = await sessions.load(session_id)
        assert (after.status, after.run_epoch) == (SessionStatus.INTERRUPTING, before.run_epoch)
        assert await sessions.load_checkpoint(session_id) == checkpoint
        active = await sessions.load_active_model_completion_stage(session_id)
        assert (active is None) if stage == "closed" else (active.stage.state == stage)
        kinds = [event.type for event in await sessions.load_events(session_id)]
        assert kinds.count(EventType.SESSION_EXECUTION_PROFILE_REJECTED) == 1
        assert hook.stopped == []
        await app.aclose()
        if backend != "memory":
            await sessions.close()
            await tasks.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


def test_a_stop_decided_after_its_turn_closed_is_refused_before_any_claim() -> None:
    async def scenario() -> None:
        sessions, tasks = InMemorySessionStore(), InMemoryTaskStore()
        session_id = _new_id()
        await _stop_during_model_call(sessions, tasks, session_id, stage="closed")
        before = (await sessions.load(session_id), await sessions.load_checkpoint(session_id))
        # Recovery publishes this stop only with the agent that decided it.
        app, _ = _app(sessions, tasks, point="work", dropped=True)
        for _ in range(2):
            with pytest.raises(ExecutionProfileMismatchError):
                await _recover(app, session_id)
        after = await sessions.load(session_id)
        assert (after.status, after.run_epoch) == (before[0].status, before[0].run_epoch)
        assert await sessions.load_checkpoint(session_id) == before[1]
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


def test_a_stop_of_another_interaction_than_the_profiles_is_not_recorded_for_it() -> None:
    async def scenario() -> None:
        sessions, tasks = InMemorySessionStore(), InMemoryTaskStore()
        session_id = _new_id()
        decision = await _stop(sessions, tasks, session_id, point="work", lose=lambda: None)
        session = await sessions.load(session_id)
        checkpoint = await sessions.load_checkpoint(session_id)
        profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
        assert _records_stop_of_invocation(session, checkpoint, profile)

        def event_id(kind: str) -> str:
            return invocation_terminal_event_id(
                outcome=decision.outcome,
                session_id=session_id,
                session_instance_id=decision.session_instance_id,
                run_epoch=decision.run_epoch,
                interaction_id="another-interaction",
                source_id=decision.interruption_request_id,
                event_kind=kind,
            )

        other = build_invocation_terminal_decision(
            outcome=decision.outcome,
            session_id=session_id,
            session_instance_id=decision.session_instance_id,
            run_epoch=decision.run_epoch,
            profile_interaction_id=decision.profile_interaction_id,
            interaction_id="another-interaction",
            execution_profile_fingerprint=decision.execution_profile_fingerprint,
            interaction_event_id=event_id("interaction"),
            terminal_event_id=event_id("session"),
            observed_at=decision.observed_at,
            terminal_payload=decision.terminal_payload,
            interruption_request_id=decision.interruption_request_id,
        )
        checkpoint = dict(checkpoint)
        del checkpoint[INVOCATION_TERMINAL_DECISION_CHECKPOINT_KEY]
        checkpoint = checkpoint_with_invocation_terminal_decision(checkpoint, other)
        assert not _records_stop_of_invocation(session, checkpoint, profile)

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("resource", ["deferred", "pending", "bound"])
def test_a_recorded_stop_removes_its_environment_without_the_tool(
    backend, resource, tmp_path, request
) -> None:
    async def scenario() -> None:
        sessions, tasks = _stores(backend, tmp_path, request)
        removals = 0 if resource == "bound" else 1

        async def recovered(*, dropped: bool):
            session_id = _new_id()
            point = "creating" if resource == "pending" else "work"
            lost = _Factory(resource=resource, root=tmp_path)
            lost.alive = False
            await _stop(sessions, tasks, session_id, point=point, lose=lambda: None, factory=lost)
            assert lost.removed == []
            factory = _Factory(resource=resource, root=tmp_path)
            app, hook = _app(sessions, tasks, point=point, dropped=dropped, factory=factory)
            result = await _recover(app, session_id)
            state = await _state(app, hook, session_id)
            again = await _recover(app, session_id)
            assert again.actions == (IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,)
            assert len(factory.removed) == len(factory.removal_requirements) == removals
            for requirements in factory.removal_requirements:
                # Without the tool, the Agent's own requirements arrive and no tool's do.
                if dropped:
                    assert requirements == _AGENT_REQUIREMENTS
                else:
                    assert requirements.required_executables == ("sh",)
                    [clause] = requirements.tool_requirements
                    assert clause.tool_name == "needs_shell"
            await app.aclose()
            return result.status, result.actions, state

        expected = await recovered(dropped=False)
        assert expected[0] is SessionStatus.INTERRUPTED
        assert expected[1].count(IncompleteSessionRecoveryAction.REAPED_ALLOCATION) == removals
        assert IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT in expected[1]
        assert len(expected[2]["hooks"]) == 1
        assert await recovered(dropped=True) == expected
        if backend != "memory":
            await sessions.close()
            await tasks.close()

    asyncio.run(asyncio.wait_for(scenario(), 90))


async def _plan(app, session_id: str):
    return await app.plan_recovery(
        RecoveryPlanRequest(
            selection=RecoveryPlanSelection(session_ids=(session_id,), inactive_for_seconds=None)
        )
    )


async def _plan_item(app, session_id: str):
    [item] = (await _plan(app, session_id)).items
    return item


@pytest.mark.parametrize("dropped", [False, True])
def test_a_plan_claims_only_a_profile_it_validated_and_publishes_the_stop(dropped) -> None:
    async def scenario() -> None:
        sessions, tasks, session_id = InMemorySessionStore(), InMemoryTaskStore(), _new_id()
        await _stop(sessions, tasks, session_id, point="work", linked_task=False, lose=lambda: None)
        app, hook = _app(sessions, tasks, point="work", dropped=dropped)
        before = await _state(app, hook, session_id)
        plan = await _plan(app, session_id)
        assert await _state(app, hook, session_id) == before
        [item] = plan.items
        registration = item.registration
        if dropped:
            assert registration.status is RecoveryRegistrationStatus.TERMINALIZATION_ONLY
            assert registration.reason_code == "recorded_stop_does_not_require_executable_profile"
            assert registration.validated_execution_profile_fingerprint is None
        else:
            assert registration.status is RecoveryRegistrationStatus.READY
            assert (
                registration.validated_execution_profile_fingerprint
                == registration.expected_execution_profile_fingerprint
            )
        assert item.blockers == ()
        assert item.allowed_actions == (
            RecoveryPlanAction.LEAVE_INTACT,
            RecoveryPlanAction.AUTOMATIC_REPAIR,
        )
        receipt = await app.execute_recovery(
            RecoveryExecutionRequest(plan=plan, execution_id="publish-the-stop")
        )
        assert receipt.items[0].status is RecoveryItemExecutionStatus.EXECUTED
        assert receipt.items[0].final_session_status is SessionStatus.INTERRUPTED
        assert len(hook.stopped) == 1
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_concurrent_recoveries_without_the_tool_publish_one_stop(
    backend, tmp_path, request
) -> None:
    async def scenario() -> None:
        sessions, tasks = _stores(backend, tmp_path, request)
        session_id = _new_id()
        decision = await _stop(sessions, tasks, session_id, point="work", lose=lambda: None)
        apps = [_app(sessions, tasks, point="work", dropped=True) for _ in range(3)]
        results = await asyncio.gather(*(_recover(app, session_id) for app, _ in apps))
        actions = [action for result in results for action in result.actions]
        assert actions.count(IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT) == 1
        assert sum(len(hook.stopped) for _, hook in apps) == 1
        assert [
            event.id
            for event in await sessions.load_events(session_id)
            if event.type is EventType.SESSION_INTERRUPTED
        ] == [decision.terminal_event_id]
        assert (await sessions.load(session_id)).status is SessionStatus.INTERRUPTED
        for app, _ in apps:
            await app.aclose()
        if backend != "memory":
            await sessions.close()
            await tasks.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("dropped", [False, True])
def test_a_recovery_that_fails_before_publishing_is_retried_once(dropped) -> None:
    async def scenario() -> None:
        sessions, tasks, session_id = InMemorySessionStore(), InMemoryTaskStore(), _new_id()
        decision = await _stop(sessions, tasks, session_id, point="work", lose=lambda: None)
        app, _ = _app(sessions, tasks, point="work", dropped=True)

        async def fail(*args, **kwargs):
            raise RuntimeError("recovery died")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(SessionFinalization, "prepare_terminal_event_for_atomic_transition", fail)
            with pytest.raises(RuntimeError, match="recovery died"):
                await _recover(app, session_id)
        assert (await sessions.load(session_id)).status is SessionStatus.INTERRUPTING
        await app.aclose()
        app, hook = _app(sessions, tasks, point="work", dropped=dropped)
        result = await _recover(app, session_id)
        assert result.actions == (IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT,)
        assert len(hook.stopped) == 1
        assert [
            event.id
            for event in await sessions.load_events(session_id)
            if event.type is EventType.SESSION_INTERRUPTED
        ] == [decision.terminal_event_id]
        again = await _recover(app, session_id)
        assert again.actions == (IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,)
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))
