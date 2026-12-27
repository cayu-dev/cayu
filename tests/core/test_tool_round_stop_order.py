"""A stop of a running tool round is published before its run's consumer gets the round's events."""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import itertools
import json
import re
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Coroutine
from datetime import UTC, datetime
from decimal import Decimal
from functools import partial
from typing import Any, TypeVar
from uuid import uuid4

import httpx
import pytest
from tests.core import test_recovery_owner_settlement as recoveries
from tests.core._event_projection_support import private_events_for_public_events
from tests.core._recovery_settlement_observers import InterruptionHook
from tests.core.test_provider_operation_offline_recovery import (
    _OfflineOperationProvider,
    _prepare_explicit_fallback_resolution,
)
from tests.core.test_resume_settlement_exits import _BoundWorkspaceFactory
from tests.core.test_sleep_until import _Clock, _StableScriptedProvider
from tests.core.test_user_input import _crashed_user_input_resume_events
from tests.runtime.runtime_tool_support import PureRecordingTool

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.approvals.tools import (
    ToolApprovalDecision,
    ToolApprovalRecoveryOutcome,
    ToolApprovalRequest,
)
from cayu.approvals.user_input import UserInputRecoveryRequest, UserInputResponse
from cayu.budgets import BudgetLimit, BudgetReservation
from cayu.budgets._store_ledgers import session_store_budget_ledger
from cayu.configuration import CayuConfig, ToolExecutionConfig
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.events import Event
from cayu.observability.hooks import RuntimeHook
from cayu.providers.base import ModelRequest, ModelStreamEvent
from cayu.providers.operations import ProviderOperationStatus
from cayu.runtime import _session_control
from cayu.runtime._environment_lifecycle import EnvironmentLifecycle
from cayu.runtime._interruption_coordinator import BackgroundInterruptionCoordinator
from cayu.runtime._recovery_ownership import RecoveryOwnership
from cayu.runtime._session_control import ForwardedStream
from cayu.runtime._session_finalization import SessionFinalization, _yielded_once_published
from cayu.runtime._terminal_event_publication import TerminalEventPublication
from cayu.runtime._terminal_finalization_lifetime import InterruptionFinalization
from cayu.runtime._tool_invocation.admission import ToolInvocationAdmission
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.server import ServerConfig, create_server
from cayu.server import routes as server_routes
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest
from cayu.sessions.requests import InterruptSessionRequest
from cayu.storage import PostgresSessionStore, SQLiteSessionStore
from cayu.storage.migrations import SchemaMode
from cayu.tasks import InMemoryTaskStore
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy
from cayu.tools.subagents import SubagentSpec, SubagentTool
from cayu.tools.user_input import UserInputTool
from cayu.workspaces.local import LocalWorkspace

_GENERATED = re.compile(
    r"\d{4}-\d\d-\d\d[T ][^\"]*"
    r"|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
    r"|[0-9a-f]{32,64}"
    r"|cayu_authority_v1[\w.-]*"
    r'|(?<=duration_ms": )[\d.]+|(?<="start_event_sequence": )\d+'
)
_T = TypeVar("_T")
_LIMITED_MODEL = "claude-sonnet-5"

# Per round: the calls the model asks for, how many run at once, and what it runs in.
_ROUNDS = {
    "one_call": (["wait"], 1, None),
    "one_after_another": (["fast", "wait", "later"], 1, None),
    "side_by_side": (["fast", "wait", "later"], 2, None),
    "outside_effect": (["send"], 1, None),
    "in_a_workspace": (["edit", "later"], 1, "workspace"),
    "in_a_created_environment": (["fast", "edit"], 1, "factory"),
    "asks_for_approval": (["fast", "ask"], 2, None),
    "child_session": (["fast", "subagent"], 1, None),
    "finishes_when_cancelled": (["finish", "later"], 1, None),
}
_APPROVED_CALL = "approved_call"
_ROUND_AFTER_APPROVAL = "round_after_approval"
_MODEL_STEP = "model_step"
# Only a wait that would never end should run into these. A scenario that usually takes ten
# seconds has taken over thirty on a busy machine, so they leave room for that.
_SCENARIO_S = 120
_STEP_S = 60


def _identity(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=f"tests:tool-round-stop-order:{name}", behavior_version="1", implementation_version="1"
    )


class _RoundTool(Tool):
    """Returns at once, or runs until it is stopped or released."""

    def __init__(self, name: str, started: asyncio.Event, release: asyncio.Event) -> None:
        effects = {"send": ToolEffect.EXTERNAL, "edit": ToolEffect.IDEMPOTENT}
        self.spec = ToolSpec(
            name=name,
            description=name,
            input_schema={"type": "object", "properties": {}},
            execution_profile_identity=_identity(name),
            max_terminal_payload_bytes=64 * 1024,
            effect=effects.get(name, ToolEffect.NONE),
            workspace_mutation=name == "edit",
            parallel_safe=name != "edit",
        )
        self._started, self._release = started, release

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        if self.spec.name not in {"fast", "later", "ask"}:
            self._started.set()
            try:
                await self._release.wait()
            except asyncio.CancelledError:
                if self.spec.name not in {"finish", "confirm"}:
                    raise
        return ToolResult(content=self.spec.name)


class _Provider(_StableScriptedProvider):
    """Answers at once, or once it is released when it holds the step after a round."""

    def __init__(self, rounds: _Rounds) -> None:
        super().__init__(response_factory=rounds._respond)
        self._rounds = rounds

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        if self._rounds.shape == _MODEL_STEP and request.messages[-1].role == "tool":
            self._rounds.started.set()
            await self._rounds.release.wait()
        async for event in super().stream(request):
            yield event


class _AfterStop(RuntimeHook):
    """Runs what a test gives it after a stop, once the test has armed it."""

    name = "after_stop"

    def __init__(self) -> None:
        self.act: Callable[[], Awaitable[None]] | None = None
        self.finished = 0

    async def after_session_interrupted(self, context) -> None:
        if self.act is not None:
            await self.act()
            self.finished += 1


class _Rounds:
    """One session whose turn is a single tool round, and the apps that serve it."""

    def __init__(
        self, sessions, shape: str, root=None, *, limited: bool = False, hook=None
    ) -> None:
        approved = {
            _APPROVED_CALL: (["confirm", "later"], 1, None),
            _ROUND_AFTER_APPROVAL: (["fast", "ask"], 1, None),
            _MODEL_STEP: (["fast"], 1, None),
        }
        self.calls, width, place = (_ROUNDS | approved)[shape]
        self.shape, self.sessions, self.limited = shape, sessions, limited
        self.session_id = f"s_{uuid4().hex}"
        self.started, self.release = asyncio.Event(), asyncio.Event()
        # The consumer has the first event of the stopped round.
        self.received = asyncio.Event()
        self.fail_next_step = False
        self.hook = hook
        # The calls the model asks for once it has the round's results.
        self.next_calls = ["fast", "wait"] if shape == _ROUND_AFTER_APPROVAL else []
        clock = _Clock(datetime.now(UTC))
        tasks = InMemoryTaskStore(clock=clock)
        self.apps = [self._build(tasks, clock, width, place, root) for _ in range(2)]
        self.app, self.other = self.apps

    def _build(self, tasks, clock, width: int, place: str | None, root) -> CayuApp:
        app = CayuApp(
            session_store=self.sessions,
            task_store=tasks,
            runtime_hooks=[] if self.hook is None else [self.hook],
            enable_logging=False,
            clock=clock,
            config=CayuConfig(tool_execution=ToolExecutionConfig(max_parallel_tool_calls=width)),
        )
        provider = _Provider(self)
        if self.limited:
            provider.name = "anthropic"
        app.register_provider(provider, default=True)
        if place == "workspace":
            root.mkdir(exist_ok=True)
            workspace = LocalWorkspace(root, workspace_id="round")
            app.register_environment(
                Environment(EnvironmentSpec(name="local"), workspace=workspace), default=True
            )
        elif place == "factory":
            app.register_environment_factory(
                EnvironmentSpec(name="local"), _BoundWorkspaceFactory(root), default=True
            )
        names = {name for name in self.calls if name != "subagent"} | {"wait"}
        tools: list[Tool] = [_RoundTool(name, self.started, self.release) for name in sorted(names)]
        model = _LIMITED_MODEL if self.limited else "scripted-model"
        app.register_agent(
            AgentSpec(name="child", model=model),
            tools=[_RoundTool("wait", self.started, self.release)],
        )
        if "subagent" in self.calls:
            children = {"child": SubagentSpec(agent_name="child")}
            tools.append(
                SubagentTool(app, agents=children, execution_profile_identity=_identity("child"))
            )
        app.register_agent(
            AgentSpec(name="worker", model=model),
            tools=tools,
            tool_policy=AlwaysRequireApprovalToolPolicy(tools=["ask", "confirm"]),
        )
        return app

    def _respond(self, request: ModelRequest):
        last = request.messages[-1]
        said = getattr(last.content[0], "text", "") if last.role == "user" else ""
        usage = {"usage": {"input_tokens": 1000, "output_tokens": 0, "total_tokens": 1000}}
        asked = {"finish_reason": "tool_calls", **(usage if self.limited else {})}
        if said == "go":
            child = {"agent": "child", "task": "child work"}
            return [
                *(
                    ModelStreamEvent.tool_call(
                        id=f"call_{index}", name=name, arguments=child if name == "subagent" else {}
                    )
                    for index, name in enumerate(self.calls)
                ),
                ModelStreamEvent.completed(asked),
            ]
        if "child work" in said:
            return [
                ModelStreamEvent.tool_call(id="child_call", name="wait", arguments={}),
                ModelStreamEvent.completed(asked),
            ]
        if last.role == "tool" and self.next_calls:
            names, self.next_calls = self.next_calls, []
            return [
                *(ModelStreamEvent.tool_call(id=f"next_{n}", name=n, arguments={}) for n in names),
                ModelStreamEvent.completed(asked),
            ]
        if last.role == "tool" and self.fail_next_step:
            raise RuntimeError("The model could not answer.")
        return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed(usage)]

    def run(self, word: str = "go"):
        limit = BudgetLimit.usd(
            1,
            scope="causal",
            key=self.session_id,
            reservation=BudgetReservation(max_input_tokens=2000, max_output_tokens=0),
        )
        return self.app.run(
            RunRequest(
                agent_name="worker",
                session_id=self.session_id,
                messages=[Message.text("user", word)],
                budget_limits=(limit,) if self.limited else (),
            )
        )

    def resume(self, word: str = "go"):
        return self.app.resume(
            ResumeRequest(session_id=self.session_id, messages=[Message.text("user", word)])
        )

    async def approve(self) -> AsyncGenerator[Event, None]:
        """Run to the round's approval, then return the stream that carries out the call."""

        events = [event async for event in self.run()]
        [asked] = [event.payload["approval"] for event in events if "approval" in event.payload][:1]
        names = ("approval_id", "tool_round_id", "tool_call_id")
        self.approval = ToolApprovalRequest(
            session_id=self.session_id,
            decision=ToolApprovalDecision.APPROVE,
            **{name: asked[name] for name in names},
        )
        return self.app.resolve_tool_approval(self.approval)

    async def stop(self, by: str = "same_app") -> list[Event]:
        app = self.other if by == "another_app" else self.app
        request = InterruptSessionRequest(session_id=self.session_id)
        return [event async for event in app.interrupt_session(request)]

    async def status(self) -> SessionStatus:
        return (await self.sessions.load(self.session_id)).status

    async def events(self) -> list[Event]:
        query = EventQuery(session_id=self.session_id, limit=500)
        return [record.event for record in await self.sessions.query_events(query)]

    async def close(self) -> None:
        for app in self.apps:
            await app.aclose()


def _run(scenario: Coroutine[Any, Any, _T]) -> _T:
    """Run a scenario that would otherwise wait for ever when a stop does not arrive."""

    async def bounded() -> _T:
        return await asyncio.wait_for(scenario, _SCENARIO_S)

    return asyncio.run(bounded())


def _comparable(value: object, session_id: str) -> str:
    text = json.dumps(value, sort_keys=True, default=str).replace(session_id, "<session>")
    return _GENERATED.sub("*", text)


def _once(events: list[tuple]) -> list[tuple]:
    """The stream without the exact repeats of an uncertain effect."""

    unknown = EventType.TOOL_EFFECT_OUTCOME_UNKNOWN
    return [e for i, e in enumerate(events) if e[0] is not unknown or e not in events[:i]]


def _forward_at_once(monkeypatch) -> None:
    """Let a stopping run's events through as they come, as before they were held."""

    monkeypatch.setattr(
        ForwardedStream, "stopping", property(lambda run: False, lambda run, value: None)
    )


async def _stop_a_round(
    rounds: _Rounds,
    monkeypatch,
    *,
    start: str = "run",
    by: str = "same_app",
    consumer: str = "reads",
    first: EventType | None = None,
) -> dict:
    """Stop the round once a call runs, or its approval opens, and say how that ended."""

    if start == "resume":
        assert [event async for event in rounds.run("hello")]
    if start == "approval":
        stream = await rounds.approve()
    else:
        stream = rounds.resume() if start == "resume" else rounds.run()
    before = len(await rounds.events()) if start != "run" else 0
    caller = contextvars.copy_context()
    stops: list[asyncio.Task] = []
    cancelled = asyncio.Event()
    cancel_active_runs = rounds.app._session_control.cancel_active_runs
    pause_for_approval = ToolInvocationAdmission.pause_for_approval
    seen: list[Event] = []
    at_first: dict = {}
    reader: asyncio.Task | None = None

    def start_stop() -> None:
        # Its caller is not the run, so it must not inherit the run's fence.
        stops.append(asyncio.create_task(rounds.stop(by), context=caller.copy()))

    async def stop_is_durable() -> None:
        while await rounds.status() is SessionStatus.RUNNING:
            await asyncio.sleep(0.002)

    async def stop_when_running() -> None:
        await rounds.started.wait()
        start_stop()
        if by == "another_app":
            await stop_is_durable()
            if consumer == "is_cancelled":
                assert reader is not None
                reader.cancel()
            else:
                rounds.release.set()

    def note_cancelled(session_id: str) -> bool:
        signalled = cancel_active_runs(session_id)
        cancelled.set()
        return signalled

    async def stop_while_opening(self, **options):
        opened = await pause_for_approval(self, **options)
        start_stop()
        await cancelled.wait()
        return opened

    async def read() -> None:
        async for event in stream:
            seen.append(event)
            if consumer == "emits" and event.type != "custom.seen":
                note = Event(
                    type="custom.seen",
                    session_id=rounds.session_id,
                    payload={"kind": str(event.type)},
                )
                await asyncio.create_task(rounds.app.emit_event(note), context=caller.copy())
            if at_first or not stops or await rounds.status() is SessionStatus.RUNNING:
                continue
            if first is not None and event.type is not first:
                continue
            at_first["event"] = event.type
            rounds.received.set()
            if consumer in {"waits", "is_cancelled"}:
                await asyncio.wait(stops)
            at_first["status"] = await rounds.status()
            at_first["owned"] = rounds.app._session_control.is_emitting_interrupted(
                rounds.session_id
            )
            stored = [event.type for event in await rounds.events()]
            at_first["published"] = stored[before:].count(EventType.SESSION_INTERRUPTED)
            if consumer in {"closes", "never_reads_again"}:
                return

    with monkeypatch.context() as patch:
        watcher = None
        if rounds.shape == "asks_for_approval":
            patch.setattr(rounds.app._session_control, "cancel_active_runs", note_cancelled)
            patch.setattr(ToolInvocationAdmission, "pause_for_approval", stop_while_opening)
        else:
            watcher = asyncio.create_task(stop_when_running(), context=caller.copy())
        reader = asyncio.create_task(read())
        [failure] = await asyncio.gather(reader, return_exceptions=True)
        if watcher is not None:
            await watcher
        if consumer == "closes":
            await asyncio.create_task(stream.aclose())
        [stopped] = await asyncio.gather(*stops, return_exceptions=True)
        if consumer == "never_reads_again":
            await asyncio.create_task(stream.aclose())
    events = (await rounds.events())[before:]
    checkpoint = await rounds.sessions.load_checkpoint(rounds.session_id) or {}
    return {
        "at_first": at_first,
        "failure": None if failure is None else type(failure),
        "stop": [event.type for event in stopped] if isinstance(stopped, list) else repr(stopped),
        "stream": [
            (event.type, _comparable(event.payload, rounds.session_id), event.id) for event in seen
        ],
        "events": [event.type for event in events],
        "payloads": [_comparable(event.payload, rounds.session_id) for event in events],
        "transcript": [
            _comparable(message.model_dump(mode="json"), rounds.session_id)
            for message in await rounds.sessions.load_transcript(rounds.session_id)
        ],
        "status": await rounds.status(),
        "round_open": "pending_tool_round" in checkpoint,
        "owned": rounds.app._session_control.is_emitting_interrupted(rounds.session_id),
        "active": rounds.app._session_control.has_active_tasks(rounds.session_id),
        "open_streams": len(rounds.app._session_control._forwarded_streams),
    }


def _assert_stopped_before_the_first_event(seen: dict) -> None:
    assert seen["at_first"]["status"] is SessionStatus.INTERRUPTED
    assert seen["at_first"]["published"] == 1
    # Its hooks have run too, so nothing is left to do for it.
    assert not seen["at_first"]["owned"]
    assert seen["stop"] == [EventType.SESSION_INTERRUPTED]
    assert seen["events"].count(EventType.SESSION_INTERRUPTED) == 1
    assert not seen["owned"] and not seen["active"] and not seen["open_streams"]


@pytest.fixture(scope="module")
def sqlite_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("tool_round_stop_order") / "sessions.db"
    asyncio.run(SQLiteSessionStore(path).load("s_none"))
    return path


@pytest.fixture(scope="module")
def postgres_schema(postgres_dsn):
    store = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
    asyncio.run(store.load("s_none"))
    return postgres_dsn


@pytest.fixture
def sessions(request):
    # Each session has its own id, so the runs can share one database per store.
    backend = getattr(request, "param", "memory")
    if backend == "memory":
        return InMemorySessionStore()
    if backend == "sqlite":
        return SQLiteSessionStore(request.getfixturevalue("sqlite_path"))
    return PostgresSessionStore(
        request.getfixturevalue("postgres_schema"), schema_mode=SchemaMode.CREATE
    )


@pytest.mark.parametrize(
    ("shape", "start"),
    [
        *((shape, start) for shape in _ROUNDS for start in ("run", "resume")),
        (_APPROVED_CALL, "approval"),
    ],
)
def test_a_consumer_that_keeps_reading_sees_the_same_events_in_the_same_order(
    shape, start, monkeypatch, tmp_path
) -> None:
    async def scenario() -> tuple[dict, dict]:
        ends = []
        for held in (False, True):
            rounds = _Rounds(InMemorySessionStore(), shape, tmp_path / str(held))
            try:
                with monkeypatch.context() as patch:
                    if not held:
                        _forward_at_once(patch)
                    ends.append(await _stop_a_round(rounds, monkeypatch, start=start))
            finally:
                await rounds.close()
        return ends[0], ends[1]

    at_once, held = _run(scenario())
    _assert_stopped_before_the_first_event(held)
    assert at_once["at_first"]["status"] is SessionStatus.INTERRUPTING
    assert len({event_id for *_, event_id in held["stream"]}) == len(held["stream"])
    assert [event[:2] for event in held["stream"]] == _once(
        [event[:2] for event in at_once["stream"]]
    )
    # Before, a round left open by an uncertain effect delivered that effect twice.
    repeats = len(at_once["stream"]) - len(held["stream"])
    assert repeats == (shape in {"outside_effect", "child_session"})
    for ending in ("failure", "stop", "events", "payloads", "transcript", "status", "round_open"):
        assert held[ending] == at_once[ending], ending


@pytest.mark.parametrize(
    "shape",
    # A call that finishes when it is cancelled leaves its run registered while it is stopped.
    ["one_after_another", "outside_effect", "finishes_when_cancelled", _APPROVED_CALL],
)
def test_events_the_consumer_emits_on_receiving_an_event_reach_its_stream(shape, monkeypatch):
    async def scenario() -> list[dict]:
        ends = []
        for held in (False, True):
            rounds = _Rounds(InMemorySessionStore(), shape)
            start = "approval" if shape == _APPROVED_CALL else "run"
            try:
                with monkeypatch.context() as patch:
                    if not held:
                        _forward_at_once(patch)
                    ends.append(
                        await _stop_a_round(rounds, monkeypatch, start=start, consumer="emits")
                    )
            finally:
                await rounds.close()
        return ends

    at_once, held = _run(scenario())
    # Identifiers in payloads carry the event's place in the store, which the stop changes.
    streams = [
        [(kind, re.sub(r"cayu_event_\d+", "*", payload)) for kind, payload, _ in end["stream"]]
        for end in (at_once, held)
    ]
    assert streams[1] == _once(streams[0])
    # An approved call has no registered run, so its stream never carried such events.
    assert ("custom.seen" in [kind for kind, _ in streams[1]]) == (shape != _APPROVED_CALL)
    # The stop is published first, so an event emitted on a held one is stored after it.
    published = held["events"].index(EventType.SESSION_INTERRUPTED)
    assert set(held["events"][published + 1 :]) == {"custom.seen"}


@pytest.mark.parametrize("consumer", ["waits", "closes", "never_reads_again"])
@pytest.mark.parametrize(
    ("shape", "sessions", "by"),
    [
        *((shape, "memory", "same_app") for shape in [*_ROUNDS, _APPROVED_CALL]),
        ("side_by_side", "memory", "another_app"),
        *(
            (shape, backend, "same_app")
            for backend in ("sqlite", "postgres")
            for shape in ("one_after_another", "outside_effect", _APPROVED_CALL)
        ),
        ("side_by_side", "sqlite", "another_app"),
        ("side_by_side", "postgres", "another_app"),
    ],
    indirect=["sessions"],
)
def test_a_stop_does_not_wait_for_the_consumer(
    shape, sessions, by, consumer, monkeypatch, tmp_path
) -> None:
    async def scenario() -> dict:
        rounds = _Rounds(sessions, shape, tmp_path / "root")
        try:
            start = "approval" if shape == _APPROVED_CALL else "run"
            return await _stop_a_round(rounds, monkeypatch, start=start, by=by, consumer=consumer)
        finally:
            await rounds.close()

    seen = _run(scenario())
    _assert_stopped_before_the_first_event(seen)
    # The stop of an approved call publishes no turn of its own.
    assert seen["events"].count(EventType.TURN_COMPLETED) == (shape != _APPROVED_CALL)


async def _until_it_can_be_resumed(store, session_id: str) -> None:
    """Wait until the stop has been passed on to child sessions; a resume is refused before."""

    async def passed_on() -> None:
        while "pending_interruption_cascade" in (await store.load_checkpoint(session_id) or {}):
            await asyncio.sleep(0.002)

    await asyncio.wait_for(passed_on(), _STEP_S)


def _finish_the_call_once_the_stop_is_stored(patch, release: asyncio.Event) -> None:
    transition = InMemorySessionStore.transition_status_and_checkpoint

    async def store_the_stop(self, *args, **kwargs):
        session = await transition(self, *args, **kwargs)
        if kwargs.get("to_status") is SessionStatus.INTERRUPTING:
            release.set()
        return session

    patch.setattr(InMemorySessionStore, "transition_status_and_checkpoint", store_the_stop)


def test_a_call_that_finishes_before_the_stop_reaches_the_run_is_held(monkeypatch) -> None:
    async def scenario() -> dict:
        rounds = _Rounds(InMemorySessionStore(), "one_after_another")
        prepare = InterruptionFinalization.prepare_dispatch

        async def prepare_slowly(self, **options):
            await asyncio.sleep(0.05)
            return await prepare(self, **options)

        try:
            with monkeypatch.context() as patch:
                _finish_the_call_once_the_stop_is_stored(patch, rounds.release)
                patch.setattr(InterruptionFinalization, "prepare_dispatch", prepare_slowly)
                return await _stop_a_round(rounds, monkeypatch, consumer="waits")
        finally:
            await rounds.close()

    seen = _run(scenario())
    _assert_stopped_before_the_first_event(seen)
    assert seen["at_first"]["event"] is EventType.TOOL_CALL_COMPLETED


def test_a_stop_that_fails_after_it_is_stored_still_lets_every_event_through(monkeypatch) -> None:
    async def scenario() -> dict:
        rounds = _Rounds(InMemorySessionStore(), "one_after_another")

        async def fail_to_prepare(self, **options):
            raise RuntimeError("The stop's caller failed.")

        try:
            with monkeypatch.context() as patch:
                _finish_the_call_once_the_stop_is_stored(patch, rounds.release)
                patch.setattr(InterruptionFinalization, "prepare_dispatch", fail_to_prepare)
                return await _stop_a_round(rounds, monkeypatch)
        finally:
            await rounds.close()

    seen = _run(scenario())
    assert "The stop's caller failed." in seen["stop"]
    assert seen["status"] is SessionStatus.INTERRUPTED and seen["failure"] is None
    assert seen["events"].count(EventType.SESSION_INTERRUPTED) == 1
    kinds = [kind for kind, *_ in seen["stream"]]
    assert sorted(kinds) == sorted(seen["events"])
    assert not seen["active"] and not seen["open_streams"]


@pytest.mark.parametrize("then", ["reads_on", "closes"])
def test_a_stop_waits_for_a_consumer_that_stopped_reading_before_it(then, monkeypatch) -> None:
    async def scenario() -> None:
        rounds = _Rounds(InMemorySessionStore(), "one_after_another")
        monkeypatch.setattr(_session_control, "ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 20)
        stream = rounds.run()
        caller = contextvars.copy_context()

        async def read_one_call() -> None:
            async for event in stream:
                if event.type is EventType.TOOL_CALL_COMPLETED:
                    return

        try:
            await asyncio.create_task(read_one_call(), context=caller.copy())
            with pytest.raises(TimeoutError):
                await asyncio.create_task(rounds.stop(), context=caller.copy())
            assert await rounds.status() is SessionStatus.INTERRUPTING
            if then == "closes":
                await stream.aclose()
            else:
                rest = [event async for event in stream]
                assert rest[-1].type is EventType.SESSION_INTERRUPTED
            assert await rounds.status() is SessionStatus.INTERRUPTED
            events = [event.type for event in await rounds.events()]
            assert events.count(EventType.SESSION_INTERRUPTED) == 1
        finally:
            await rounds.close()

    _run(scenario())


def test_a_cancelled_run_that_another_app_stopped_publishes_before_its_events(monkeypatch) -> None:
    async def scenario() -> dict:
        rounds = _Rounds(InMemorySessionStore(), "one_after_another")
        try:
            return await _stop_a_round(
                rounds, monkeypatch, by="another_app", consumer="is_cancelled"
            )
        finally:
            await rounds.close()

    _assert_stopped_before_the_first_event(_run(scenario()))


def test_a_cancelled_run_that_nobody_stopped_holds_no_event_back() -> None:
    async def scenario() -> None:
        rounds = _Rounds(InMemorySessionStore(), "one_after_another")
        at_close: list[SessionStatus] = []

        async def read() -> None:
            async for event in rounds.run():
                if event.type is EventType.TOOL_CALL_FAILED:
                    at_close.append(await rounds.status())

        try:
            reader = asyncio.create_task(read())
            await rounds.started.wait()
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            assert at_close[0] is SessionStatus.RUNNING
        finally:
            await rounds.close()

    _run(scenario())


@pytest.mark.parametrize("consumer", ["waits", "closes"])
def test_a_stopped_round_charges_once_and_leaves_nothing_reserved(consumer, monkeypatch) -> None:
    async def scenario() -> None:
        sessions = InMemorySessionStore()
        rounds = _Rounds(sessions, "one_after_another", limited=True)
        try:
            seen = await _stop_a_round(rounds, monkeypatch, consumer=consumer)
            _assert_stopped_before_the_first_event(seen)
            events = await rounds.events()
            [reserved] = [e for e in events if e.type is EventType.BUDGET_RESERVED]
            [charged] = [e for e in events if e.type is EventType.BUDGET_RECONCILED]
            assert Decimal(charged.payload["actual_amount"]) == Decimal("0.002")
            ledger = session_store_budget_ledger(sessions) or rounds.app.budget_ledger
            record = await ledger.load_reservation(reserved.payload["reservation_id"])
            assert record is not None and record.status == "reconciled"
        finally:
            await rounds.close()

    _run(scenario())


# The store calls of a publication are broken one by one, shared out over this many tests.
_PARTS = 4
_PUBLISHING: contextvars.ContextVar[bool] = contextvars.ContextVar("_PUBLISHING", default=False)


def _fault_in_the_publication(patch, fault: str, at_call: int) -> tuple[list[str], list[str]]:
    """Break one store call that the run makes while it publishes the stop."""

    calls: list[str] = []
    broken: list[str] = []
    publish = SessionFinalization.handle_session_interrupted

    async def publishing(self, **options):
        token = _PUBLISHING.set(True)
        try:
            events = [event async for event in publish(self, **options)]
        finally:
            _PUBLISHING.reset(token)
        for event in events:
            yield event

    def counted(name, call):
        async def store_call(self, *args, **kwargs):
            if _PUBLISHING.get():
                calls.append(name)
                if len(calls) == at_call:
                    broken.append(name)
                    if fault == "store_error":
                        raise RuntimeError("The store was briefly unavailable.")
                    current = asyncio.current_task()
                    assert current is not None
                    current.cancel()
                    await asyncio.sleep(0)
            return await call(self, *args, **kwargs)

        return store_call

    patch.setattr(SessionFinalization, "handle_session_interrupted", publishing)
    for name, call in inspect.getmembers(InMemorySessionStore, inspect.iscoroutinefunction):
        if not name.startswith("_"):
            patch.setattr(InMemorySessionStore, name, counted(name, call))
    patch.setattr(_session_control, "ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 20)
    return calls, broken


async def _stop_with_a_fault(monkeypatch, fault: str, at_call: int) -> dict:
    rounds = _Rounds(InMemorySessionStore(), "one_after_another")
    try:
        with monkeypatch.context() as patch:
            calls, broken = _fault_in_the_publication(patch, fault, at_call)
            seen = await asyncio.wait_for(_stop_a_round(rounds, monkeypatch), _SCENARIO_S)
        seen["calls"], seen["broken"] = len(calls), broken
        await rounds.app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=rounds.session_id)
        )
        seen["recovered"] = await rounds.status()
        seen["recovered_events"] = [event.type for event in await rounds.events()]
        return seen
    finally:
        await rounds.close()


@pytest.mark.parametrize("part", range(_PARTS))
@pytest.mark.parametrize("fault", ["store_error", "cancelled_again"])
def test_a_publication_that_breaks_at_any_store_call_loses_no_event(
    fault, part, monkeypatch
) -> None:
    def closed_round(seen: dict) -> list[tuple]:
        events = [event[:2] for event in seen["stream"]]
        last = max(i for i, event in enumerate(events) if event[0] is EventType.TOOL_CALL_FAILED)
        return events[: last + 1]

    async def scenario() -> None:
        whole = await _stop_with_a_fault(monkeypatch, fault, 0)
        assert whole["calls"] > _PARTS
        assert whole["failure"] is None
        for at_call in range(1 + part, whole["calls"] + 1, _PARTS):
            seen = await _stop_with_a_fault(monkeypatch, fault, at_call)
            assert len(seen["broken"]) == 1, at_call
            assert closed_round(seen) == closed_round(whole), at_call
            ids = [event_id for *_, event_id in seen["stream"]]
            assert len(set(ids)) == len(ids), at_call
            assert not seen["owned"] and not seen["active"], at_call
            assert seen["recovered"] is SessionStatus.INTERRUPTED, at_call
            assert seen["recovered_events"].count(EventType.SESSION_INTERRUPTED) == 1, at_call

    asyncio.run(scenario())


# How many streams the session has once this caller's own stream is open; zero for the others.
_BESIDE: contextvars.ContextVar[int] = contextvars.ContextVar("_BESIDE", default=0)
# Whether this caller's own checks let another caller in, once its stream is open.
_LETS_IN: contextvars.ContextVar[bool] = contextvars.ContextVar("_LETS_IN", default=False)


def _open_resumes_beside(rounds: _Rounds, patch, order: str) -> list[BaseException | None]:
    """Open another caller's `resume()` around the stopped stream; check it only after the stop."""

    control = rounds.app._session_control
    streams = control._forwarded_streams
    others = contextvars.copy_context()
    stopped = asyncio.Event()
    beside: list[asyncio.Task] = []
    outcomes: list[BaseException | None] = []

    def delayed(read):
        async def store_read(self, *args, **kwargs):
            if _BESIDE.get() and len(streams.get(rounds.session_id, ())) >= _BESIDE.get():
                await stopped.wait()
            if _LETS_IN.get() and streams.get(rounds.session_id) and not beside:
                assert not control.active_runs(rounds.session_id)
                await open_beside()
                assert not control.active_runs(rounds.session_id)
            return await read(self, *args, **kwargs)

        return store_read

    for name in ("load", "load_checkpoint", "load_state"):
        patch.setattr(InMemorySessionStore, name, delayed(getattr(InMemorySessionStore, name)))
    resume, approve, stop = rounds.resume, rounds.approve, rounds.stop

    async def open_beside() -> None:
        async def refused() -> list[Event]:
            return [event async for event in resume("hello")]

        caller = others.copy()
        opened = len(streams.get(rounds.session_id, ())) + 1
        caller.run(_BESIDE.set, opened)
        beside.append(asyncio.create_task(refused(), context=caller))
        while len(streams.get(rounds.session_id, ())) < opened:
            assert not beside[-1].done(), beside[-1]
            await asyncio.sleep(0.001)

    async def resume_after_another() -> AsyncIterator[Event]:
        await open_beside()
        async for event in resume():
            yield event

    async def resume_letting_another_in() -> AsyncIterator[Event]:
        _LETS_IN.set(True)
        async for event in resume():
            yield event

    async def approve_after_another() -> AsyncGenerator[Event, None]:
        stream = await approve()
        await open_beside()
        return stream

    async def stop_beside(by: str) -> list[Event]:
        if order in {"later", "both"}:
            await open_beside()
        opened = len(streams[rounds.session_id])
        try:
            events = await stop(by)
        finally:
            stopped.set()
            # Bounded, because a stop that timed out leaves the run to its waiting consumer.
            ended, _ = await asyncio.wait(beside, timeout=20)
            outcomes.extend(task.exception() for task in ended)
        assert opened == len(beside) + (2 if rounds.shape == _ROUND_AFTER_APPROVAL else 1)
        return events

    if order == "before_the_run_registers":
        patch.setattr(rounds, "resume", resume_letting_another_in)
    if order in {"earlier", "both"}:
        patch.setattr(rounds, "resume", resume_after_another)
        patch.setattr(rounds, "approve", approve_after_another)
    patch.setattr(rounds, "stop", stop_beside)
    return outcomes


@pytest.mark.parametrize(
    ("shape", "order"),
    [
        *(
            (shape, order)
            for shape in ("one_after_another", _APPROVED_CALL, _ROUND_AFTER_APPROVAL)
            for order in ("later", "earlier", "both")
        ),
        ("one_after_another", "before_the_run_registers"),
    ],
)
def test_another_callers_refused_resume_does_not_take_the_stopped_streams_place(
    shape, order, monkeypatch
) -> None:
    start = "resume" if shape == "one_after_another" else "approval"

    async def stopped(beside: bool) -> tuple[dict, list]:
        rounds = _Rounds(InMemorySessionStore(), shape)
        outcomes: list = []
        try:
            with monkeypatch.context() as patch:
                if beside:
                    outcomes = _open_resumes_beside(rounds, patch, order)
                seen = await _stop_a_round(rounds, monkeypatch, start=start, consumer="waits")
                return seen, outcomes
        finally:
            await rounds.close()

    async def scenario() -> None:
        alone, _ = await stopped(False)
        seen, outcomes = await stopped(True)
        _assert_stopped_before_the_first_event(seen)
        assert [event[:2] for event in seen["stream"]] == [event[:2] for event in alone["stream"]]
        assert seen["events"] == alone["events"]
        assert len(outcomes) == (2 if order == "both" else 1)
        assert all(isinstance(outcome, Exception) for outcome in outcomes), outcomes

    _run(scenario())


_ASKING: contextvars.ContextVar[bool] = contextvars.ContextVar("_ASKING", default=False)


@pytest.mark.parametrize("wins", ["the_answer", "a_failure"])
def test_a_stop_that_comes_too_late_holds_no_event_back(wins, monkeypatch) -> None:
    async def scenario() -> None:
        rounds = _Rounds(InMemorySessionStore(), "one_after_another")
        rounds.fail_next_step = wins == "a_failure"
        control = rounds.app._session_control
        ended = asyncio.Event()
        decide = InMemorySessionStore.transition_status_and_checkpoint

        async def decide_after_the_run(self, *args, **kwargs):
            if _ASKING.get():
                await ended.wait()
            return await decide(self, *args, **kwargs)

        async def stop_late() -> list[Event]:
            await rounds.started.wait()
            _ASKING.set(True)
            stop = asyncio.create_task(rounds.stop())
            while not (control.is_interruption_request_active(rounds.session_id) or stop.done()):
                await asyncio.sleep(0)
            rounds.release.set()
            return await stop

        try:
            with monkeypatch.context() as patch:
                patch.setattr(
                    InMemorySessionStore, "transition_status_and_checkpoint", decide_after_the_run
                )
                stop = asyncio.create_task(stop_late())
                seen, stored = [], []
                async for event in rounds.run():
                    if control.is_interruption_request_active(rounds.session_id):
                        stored.append(len(await rounds.events()) - len(seen))
                    seen.append(event)
                ended.set()
                [stopped] = await asyncio.gather(stop, return_exceptions=True)
            events = await rounds.events()
            last = (
                EventType.SESSION_FAILED if rounds.fail_next_step else EventType.SESSION_COMPLETED
            )
            assert last in {event.type for event in seen}
            assert len({event.id for event in seen}) == len(seen) == len(events)
            assert EventType.SESSION_INTERRUPTED not in {event.type for event in events}
            assert isinstance(stopped, Exception)
            # Each event was delivered before the run stored more than the next one or two.
            assert stored and max(stored) <= 2, stored
        finally:
            await rounds.close()

    _run(scenario())


def _event(kind: EventType, session_id: str = "s_forwarded") -> Event:
    return Event(type=kind, session_id=session_id, payload={})


def _register_run(control) -> None:
    current = asyncio.current_task()
    assert current is not None
    control.register_active_task(
        "s_forwarded", current, task_id=None, task_started=False, task_finished=False
    )


async def _forwarded(script) -> list[tuple[str, int]]:
    """Forward a scripted run; per event, how far the run had got when it was delivered."""

    control = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)._session_control
    current = asyncio.current_task()
    assert current is not None
    step = 0

    async def stream() -> AsyncIterator[Event]:
        nonlocal step
        _register_run(control)
        async for event in script(control):
            step += 1
            yield event

    got: list[tuple[str, int]] = []
    try:
        async for event in control.stream_with_out_of_band_events("s_forwarded", stream()):
            got.append((event.type, step))
    except RuntimeError as failure:
        assert str(failure) == "The run failed."
        got.append((EventType.SESSION_FAILED, step))
    finally:
        control.unregister_active_task("s_forwarded", current)
    return got


def test_a_run_that_is_not_stopping_is_forwarded_event_by_event() -> None:
    async def script(control):
        yield _event(EventType.TOOL_CALL_STARTED)
        control.begin_interruption_request("s_forwarded")
        yield _event(EventType.TOOL_CALL_COMPLETED)
        yield _event(EventType.SESSION_COMPLETED)
        control.queue_out_of_band_event(_event(EventType.HOOK_FAILED))

    assert _run(_forwarded(script)) == [
        (EventType.TOOL_CALL_STARTED, 1),
        (EventType.TOOL_CALL_COMPLETED, 2),
        (EventType.SESSION_COMPLETED, 3),
        (EventType.HOOK_FAILED, 3),
    ]


def test_a_stopping_run_is_held_only_until_its_stop_is_published() -> None:
    async def script(control):
        yield _event(EventType.TOOL_CALL_STARTED)
        control.hold_events_until_stopped("s_forwarded")
        control.queue_out_of_band_event(_event(EventType.HOOK_FAILED))
        yield _event(EventType.TOOL_CALL_FAILED)
        yield _event(EventType.SESSION_INTERRUPTED)
        yield _event(EventType.HOOK_STARTED)
        control.queue_out_of_band_event(_event(EventType.HOOK_FAILED))
        yield _event(EventType.HOOK_COMPLETED)
        yield _event(EventType.HOOK_STARTED)

    assert _run(_forwarded(script)) == [
        (EventType.TOOL_CALL_STARTED, 1),
        (EventType.TOOL_CALL_FAILED, 3),
        (EventType.HOOK_FAILED, 3),
        (EventType.SESSION_INTERRUPTED, 3),
        (EventType.HOOK_STARTED, 4),
        (EventType.HOOK_COMPLETED, 5),
        (EventType.HOOK_FAILED, 5),
        (EventType.HOOK_STARTED, 6),
    ]


@pytest.mark.parametrize("fails", [False, True])
def test_a_stopping_run_that_ends_without_a_publication_still_delivers_its_events(fails) -> None:
    async def script(control):
        control.hold_events_until_stopped("s_forwarded")
        yield _event(EventType.TOOL_CALL_COMPLETED)
        yield _event(EventType.TOOL_CALL_FAILED)
        if fails:
            raise RuntimeError("The run failed.")

    assert _run(_forwarded(script)) == [
        (EventType.TOOL_CALL_COMPLETED, 2),
        (EventType.TOOL_CALL_FAILED, 2),
        *([(EventType.SESSION_FAILED, 2)] if fails else []),
    ]


def test_the_running_stream_is_held_and_still_takes_its_consumers_events() -> None:
    async def scenario() -> list[str]:
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        control = app._session_control
        current = asyncio.current_task()
        assert current is not None
        got: list[str] = []
        ran: list[str] = []

        async def run() -> AsyncIterator[Event]:
            _register_run(control)
            yield _event(EventType.TOOL_CALL_STARTED)
            control.hold_events_until_stopped("s_forwarded")
            yield _event(EventType.TOOL_CALL_FAILED)
            control.unregister_active_task("s_forwarded", current)
            yield _event(EventType.SESSION_INTERRUPTED)
            ran.append("ended")

        async def earlier() -> AsyncIterator[Event]:
            _register_run(control)
            yield _event(EventType.SESSION_STARTED)
            yield _event(EventType.SESSION_RESUMED)

        # An earlier stream that its consumer left open must not take the run's place.
        left_open = control.stream_with_out_of_band_events("s_forwarded", earlier())
        await anext(left_open)
        # A resolver forwards the stream of the run that it continues.
        inner = control.stream_with_out_of_band_events("s_forwarded", run())
        async for event in control.stream_with_out_of_band_events("s_forwarded", inner):
            got.append(event.type)
            if event.type is EventType.TOOL_CALL_STARTED:
                control.queue_out_of_band_event(_event(EventType.HOOK_COMPLETED))
            if event.type is EventType.TOOL_CALL_FAILED:
                assert not control.active_runs("s_forwarded")
                control.queue_out_of_band_event(_event(EventType.HOOK_STARTED))
            if event.type is EventType.SESSION_INTERRUPTED:
                control.queue_out_of_band_event(_event(EventType.HOOK_FAILED))
        await left_open.aclose()
        assert not control._forwarded_streams and ran == ["ended"]
        return got

    assert _run(scenario()) == [
        EventType.TOOL_CALL_STARTED,
        EventType.HOOK_COMPLETED,
        EventType.TOOL_CALL_FAILED,
        EventType.HOOK_STARTED,
        EventType.SESSION_INTERRUPTED,
    ]


def test_only_the_streams_of_a_session_that_carry_its_run_are_held() -> None:
    async def scenario() -> None:
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        control = app._session_control
        ran: list[str] = []

        async def run() -> AsyncIterator[Event]:
            yield _event(EventType.SESSION_STARTED)
            _register_run(control)
            for kind in (EventType.TOOL_CALL_STARTED, EventType.TOOL_CALL_FAILED):
                ran.append(kind)
                yield _event(kind)
            ran.append("ended")

        async def checked() -> AsyncIterator[Event]:
            for kind in (EventType.HOOK_STARTED, EventType.HOOK_COMPLETED):
                ran.append(kind)
                yield _event(kind)

        running = control.stream_with_out_of_band_events("s_forwarded", run())
        await anext(running)
        # The run's own consumer asks for something else, so one task drives both streams.
        beside = control.stream_with_out_of_band_events("s_forwarded", checked())
        await anext(beside)
        assert (await anext(running)).type is EventType.TOOL_CALL_STARTED
        control.hold_events_until_stopped("s_forwarded")
        assert (await anext(beside)).type is EventType.HOOK_COMPLETED
        assert ran[-1] == EventType.HOOK_COMPLETED
        assert [event.type async for event in beside] == []
        assert (await anext(running)).type is EventType.TOOL_CALL_FAILED
        assert ran[-1] == "ended"
        assert [event.type async for event in running] == []
        assert not control._forwarded_streams

    _run(scenario())


def test_an_event_emitted_on_a_held_one_is_delivered_once_while_the_run_is_registered() -> None:
    async def scenario() -> list[str]:
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        control = app._session_control

        async def run() -> AsyncIterator[Event]:
            _register_run(control)
            control.hold_events_until_stopped("s_forwarded")
            yield _event(EventType.TOOL_CALL_FAILED)
            yield _event(EventType.SESSION_INTERRUPTED)
            yield _event(EventType.HOOK_STARTED)

        got: list[str] = []
        async for event in control.stream_with_out_of_band_events("s_forwarded", run()):
            got.append(event.type)
            if event.type is EventType.TOOL_CALL_FAILED:
                control.queue_out_of_band_event(_event(EventType.HOOK_FAILED))
        return got

    assert _run(scenario()) == [
        EventType.TOOL_CALL_FAILED,
        EventType.HOOK_FAILED,
        EventType.SESSION_INTERRUPTED,
        EventType.HOOK_STARTED,
    ]


def test_a_stopped_stream_left_open_does_not_take_the_next_runs_events() -> None:
    async def scenario() -> list[str]:
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        control = app._session_control
        current = asyncio.current_task()
        assert current is not None

        async def stopped() -> AsyncIterator[Event]:
            _register_run(control)
            control.hold_events_until_stopped("s_forwarded")
            yield _event(EventType.TOOL_CALL_FAILED)
            control.unregister_active_task("s_forwarded", current)
            yield _event(EventType.SESSION_INTERRUPTED)

        async def resumed() -> AsyncIterator[Event]:
            _register_run(control)
            yield _event(EventType.SESSION_RESUMED)
            yield _event(EventType.SESSION_COMPLETED)

        left_open = control.stream_with_out_of_band_events("s_forwarded", stopped())
        await anext(left_open)
        got: list[str] = []
        async for event in control.stream_with_out_of_band_events("s_forwarded", resumed()):
            got.append(event.type)
            if event.type is EventType.SESSION_RESUMED:
                # The old stream's consumer still has a held event; the new run gets this too.
                control.queue_out_of_band_event(_event(EventType.HOOK_FAILED))
                assert (await anext(left_open)).type is EventType.HOOK_FAILED
                assert (await anext(left_open)).type is EventType.SESSION_INTERRUPTED
                control.queue_out_of_band_event(_event(EventType.HOOK_STARTED))
                assert [event.type async for event in left_open] == []
        return got

    assert _run(scenario()) == [
        EventType.SESSION_RESUMED,
        EventType.HOOK_FAILED,
        EventType.HOOK_STARTED,
        EventType.SESSION_COMPLETED,
    ]


@pytest.mark.parametrize("held", [True, False])
def test_an_approved_call_that_another_app_stopped_publishes_before_its_round_closes(
    held, monkeypatch
) -> None:
    # Some recoveries publish a stop outside a held stream, so the publication must do on its own.
    if not held:
        _forward_at_once(monkeypatch)

    async def scenario() -> dict:
        rounds = _Rounds(InMemorySessionStore(), _APPROVED_CALL)
        try:
            return await _stop_a_round(
                rounds,
                monkeypatch,
                start="approval",
                by="another_app",
                consumer="waits",
                first=EventType.INTERACTION_PAUSED,
            )
        finally:
            await rounds.close()

    _assert_stopped_before_the_first_event(_run(scenario()))


@pytest.mark.parametrize(
    "shape", ["one_after_another", "side_by_side", _APPROVED_CALL, _ROUND_AFTER_APPROVAL]
)
def test_a_stop_that_reaches_a_finished_run_leaves_its_consumer_alone(shape, monkeypatch) -> None:
    async def scenario() -> dict:
        rounds = _Rounds(InMemorySessionStore(), shape)
        prepare = InterruptionFinalization.prepare_dispatch

        async def prepare_late(self, **options):
            await asyncio.wait_for(rounds.received.wait(), _STEP_S)
            return await prepare(self, **options)

        try:
            with monkeypatch.context() as patch:
                _finish_the_call_once_the_stop_is_stored(patch, rounds.release)
                patch.setattr(InterruptionFinalization, "prepare_dispatch", prepare_late)
                start = "approval" if "approv" in shape else "run"
                return await _stop_a_round(rounds, monkeypatch, start=start, consumer="waits")
        finally:
            await rounds.close()

    seen = _run(scenario())
    assert seen["failure"] is None
    _assert_stopped_before_the_first_event(seen)
    assert seen["stream"][-1][0] is EventType.SESSION_INTERRUPTED


@pytest.mark.parametrize("shape", ["one_after_another", _ROUND_AFTER_APPROVAL])
def test_an_event_queued_after_the_stop_is_not_handed_over_before_it(shape, monkeypatch) -> None:
    async def scenario() -> tuple[list[str], SessionStatus, object]:
        rounds = _Rounds(InMemorySessionStore(), shape)
        prepare = InterruptionFinalization.prepare_dispatch
        queued = asyncio.Event()

        async def prepare_late(self, **options):
            await queued.wait()
            return await prepare(self, **options)

        monkeypatch.setattr(InterruptionFinalization, "prepare_dispatch", prepare_late)
        caller = contextvars.copy_context()
        got: list[str] = []
        try:
            nested = shape == _ROUND_AFTER_APPROVAL
            stream = await rounds.approve() if nested else rounds.run()
            async for event in stream:
                if event.type is EventType.TOOL_CALL_STARTED and event.tool_name == "wait":
                    break
            stop = asyncio.create_task(rounds.stop(), context=caller.copy())
            while await rounds.status() is SessionStatus.RUNNING:
                await asyncio.sleep(0.001)
            note = Event(type="custom.seen", session_id=rounds.session_id, payload={})
            await asyncio.create_task(rounds.app.emit_event(note), context=caller.copy())
            queued.set()
            got.append((await anext(stream)).type)
            await asyncio.wait([stop])
            at_first = await rounds.status()
            got += [event.type async for event in stream]
            return got, at_first, stop.exception()
        finally:
            await rounds.close()

    got, at_first, failure = _run(scenario())
    assert failure is None and at_first is SessionStatus.INTERRUPTED
    assert got[0] == "custom.seen" and got[-1] == EventType.SESSION_INTERRUPTED


@pytest.mark.parametrize("stopped", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_a_stream_around_the_runs_own_does_not_deliver_ahead_of_it(nested, stopped) -> None:
    async def scenario() -> list[str]:
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        control = app._session_control
        published = False

        async def run() -> AsyncIterator[Event]:
            nonlocal published
            _register_run(control)
            control.queue_out_of_band_event(_event(EventType.HOOK_STARTED))
            yield _event(EventType.TOOL_CALL_COMPLETED)
            published = True
            yield _event(EventType.SESSION_INTERRUPTED if stopped else EventType.SESSION_COMPLETED)

        stream = control.stream_with_out_of_band_events("s_forwarded", run())
        if nested:
            stream = control.stream_with_out_of_band_events("s_forwarded", stream, carries_run=True)
        got: list[str] = []
        async for event in stream:
            got.append(event.type)
            if event.type is EventType.TOOL_CALL_COMPLETED:
                if stopped:
                    control.hold_events_until_stopped("s_forwarded")
                control.queue_out_of_band_event(_event(EventType.HOOK_COMPLETED))
            elif stopped:
                assert published, event.type
        return got

    assert _run(scenario()) == [
        EventType.TOOL_CALL_COMPLETED,
        EventType.HOOK_STARTED,
        EventType.HOOK_COMPLETED,
        EventType.SESSION_INTERRUPTED if stopped else EventType.SESSION_COMPLETED,
    ]


def test_a_run_that_registered_outside_its_stream_still_gets_its_queued_events() -> None:
    async def scenario() -> list[str]:
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        control = app._session_control
        _register_run(control)

        async def run() -> AsyncIterator[Event]:
            control.queue_out_of_band_event(_event(EventType.HOOK_STARTED))
            yield _event(EventType.SESSION_COMPLETED)

        stream = control.stream_with_out_of_band_events("s_forwarded", run())
        return [event.type async for event in stream]

    assert _run(scenario()) == [EventType.SESSION_COMPLETED, EventType.HOOK_STARTED]


@pytest.mark.parametrize("shape", ["one_after_another", _ROUND_AFTER_APPROVAL])
def test_what_a_consumer_emits_on_a_call_follows_what_the_application_queued(shape) -> None:
    async def scenario() -> tuple[list[str], list[str]]:
        rounds = _Rounds(InMemorySessionStore(), shape)
        caller = contextvars.copy_context()

        async def emit(kind: str) -> None:
            note = Event(type=kind, session_id=rounds.session_id, payload={})
            await asyncio.create_task(rounds.app.emit_event(note), context=caller.copy())

        async def report_progress() -> None:
            await rounds.started.wait()
            await emit("custom.progress")
            rounds.release.set()

        got: list[str] = []
        try:
            nested = shape == _ROUND_AFTER_APPROVAL
            stream = await rounds.approve() if nested else rounds.run()
            progress = asyncio.create_task(report_progress(), context=caller.copy())
            async for event in stream:
                got.append(event.type)
                if event.type is EventType.TOOL_CALL_COMPLETED and event.tool_name == "wait":
                    await emit("custom.seen")
            await progress
            return got, [event.type for event in await rounds.events()]
        finally:
            await rounds.close()

    for events in _run(scenario()):
        assert [kind for kind in events if kind.startswith("custom.")] == [
            "custom.progress",
            "custom.seen",
        ]


def test_what_a_consumer_emits_follows_what_was_queued_before() -> None:
    async def scenario(held: bool) -> list[tuple[str, str]]:
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        control = app._session_control

        def hook(kind: EventType, says: str) -> Event:
            return Event(type=kind, session_id="s_forwarded", payload={"says": says})

        async def run() -> AsyncIterator[Event]:
            _register_run(control)
            yield _event(EventType.TOOL_CALL_STARTED)
            if held:
                control.hold_events_until_stopped("s_forwarded")
            control.queue_out_of_band_event(hook(EventType.HOOK_STARTED, "queued"))
            control.queue_out_of_band_event(hook(EventType.HOOK_FAILED, "queued"))
            yield _event(EventType.TOOL_CALL_FAILED)
            yield _event(EventType.SESSION_INTERRUPTED)

        got: list[tuple[str, str]] = []
        async for event in control.stream_with_out_of_band_events("s_forwarded", run()):
            got.append((str(event.type), event.payload.get("says", "")))
            if event.type in {EventType.TOOL_CALL_FAILED, EventType.HOOK_STARTED}:
                control.queue_out_of_band_event(hook(EventType.HOOK_COMPLETED, got[-1][0]))
        return got

    at_once, held = _run(scenario(False)), _run(scenario(True))
    assert [kind for kind, _ in at_once] == [
        "tool.call.started",
        "tool.call.failed",
        "hook.started",
        "hook.failed",
        "hook.completed",
        "hook.completed",
        "session.interrupted",
    ]
    assert held == at_once


@pytest.mark.parametrize(
    ("shape", "by", "first"),
    [
        (_MODEL_STEP, "same_app", None),
        (_MODEL_STEP, "another_app", None),
        ("one_after_another", "another_app", EventType.TOOL_CALL_FAILED),
        ("in_a_workspace", "another_app", EventType.TOOL_CALL_FAILED),
        ("child_session", "another_app", None),
        (_ROUND_AFTER_APPROVAL, "another_app", EventType.TURN_COMPLETED),
    ],
)
def test_a_stop_that_the_run_notices_is_published_before_its_next_event(
    shape, by, first, monkeypatch, tmp_path
) -> None:
    # A model's stream is checked only now and then; here it is before each of its events.
    monkeypatch.setattr(_session_control, "STREAM_INTERRUPT_POLL_INTERVAL_S", 0)

    async def scenario() -> dict:
        rounds = _Rounds(InMemorySessionStore(), shape, tmp_path / "root")
        try:
            start = "approval" if shape == _ROUND_AFTER_APPROVAL else "run"
            return await _stop_a_round(
                rounds, monkeypatch, start=start, by=by, consumer="waits", first=first
            )
        finally:
            await rounds.close()

    _assert_stopped_before_the_first_event(_run(scenario()))


def test_text_that_a_model_sends_between_two_checks_is_delivered_at_once(monkeypatch) -> None:
    monkeypatch.setattr(_session_control, "STREAM_INTERRUPT_POLL_INTERVAL_S", float("inf"))

    async def scenario() -> dict:
        rounds = _Rounds(InMemorySessionStore(), _MODEL_STEP)
        try:
            return await _stop_a_round(rounds, monkeypatch, by="another_app")
        finally:
            await rounds.close()

    seen = _run(scenario())
    # The run has not read the other application's stop yet; it does once its consumer reads on.
    assert seen["at_first"]["event"] is EventType.MODEL_TEXT_DELTA
    assert seen["at_first"]["status"] is SessionStatus.INTERRUPTING
    assert seen["stop"] == [EventType.SESSION_INTERRUPTED]
    assert seen["stream"][-1][0] is EventType.SESSION_INTERRUPTED


def test_a_run_that_its_consumer_starts_on_a_stopped_runs_event_can_be_stopped() -> None:
    async def scenario() -> list[str]:
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        control = app._session_control
        reached: list[str] = []
        tried = asyncio.Event()

        async def stopped_run() -> AsyncIterator[Event]:
            _register_run(control)
            control.record_stop("s_forwarded", "stopped")
            control.hold_events_until_stopped("s_forwarded")
            control.begin_emitting_interrupted("s_forwarded")
            control.end_emitting_interrupted("s_forwarded")
            yield _event(EventType.SESSION_INTERRUPTED)

        async def next_run() -> AsyncIterator[Event]:
            _register_run(control)
            yield _event(EventType.SESSION_RESUMED)

        async def read() -> None:
            async for _ in control.stream_with_out_of_band_events("s_forwarded", stopped_run()):
                reached.append("stopped")
                await tried.wait()
                reached.append("kept")
                async for _ in control.stream_with_out_of_band_events("s_forwarded", next_run()):
                    reached.append("resumed")
                    await asyncio.sleep(60)

        async def stop_at(point: str) -> bool:
            while reached[-1:] != [point]:
                await asyncio.sleep(0)
            return control.cancel_for_stop("s_forwarded", point)

        async def checked() -> AsyncIterator[Event]:
            yield _event(EventType.HOOK_STARTED)

        reader = asyncio.create_task(read())
        while not reached:
            await asyncio.sleep(0)
        # Another caller's stream does not make the reader a target again.
        beside = control.stream_with_out_of_band_events("s_forwarded", checked())
        await anext(beside)
        assert await stop_at("stopped")
        tried.set()
        await beside.aclose()
        control.record_stop("s_forwarded", "resumed")
        assert await stop_at("resumed")
        await asyncio.wait([reader], timeout=20)
        assert reader.cancelled()
        return reached

    assert _run(scenario()) == ["stopped", "kept", "resumed"]


@pytest.mark.parametrize("path", ["paused_approval", "setup"])
def test_a_published_stop_is_delivered_before_its_hooks_end(path, monkeypatch, tmp_path) -> None:
    async def scenario() -> tuple[list[str], int]:
        shapes = {"paused_approval": "asks_for_approval", "setup": "in_a_created_environment"}
        rounds = _Rounds(
            InMemorySessionStore(),
            shapes[path],
            tmp_path / "root",
            hook=_AfterStop(),
        )
        caller = contextvars.copy_context()
        delivered = asyncio.Event()
        got: list[str] = []

        async def wait_for_the_consumer() -> None:
            await asyncio.wait_for(delivered.wait(), _STEP_S)

        async def never_made(self, **options):
            rounds.started.set()
            await asyncio.Event().wait()

        async def read(stream) -> None:
            async for event in stream:
                got.append(event.type)
                if event.type is EventType.SESSION_INTERRUPTED:
                    delivered.set()

        async def stop_when_running() -> None:
            await rounds.started.wait()
            await asyncio.create_task(rounds.stop(), context=caller.copy())

        try:
            if path == "paused_approval":
                assert [event async for event in rounds.run()]
                rounds.hook.act = wait_for_the_consumer
                await read(
                    rounds.app.interrupt_session(
                        InterruptSessionRequest(session_id=rounds.session_id)
                    )
                )
            else:
                monkeypatch.setattr(EnvironmentLifecycle, "resolve_factory", never_made)
                rounds.hook.act = wait_for_the_consumer
                stop = asyncio.create_task(stop_when_running(), context=caller.copy())
                await asyncio.create_task(read(rounds.run()), context=caller.copy())
                await stop
            return got, rounds.hook.finished
        finally:
            await rounds.close()

    got, finished = _run(scenario())
    assert finished == 1
    assert got.index(EventType.SESSION_INTERRUPTED) < got.index(EventType.HOOK_COMPLETED)


# A stop from another application is not known to this one before the call's first event.
@pytest.mark.parametrize("by", ["same_app"])
def test_an_approved_calls_stop_runs_its_hooks_before_it_is_delivered(by, monkeypatch) -> None:
    async def scenario() -> tuple[dict, list[bool]]:
        rounds = _Rounds(InMemorySessionStore(), _APPROVED_CALL, hook=_AfterStop())
        delivered: list[bool] = []

        async def note_whether_delivered() -> None:
            # The approval's own pause runs this hook too, before the call starts.
            if rounds.started.is_set():
                delivered.append(rounds.received.is_set())

        rounds.hook.act = note_whether_delivered
        try:
            seen = await _stop_a_round(
                rounds, monkeypatch, start="approval", by=by, consumer="closes"
            )
            return seen, delivered
        finally:
            await rounds.close()

    seen, delivered = _run(scenario())
    _assert_stopped_before_the_first_event(seen)
    # The hook ran once, before the consumer got the first event and left.
    assert delivered == [False]


def test_the_server_accepts_a_stop_before_its_hooks_end(monkeypatch) -> None:
    async def scenario() -> tuple[int, int]:
        rounds = _Rounds(InMemorySessionStore(), "asks_for_approval", hook=_AfterStop())
        accepted = asyncio.Event()
        respond = server_routes._accepted_event_stream_response

        async def note_accepted(*args, **options):
            response = await respond(*args, **options)
            accepted.set()
            return response

        async def wait_for_the_answer() -> None:
            await asyncio.wait_for(accepted.wait(), _STEP_S)

        monkeypatch.setattr(server_routes, "_accepted_event_stream_response", note_accepted)
        try:
            assert [event async for event in rounds.run()]
            rounds.hook.act = wait_for_the_answer
            server = create_server(rounds.app, config=ServerConfig.local_development())
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server), base_url="http://testserver"
            ) as client:
                url = f"/api/sessions/{rounds.session_id}/interrupt"
                answer = await client.post(url, json={}, timeout=_STEP_S)
            return answer.status_code, rounds.hook.finished
        finally:
            await rounds.close()

    assert _run(scenario()) == (200, 1)


@pytest.mark.parametrize("fails", ["before_the_stop_is_stored", "after_the_stop_is_stored"])
def test_a_failed_publication_of_an_approved_calls_stop_ends_its_stream(fails, monkeypatch) -> None:
    async def scenario() -> tuple[list[str], list[str], str]:
        rounds = _Rounds(InMemorySessionStore(), _APPROVED_CALL)
        caller = contextvars.copy_context()

        def fail_to_emit(self, **options):
            raise RuntimeError("The publication broke.")

        async def fail_to_clear(self, *args, **options):
            raise RuntimeError("The publication broke.")

        async def stop_when_running() -> None:
            await rounds.started.wait()
            stop = asyncio.create_task(rounds.stop("another_app"), context=caller.copy())
            while await rounds.status() is SessionStatus.RUNNING:
                await asyncio.sleep(0.002)
            if fails == "before_the_stop_is_stored":
                monkeypatch.setattr(TerminalEventPublication, "emit", fail_to_emit)
            else:
                monkeypatch.setattr(
                    SessionFinalization, "clear_pending_session_interrupt", fail_to_clear
                )
            rounds.release.set()
            await asyncio.gather(stop, return_exceptions=True)

        got: list[str] = []
        error = ""
        try:
            stream = await rounds.approve()
            before = len(await rounds.events())
            monkeypatch.setattr(_session_control, "ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 50)
            stop = asyncio.create_task(stop_when_running(), context=caller.copy())
            try:
                async for event in stream:
                    got.append(event.type)
            except RuntimeError as failure:
                error = str(failure)
            await stop
            stored = [event.type for event in (await rounds.events())[before:]]
            assert got == stored[: len(got)]
            return got, stored[len(got) :], error
        finally:
            await rounds.close()

    delivered, missing, error = _run(scenario())
    assert error == "The publication broke."
    assert delivered[-1] == EventType.TOOL_CALL_COMPLETED
    # An approval hands over its stop only as a whole, so the stream has none of it.
    stored_stop = [] if fails == "before_the_stop_is_stored" else [EventType.SESSION_INTERRUPTED]
    assert missing == [EventType.INTERACTION_PAUSED, *stored_stop]


def test_a_failed_publication_delivers_what_it_stored_before_its_error() -> None:
    async def scenario() -> list[str]:
        @_yielded_once_published
        async def publish() -> AsyncGenerator[Event, None]:
            yield _event(EventType.INTERACTION_PAUSED)
            raise RuntimeError("The publication broke.")

        got: list[str] = []
        with pytest.raises(RuntimeError, match="The publication broke"):
            async for event in publish():
                got.append(event.type)
        return got

    assert _run(scenario()) == [EventType.INTERACTION_PAUSED]


def test_a_consumer_that_closes_at_a_published_stop_closes_its_publication() -> None:
    async def scenario() -> list[str]:
        ran: list[str] = []

        @_yielded_once_published
        async def publish() -> AsyncGenerator[Event, None]:
            try:
                yield _event(EventType.INTERACTION_PAUSED)
                ran.append("published")
                yield _event(EventType.SESSION_INTERRUPTED)
                ran.append("hooks")
            finally:
                ran.append("released")

        stream = publish()
        assert (await anext(stream)).type is EventType.INTERACTION_PAUSED
        await stream.aclose()
        return list(ran)

    assert _run(scenario()) == ["published", "released"]


def test_a_stop_during_setup_is_published_before_its_first_event(monkeypatch, tmp_path) -> None:
    async def scenario() -> tuple[dict, list[Event]]:
        rounds = _Rounds(InMemorySessionStore(), "in_a_created_environment", tmp_path / "root")
        caller = contextvars.copy_context()
        stops: list[asyncio.Task[list[Event]]] = []
        at_first: dict = {}

        async def never_made(self, **options):
            stops.append(asyncio.create_task(rounds.stop(), context=caller.copy()))
            await asyncio.Event().wait()

        monkeypatch.setattr(EnvironmentLifecycle, "resolve_factory", never_made)
        try:
            async for event in rounds.run():
                if stops and not at_first:
                    at_first["event"] = event.type
                    await asyncio.wait(stops)
                    at_first["status"] = await rounds.status()
            return at_first, await stops[0]
        finally:
            await rounds.close()

    at_first, stopped = _run(scenario())
    assert at_first == {
        "event": EventType.INTERACTION_INTERRUPTED,
        "status": SessionStatus.INTERRUPTED,
    }
    assert [event.type for event in stopped] == [EventType.SESSION_INTERRUPTED]


@pytest.mark.parametrize(
    ("first_closes", "by"),
    [("during_the_next_stop", "another_app"), ("at_once", "same_app"), ("never", "same_app")],
)
def test_an_earlier_stopped_stream_does_not_disturb_the_next_stop(
    first_closes, by, monkeypatch
) -> None:
    async def scenario() -> tuple[list[str], list[str], bool]:
        rounds = _Rounds(InMemorySessionStore(), _APPROVED_CALL)
        control = rounds.app._session_control
        caller = contextvars.copy_context()
        load = BackgroundInterruptionCoordinator.load_pending_session_interrupt_payload
        closed: list[str] = []

        def start(work) -> asyncio.Task:
            return asyncio.create_task(work, context=caller.copy())

        async def stop_when_running(by: str) -> list[Event]:
            await rounds.started.wait()
            stop = start(rounds.stop(by))
            if by == "another_app":
                while await rounds.status() is SessionStatus.RUNNING:
                    await asyncio.sleep(0.002)
                rounds.release.set()
            return await stop

        async def close_and_cancel_late(stream) -> None:
            await stream.aclose()
            closed.append(first_closes)
            control.cancel_active_runs(rounds.session_id)

        async def read() -> tuple[list[str], list[Event]]:
            first = await rounds.approve()
            stop = start(stop_when_running("same_app"))
            async for event in first:
                if event.type is EventType.SESSION_INTERRUPTED:
                    break
            await stop

            async def load_after_the_close(self, *args, **options):
                in_time = first_closes == "during_the_next_stop" and not closed
                if in_time and await rounds.status() is SessionStatus.INTERRUPTING:
                    await start(close_and_cancel_late(first))
                return await load(self, *args, **options)

            if first_closes == "at_once":
                await first.aclose()
                closed.append(first_closes)
            monkeypatch.setattr(
                BackgroundInterruptionCoordinator,
                "load_pending_session_interrupt_payload",
                load_after_the_close,
            )
            rounds.started.clear()
            rounds.next_calls = ["fast", "wait"]
            stop = start(stop_when_running(by))
            second = rounds.app.resolve_tool_approval(rounds.approval)
            got = [event.type async for event in second]
            return got, await stop

        try:
            got, stopped = await start(read())
            assert closed == ([] if first_closes == "never" else [first_closes])
            left = control.is_emitting_interrupted(rounds.session_id)
            return got, [event.type for event in stopped], left
        finally:
            await rounds.close()

    got, stopped, left = _run(scenario())
    assert got[-1] is EventType.SESSION_INTERRUPTED
    assert stopped == [EventType.SESSION_INTERRUPTED]
    assert not left


async def _ask_the_question(store, hook, *calls: str):
    tools = [UserInputTool(), PureRecordingTool()]
    app = recoveries._app(store, hook, recoveries._calls(*calls), tools)
    paused = await recoveries._paused(app)
    asked = next(e for e in paused if e.type is EventType.SESSION_AWAITING_USER_INPUT)
    answer = UserInputResponse(
        session_id=recoveries._SESSION, input_id=asked.payload["input_id"], answer="yes"
    )
    return app, paused, answer


async def _answer_the_question(store, hook):
    app, _, answer = await _ask_the_question(store, hook, "ask_user")
    return app, app.resolve_user_input(answer)


async def _recover_a_call_beside_the_question(store, hook):
    app, paused, answer = await _ask_the_question(store, hook, "side_effect", "ask_user")
    # The process that first carried out the answer was lost while it ran the other call.
    lost = _crashed_user_input_resume_events(
        await private_events_for_public_events(store, paused),
        session_id=answer.session_id,
        tool_call_id="call_side_effect",
    )
    await store.append_events(answer.session_id, lost)
    refused = [event async for event in app.resolve_user_input(answer)]
    assert any(event.payload.get("manual_recovery_required") for event in refused)
    return app, app.recover_user_input(
        UserInputRecoveryRequest(
            session_id=answer.session_id,
            input_id=answer.input_id,
            answer=answer.answer,
            tool_call_id="call_side_effect",
            outcome=ToolApprovalRecoveryOutcome.COMPLETED,
            message="recorded outside",
        )
    )


async def _retry_with_the_fallback(store, hook):
    provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
    app, request = await _prepare_explicit_fallback_resolution(
        store,
        session_id=recoveries._SESSION,
        provider=provider,
        tools=(PureRecordingTool(),),
    )
    provider.adapter.start_events = tuple(recoveries._done())
    return app, app.resolve_provider_operation(request)


# What lets a session go on with its model, and the tool of the round that follows.
_CONTINUATIONS = {
    "fallback_retry": (_retry_with_the_fallback, "side_effect"),
    "question_answered": (_answer_the_question, "side_effect"),
    "answered_call_recovered": (_recover_a_call_beside_the_question, "side_effect"),
    "round_recovered": (recoveries._tool_round_recovery, "side_effect"),
    "effect_reconciled": (recoveries._tool_effect_reconciliation, "record"),
}


@pytest.mark.parametrize("continued_by", _CONTINUATIONS)
def test_a_stop_of_a_round_in_a_continued_run_is_published_before_its_events(
    continued_by, monkeypatch
) -> None:
    open_run, name = _CONTINUATIONS[continued_by]
    opened, started = asyncio.Event(), asyncio.Event()
    monkeypatch.setattr(
        recoveries,
        "_done",
        lambda: [
            ModelStreamEvent.tool_call(id="call_next", name=name, arguments={}),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ],
    )
    for tool in (PureRecordingTool, recoveries._External):
        monkeypatch.setattr(tool, "run", _blocking_once_opened(tool.run, opened, started))

    async def scenario() -> tuple[list[tuple], list[Event], list[Event]]:
        store = recoveries._Store()
        app, stream = await open_run(store, InterruptionHook())
        opened.set()
        before = len(await store.load_events(recoveries._SESSION))
        caller = contextvars.copy_context()

        async def stop_when_running() -> list[Event]:
            await started.wait()
            request = InterruptSessionRequest(session_id=recoveries._SESSION)
            return [event async for event in app.interrupt_session(request)]

        stop = asyncio.create_task(stop_when_running(), context=caller)
        got = []
        try:
            async for event in stream:
                if started.is_set():
                    await asyncio.wait([stop])
                    got.append((event.type, (await store.load(recoveries._SESSION)).status))
            assert started.is_set(), "The run ended before its next round."
            stopped = await stop
            return got, stopped, (await store.load_events(recoveries._SESSION))[before:]
        finally:
            await app.aclose()

    got, stopped, stored = _run(scenario())
    assert {status for _, status in got} == {SessionStatus.INTERRUPTED}
    kinds = [kind for kind, _ in got]
    after = kinds[kinds.index(EventType.SESSION_INTERRUPTED) + 1 :]
    assert set(after) <= {EventType.HOOK_STARTED, EventType.HOOK_COMPLETED}
    assert [event.type for event in stopped] == [EventType.SESSION_INTERRUPTED]
    assert [event.type for event in stored].count(EventType.SESSION_INTERRUPTED) == 1


def _blocking_once_opened(run, opened: asyncio.Event, started: asyncio.Event):
    async def blocking(self, ctx: ToolContext, args: dict) -> ToolResult:
        if not opened.is_set():
            return await run(self, ctx, args)
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("The call was not stopped.")

    return blocking


def _ask_for_two_more_calls(patch, name: str, run) -> None:
    """Have a continued session ask for two calls one after another, which ``run`` carries out."""

    steps = itertools.count(1)

    def ask() -> list[ModelStreamEvent]:
        step = next(steps)
        return [
            ModelStreamEvent.tool_call(id=f"call_next_{step}", name=name, arguments={}),
            ModelStreamEvent.tool_call(id=f"call_later_{step}", name=name, arguments={}),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    patch.setattr(recoveries, "_done", ask)
    for tool in (PureRecordingTool, recoveries._External):
        patch.setattr(tool, "run", run(tool.run))
    one_at_a_time = CayuConfig(tool_execution=ToolExecutionConfig(max_parallel_tool_calls=1))
    patch.setattr(recoveries, "CayuApp", partial(CayuApp, config=one_at_a_time))


def _note_whom_the_stop_cancels(patch, control, reached: asyncio.Event) -> list[int]:
    """Per task that a stop reaches, how often it was cancelled by then."""

    cancel_active_runs = control.cancel_active_runs
    cancelled: list[int] = []

    def noted(session_id: str) -> bool:
        targets = control._interrupt_targets(session_id)
        signalled = cancel_active_runs(session_id)
        cancelled.extend(task.cancelling() for task in targets)
        reached.set()
        return signalled

    patch.setattr(control, "cancel_active_runs", noted)
    return cancelled


def _build_two_apps(patch) -> list[CayuApp]:
    """Have a recovery scenario build two applications; the first one runs it."""

    apps: list[CayuApp] = []
    build = recoveries._app

    def build_two(*args, **options) -> CayuApp:
        apps.extend(build(*args, **options) for _ in range(2))
        return apps[0]

    patch.setattr(recoveries, "_app", build_two)
    return apps


@pytest.mark.parametrize("by", ["same_app", "another_app"])
def test_a_recovered_rounds_call_that_finishes_when_cancelled_is_held(by, monkeypatch) -> None:
    opened, started = asyncio.Event(), asyncio.Event()

    def finishing(run):
        blocking = _blocking_once_opened(run, opened, started)

        async def finish(self, ctx: ToolContext, args: dict) -> ToolResult:
            try:
                return await blocking(self, ctx, args)
            except asyncio.CancelledError:
                return ToolResult(content="finished")

        return finish

    _ask_for_two_more_calls(monkeypatch, "side_effect", finishing)
    apps = _build_two_apps(monkeypatch)

    async def scenario() -> tuple[list[tuple[str, SessionStatus]], list[Event]]:
        store = recoveries._Store()
        _, stream = await recoveries._tool_round_recovery(store, InterruptionHook())
        stopping = apps[0] if by == "same_app" else apps[1]
        opened.set()
        caller = contextvars.copy_context()

        async def stop_when_running() -> list[Event]:
            await started.wait()
            request = InterruptSessionRequest(session_id=recoveries._SESSION)
            return [event async for event in stopping.interrupt_session(request)]

        stop = asyncio.create_task(stop_when_running(), context=caller)
        got: list[tuple[str, SessionStatus]] = []
        try:
            async for event in stream:
                if started.is_set():
                    await asyncio.wait([stop])
                    got.append((event.type, (await store.load(recoveries._SESSION)).status))
            return got, await stop
        finally:
            for app in apps:
                await app.aclose()

    got, stopped = _run(scenario())
    kinds = [kind for kind, _ in got]
    assert {status for _, status in got} == {SessionStatus.INTERRUPTED}
    assert kinds.index(EventType.TOOL_CALL_COMPLETED) < kinds.index(EventType.SESSION_INTERRUPTED)
    assert kinds.count(EventType.SESSION_INTERRUPTED) == 1
    assert [event.type for event in stopped] == [EventType.SESSION_INTERRUPTED]


@pytest.mark.parametrize("second", ["finds_the_first", "loses_to_the_first"])
def test_a_second_stop_that_learns_of_another_apps_stop_holds_the_run(second, monkeypatch) -> None:
    # The run itself reads the first stop only after it has delivered its call's result.
    async def scenario() -> tuple[list[tuple[str, SessionStatus]], list[list[Event]]]:
        rounds = _Rounds(InMemorySessionStore(), "one_call")
        control = rounds.app._session_control
        caller = contextvars.copy_context()
        transition = InMemorySessionStore.transition_status_and_checkpoint
        wait = control.wait_for_active_interrupted_event
        stops: list[asyncio.Task[list[Event]]] = []

        def start_stop(by: str) -> None:
            stops.append(asyncio.create_task(rounds.stop(by), context=caller.copy()))

        async def stored() -> None:
            while await rounds.status() is SessionStatus.RUNNING:
                await asyncio.sleep(0.002)

        async def lose(self, *args, **options):
            if options.get("to_status") is SessionStatus.INTERRUPTING and len(stops) == 1:
                start_stop("another_app")
                await stored()
            return await transition(self, *args, **options)

        async def finish_the_call(*args, **options):
            rounds.release.set()
            return await wait(*args, **options)

        async def stop_when_running() -> None:
            await rounds.started.wait()
            if second == "finds_the_first":
                start_stop("another_app")
                await stored()
            else:
                monkeypatch.setattr(InMemorySessionStore, "transition_status_and_checkpoint", lose)
            start_stop("same_app")

        monkeypatch.setattr(control, "wait_for_active_interrupted_event", finish_the_call)
        stop = asyncio.create_task(stop_when_running(), context=caller.copy())
        got: list[tuple[str, SessionStatus]] = []
        try:
            async for event in rounds.run():
                if rounds.release.is_set():
                    await asyncio.wait(stops)
                    got.append((event.type, await rounds.status()))
            await stop
            return got, [await stopped for stopped in stops]
        finally:
            await rounds.close()

    got, stopped = _run(scenario())
    assert got[0] == (EventType.TOOL_CALL_COMPLETED, SessionStatus.INTERRUPTED)
    assert [[event.type for event in events] for events in stopped] == [
        [EventType.SESSION_INTERRUPTED]
    ] * 2


class _LateRead:
    """A store whose next read of a session returns only when it is let go."""

    def __init__(self, store) -> None:
        self._store = store
        self.late = False
        self.taken, self.let_go = asyncio.Event(), asyncio.Event()

    def __getattr__(self, name: str):
        return getattr(self._store, name)

    async def load(self, session_id: str):
        session = await self._store.load(session_id)
        if self.late:
            self.late = False
            self.taken.set()
            await self.let_go.wait()
        return session


@pytest.mark.parametrize("by_then", ["same_run", "next_run", "next_run_is_stopped"])
def test_a_second_stops_late_read_holds_only_the_run_it_read(by_then, monkeypatch) -> None:
    async def scenario() -> tuple[list[tuple[str, SessionStatus]], list[Event] | None]:
        rounds = _Rounds(InMemorySessionStore(), "one_call")
        control = rounds.app._session_control
        reads = _LateRead(rounds.app._session_interruption.session_store)
        monkeypatch.setattr(rounds.app._session_interruption, "session_store", reads)
        caller = contextvars.copy_context()
        hold = control.hold_events_until_stopped
        reported = asyncio.Event()
        # What the consumer waits for at each event it gets.
        waits_for: list[asyncio.Task] = []
        got: list[tuple[str, SessionStatus]] = []

        def start(work) -> asyncio.Task:
            return asyncio.create_task(work, context=caller.copy())

        def note_report(*args, **options) -> None:
            hold(*args, **options)
            if reads.taken.is_set():
                reported.set()

        async def read(stream) -> None:
            async for event in stream:
                if reported.is_set():
                    if waits_for:
                        await asyncio.wait(waits_for)
                    got.append((event.type, await rounds.status()))

        try:
            reader = start(read(rounds.run()))
            await rounds.started.wait()
            # The run learns of this stop only from what is read here.
            first = start(rounds.stop("another_app"))
            while await rounds.status() is SessionStatus.RUNNING:
                await asyncio.sleep(0.002)
            reads.late = True
            second = start(rounds.stop())
            await reads.taken.wait()
            if by_then != "same_run":
                rounds.release.set()
                await asyncio.gather(reader, first)
                await _until_it_can_be_resumed(rounds.sessions, rounds.session_id)
                rounds.started.clear()
                rounds.release.clear()
                reader = start(read(rounds.resume()))
                await rounds.started.wait()
            monkeypatch.setattr(control, "hold_events_until_stopped", note_report)
            reads.let_go.set()
            await reported.wait()
            if by_then == "next_run_is_stopped":
                waits_for.append(start(rounds.stop()))
            else:
                if by_then == "same_run":
                    waits_for.append(first)
                rounds.release.set()
            await reader
            await asyncio.wait([second])
            return got, await waits_for[0] if waits_for else None
        finally:
            await rounds.close()

    got, stopped = _run(scenario())
    kinds = [kind for kind, _ in got]
    if by_then == "next_run":
        # Each event comes as it happens, not all of them once the run has ended.
        assert got[0] == (EventType.TOOL_CALL_COMPLETED, SessionStatus.RUNNING)
        assert (EventType.MODEL_TEXT_DELTA, SessionStatus.RUNNING) in got
        assert kinds[-1] is EventType.SESSION_COMPLETED
    else:
        assert got[0][1] is SessionStatus.INTERRUPTED
        assert kinds.count(EventType.SESSION_INTERRUPTED) == 1
        assert stopped is not None
        assert [event.type for event in stopped] == [EventType.SESSION_INTERRUPTED]


@pytest.mark.parametrize("approved_again", [True, False])
@pytest.mark.parametrize("late_read", ["first", "after_its_refused_write"])
def test_a_second_stops_late_read_does_not_hold_a_call_approved_again(
    late_read, approved_again, monkeypatch
) -> None:
    async def scenario() -> tuple[list[tuple[str, SessionStatus]], list[str]]:
        rounds = _Rounds(InMemorySessionStore(), _APPROVED_CALL)
        control = rounds.app._session_control
        reads = _LateRead(rounds.app._session_interruption.session_store)
        monkeypatch.setattr(rounds.app._session_interruption, "session_store", reads)
        caller = contextvars.copy_context()
        hold = control.hold_events_until_stopped
        transition = InMemorySessionStore.transition_status_and_checkpoint
        reported = asyncio.Event()
        stops: list[asyncio.Task] = []
        got: list[tuple[str, SessionStatus]] = []

        def start(work) -> asyncio.Task:
            return asyncio.create_task(work, context=caller.copy())

        async def stop_from_another_app() -> None:
            # The approved call learns of this stop only from what is read here.
            stops.append(start(rounds.stop("another_app")))
            while await rounds.status() is SessionStatus.RUNNING:
                await asyncio.sleep(0.002)
            reads.late = True

        async def lose(self, *args, **options):
            if options.get("to_status") is SessionStatus.INTERRUPTING and not stops:
                await stop_from_another_app()
            return await transition(self, *args, **options)

        def note_report(*args, **options) -> None:
            hold(*args, **options)
            if reads.let_go.is_set():
                reported.set()

        async def let_the_read_return() -> None:
            monkeypatch.setattr(control, "hold_events_until_stopped", note_report)
            reads.let_go.set()
            await reported.wait()

        async def read(stream) -> None:
            async for event in stream:
                if approved_again and event.type is EventType.INTERACTION_RESUMED and stops:
                    await let_the_read_return()
                if reported.is_set():
                    if not approved_again:
                        await asyncio.wait(stops)
                    got.append((event.type, await rounds.status()))

        try:
            reader = start(read(await start(rounds.approve())))
            await rounds.started.wait()
            if late_read == "first":
                await stop_from_another_app()
            else:
                monkeypatch.setattr(InMemorySessionStore, "transition_status_and_checkpoint", lose)
            second = start(rounds.stop())
            await reads.taken.wait()
            if approved_again:
                rounds.release.set()
                await asyncio.wait([reader, *stops])
                await _until_it_can_be_resumed(rounds.sessions, rounds.session_id)
                rounds.started.clear()
                rounds.release.clear()
                rounds.next_calls = ["wait"]
                reader = start(read(rounds.app.resolve_tool_approval(rounds.approval)))
                await rounds.started.wait()
            else:
                await let_the_read_return()
            before_the_release = [kind for kind, _ in got]
            rounds.release.set()
            # A stop that cancels an approved call ends its stream with that cancellation.
            await asyncio.wait([reader, second])
            if approved_again:
                await reader
            return got, before_the_release
        finally:
            await rounds.close()

    got, before_the_release = _run(scenario())
    kinds = [kind for kind, _ in got]
    if approved_again:
        # The consumer has the start of the call while the call still runs.
        assert before_the_release[0] is EventType.INTERACTION_RESUMED
        assert before_the_release[-1] is EventType.TOOL_CALL_STARTED
        assert {status for _, status in got[: len(before_the_release)]} == {SessionStatus.RUNNING}
        assert kinds[-1] is EventType.SESSION_COMPLETED
    else:
        assert before_the_release == []
        assert {status for _, status in got} == {SessionStatus.INTERRUPTED}
        assert kinds.count(EventType.SESSION_INTERRUPTED) == 1


@pytest.mark.parametrize("named_by", ["admission", "registration"])
@pytest.mark.parametrize("stop_of", ["previous_run", "this_run", "unnamed_run"])
def test_a_stop_noted_before_the_run_is_known_holds_only_that_run(stop_of, named_by) -> None:
    previous, this = ("instance", 1), ("instance", 2)
    read = {"previous_run": previous, "this_run": this, "unnamed_run": None}[stop_of]

    async def scenario() -> list[tuple[str, int]]:
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        control = app._session_control
        current = asyncio.current_task()
        assert current is not None
        step = 0

        async def run() -> AsyncIterator[Event]:
            nonlocal step
            control.register_active_task(
                "s_forwarded",
                current,
                task_id=None,
                task_started=False,
                task_finished=False,
                run_identity=this,
            )
            for kind in (EventType.TOOL_CALL_STARTED, EventType.SESSION_INTERRUPTED):
                step += 1
                yield _event(kind)

        async def resolve() -> AsyncIterator[Event]:
            nonlocal step
            control.hold_events_until_stopped("s_forwarded", run_identity=read)
            if named_by == "admission":
                control.note_admitted_run("s_forwarded", this)
                # Too late for this run, however slow the read was.
                control.hold_events_until_stopped("s_forwarded", run_identity=previous)
                step += 1
                yield _event(EventType.INTERACTION_RESUMED)
            async for event in control.stream_with_out_of_band_events("s_forwarded", run()):
                yield event

        stream = control.stream_with_out_of_band_events("s_forwarded", resolve(), carries_run=True)
        return [(event.type, step) async for event in stream]

    expected = [EventType.TOOL_CALL_STARTED, EventType.SESSION_INTERRUPTED]
    if named_by == "admission":
        expected.insert(0, EventType.INTERACTION_RESUMED)
    held = stop_of != "previous_run"
    assert _run(scenario()) == [
        (kind, len(expected) if held else step) for step, kind in enumerate(expected, 1)
    ]


@pytest.mark.parametrize("slow_on", range(4))
@pytest.mark.parametrize("by", ["same_app", "another_app"])
@pytest.mark.parametrize("continued_by", ["round_recovered", "effect_reconciled"])
def test_a_slow_consumer_of_a_recovered_round_gets_every_event_of_its_stop(
    continued_by, by, slow_on, monkeypatch
) -> None:
    open_run, name = _CONTINUATIONS[continued_by]
    opened, started = asyncio.Event(), asyncio.Event()
    ended: list[type] = []

    def until_stopped(run):
        blocking = _blocking_once_opened(run, opened, started)

        async def noted(self, ctx: ToolContext, args: dict) -> ToolResult:
            try:
                return await blocking(self, ctx, args)
            except asyncio.CancelledError as stopped:
                ended.append(type(stopped))
                raise

        return noted

    _ask_for_two_more_calls(monkeypatch, name, until_stopped)
    apps = _build_two_apps(monkeypatch)

    async def scenario() -> tuple[list[Event], list[Event], list[Event]]:
        store = recoveries._Store()
        _, stream = await open_run(store, InterruptionHook())
        stopping = apps[0] if by == "same_app" else apps[1]
        opened.set()
        caller = contextvars.copy_context()

        async def stop_when_running() -> list[Event]:
            await started.wait()
            request = InterruptSessionRequest(session_id=recoveries._SESSION)
            return [event async for event in stopping.interrupt_session(request)]

        stop = asyncio.create_task(stop_when_running(), context=caller)
        got: list[Event] = []
        try:
            async for event in stream:
                if started.is_set():
                    got.append(event)
                    if len(got) == slow_on + 1:
                        # Longer than the recovery takes to look for a stop twice.
                        await asyncio.sleep(0.6)
            assert started.is_set(), "The run ended before its next round."
            stopped = await stop
            return got, stopped, await store.load_events(recoveries._SESSION)
        finally:
            for app in apps:
                await app.aclose()

    got, stopped, stored = _run(scenario())
    last_start = max(i for i, e in enumerate(stored) if e.type is EventType.TOOL_CALL_STARTED)
    kinds = [event.type for event in got]
    assert kinds == [event.type for event in stored[last_start + 1 :]]
    assert len(kinds) > slow_on and kinds.count(EventType.SESSION_INTERRUPTED) == 1
    assert len({event.id for event in got}) == len(got)
    assert [event.type for event in stopped] == [EventType.SESSION_INTERRUPTED]
    # The first call was cancelled, whoever stopped it, and the second never ran.
    assert ended == [asyncio.CancelledError]


def test_a_consumer_that_stops_reading_a_recovered_round_does_not_keep_its_claim(
    monkeypatch,
) -> None:
    opened, started = asyncio.Event(), asyncio.Event()
    _ask_for_two_more_calls(
        monkeypatch, "side_effect", lambda run: _blocking_once_opened(run, opened, started)
    )

    async def scenario() -> tuple[list[str], list[str]]:
        store = recoveries._Store()
        app, stream = await recoveries._tool_round_recovery(store, InterruptionHook())
        opened.set()
        caller = contextvars.copy_context()

        async def claimed() -> bool:
            checkpoint = await store.load_checkpoint(recoveries._SESSION) or {}
            return "incomplete_session_recovery_claim" in checkpoint

        async def stop_when_running() -> list[Event]:
            await started.wait()
            assert await claimed()
            request = InterruptSessionRequest(session_id=recoveries._SESSION)
            return [event async for event in app.interrupt_session(request)]

        async def released() -> None:
            while await claimed() or app._session_control.has_active_tasks(recoveries._SESSION):
                await asyncio.sleep(0.01)

        stop = asyncio.create_task(stop_when_running(), context=caller)
        got: list[str] = []
        try:
            async for event in stream:
                if started.is_set():
                    got.append(event.type)
                    if len(got) == 1:
                        await stop
                        await asyncio.wait_for(released(), _STEP_S)
            stored = [event.type for event in await store.load_events(recoveries._SESSION)]
            return got, stored[-len(got) :]
        finally:
            await app.aclose()

    got, stored = _run(scenario())
    assert got == stored
    assert got[0] == EventType.TOOL_CALL_FAILED and EventType.SESSION_INTERRUPTED in got


@pytest.mark.parametrize("cancel_comes", ["while_publishing", "once_published"])
@pytest.mark.parametrize("shape", ["one_after_another", _ROUND_AFTER_APPROVAL])
def test_a_late_stop_does_not_cancel_a_consumer_whose_child_task_reads(
    shape, cancel_comes, monkeypatch
) -> None:
    async def scenario() -> tuple[object, list[Event], list[str], list[str], list[int], object]:
        rounds = _Rounds(InMemorySessionStore(), shape)
        control = rounds.app._session_control
        caller = contextvars.copy_context()
        publishing, reached = asyncio.Event(), asyncio.Event()
        prepare = InterruptionFinalization.prepare_dispatch
        load = BackgroundInterruptionCoordinator.load_pending_session_interrupt_payload
        may_cancel = publishing if cancel_comes == "while_publishing" else rounds.received
        got: list[Event] = []

        async def prepare_late(self, **options):
            await asyncio.wait_for(may_cancel.wait(), _STEP_S)
            return await prepare(self, **options)

        async def load_slowly(self, *args, **options):
            # The run's publication reads this once it has closed the round.
            if rounds.started.is_set() and cancel_comes == "while_publishing":
                publishing.set()
                await asyncio.wait_for(reached.wait(), _STEP_S)
            return await load(self, *args, **options)

        async def stop_when_running() -> list[Event]:
            await rounds.started.wait()
            return await rounds.stop()

        async def read(stream) -> None:
            async for event in stream:
                if event.type is EventType.TOOL_CALL_STARTED and event.tool_name == "wait":
                    break
            stop = asyncio.create_task(stop_when_running(), context=caller.copy())
            stops.append(stop)
            while True:
                try:
                    event = await asyncio.create_task(anext(stream))
                except StopAsyncIteration:
                    return
                got.append(event)
                rounds.received.set()
                await asyncio.wait([stop])

        stops: list[asyncio.Task[list[Event]]] = []
        try:
            nested = shape == _ROUND_AFTER_APPROVAL
            stream = await rounds.approve() if nested else rounds.run()
            with monkeypatch.context() as patch:
                _finish_the_call_once_the_stop_is_stored(patch, rounds.release)
                patch.setattr(InterruptionFinalization, "prepare_dispatch", prepare_late)
                patch.setattr(
                    BackgroundInterruptionCoordinator,
                    "load_pending_session_interrupt_payload",
                    load_slowly,
                )
                cancelled = _note_whom_the_stop_cancels(patch, control, reached)
                reader = asyncio.create_task(read(stream), context=caller.copy())
                [failure] = await asyncio.gather(reader, return_exceptions=True)
                [stopped] = await asyncio.gather(*stops, return_exceptions=True)
            stored = [event.id for event in await rounds.events()]
            delivered = await private_events_for_public_events(rounds.sessions, got)
            ids = [event.id for event in delivered]
            return failure, got, ids, stored[-len(got) :], cancelled, stopped
        finally:
            await rounds.close()

    failure, got, ids, stored, cancelled, stopped = _run(scenario())
    assert failure is None and set(cancelled) == {0}
    assert sorted(ids) == sorted(stored)
    # The stop's handler yields its interaction event before `turn.completed`; the store
    # has them the other way round. In the first shape a call that never ran is closed too.
    kinds = [str(event.type) for event in got]
    assert kinds[-3:] == [
        EventType.INTERACTION_INTERRUPTED,
        EventType.TURN_COMPLETED,
        EventType.SESSION_INTERRUPTED,
    ], kinds
    closed = [EventType.TOOL_CALL_FAILED] if shape == "one_after_another" else []
    assert kinds[:-3] == [EventType.TOOL_CALL_COMPLETED, *closed], kinds
    assert isinstance(stopped, list), stopped
    assert [event.type for event in stopped] == [EventType.SESSION_INTERRUPTED]


def test_a_late_stop_does_not_cancel_a_recovered_round_that_is_ending(monkeypatch) -> None:
    opened, started, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    ending, reached = asyncio.Event(), asyncio.Event()
    prepare = InterruptionFinalization.prepare_dispatch
    clean_up = RecoveryOwnership.cleanup_claim

    def until_released(run):
        async def blocking(self, ctx: ToolContext, args: dict) -> ToolResult:
            if opened.is_set():
                started.set()
                await release.wait()
            return await run(self, ctx, args)

        return blocking

    async def prepare_late(self, **options):
        await asyncio.wait_for(ending.wait(), _STEP_S)
        return await prepare(self, **options)

    async def clean_up_slowly(self, **options):
        # The run has ended and published; only the task that supervised it is left.
        if started.is_set():
            ending.set()
            await asyncio.wait_for(reached.wait(), _STEP_S)
        return await clean_up(self, **options)

    async def scenario() -> tuple[list[str], list[str], list[Event], list[int]]:
        store = recoveries._Store()
        app, stream = await recoveries._tool_round_recovery(store, InterruptionHook())
        opened.set()
        caller = contextvars.copy_context()

        async def stop_when_running() -> list[Event]:
            await started.wait()
            request = InterruptSessionRequest(session_id=recoveries._SESSION)
            return [event async for event in app.interrupt_session(request)]

        cancelled = _note_whom_the_stop_cancels(monkeypatch, app._session_control, reached)
        stop = asyncio.create_task(stop_when_running(), context=caller)
        try:
            got = [event.type async for event in stream if started.is_set()]
            stopped = await stop
            stored = [event.type for event in await store.load_events(recoveries._SESSION)]
            return got, stored[-len(got) :], stopped, cancelled
        finally:
            await app.aclose()

    _ask_for_two_more_calls(monkeypatch, "side_effect", until_released)
    _finish_the_call_once_the_stop_is_stored(monkeypatch, release)
    monkeypatch.setattr(InterruptionFinalization, "prepare_dispatch", prepare_late)
    monkeypatch.setattr(RecoveryOwnership, "cleanup_claim", clean_up_slowly)
    got, stored, stopped, cancelled = _run(scenario())
    assert cancelled == [0]
    assert got == stored and got.count(EventType.SESSION_INTERRUPTED) == 1
    assert [event.type for event in stopped] == [EventType.SESSION_INTERRUPTED]


def test_a_consumer_that_reads_each_event_in_a_new_task_gets_it_after_the_stop(
    monkeypatch,
) -> None:
    async def scenario() -> tuple[list[str], set[SessionStatus], list[str]]:
        rounds = _Rounds(InMemorySessionStore(), "one_after_another")
        caller = contextvars.copy_context()

        async def stop_when_running() -> list[Event]:
            await rounds.started.wait()
            return await rounds.stop()

        try:
            with monkeypatch.context() as patch:
                _finish_the_call_once_the_stop_is_stored(patch, rounds.release)
                stop = asyncio.create_task(stop_when_running(), context=caller.copy())
                stream = rounds.run()
                got: list[str] = []
                statuses: set[SessionStatus] = set()
                while True:
                    try:
                        event = await asyncio.create_task(anext(stream))
                    except StopAsyncIteration:
                        break
                    if rounds.started.is_set():
                        await asyncio.wait([stop])
                        got.append(event.type)
                        statuses.add(await rounds.status())
                return got, statuses, [event.type for event in await stop]
        finally:
            await rounds.close()

    got, statuses, stopped = _run(scenario())
    assert got[0] == EventType.TOOL_CALL_COMPLETED and got[-1] == EventType.SESSION_INTERRUPTED
    assert statuses == {SessionStatus.INTERRUPTED}
    assert stopped == [EventType.SESSION_INTERRUPTED]


def test_only_the_stopped_run_itself_is_known_to_have_only_events_left() -> None:
    async def scenario() -> list[bool]:
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        control = app._session_control
        known: list[bool] = []

        async def run() -> AsyncIterator[Event]:
            current = asyncio.current_task()
            assert current is not None
            control.register_active_task(
                "s_forwarded",
                current,
                task_id=None,
                task_started=False,
                task_finished=False,
                run_identity=("instance", 1),
            )
            yield _event(EventType.TOOL_CALL_STARTED)
            control.hold_events_until_stopped("s_forwarded")
            yield _event(EventType.TOOL_CALL_FAILED)
            known.append(control.has_only_events_left("s_forwarded", ("instance", 1)))
            yield _event(EventType.SESSION_INTERRUPTED)

        async for event in control.stream_with_out_of_band_events("s_forwarded", run()):
            known.append(control.has_only_events_left("s_forwarded", ("instance", 1)))
            if event.type is EventType.TOOL_CALL_FAILED:
                # Another run of the session, or one that is not admitted yet.
                known.append(control.has_only_events_left("s_forwarded", ("instance", 2)))
                known.append(control.has_only_events_left("s_forwarded", None))
        known.append(control.has_only_events_left("s_forwarded", ("instance", 1)))
        return known

    # The call that starts; the run before it publishes; then the two events of its stop.
    assert _run(scenario()) == [False, False, True, False, False, True, False]


@pytest.mark.parametrize("consumer", ["closes", "closes_and_is_cancelled", "is_cancelled"])
@pytest.mark.parametrize("continued_by", ["round_recovered", "effect_reconciled"])
def test_a_consumer_that_leaves_while_a_recovered_round_gives_up_its_claim(
    continued_by, consumer, monkeypatch
) -> None:
    open_run, name = _CONTINUATIONS[continued_by]
    opened, started = asyncio.Event(), asyncio.Event()
    removing, may_remove = asyncio.Event(), asyncio.Event()
    claims: list[str] = []
    release_claim = RecoveryOwnership.release_claim
    _ask_for_two_more_calls(
        monkeypatch, name, lambda run: _blocking_once_opened(run, opened, started)
    )

    async def release_slowly(self, session_id: str, claim_id: str) -> None:
        # The stop gives up a claim of its own too; only the recovery's is held up.
        if claim_id in claims:
            removing.set()
            await asyncio.wait_for(may_remove.wait(), _STEP_S)
        await release_claim(self, session_id, claim_id)

    async def scenario() -> tuple[object, dict, list[Event], list[Event], list[str]]:
        store = recoveries._Store()
        app, stream = await open_run(store, InterruptionHook())
        control = app._session_control
        opened.set()
        caller = contextvars.copy_context()
        got: list[Event] = []

        async def stop() -> list[Event]:
            request = InterruptSessionRequest(session_id=recoveries._SESSION)
            return [event async for event in app.interrupt_session(request)]

        async def stop_when_running() -> list[Event]:
            await started.wait()
            checkpoint = await store.load_checkpoint(recoveries._SESSION)
            claims.append(checkpoint["incomplete_session_recovery_claim"]["claim_id"])
            return await stop()

        async def read() -> None:
            async for event in stream:
                if started.is_set():
                    got.append(event)
                    if consumer != "is_cancelled":
                        return

        async def every_event_is_read() -> None:
            while True:
                kinds = [event.type for event in await store.load_events(recoveries._SESSION)]
                last_start = max(i for i, k in enumerate(kinds) if k is EventType.TOOL_CALL_STARTED)
                if len(got) == len(kinds) - last_start - 1:
                    return
                await asyncio.sleep(0.002)

        async def settled() -> None:
            while control.has_active_tasks(recoveries._SESSION):
                await asyncio.sleep(0.002)

        try:
            stopping = asyncio.create_task(stop_when_running(), context=caller.copy())
            reader = asyncio.create_task(read(), context=caller.copy())
            first = await stopping
            await asyncio.wait_for(removing.wait(), _STEP_S)
            if consumer == "is_cancelled":
                await asyncio.wait_for(every_event_is_read(), _STEP_S)
                leaving = reader
            else:
                await reader
                leaving = asyncio.create_task(stream.aclose(), context=caller.copy())
            # Let it reach the wait for the next event, or for the end of the cleanup.
            await asyncio.sleep(0.05)
            assert not leaving.done()
            if consumer != "closes":
                leaving.cancel()
                await asyncio.sleep(0.05)
            may_remove.set()
            [failure] = await asyncio.gather(leaving, return_exceptions=True)
            await asyncio.wait_for(settled(), _STEP_S)
            checkpoint = await store.load_checkpoint(recoveries._SESSION) or {}
            again = await asyncio.create_task(stop(), context=caller.copy())
            resumed_events: list[str] = []
            # A stopped outside effect is uncertain, so that session has to be reconciled first.
            if continued_by == "round_recovered":
                await _until_it_can_be_resumed(store, recoveries._SESSION)
                resumed = app.resume(
                    ResumeRequest(
                        session_id=recoveries._SESSION, messages=[Message.text("user", "go on")]
                    )
                )
                async for event in resumed:
                    resumed_events.append(event.type)
                    if event.type is EventType.TOOL_CALL_STARTED:
                        break
                await resumed.aclose()
            return failure, checkpoint, first, again, resumed_events
        finally:
            await app.aclose()

    monkeypatch.setattr(RecoveryOwnership, "release_claim", release_slowly)
    failure, checkpoint, first, again, resumed_events = _run(scenario())
    if consumer == "closes":
        assert failure is None
    else:
        assert isinstance(failure, asyncio.CancelledError), failure
    assert "incomplete_session_recovery_claim" not in checkpoint
    assert [event.type for event in first] == [EventType.SESSION_INTERRUPTED]
    assert [event.id for event in again] == [event.id for event in first]
    if continued_by == "round_recovered":
        assert resumed_events[-1] == EventType.TOOL_CALL_STARTED


def test_a_session_resumed_beside_an_unread_recovered_round_can_be_stopped(monkeypatch) -> None:
    opened, started = asyncio.Event(), asyncio.Event()
    _ask_for_two_more_calls(
        monkeypatch, "side_effect", lambda run: _blocking_once_opened(run, opened, started)
    )

    async def scenario() -> tuple[list[str], list[str], list[str], list[Event]]:
        store = recoveries._Store()
        app, stream = await recoveries._tool_round_recovery(store, InterruptionHook())
        control = app._session_control
        opened.set()
        caller = contextvars.copy_context()

        async def stop_when_running() -> list[Event]:
            await started.wait()
            request = InterruptSessionRequest(session_id=recoveries._SESSION)
            return [event async for event in app.interrupt_session(request)]

        async def released() -> None:
            while control.has_active_tasks(recoveries._SESSION):
                await asyncio.sleep(0.01)

        try:
            stop = asyncio.create_task(stop_when_running(), context=caller.copy())
            got: list[str] = []
            async for event in stream:
                if started.is_set():
                    got.append(event.type)
                    break
            await stop
            await asyncio.wait_for(released(), _STEP_S)
            stored = [event.type for event in await store.load_events(recoveries._SESSION)]
            await _until_it_can_be_resumed(store, recoveries._SESSION)
            started.clear()
            resumed = app.resume(
                ResumeRequest(
                    session_id=recoveries._SESSION, messages=[Message.text("user", "go on")]
                )
            )
            async for event in resumed:
                if event.type is EventType.TOOL_CALL_STARTED:
                    break
            # The same task reads the old stream to its end while the new run is registered.
            got += [event.type async for event in stream]
            assert control.has_active_run(recoveries._SESSION)
            stop = asyncio.create_task(stop_when_running(), context=caller.copy())
            rest = [event.type async for event in resumed]
            return got, stored[-len(got) :], rest, await stop
        finally:
            await app.aclose()

    got, stored, rest, stopped = _run(scenario())
    assert got == stored and got.count(EventType.SESSION_INTERRUPTED) == 1
    assert rest[0] == EventType.TOOL_CALL_FAILED
    assert rest.count(EventType.SESSION_INTERRUPTED) == 1
    assert [event.type for event in stopped] == [EventType.SESSION_INTERRUPTED]
