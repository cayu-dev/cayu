"""A stop that lands while a run writes its tool-approval pause ends as any stop does."""

from __future__ import annotations

import asyncio
import contextvars
import json
import re
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from tests.core.interruption_cascade_support import checkpoint_after_the_cascade
from tests.core.test_foreground_subagent_recovery import _app as _app_with_a_child
from tests.core.test_foreground_subagent_recovery import _Provider
from tests.core.test_sleep_until import _Clock, _collect, _StableScriptedProvider
from tests.runtime.runtime_tool_support import SideEffectApprovalPolicy, SideEffectTool

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.events import Event
from cayu.observability.hooks import RuntimeHook, RuntimeHookContext
from cayu.providers.base import ModelRequest, ModelStreamEvent
from cayu.runtime import _session_control, _session_outcome_publication
from cayu.runtime._pending_tool_round_recovery import PendingToolRoundRecovery
from cayu.runtime._session_control import SessionControl
from cayu.runtime._session_finalization import SessionFinalization
from cayu.runtime._session_interruption_cleanup import SessionInterruptionCleanup
from cayu.runtime._terminal_finalization_lifetime import InterruptionFinalization
from cayu.runtime._tool_invocation.admission import ToolInvocationAdmission
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.orphaned_sessions import DEFAULT_ORPHANED_SESSION_INACTIVE_AFTER_SECONDS
from cayu.sessions._invocation_terminal_decision import (
    invocation_terminal_decision_from_checkpoint,
    settled_invocation_terminal_decision_from_checkpoint,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.pending_action_contracts import PendingActionQuery
from cayu.sessions.records import SessionStatus
from cayu.sessions.requests import InterruptSessionRequest
from cayu.storage import PostgresSessionStore, SQLiteSessionStore
from cayu.storage.migrations import SchemaMode
from cayu.tasks import InMemoryTaskStore
from cayu.tools.user_input import UserInputTool

# Generated ids, digests and times, how long things took, and an event's position among
# all the store's events differ in every run.
_GENERATED = re.compile(
    r"\d{4}-\d\d-\d\d[T ][^\"]*"
    r"|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
    r"|[0-9a-f]{32,64}"
    r'|(?<=duration_ms": )[\d.]+|(?<="start_event_sequence": )\d+'
)


_FIRST_OF_A_STOP = {EventType.TOOL_CALL_FAILED, EventType.TOOL_EFFECT_OUTCOME_UNKNOWN}


def _comparable(value: object) -> str:
    return _GENERATED.sub("*", json.dumps(value, sort_keys=True, default=str))


def _ask_for_approval(request: ModelRequest):
    last = request.messages[-1]
    said = getattr(last.content[0], "text", "") if last.role == "user" else ""
    calls = {"approve": 1, "approve both": 2, "approve twice": 1}.get(said, 0)
    said_first = getattr(request.messages[0].content[0], "text", "")
    if last.role == "tool" and said_first == "approve twice":
        calls = 1 if sum(message.role == "tool" for message in request.messages) == 1 else 0
    if calls:
        asked = len(request.messages)
        return [
            *(
                ModelStreamEvent.tool_call(id=f"call_{asked}_{n}", name="side_effect", arguments={})
                for n in range(calls)
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]
    return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]


class _StableApprovalPolicy(SideEffectApprovalPolicy):
    """The same policy in every app that serves the session."""

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:approval-pause-stop:policy",
            behavior_version="1",
            implementation_version="1",
        )


class _InterruptedHook(RuntimeHook):
    def __init__(self) -> None:
        self.seen: list[str] = []

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:approval-pause-stop:hook", behavior_version="1", implementation_version="1"
        )

    async def after_session_interrupted(self, context: RuntimeHookContext) -> None:
        self.seen.append(context.terminal_event.payload["interruption_type"])


def _build(sessions, tasks, clock, hook: _InterruptedHook) -> CayuApp:
    app = CayuApp(
        session_store=sessions,
        task_store=tasks,
        enable_logging=False,
        clock=clock,
        runtime_hooks=[hook],
    )
    app.register_provider(_StableScriptedProvider(response_factory=_ask_for_approval), default=True)
    app.register_agent(
        AgentSpec(name="asker", model="scripted-model"),
        tools=[SideEffectTool()],
        tool_policy=_StableApprovalPolicy(),
    )
    return app


def _from_the_closed_call(types: list[str]) -> list[str]:
    return types[types.index(EventType.TOOL_CALL_FAILED) :]


def _approve(session_id: str, asked: Event) -> ToolApprovalRequest:
    approval = asked.payload["approval"]
    return ToolApprovalRequest(
        session_id=session_id,
        decision=ToolApprovalDecision.APPROVE,
        **{key: approval[key] for key in ("approval_id", "tool_round_id", "tool_call_id")},
    )


def _stop_at(
    monkeypatch, where: str, app: CayuApp, other: CayuApp, session_id: str
) -> list[asyncio.Task]:
    """Arrange for one stop to land at ``where``; the list holds it once it starts."""

    stops: list[asyncio.Task] = []
    caller = contextvars.copy_context()
    cut_off: list[str] = []
    run_cancelled = asyncio.Event()
    stopping = asyncio.Event()
    pause_refused = asyncio.Event()
    cancel_active_runs = app._session_control.cancel_active_runs
    pause_for_approval = ToolInvocationAdmission.pause_for_approval
    publish = SessionFinalization.publish_interaction_transition
    prepare_dispatch = InterruptionFinalization.prepare_dispatch
    settle = type(app.session_store).settle_session_invocation

    def start_stop(on: CayuApp) -> None:
        request = InterruptSessionRequest(session_id=session_id)
        stop = _collect(on.interrupt_session(request))
        # Its caller is not the run, so it must not inherit the run's fence.
        stops.append(asyncio.create_task(stop, context=caller.copy()))

    def note_cancelled(stopped_id: str) -> bool:
        signalled = cancel_active_runs(stopped_id)
        if stopped_id == session_id:
            run_cancelled.set()
        return signalled

    async def stop_before_the_pause(self, **options):
        # The approval is open and the run is at an ordinary await of its tool round.
        opened = await pause_for_approval(self, **options)
        start_stop(app)
        await run_cancelled.wait()
        return opened

    async def stop_cancels_the_write(self, **options):
        pausing = options.get("owed_outcome") is not None and options["session"].id == session_id
        if pausing and not stops:
            start_stop(app)
            await run_cancelled.wait()
        return await publish(self, **options)

    async def note_stopping(self, **options):
        # The stop has moved the session on and has not cancelled the run yet.
        stopping.set()
        await pause_refused.wait()
        return await prepare_dispatch(self, **options)

    async def stop_wins_the_write(self, **options):
        if options.get("owed_outcome") is None or stops:
            return await publish(self, **options)
        start_stop(app if where == "wins_the_write" else other)
        await stopping.wait()
        try:
            return await publish(self, **options)
        finally:
            pause_refused.set()

    async def stop_during_the_cleanup(self, **options):
        if options.get("owed_outcome") is None or stops:
            return await publish(self, **options)
        if not cut_off:
            # Something other than a stop (a shutdown, a timeout) cancels the run.
            cut_off.append(session_id)
            current = asyncio.current_task()
            assert current is not None
            current.cancel()
            await asyncio.sleep(0)
        # The run's cleanup publishes its pause again, and the stop lands before that.
        start_stop(app)
        await stopping.wait()
        try:
            return await publish(self, **options)
        finally:
            pause_refused.set()

    async def stop_during_the_store_call(self, command):
        if command.transition.to_status is SessionStatus.INTERRUPTED and not stops:
            start_stop(app)
            if where == "beats_the_replay":
                await stopping.wait()
            else:
                await run_cancelled.wait()
            if where != "cancels_the_store_call":
                raise RuntimeError("The store was briefly unavailable.")
        return await settle(self, command)

    async def note_refused(self, **options):
        try:
            return await publish(self, **options)
        finally:
            if stops:
                pause_refused.set()

    monkeypatch.setattr(app._session_control, "cancel_active_runs", note_cancelled)
    if where == "ordinary":
        monkeypatch.setattr(ToolInvocationAdmission, "pause_for_approval", stop_before_the_pause)
        return stops
    if where in {"cancels_the_store_call", "cancels_a_failing_store_call", "beats_the_replay"}:
        monkeypatch.setattr(
            type(app.session_store), "settle_session_invocation", stop_during_the_store_call
        )
        if where == "beats_the_replay":
            monkeypatch.setattr(InterruptionFinalization, "prepare_dispatch", note_stopping)
            monkeypatch.setattr(SessionFinalization, "publish_interaction_transition", note_refused)
        return stops
    replacement = {
        "cancels_the_write": stop_cancels_the_write,
        "wins_the_write": stop_wins_the_write,
        "wins_the_write_from_another_app": stop_wins_the_write,
        "lands_in_the_cleanup": stop_during_the_cleanup,
    }[where]
    monkeypatch.setattr(SessionFinalization, "publish_interaction_transition", replacement)
    if where != "cancels_the_write":
        monkeypatch.setattr(InterruptionFinalization, "prepare_dispatch", note_stopping)
    return stops


def _break_the_first_publication(monkeypatch, fault: str) -> None:
    """Fail, or cancel once more, the run's first attempt to publish the stop."""

    publish_stop = SessionFinalization.handle_session_interrupted
    broken: list[str] = []

    async def publish_after_a_fault(self, **options):
        if not broken:
            broken.append(fault)
            if fault == "publication_fails":
                raise RuntimeError("The stop could not be published.")
            current = asyncio.current_task()
            assert current is not None
            current.cancel()
            await asyncio.sleep(0)
        async for event in publish_stop(self, **options):
            yield event

    monkeypatch.setattr(SessionFinalization, "handle_session_interrupted", publish_after_a_fault)


# The call that fails once while settlement publishes the stop.
_ERRORS_WHILE_SETTLEMENT_PUBLISHES = {
    "no_second_error": None,
    "before_the_status": (SessionFinalization, "publish_sibling_interaction_transition"),
    "between_the_status_and_the_event": (SessionControl, "wait_for_interrupted_event"),
}


def _leave_the_stop_to_settlement(monkeypatch, fault: str) -> None:
    """Fail to close the stopped tool round, so settlement publishes the stop, and fail that once."""

    close_round = PendingToolRoundRecovery.close_interrupted_tool_round
    second = _ERRORS_WHILE_SETTLEMENT_PUBLISHES[fault]
    failed: list[str] = []

    async def fail_to_close(self, *args, **options):
        if not failed:
            failed.append("close")
            raise RuntimeError("The store was briefly unavailable.")
        async for event in close_round(self, *args, **options):
            yield event

    monkeypatch.setattr(PendingToolRoundRecovery, "close_interrupted_tool_round", fail_to_close)
    if second is None:
        return
    call = getattr(*second)

    async def call_or_fail(*args, **options):
        if failed == ["close"]:
            failed.append(second[1])
            raise RuntimeError("The store was briefly unavailable.")
        return await call(*args, **options)

    monkeypatch.setattr(*second, call_or_fail)


_CHECKING: contextvars.ContextVar[bool] = contextvars.ContextVar("_CHECKING", default=False)


def _fail_the_stop_check(monkeypatch, app: CayuApp, times: int) -> None:
    """Fail the run's next reads of whether a stop ended its pause write, and no other read."""

    check = SessionInterruptionCleanup.stop_that_ended_pause
    load = type(app.session_store).load
    failed: list[str] = []

    async def checking(self, ended, **options):
        token = _CHECKING.set(True)
        try:
            return await check(self, ended, **options)
        finally:
            _CHECKING.reset(token)
            assert failed

    async def load_or_fail(self, session_id):
        if _CHECKING.get() and len(failed) < times:
            failed.append(session_id)
            raise RuntimeError("The session could not be read.")
        return await load(self, session_id)

    monkeypatch.setattr(SessionInterruptionCleanup, "stop_that_ended_pause", checking)
    monkeypatch.setattr(type(app.session_store), "load", load_or_fail)


async def _read(
    stream, stops: list[asyncio.Task], *, close_at: int | None = None, wait_at: int | None = None
) -> list[Event]:
    """Read a run. At the given event of its stop, close it or wait for the stop to end."""

    seen: list[Event] = []

    async def read() -> None:
        position = -1
        async for event in stream:
            seen.append(event)
            if position >= 0 or event.type in _FIRST_OF_A_STOP:
                position += 1
            if position >= 0 and position == wait_at:
                await asyncio.wait(stops)
            if position >= 0 and position == close_at:
                return

    if close_at is None:
        await read()
    else:
        # A server closes the stream from another task than the one that read it.
        await asyncio.create_task(read())
        await asyncio.create_task(stream.aclose())
    return seen


async def _stop_an_approval(
    sessions,
    monkeypatch,
    *,
    where: str,
    start: str = "run",
    fault: str | None = None,
    resume_from: str | None = None,
    approve: str = "approve",
    close_at: int | None = None,
    wait_at: int | None = None,
    reconcile: bool = False,
) -> dict:
    """Stop a run that asked for approval; say what a caller can see of the end.

    Left out: generated ids, times, durations and event positions; the checkpoint's values (its keys
    are compared); and what the run's own stream yielded before its tool call was
    closed, because a run stopped in its pause write has yielded the approval request.
    """

    session_id = f"s_{uuid4().hex}"
    clock = _Clock(datetime.now(UTC))
    tasks = InMemoryTaskStore(clock=clock)
    hook = _InterruptedHook()

    def run(word: str):
        messages = [Message.text("user", word)]
        return app.run(RunRequest(agent_name="asker", session_id=session_id, messages=messages))

    def resume(on: CayuApp, word: str):
        messages = [Message.text("user", word)]
        return on.resume(ResumeRequest(session_id=session_id, messages=messages))

    app, other = (_build(sessions, tasks, clock, hook) for _ in range(2))
    try:
        if start == "resume":
            await _collect(run("hello"))
        if start == "second_approval":
            [first] = [
                event
                for event in await _collect(run("approve twice"))
                if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
            ]
            stream = app.resolve_tool_approval(_approve(session_id, first))
        else:
            stream = resume(app, approve) if start == "resume" else run(approve)
        with monkeypatch.context() as patch:
            stops = _stop_at(patch, where, app, other, session_id)
            if fault == "stop_check_fails_once":
                _fail_the_stop_check(patch, app, times=1)
            elif fault in _ERRORS_WHILE_SETTLEMENT_PUBLISHES:
                _leave_the_stop_to_settlement(patch, fault)
            elif fault is not None:
                if start == "second_approval":
                    # The stop is never published there, so its caller waits in vain.
                    patch.setattr(_session_control, "ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 100)
                _break_the_first_publication(patch, fault)
            [run_events] = await asyncio.gather(
                _read(stream, stops, close_at=close_at, wait_at=wait_at), return_exceptions=True
            )
            [stopped] = await asyncio.gather(*stops, return_exceptions=True)
        if reconcile:
            await app.reconcile_orphaned_sessions(
                inactive_for_seconds=DEFAULT_ORPHANED_SESSION_INACTIVE_AFTER_SECONDS
            )
        session = await sessions.load(session_id)
        checkpoint = await checkpoint_after_the_cascade(sessions, session_id)
        records = await sessions.query_events(EventQuery(session_id=session_id, limit=500))
        events = [record.event for record in records]
        asked = [
            index
            for index, event in enumerate(events)
            if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
        ][-1]
        pending = await sessions.query_pending_actions(PendingActionQuery(session_id=session_id))
        settled = settled_invocation_terminal_decision_from_checkpoint(checkpoint)
        seen = {
            "status": session.status,
            "run": (
                _from_the_closed_call([event.type for event in run_events])
                if isinstance(run_events, list)
                else _comparable(repr(run_events))
            ),
            "stop": (
                [event.type for event in stopped]
                if isinstance(stopped, list)
                else _comparable(repr(stopped))
            ),
            "events": [event.type for event in events[asked + 1 :]],
            "payloads": [_comparable(event.payload) for event in events[asked + 1 :]],
            "transcript": [
                _comparable(message.model_dump(mode="json"))
                for message in await sessions.load_transcript(session_id)
            ],
            "interrupted": [
                event.payload.get("interruption_type")
                for event in events
                if event.type is EventType.SESSION_INTERRUPTED
            ],
            "hooks": list(hook.seen),
            "checkpoint": sorted(checkpoint),
            "decision_owed": invocation_terminal_decision_from_checkpoint(checkpoint) is not None,
            "settled_outcome": None if settled is None else settled.outcome.value,
            "pending_actions": [str(action.kind) for action in pending.actions],
            # While this holds, a child's result is not delivered to the session.
            "still_publishing": app._session_control.is_emitting_interrupted(session_id),
        }
        answers = {
            "resolved": app.resolve_tool_approval(_approve(session_id, events[asked])),
        }
        if resume_from is not None:
            answers["resumed"] = resume(app if resume_from == "same_app" else other, "go on")
        for name, answer in answers.items():
            [outcome] = await asyncio.gather(_collect(answer), return_exceptions=True)
            seen[name] = outcome[-1].type if isinstance(outcome, list) else repr(outcome)
        return seen
    finally:
        await app.aclose()
        await other.aclose()


@pytest.fixture(scope="module")
def sqlite_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("approval_pause_stop") / "sessions.db"
    asyncio.run(SQLiteSessionStore(path).load("s_none"))
    return path


@pytest.fixture(scope="module")
def postgres_schema(postgres_dsn):
    store = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
    asyncio.run(store.load("s_none"))
    return postgres_dsn


@pytest.fixture(scope="module")
def ordinary_stops() -> dict:
    return {}


@pytest.fixture
def ordinary(start, fault, ordinary_stops, monkeypatch) -> dict:
    """How an ordinary stop ends, for a run started and then broken the same way."""

    if fault == "stop_check_fails_once":
        # An ordinary stop makes no such check.
        fault = None
    if (start, fault) not in ordinary_stops:
        stop = _stop_an_approval(
            InMemorySessionStore(),
            monkeypatch,
            where="ordinary",
            start=start,
            fault=fault,
            resume_from="same_app",
        )
        ordinary_stops[start, fault] = asyncio.run(stop)
    return ordinary_stops[start, fault]


@pytest.fixture
def sessions(backend, request):
    # Creating a schema costs more than a stop, so the runs share one database per
    # store. Each has its own session, and nothing here looks across sessions.
    if backend == "memory":
        return InMemorySessionStore()
    if backend == "sqlite":
        return SQLiteSessionStore(request.getfixturevalue("sqlite_path"))
    return PostgresSessionStore(
        request.getfixturevalue("postgres_schema"), schema_mode=SchemaMode.CREATE
    )


_RACES = [
    "cancels_the_write",
    "wins_the_write",
    "wins_the_write_from_another_app",
    "lands_in_the_cleanup",
]


@pytest.mark.parametrize(
    ("backend", "where", "fault", "start"),
    [
        *(
            (backend, race, None, start)
            for backend in ("memory", "sqlite", "postgres")
            for race in _RACES
            for start in ("run", "resume")
        ),
        # What goes wrong here goes wrong in the run, whatever the store.
        ("memory", "beats_the_replay", None, "run"),
        ("memory", "cancels_the_write", "publication_fails", "run"),
        ("memory", "cancels_the_write", "cancelled_again", "run"),
        ("memory", "wins_the_write", "publication_fails", "run"),
        ("memory", "cancels_the_store_call", None, "run"),
        ("memory", "cancels_a_failing_store_call", None, "run"),
        ("sqlite", "beats_the_replay", None, "run"),
        ("memory", "cancels_the_write", "stop_check_fails_once", "run"),
        ("sqlite", "wins_the_write", "stop_check_fails_once", "run"),
        # The approval that resolving another one led to is paused by other code.
        ("memory", "cancels_the_write", None, "second_approval"),
        ("sqlite", "wins_the_write", None, "second_approval"),
        ("memory", "wins_the_write", "stop_check_fails_once", "second_approval"),
        ("memory", "wins_the_write", "publication_fails", "second_approval"),
    ],
)
def test_a_stop_inside_an_approval_pause_write_ends_as_a_stop_at_any_other_await(
    backend, where, fault, start, sessions, monkeypatch, ordinary
) -> None:
    """The ordinary stop is made once, in memory: its end is the same in every store.

    What the stopped app kept in its process does not depend on the store, so the
    in-memory runs that begin a session resume there. The SQLite runs resume from
    another app, which only has what the store kept. The others do not resume.
    """

    resume_from = {"memory": "same_app", "sqlite": "another_app"}.get(backend)
    if start != "run" and backend == "memory":
        resume_from = None

    async def scenario() -> None:
        pausing = await _stop_an_approval(
            sessions,
            monkeypatch,
            where=where,
            start=start,
            fault=fault,
            resume_from=resume_from,
        )
        unread = set()
        if where == "lands_in_the_cleanup":
            # The run's caller had already cancelled it, so the stream ends with that.
            assert "CancelledError" in pausing.pop("run")
            unread = {"run"}
        assert pausing == {name: seen for name, seen in ordinary.items() if name in pausing}
        assert ordinary.keys() - pausing.keys() - unread == (set() if resume_from else {"resumed"})
        if (start, fault) == ("second_approval", "publication_fails"):
            # No stop ends well here: resolving an approval fails the session itself.
            assert ordinary["status"] is SessionStatus.FAILED
            return
        published = [
            EventType.TOOL_CALL_FAILED,
            EventType.INTERACTION_INTERRUPTED,
            EventType.TURN_COMPLETED,
            EventType.SESSION_INTERRUPTED,
            EventType.HOOK_STARTED,
            EventType.HOOK_COMPLETED,
        ]
        if fault in {None, "stop_check_fails_once"}:
            assert ordinary["run"] == published
        else:
            # Settlement publishes the stop for a run that could not; it has no turn to end.
            published.remove(EventType.TURN_COMPLETED)
        assert sorted(ordinary["events"]) == sorted(published)
        assert ordinary["status"] is SessionStatus.INTERRUPTED
        assert ordinary["stop"] == [EventType.SESSION_INTERRUPTED]
        paused_before = ["tool_approval_required"] if start == "second_approval" else []
        assert (
            ordinary["interrupted"] == ordinary["hooks"] == [*paused_before, "operator_requested"]
        )
        assert ordinary["settled_outcome"] == "interrupted" and not ordinary["decision_owed"]
        assert ordinary["pending_actions"] == [] and not ordinary["still_publishing"]
        assert "no pending tool approval" in ordinary["resolved"]
        if fault != "cancelled_again":
            # A run cancelled again can leave its release to recovery, wherever the stop landed.
            assert ordinary["resumed"] == EventType.SESSION_COMPLETED

    asyncio.run(scenario())


@pytest.fixture(scope="module")
def ordinary_stop_of_two_calls() -> dict:
    with pytest.MonkeyPatch.context() as patch:
        return asyncio.run(
            _stop_an_approval(
                InMemorySessionStore(), patch, where="ordinary", approve="approve both"
            )
        )


@pytest.mark.parametrize(
    ("backend", "close_at"), [*(("memory", event) for event in range(7)), ("sqlite", 0)]
)
def test_a_consumer_that_closes_while_a_stop_ends_its_run_loses_nothing_durable(
    close_at, sessions, monkeypatch, ordinary_stop_of_two_calls
) -> None:
    ordinary = ordinary_stop_of_two_calls
    assert len(ordinary["run"]) == 7
    closed = asyncio.run(
        _stop_an_approval(
            sessions,
            monkeypatch,
            where="cancels_the_write",
            approve="approve both",
            close_at=close_at,
        )
    )
    assert closed == {**ordinary, "run": ordinary["run"][: close_at + 1]}


@pytest.mark.parametrize(
    ("backend", "where"), [("memory", "cancels_the_write"), ("sqlite", "wins_the_write")]
)
def test_a_stop_ends_while_its_runs_consumer_waits_for_it(
    where, sessions, monkeypatch, ordinary_stop_of_two_calls
) -> None:
    waited = asyncio.run(
        _stop_an_approval(sessions, monkeypatch, where=where, approve="approve both", wait_at=0)
    )
    assert waited["stop"] == [EventType.SESSION_INTERRUPTED]
    assert waited == ordinary_stop_of_two_calls


@pytest.mark.parametrize("fault", ["before_the_status", "between_the_status_and_the_event"])
@pytest.mark.parametrize("where", ["wins_the_write", "cancels_the_write"])
def test_a_stop_that_settlement_publishes_is_published_once_despite_a_store_error(
    where, fault, monkeypatch
) -> None:
    def stop(fault: str, *, reconcile: bool = False) -> dict:
        stopped = _stop_an_approval(
            InMemorySessionStore(), monkeypatch, where=where, fault=fault, reconcile=reconcile
        )
        return asyncio.run(stopped)

    plain = stop("no_second_error")
    assert plain["status"] is SessionStatus.INTERRUPTED
    assert plain["interrupted"] == plain["hooks"] == ["operator_requested"]
    assert stop(fault) == plain
    # What the first attempt left behind does not make reconciliation publish another.
    assert stop(fault, reconcile=True) == plain


@pytest.mark.parametrize("consumer", [{"wait_at": 0}, {"close_at": 0}], ids=["waits", "closes"])
def test_a_stop_inside_a_child_pause_write_does_not_depend_on_the_consumer(
    consumer, monkeypatch
) -> None:
    async def stop(**consumer: int) -> dict:
        sessions = InMemorySessionStore()
        calls = [
            ("subagent", {"agent": "child", "task": "work"}),
            ("ask_user", {"question": "Which?"}),
        ]
        provider = _Provider(
            [
                [
                    ModelStreamEvent.tool_call(id=name, name=name, arguments=arguments),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ]
                for name, arguments in calls
            ]
        )
        app = _app_with_a_child(sessions, provider, child_tools=(UserInputTool(),))
        request = RunRequest(
            agent_name="parent", session_id="s_parent", messages=[Message.text("user", "go")]
        )
        try:
            with monkeypatch.context() as patch:
                stops = _stop_at(patch, "cancels_the_write", app, app, "s_parent")
                read = await _read(app.run(request), stops, **consumer)
                [stopped] = await asyncio.gather(*stops, return_exceptions=True)
            records = await sessions.query_events(EventQuery(session_id="s_parent", limit=500))
            return {
                "yielded_unknown_outcome": EventType.TOOL_EFFECT_OUTCOME_UNKNOWN
                in [event.type for event in read],
                "stop": [event.type for event in stopped]
                if isinstance(stopped, list)
                else repr(stopped),
                "events": [record.event.type for record in records],
                "still_publishing": app._session_control.is_emitting_interrupted("s_parent"),
            }
        finally:
            await app.aclose()

    async def scenario() -> None:
        plain = await stop()
        assert plain["yielded_unknown_outcome"] and not plain["still_publishing"]
        assert plain["stop"] == [EventType.SESSION_INTERRUPTED]
        assert plain["events"].count(EventType.TURN_COMPLETED) == 1
        assert await stop(**consumer) == plain

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("where", "status"),
    [
        ("write_fails", SessionStatus.RUNNING),
        # The run's cleanup publishes the pause that the cancellation kept from starting.
        ("cancelled_before_the_write_and_the_stop_check_fails", SessionStatus.INTERRUPTED),
        ("cancelled_after_the_commit", SessionStatus.INTERRUPTED),
        ("commit_never_acknowledged", SessionStatus.INTERRUPTED),
    ],
)
def test_an_approval_whose_pause_write_goes_wrong_without_a_stop_can_still_be_resolved(
    where, status, monkeypatch
) -> None:
    async def scenario() -> None:
        clock = _Clock(datetime.now(UTC))
        sessions, tasks = InMemorySessionStore(), InMemoryTaskStore(clock=clock)
        app = _build(sessions, tasks, clock, _InterruptedHook())
        settle = type(sessions).settle_session_invocation
        prepare = _session_outcome_publication.prepared_outcome
        cancelled: list[str] = []

        async def cancel_the_run() -> None:
            if not cancelled:
                cancelled.append(where)
                running.cancel()
                await asyncio.sleep(0)

        async def settle_badly(self, command):
            if command.transition.to_status is not SessionStatus.INTERRUPTED:
                return await settle(self, command)
            if where == "write_fails":
                raise RuntimeError("The store is unavailable.")
            settled = await settle(self, command)
            if where == "commit_never_acknowledged":
                raise RuntimeError("The store did not answer.")
            await cancel_the_run()
            return settled

        async def cancel_before_the_write(*args, **options):
            await cancel_the_run()
            return await prepare(*args, **options)

        request = RunRequest(
            agent_name="asker", session_id="s_stop", messages=[Message.text("user", "approve")]
        )
        try:
            with monkeypatch.context() as patch:
                if where == "cancelled_before_the_write_and_the_stop_check_fails":
                    patch.setattr(
                        _session_outcome_publication, "prepared_outcome", cancel_before_the_write
                    )
                    _fail_the_stop_check(patch, app, times=100)
                else:
                    patch.setattr(type(sessions), "settle_session_invocation", settle_badly)
                running = asyncio.create_task(_collect(app.run(request)))
                [ended] = await asyncio.gather(running, return_exceptions=True)
            assert isinstance(
                ended, asyncio.CancelledError if where.startswith("cancelled") else ExceptionGroup
            )
            session = await sessions.load("s_stop")
            assert session is not None and session.status is status
            records = await sessions.query_events(EventQuery(session_id="s_stop", limit=500))
            events = [record.event for record in records]
            assert [
                event.payload["interruption_type"]
                for event in events
                if event.type is EventType.SESSION_INTERRUPTED
            ] == (["tool_approval_required"] if status is SessionStatus.INTERRUPTED else [])
            [asked] = [
                event for event in events if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
            ]
            resolved = await _collect(app.resolve_tool_approval(_approve("s_stop", asked)))
        finally:
            await app.aclose()
        assert resolved[-1].type is EventType.SESSION_COMPLETED

    asyncio.run(scenario())
