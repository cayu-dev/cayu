"""One active-time limit shared by the sessions that retry the same work."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.test_continuation_deadlines import _app, _run, _settle, _store
from tests.core.test_continuation_deadlines import skip_ahead as skip_ahead

from cayu import AgentSpec, CayuApp, Message, RunRequest, run_to_completion
from cayu.deadlines import (
    ExecutionDeadline,
    ExecutionDeadlineExceeded,
    HandlerTimeLimit,
    default_run_deadline,
    execution_deadline_scope,
    task_event_deadline_scope,
)
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import Event, EventType
from cayu.providers import ModelStreamEvent
from cayu.sessions import (
    InMemorySessionStore,
    ResumeRequest,
    SessionIdentity,
    SessionQuery,
    SessionStatus,
    active_seconds,
    active_time_limit,
)
from cayu.sessions.interactions import InteractionStatus, InteractionSummaryEvidence
from cayu.sessions.outside_content import OutsideContent, deliver_outside_content
from cayu.tasks import InMemoryTaskStore
from cayu.tools import SubagentSpec, SubagentTool, UserInputTool

BACKENDS = ["memory", "sqlite", pytest.param("postgres", marks=pytest.mark.postgres)]
START = datetime(2026, 1, 1, tzinfo=UTC)
_STATUS = {
    EventType.INTERACTION_STARTED: InteractionStatus.ACTIVE,
    EventType.INTERACTION_PAUSED: InteractionStatus.PAUSED,
    EventType.INTERACTION_RESUMED: InteractionStatus.ACTIVE,
    EventType.INTERACTION_COMPLETED: InteractionStatus.COMPLETED,
}


async def _attempt(store, session_id, job, *turns, parent=None, last=None) -> None:
    """A session whose turns record ``(event type, seconds active so far)`` steps."""
    await store.create(
        RunRequest(
            agent_name="plain",
            session_id=session_id,
            messages=[Message.text("user", "go")],
            labels={"job": job},
            parent_session_id=parent,
        ),
        identity=SessionIdentity(provider_name="fake", model="plain"),
    )
    for number, steps in enumerate(turns):
        for kind, seconds, *waits_for in steps:
            done = kind is EventType.INTERACTION_COMPLETED
            evidence = InteractionSummaryEvidence(
                status=_STATUS[kind],
                start_event_id=f"{session_id}-{number}",
                started_at=START,
                completed_at=START if done else None,
                active_duration_ms=seconds * 1000,
                pending_action_kind=waits_for[0] if waits_for else None,
                wall_duration_ms=9_000_000 if done else None,
            )
            await store.append_event(
                session_id,
                Event(
                    type=kind,
                    session_id=session_id,
                    timestamp=START,
                    payload=evidence.model_dump(mode="json"),
                ),
            )
    if last is not None:
        await store.append_event(
            session_id,
            Event(
                type=EventType.MODEL_STARTED,
                session_id=session_id,
                timestamp=START + timedelta(seconds=last),
            ),
        )


def _turn(seconds) -> list:
    return [(EventType.INTERACTION_STARTED, 0), (EventType.INTERACTION_COMPLETED, seconds)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_only_time_at_work_in_matching_sessions_counts(backend, tmp_path, request) -> None:
    async def scenario() -> None:
        store = _store(backend, tmp_path, request)
        await _attempt(store, "first", "close", _turn(12), _turn(8))
        # A turn that paused at ten seconds and went on for five more.
        paused = [(EventType.INTERACTION_STARTED, 0), (EventType.INTERACTION_PAUSED, 10)]
        await _attempt(
            store,
            "second",
            "close",
            [
                *paused,
                (EventType.INTERACTION_RESUMED, 10),
                (EventType.INTERACTION_COMPLETED, 15),
            ],
        )
        await _attempt(store, "other", "open", _turn(500))
        query = SessionQuery(labels={"job": "close"})
        assert await active_seconds(store, query) == 35
        # The page a query asks for doesn't hide a match.
        assert await active_seconds(store, query.model_copy(update={"limit": 1})) == 35
        # A subagent works inside its parent's time.
        await _attempt(store, "child", "close", _turn(9), parent="first")
        assert await active_seconds(store, query) == 35
        # One still paused counts up to the pause, whatever was recorded since.
        await _attempt(store, "waiting", "pause", paused, last=4000)
        assert await active_seconds(store, SessionQuery(labels={"job": "pause"})) == 10
        # A lost worker's turn counts until the session's last event.
        resumed = [*paused, (EventType.INTERACTION_RESUMED, 10)]
        await _attempt(store, "lost", "lost", resumed, last=7)
        assert await active_seconds(store, SessionQuery(labels={"job": "lost"})) == 17
        async with active_time_limit(store, 60, sessions=query) as deadline:
            assert 20 < deadline.remaining_seconds() <= 25
        with pytest.raises(ExecutionDeadlineExceeded):
            async with active_time_limit(store, 35, sessions=query):
                pytest.fail("nothing was left")

    asyncio.run(scenario())


def test_every_page_of_sessions_counts(monkeypatch) -> None:
    async def scenario() -> None:
        monkeypatch.setattr("cayu.sessions.active_time._PAGE", 2)
        store = InMemorySessionStore()
        for number in range(5):
            await _attempt(store, f"s{number}", "close", _turn(1), _turn(1), _turn(1))
        assert await active_seconds(store, SessionQuery(labels={"job": "close"})) == 15

    asyncio.run(scenario())


def test_waits_outside_the_session_do_not_count() -> None:
    from tests.core import test_foreground_gate_recovery_tool_hooks as gate
    from tests.core import test_sleep_until as sleeping

    async def subagent_question() -> None:
        store = InMemorySessionStore()
        ask = ModelStreamEvent.tool_call(id="q", name="ask_user", arguments={"question": "Go on?"})
        delegate = ModelStreamEvent.tool_call(
            id="d", name="subagent", arguments={"agent": "child", "task": "work"}
        )
        done = [ModelStreamEvent.text_delta("Done."), ModelStreamEvent.completed()]
        script = [[delegate, ModelStreamEvent.completed()], [ask, ModelStreamEvent.completed()]]
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(gate._Provider([*script, done, done]), default=True)
        subagent = SubagentTool(
            app,
            agents={"child": SubagentSpec(agent_name="child")},
            execution_profile_identity=gate._identity("active-time-subagent"),
        )
        app.register_agent(AgentSpec(name="parent", model="test"), tools=[subagent])
        app.register_agent(AgentSpec(name="child", model="test"), tools=[UserInputTool()])
        await _run(app, "parent", "parent", labels={"job": "ask"})
        query = SessionQuery(labels={"job": "ask"})
        before = await active_seconds(store, query)
        await asyncio.sleep(2)
        [child] = (await store.list_sessions(SessionQuery(parent_session_id="parent"))).sessions
        await _settle(app, child.id, "input")
        assert (await store.load("parent")).status is SessionStatus.COMPLETED
        events = await store.load_events("parent")
        elapsed = (events[-1].timestamp - events[0].timestamp).total_seconds()
        assert before < await active_seconds(store, query) <= elapsed - 1.9
        await app.aclose()

    async def timer() -> None:
        clock = sleeping._Clock()
        store, tasks = InMemorySessionStore(), InMemoryTaskStore(clock=clock)
        app = sleeping._app(store, tasks, clock)
        await sleeping._run(app, "sleeper")
        clock.advance(3600)
        assert await sleeping._work(app) == 1
        assert (await store.load("sleeper")).status is SessionStatus.COMPLETED
        assert 0 < await active_seconds(store, SessionQuery()) < 600

    asyncio.run(subagent_question())
    asyncio.run(timer())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("event", [False, True])
def test_a_later_delivery_does_not_restart_a_used_up_limit(
    skip_ahead, backend, event, tmp_path, request
) -> None:
    async def scenario() -> None:
        store = _store(backend, tmp_path, request)
        app = _app(store)
        session_id = f"mail-{event}"
        query = SessionQuery(labels={"job": session_id})
        async with AsyncExitStack() as stack:
            if event:
                await stack.enter_async_context(
                    task_event_deadline_scope(ExecutionDeadline.after(7200), event_id="e1")
                )
            async with active_time_limit(store, 60, sessions=query):
                await _run(app, session_id, "plain", labels={"job": session_id})
        content = OutsideContent(session_id=session_id, key="m", title="Reply", data={"said": "ok"})
        skip_ahead(3600)
        with default_run_deadline(ExecutionDeadline.after(600)):
            with pytest.raises(ExecutionDeadlineExceeded):
                await deliver_outside_content(app, content)
            # Inside the limit, the session gets what its item has left.
            async with active_time_limit(store, 60, sessions=query):
                await deliver_outside_content(app, content)
        session = await store.load(session_id)
        assert session.status is SessionStatus.COMPLETED
        assert 0 < session.execution_deadline.remaining_seconds() <= 60

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_retry_gets_what_is_left_and_a_wait_gives_it_back(
    skip_ahead, backend, tmp_path, request
) -> None:
    async def scenario() -> None:
        store = _store(backend, tmp_path, request)
        app = _app(store)
        await _attempt(store, "retry-first", "retry", _turn(40))
        query = SessionQuery(labels={"job": "retry"})
        async with (
            HandlerTimeLimit(600, grace_s=10, source="task_worker"),
            active_time_limit(store, 100, sessions=query),
        ):
            await _run(app, "retry-second", "approval", labels={"job": "retry"})
        paused = await store.load("retry-second")
        assert paused.execution_deadline.origin == "run_default"
        assert paused.execution_deadline.source == "active_time_limit"
        assert 50 < paused.execution_deadline.remaining_seconds() <= 60
        skip_ahead(3600)
        await _settle(app, "retry-second", "approval")
        done = await store.load("retry-second")
        assert done.status is SessionStatus.COMPLETED
        assert 40 < done.execution_deadline.remaining_seconds() <= 60

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shorter", ["event", "handler"])
def test_a_shorter_limit_does_not_hide_the_items(
    skip_ahead, backend, shorter, tmp_path, request
) -> None:
    async def scenario() -> None:
        store = _store(backend, tmp_path, request)
        app = _app(store)
        session_id = f"short-{shorter}"
        query = SessionQuery(labels={"job": session_id})
        first = ExecutionDeadline.after(30, source="task_event")
        async with AsyncExitStack() as stack:
            if shorter == "event":
                await stack.enter_async_context(task_event_deadline_scope(first, event_id="e1"))
            with default_run_deadline(first):
                async with active_time_limit(store, 90, sessions=query):
                    await _run(app, session_id, "plain", labels={"job": session_id})
        assert (await store.load(session_id)).execution_deadline.remaining_seconds() <= 30
        skip_ahead(3600)
        content = OutsideContent(session_id=session_id, key="m", title="Reply", data={"said": "ok"})
        later = ExecutionDeadline.after(600, source="task_event")
        async with task_event_deadline_scope(later, event_id="e2"):
            with default_run_deadline(later):
                with pytest.raises(ExecutionDeadlineExceeded):
                    await deliver_outside_content(app, content)
                async with active_time_limit(store, 90, sessions=query):
                    await deliver_outside_content(app, content)
        session = await store.load(session_id)
        assert session.status is SessionStatus.COMPLETED
        assert 30 < session.execution_deadline.remaining_seconds() <= 90

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_wait_is_given_back_behind_a_shorter_event(
    skip_ahead, backend, tmp_path, request
) -> None:
    async def scenario() -> None:
        store = _store(backend, tmp_path, request)
        app = _app(store)
        query = SessionQuery(labels={"job": "behind"})
        event = ExecutionDeadline.after(300, source="task_event")
        async with task_event_deadline_scope(event, event_id="e1"):
            with default_run_deadline(event):
                async with active_time_limit(store, 900, sessions=query):
                    await _run(app, "behind", "approval", labels={"job": "behind"})
                    skip_ahead(200)
                    await _settle(app, "behind", "approval")
                settled = await store.load("behind")
                # The event still bounds the turn it is for.
                assert settled.execution_deadline.remaining_seconds() <= 100
        skip_ahead(800)  # past the item's first expiry, but not past the one moved by the wait
        later = ExecutionDeadline.after(600, source="task_event")
        async with task_event_deadline_scope(later, event_id="e2"):
            await run_to_completion(
                app, ResumeRequest(session_id="behind", messages=[Message.text("user", "more")])
            )
        session = await store.load("behind")
        assert session.status is SessionStatus.COMPLETED
        assert 0 < session.execution_deadline.remaining_seconds() <= 100

    asyncio.run(scenario())


def _never_answers(store) -> CayuApp:
    class Slow(ScriptedModelProvider):
        async def stream(self, request):
            await asyncio.Event().wait()
            yield ModelStreamEvent.completed()

    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(Slow([]), default=True)
    app.register_agent(AgentSpec(name="plain", model="m"))
    return app


async def _cut_after(app, skip_ahead, seconds, *, job) -> None:
    """A run cut off when its first model call has taken ``seconds`` on the deadline clock.

    What its turn records is real time, so that stays far below ``seconds`` however busy the
    machine is."""

    request = RunRequest(
        agent_name="plain",
        session_id="first",
        messages=[Message.text("user", "go")],
        labels={"job": job},
    )
    async for event in app.run(request):
        if event.type is EventType.MODEL_STARTED:
            skip_ahead(seconds)


def test_content_for_a_session_the_limit_interrupted_waits(skip_ahead) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        app = _never_answers(store)
        async with active_time_limit(store, 600, sessions=SessionQuery(labels={"job": "cut"})):
            await _cut_after(app, skip_ahead, 600, job="cut")
        assert (await store.load("first")).status is SessionStatus.INTERRUPTED
        content = OutsideContent(session_id="first", key="m", title="Reply", data={"said": "ok"})
        with default_run_deadline(ExecutionDeadline.after(600)):
            delivery = await deliver_outside_content(app, content)
        assert delivery.run is None and delivery.status.value == "queued"

    asyncio.run(scenario())


def test_nothing_is_left_once_the_limit_has_ended_a_run(skip_ahead) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        app = _never_answers(store)
        query = SessionQuery(labels={"job": "used-up"})
        async with active_time_limit(store, 600, sessions=query):
            await _cut_after(app, skip_ahead, 600, job="used-up")
        assert (await store.load("first")).status is SessionStatus.INTERRUPTED
        # Starting the session took time no turn records, so the records alone leave some.
        assert await active_seconds(store, query) < 600
        with pytest.raises(ExecutionDeadlineExceeded):
            async with active_time_limit(store, 600, sessions=query):
                raise AssertionError("an attempt started with nothing left")
        # The same item, with its filters written in another order and listed another way.
        again = SessionQuery(labels={"job": "used-up"}, include_total_count=True, limit=5)
        with pytest.raises(ExecutionDeadlineExceeded):
            async with active_time_limit(store, 600, sessions=again):
                raise AssertionError("an attempt started with nothing left")
        # A raised limit leaves the difference, and another item's limit is its own.
        async with active_time_limit(store, 1000, sessions=query) as raised:
            assert 300 < raised.remaining_seconds() <= 400
        wider = SessionQuery(labels={"job": "used-up"}, agent_name="plain")
        async with active_time_limit(store, 600, sessions=wider) as other:
            assert 300 < other.remaining_seconds() < 600

    asyncio.run(scenario())


def test_a_shorter_limit_that_ends_the_run_leaves_the_items_time(skip_ahead) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        app = _never_answers(store)
        query = SessionQuery(labels={"job": "handler"})
        with default_run_deadline(ExecutionDeadline.after(600, source="handler")):
            async with active_time_limit(store, 2000, sessions=query):
                await _cut_after(app, skip_ahead, 600, job="handler")
        first = await store.load("first")
        assert first.status is SessionStatus.INTERRUPTED
        assert first.execution_deadline.source == "active_time_limit"
        async with active_time_limit(store, 2000, sessions=query) as left:
            assert 1500 < left.remaining_seconds() < 2000

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "turns,counts",
    [
        ([_turn(1)], True),
        (
            [
                [
                    (EventType.INTERACTION_STARTED, 0),
                    (EventType.INTERACTION_PAUSED, 1, "tool_approval"),
                ]
            ],
            True,
        ),
        ([[(EventType.INTERACTION_STARTED, 0), (EventType.INTERACTION_PAUSED, 1, "wake")]], True),
        # A wait that isn't given back, or an earlier turn: the deadline can pass with time left.
        (
            [
                [
                    (EventType.INTERACTION_STARTED, 0),
                    (EventType.INTERACTION_PAUSED, 1, "waiting_on_child_action"),
                ]
            ],
            False,
        ),
        ([[(EventType.INTERACTION_STARTED, 0), (EventType.INTERACTION_PAUSED, 1, None)]], False),
        ([_turn(1), _turn(1)], False),
    ],
)
@pytest.mark.parametrize("settlement_only", [False, True])
def test_only_a_run_the_limit_ended_at_work_uses_the_item_up(
    turns, counts, settlement_only
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        query = SessionQuery(labels={"job": "evidence"})
        async with active_time_limit(store, 30, sessions=query) as deadline:
            pass
        await _attempt(store, "s", "evidence", *turns)
        payload = {"limit": "execution_deadline", "execution_deadline": deadline.inspection()}
        if settlement_only:
            payload["deadline_settlement_only"] = True
        await store.append_event(
            "s",
            Event(
                type=EventType.SESSION_INTERRUPTED, session_id="s", timestamp=START, payload=payload
            ),
        )
        used_up = counts and not settlement_only
        if used_up:
            with pytest.raises(ExecutionDeadlineExceeded):
                async with active_time_limit(store, 30, sessions=query):
                    pass
        else:
            async with active_time_limit(store, 30, sessions=query) as left:
                assert left.remaining_seconds() > 27

    asyncio.run(scenario())


def test_the_shorter_of_two_limits_holds_and_a_run_can_set_its_own() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        app = _app(store)
        query = SessionQuery(labels={"job": "close"})
        own = ExecutionDeadline.after(5)
        async with active_time_limit(store, 100, sessions=query):
            async with active_time_limit(store, 20, sessions=query):
                await _run(app, "short", "plain")
            await _run(app, "own", "plain", execution_deadline=own)
        assert (await store.load("short")).execution_deadline.remaining_seconds() <= 20
        assert (await store.load("own")).execution_deadline.expires_at == own.expires_at

    asyncio.run(scenario())


@pytest.mark.parametrize("seconds", [0, -1, True, float("nan"), float("inf")])
def test_a_limit_must_be_a_positive_number(seconds) -> None:
    async def scenario() -> None:
        with pytest.raises(ValueError, match="above 0"):
            async with active_time_limit(InMemorySessionStore(), seconds, sessions=SessionQuery()):
                pytest.fail("entered")

    asyncio.run(scenario())


@pytest.mark.parametrize("seconds", [None, 600])
def test_a_scope_that_would_replace_the_limit_is_refused(seconds) -> None:
    async def scenario() -> None:
        async with execution_deadline_scope(ExecutionDeadline.after(seconds)):
            with pytest.raises(RuntimeError, match="outside"):
                async with active_time_limit(InMemorySessionStore(), 10, sessions=SessionQuery()):
                    pytest.fail("entered")

    asyncio.run(scenario())
