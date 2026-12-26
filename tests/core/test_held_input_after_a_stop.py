"""What a stop or a cut-off leaves for the person who comes next.

A message that waited behind the stopped round is read by the next turn. A message
sent while a call's outside effect is unknown is refused before it is stored. An
approval that a cut-off run had asked for can still be answered.
"""

from __future__ import annotations

import asyncio
import contextvars

import pytest
from tests.core.test_approval_pause_stop import _approve, _comparable
from tests.core.test_sleep_until import _collect
from tests.core.test_stop_closes_tool_round import _SESSION_ID, _app, _OneAtATime, _read, _resume

from cayu import CayuApp, EventType, Message, RunRequest
from cayu.deadlines import _TIMERS, ExecutionDeadline
from cayu.runtime import _session_control
from cayu.runtime._session_finalization import SessionFinalization
from cayu.sessions import (
    EnqueueSessionMessageRequest,
    SessionMessageDeliveryMode,
    SessionToolEffectPending,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.pending_action_contracts import PendingActionQuery
from cayu.sessions.records import SessionStatus
from cayu.sessions.requests import InterruptSessionRequest, ResumeRequest
from cayu.storage import PostgresSessionStore, SQLiteSessionStore
from cayu.storage.migrations import SchemaMode
from cayu.tasks.dispatch import DispatchRequest, DispatchStatus, TaskStoreDispatcher
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.records import TaskStatus

_HELD = "sent while the round was open"


@pytest.fixture
def stores(backend, tmp_path, request):
    """The same sessions as two processes see them."""

    if backend == "memory":
        store = InMemorySessionStore()
        return store, store
    if backend == "sqlite":
        return tuple(SQLiteSessionStore(tmp_path / "sessions.db") for _ in range(2))
    dsn = request.getfixturevalue("postgres_test_dsn")
    return tuple(PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE) for _ in range(2))


def _run(app: CayuApp):
    messages = [Message.text("user", "use the tool twice")]
    return app.run(RunRequest(agent_name="worker", session_id=_SESSION_ID, messages=messages))


def _stop(app: CayuApp):
    return app.interrupt_session(InterruptSessionRequest(session_id=_SESSION_ID, reason="stop"))


async def _leave_a_round_open(app: CayuApp) -> None:
    """Cut a run off after its model asked for calls and before any started."""

    stream = _run(app)
    assert await asyncio.create_task(_read(stream, EventType.MODEL_COMPLETED))
    await asyncio.create_task(stream.aclose())


async def _stored(store) -> dict:
    checkpoint = await store.load_checkpoint(_SESSION_ID) or {}
    records = await store.query_events(EventQuery(session_id=_SESSION_ID, limit=500))
    actions = await store.query_pending_actions(PendingActionQuery(session_id=_SESSION_ID))
    session = await store.load(_SESSION_ID)
    return {
        "status": session.status,
        "run_epoch": session.run_epoch,
        # A stop clears this marker of its own in the background, after it has ended.
        "checkpoint": sorted({*checkpoint} - {"pending_interruption_cascade"}),
        "events": [record.event.type for record in records],
        "payloads": [_comparable(record.event.payload) for record in records],
        "transcript": [
            _comparable(message.model_dump(mode="json"))
            for message in await store.load_transcript(_SESSION_ID)
        ],
        "held": await store.load_deferred_interaction_input(_SESSION_ID),
        "pending_actions": [str(action.kind) for action in actions.actions],
    }


@pytest.mark.parametrize("stopped_from", ["same_app", "another_app"])
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_a_stop_delivers_the_message_held_behind_the_round_it_retires(
    stores, backend, stopped_from, monkeypatch
) -> None:
    async def scenario() -> None:
        store, _other_store = stores
        tool = _OneAtATime()
        app, other = (_app(sessions, tool, asks=False) for sessions in stores)
        stopping = app if stopped_from == "same_app" else other
        try:
            await _leave_a_round_open(app)
            # Recovering the round needs an approval, so the message waits behind it.
            paused = await _collect(_resume(app, _HELD))
            assert paused[-1].payload["interruption_type"] == "tool_approval_required"
            assert (await _stored(store))["held"] is not None

            retiring: list[dict] = []
            transition = type(store).transition_status_and_checkpoint

            async def observe(self, session_id, **options):
                session = await transition(self, session_id, **options)
                if options["to_status"] is SessionStatus.INTERRUPTING:
                    retiring.append(await _stored(store))
                return session

            monkeypatch.setattr(type(store), "transition_status_and_checkpoint", observe)
            stopped = await _collect(_stop(stopping))
            assert [event.type for event in stopped] == [EventType.SESSION_INTERRUPTED]

            # The write that retired the round already delivered the message.
            [retired] = retiring
            left = await _stored(store)
            for seen in (retired, left):
                assert seen["held"] is None and _HELD in seen["transcript"][-1]
                assert not {"pending_tool_round", "pending_tool_approval"} & {*seen["checkpoint"]}
            assert left["status"] is SessionStatus.INTERRUPTED and left["pending_actions"] == []
            assert len(left["transcript"]) == 2

            resumed = await _collect(_resume(other, "go on"))
            assert resumed[-1].type is EventType.SESSION_COMPLETED
            read = (await _stored(store))["transcript"]
            assert [_HELD in message for message in read] == [False, True, False, False]
            assert tool.calls == []
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


class _LosesItsAnswer(_OneAtATime):
    """An outside call that is running when the stop comes, and never says how it ended."""

    def __init__(self) -> None:
        super().__init__()
        self.stopped = asyncio.Event()

    async def run(self, ctx, args):
        await super().run(ctx, args)
        await self.stopped.wait()
        raise ConnectionError("The answer was lost.")


@pytest.mark.parametrize("consumer", ["reads", "waits", "closes"])
@pytest.mark.parametrize("stopped_from", ["same_app", "another_app"])
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_message_behind_an_unknown_effect_is_refused_before_it_is_stored(
    stores, backend, stopped_from, consumer, monkeypatch
) -> None:
    # Only how long the stop of a waiting consumer takes to give up.
    attempts = 20 if consumer == "waits" else 10_000
    monkeypatch.setattr(_session_control, "ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", attempts)

    async def scenario() -> None:
        store, _other_store = stores
        tool = _LosesItsAnswer()
        app, other = (_app(sessions, tool, asks=False) for sessions in stores)
        caller = contextvars.copy_context()

        async def alone(step):
            return await asyncio.create_task(step, context=caller.copy())

        try:
            stream = _run(app)
            running = asyncio.create_task(
                _read(stream, EventType.TOOL_EFFECT_OUTCOME_UNKNOWN), context=caller.copy()
            )
            while not tool.calls:
                await asyncio.sleep(0)
            stop = asyncio.create_task(
                _collect(_stop(app if stopped_from == "same_app" else other)),
                context=caller.copy(),
            )
            if stopped_from == "another_app":
                # The run sees this stop at its next check, once the call has ended.
                while (await store.load(_SESSION_ID)).status is not SessionStatus.INTERRUPTING:
                    await asyncio.sleep(0)
                tool.stopped.set()
            assert await running
            if consumer == "waits":
                await asyncio.wait([stop])
            if consumer != "closes":
                await alone(_read(stream))
            await alone(stream.aclose())
            await asyncio.gather(stop, return_exceptions=True)

            left = await _stored(store)
            assert left["status"] is SessionStatus.INTERRUPTED
            assert "pending_tool_round" in left["checkpoint"]
            assert left["pending_actions"] == ["manual_recovery"]
            assert left["events"][-3:] == [
                EventType.INTERACTION_PAUSED,
                EventType.TURN_COMPLETED,
                EventType.SESSION_INTERRUPTED,
            ]

            for continuing in (app, other):
                with pytest.raises(SessionToolEffectPending) as refused:
                    await alone(_collect(_resume(continuing, "go on")))
                assert (refused.value.tool_name, refused.value.tool_call_id) == (
                    "side_effect",
                    "call_1",
                )
                assert "side_effect" in str(refused.value) and "call_1" in str(refused.value)
                assert "reconcile_tool_effect" in str(refused.value)
                assert await _stored(store) == left

            # An application that wants the message kept can queue it.
            queued = await other.enqueue_session_message(
                EnqueueSessionMessageRequest(
                    session_id=_SESSION_ID,
                    idempotency_key="later",
                    content="go on",
                    delivery_mode=SessionMessageDeliveryMode.NEXT_TURN,
                    admit_idle=True,
                )
            )
            assert queued.message.status == "queued"
            assert len(tool.calls) == 1
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_dispatch_behind_an_unknown_effect_does_not_hold_up_the_queue(stores, backend) -> None:
    async def scenario() -> None:
        store, _other_store = stores
        tool = _LosesItsAnswer()
        tool.stopped.set()
        tasks = InMemoryTaskStore()
        dispatcher = TaskStoreDispatcher(tasks)
        app = _app(store, tool, asks=False, task_store=tasks, dispatcher=dispatcher)
        try:
            assert (await _collect(_run(app)))[-1].type is EventType.SESSION_INTERRUPTED
            hello = [Message.text("user", "hello")]
            await _collect(
                app.run(RunRequest(agent_name="worker", session_id="healthy", messages=hello))
            )
            queued = [
                await app.dispatch(
                    DispatchRequest(session_id=session_id, dispatch_id=session_id, messages=hello)
                )
                for session_id in (_SESSION_ID, "healthy")
            ]
            before = await _stored(store)
            handled = [await dispatcher.process_next(app, worker_id="one") for _ in queued]
            assert [(handle.dispatch_id, handle.status) for handle in handled] == [
                (_SESSION_ID, DispatchStatus.FAILED),
                ("healthy", DispatchStatus.COMPLETED),
            ]
            refused = await tasks.load_task(queued[0].metadata["queue_task_id"])
            assert refused.status is TaskStatus.FAILED
            assert "side_effect" in str(refused.error) and "call_1" in str(refused.error)
            assert await _stored(store) == before
            assert len(tool.calls) == 1
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("round_was", ["opened", "recovered"])
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_deadline_that_ends_the_pause_of_an_approval_is_still_a_limit(
    stores, backend, round_was, monkeypatch
) -> None:
    async def scenario() -> None:
        store, _other_store = stores
        app = _app(store, _OneAtATime(), asks=round_was == "opened")
        limit = ExecutionDeadline.after(600)
        try:
            if round_was == "recovered":
                await asyncio.create_task(_leave_a_round_open(app))
                stream = app.resume(
                    ResumeRequest(
                        session_id=_SESSION_ID,
                        messages=[Message.text("user", _HELD)],
                        execution_deadline=limit,
                    )
                )
            else:
                stream = app.run(
                    RunRequest(
                        agent_name="worker",
                        session_id=_SESSION_ID,
                        messages=[Message.text("user", "use the tool twice")],
                        execution_deadline=limit,
                    )
                )
            write = SessionFinalization.publish_interaction_transition
            expired = []

            async def expire_first(*args, **options):
                if not expired:
                    # The deadline passes here, however slow the machine is.
                    for timer, running_limit in _TIMERS.get():
                        running_limit._expired_observed = True
                        timer.reschedule(asyncio.get_running_loop().time())
                        expired.append(timer)
                    await asyncio.Event().wait()
                return await write(*args, **options)

            monkeypatch.setattr(SessionFinalization, "publish_interaction_transition", expire_first)
            ended = await _collect(stream)
            assert expired and ended[-1].type is EventType.SESSION_INTERRUPTED
            assert ended[-1].payload["interruption_type"] == "limit_reached"
            left = await _stored(store)
            assert left["status"] is SessionStatus.INTERRUPTED
            assert left["events"].count(EventType.SESSION_INTERRUPTED) == (
                2 if round_was == "recovered" else 1
            )
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("round_was", ["opened", "recovered"])
@pytest.mark.parametrize(
    "cut_off",
    [
        "closed_at_the_request",
        "cancelled_before_the_write",
        "cancelled_in_the_write",
        "cancelled_in_a_failing_store_call",
    ],
)
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_cut_off_leaves_an_approval_that_can_be_answered(
    stores, backend, cut_off, round_was, monkeypatch
) -> None:
    async def scenario() -> None:
        store, _other_store = stores
        tool = _OneAtATime()
        app, other = (_app(sessions, tool, asks=round_was == "opened") for sessions in stores)
        caller = contextvars.copy_context()

        async def alone(step):
            return await asyncio.create_task(step, context=caller.copy())

        try:
            if round_was == "recovered":
                await alone(_leave_a_round_open(app))
                stream = _resume(app, _HELD)
            else:
                stream = _run(app)
            assert await alone(_read(stream, EventType.TOOL_CALL_APPROVAL_REQUESTED))
            if cut_off == "closed_at_the_request":
                await alone(stream.aclose())
            else:
                with monkeypatch.context() as patch:
                    reached, cancelled = asyncio.Event(), asyncio.Event()
                    owner, name = {
                        "cancelled_before_the_write": (type(store), "read_usage_accounting"),
                        "cancelled_in_the_write": (
                            SessionFinalization,
                            "publish_interaction_transition",
                        ),
                        "cancelled_in_a_failing_store_call": (
                            type(store),
                            "settle_session_invocation",
                        ),
                    }[cut_off]
                    call = getattr(owner, name)

                    async def cancelled_once(*args, **options):
                        if not reached.is_set():
                            reached.set()
                            await cancelled.wait()
                            await asyncio.sleep(0)
                            if cut_off == "cancelled_in_a_failing_store_call":
                                raise RuntimeError("The store was briefly unavailable.")
                        return await call(*args, **options)

                    patch.setattr(owner, name, cancelled_once)
                    running = asyncio.create_task(_read(stream), context=caller.copy())
                    await reached.wait()
                    running.cancel()
                    cancelled.set()
                    with pytest.raises(asyncio.CancelledError):
                        await running

            left = await _stored(store)
            assert left["status"] is SessionStatus.INTERRUPTED
            assert left["pending_actions"] == ["tool_approval"]
            asked = left["events"].index(EventType.TOOL_CALL_APPROVAL_REQUESTED)
            assert left["events"][asked + 1 :] == [
                EventType.INTERACTION_PAUSED,
                EventType.TURN_COMPLETED,
                EventType.SESSION_INTERRUPTED,
            ]
            records = await store.query_events(EventQuery(session_id=_SESSION_ID, limit=500))
            assert records[-1].event.payload["interruption_type"] == "tool_approval_required"

            answer = _approve(_SESSION_ID, records[asked].event)
            answered = await alone(_collect(other.resolve_tool_approval(answer)))
            assert answered[-1].type is EventType.SESSION_COMPLETED
            # An approval of a recovered round acknowledges it; its calls never run.
            assert len(tool.calls) == (2 if round_was == "opened" else 0)
            read = "".join((await _stored(store))["transcript"])
            assert (_HELD in read) is (round_was == "recovered")
        finally:
            await app.aclose()
            await other.aclose()

    asyncio.run(scenario())
