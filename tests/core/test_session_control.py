from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

import cayu.runtime._session_control as session_control_module
from cayu.events import Event, EventType
from cayu.messages import Message
from cayu.runtime._session_control import (
    SessionControl,
    SessionInterruptedByRequest,
)
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import EventRecord, SessionIdentity, SessionStatus
from cayu.sessions.requests import RunRequest


class _CountingSessionStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.load_calls = 0
        self.load_state_calls = 0
        self.event_queries: list[EventQuery] = []

    async def load(self, session_id: str):
        self.load_calls += 1
        return await super().load(session_id)

    async def load_state(self, session_id: str):
        self.load_state_calls += 1
        return await super().load_state(session_id)

    async def query_events(self, query: EventQuery) -> list[EventRecord]:
        self.event_queries.append(query)
        return await super().query_events(query)


async def _create_session(
    store: InMemorySessionStore,
    session_id: str,
    *,
    status: SessionStatus = SessionStatus.RUNNING,
) -> None:
    await store.create(
        RunRequest(
            agent_name="assistant",
            session_id=session_id,
            messages=[Message.text("user", "hello")],
        ),
        identity=SessionIdentity(provider_name="fake", model="fake-model"),
    )
    if status != SessionStatus.PENDING:
        await store.update_status(session_id, status)


def test_stream_interrupt_poll_throttles_reads_and_signal_bypasses_throttle() -> None:
    store = _CountingSessionStore()
    control = SessionControl[object](session_store=store)

    async def scenario() -> None:
        await _create_session(store, "sess_poll_signal", status=SessionStatus.INTERRUPTING)
        store.load_calls = store.load_state_calls = 0
        poll = control.stream_interrupt_poll("sess_poll_signal")

        await poll.raise_if_interrupted()
        assert store.load_state_calls == 0

        control.signal_interrupt("sess_poll_signal")
        assert control.interrupt_signalled("sess_poll_signal") is True
        with pytest.raises(SessionInterruptedByRequest):
            await poll.raise_if_interrupted()
        assert (store.load_state_calls, store.load_calls) == (1, 0)

        control.discard_interrupt_signal("sess_poll_signal")
        assert control.interrupt_signalled("sess_poll_signal") is False

    asyncio.run(scenario())


def test_stream_interrupt_poll_reads_once_per_expired_check(monkeypatch) -> None:
    monkeypatch.setattr(session_control_module, "STREAM_INTERRUPT_POLL_INTERVAL_S", 0.0)
    store = _CountingSessionStore()
    control = SessionControl[object](session_store=store)

    async def scenario() -> None:
        await _create_session(store, "sess_poll_expired")
        store.load_calls = store.load_state_calls = 0
        poll = control.stream_interrupt_poll("sess_poll_expired")

        await poll.raise_if_interrupted()
        assert store.load_state_calls == 1

        await store.update_status("sess_poll_expired", SessionStatus.INTERRUPTING)
        with pytest.raises(SessionInterruptedByRequest):
            await poll.raise_if_interrupted()
        assert (store.load_state_calls, store.load_calls) == (2, 0)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("status", "requested", "interrupting"),
    [
        (SessionStatus.RUNNING, False, False),
        (SessionStatus.INTERRUPTING, True, True),
        (SessionStatus.INTERRUPTED, True, False),
    ],
)
def test_interruption_checks_read_only_bounded_session_state(
    status: SessionStatus, requested: bool, interrupting: bool
) -> None:
    store = _CountingSessionStore()
    control = SessionControl[object](session_store=store)

    async def scenario() -> None:
        await _create_session(store, "sess_state_check", status=status)
        store.load_calls = store.load_state_calls = 0

        if requested:
            with pytest.raises(SessionInterruptedByRequest):
                await control.raise_if_interrupted("sess_state_check")
        else:
            await control.raise_if_interrupted("sess_state_check")
        assert await control.interrupt_requested("sess_state_check") is requested
        assert await control.is_interrupting("sess_state_check") is interrupting
        for check in (
            control.raise_if_interrupted,
            control.interrupt_requested,
            control.is_interrupting,
        ):
            with pytest.raises(KeyError):
                await check("sess_missing")
        assert (store.load_state_calls, store.load_calls) == (6, 0)

    asyncio.run(scenario())


def test_latest_interrupted_event_uses_one_bounded_tail_query() -> None:
    store = _CountingSessionStore()
    control = SessionControl[object](session_store=store)

    async def scenario() -> None:
        await _create_session(store, "sess_latest_interrupted")
        await store.append_events(
            "sess_latest_interrupted",
            [
                Event(
                    type=EventType.SESSION_INTERRUPTED,
                    session_id="sess_latest_interrupted",
                    payload={"reason": "first"},
                ),
                Event(
                    type=EventType.MODEL_TEXT_DELTA,
                    session_id="sess_latest_interrupted",
                    payload={"delta": "noise"},
                ),
                Event(
                    type=EventType.SESSION_INTERRUPTED,
                    session_id="sess_latest_interrupted",
                    payload={"reason": "second"},
                ),
            ],
        )
        store.load_calls = 0

        latest = await control.latest_interrupted_event("sess_latest_interrupted")

        assert latest is not None
        assert latest.payload["reason"] == "second"
        assert store.load_calls == 0
        assert len(store.event_queries) == 1
        query = store.event_queries[0]
        assert query.session_id == "sess_latest_interrupted"
        assert query.event_type == EventType.SESSION_INTERRUPTED
        assert query.order_by == EventOrder.SEQUENCE_DESC
        assert query.limit == 1

        latest.payload["reason"] = "mutated"
        stored = await store.load_events("sess_latest_interrupted")
        assert stored[-1].payload["reason"] == "second"

    asyncio.run(scenario())


def test_latest_interrupted_event_distinguishes_absent_event_and_session() -> None:
    store = _CountingSessionStore()
    control = SessionControl[object](session_store=store)

    async def scenario() -> None:
        await _create_session(store, "sess_no_interrupted_event")
        store.load_calls = 0

        assert await control.latest_interrupted_event("sess_no_interrupted_event") is None
        assert store.load_calls == 1

        with pytest.raises(KeyError):
            await control.latest_interrupted_event("sess_missing")
        assert store.load_calls == 2

    asyncio.run(scenario())


def test_active_run_registry_cancels_other_owners_and_cleans_empty_sessions() -> None:
    control = SessionControl[object](session_store=InMemorySessionStore())

    async def scenario() -> None:
        current_task = asyncio.current_task()
        assert current_task is not None
        release = asyncio.Event()
        other_task = asyncio.create_task(release.wait())
        current_run = control.register_active_task(
            "sess_active",
            current_task,
            task_id="task-current",
            task_started=True,
            task_finished=False,
        )
        other_run = control.register_active_task(
            "sess_active",
            other_task,
            task_id="task-other",
            task_started=False,
            task_finished=False,
        )
        try:
            assert control.active_runs("sess_active") == (current_run, other_run)
            assert control.has_active_tasks("sess_active") is True
            assert control.cancel_active_runs("sess_active") is True
            with pytest.raises(asyncio.CancelledError):
                await other_task
            assert current_task.cancelling() == 0
        finally:
            control.unregister_active_task("sess_active", current_task)
            control.unregister_active_task("sess_active", other_task)
            if not other_task.done():
                release.set()
                await other_task

        assert control.active_runs("sess_active") == ()
        assert control.has_active_tasks("sess_active") is False

    asyncio.run(scenario())


def test_control_task_registry_cancels_without_creating_run_delivery_state() -> None:
    control = SessionControl[object](session_store=InMemorySessionStore())

    async def scenario() -> None:
        release = asyncio.Event()
        control_task = asyncio.create_task(release.wait())
        control.register_active_control_task("sess_control", control_task)
        try:
            assert control.active_runs("sess_control") == ()
            assert control.has_active_tasks("sess_control") is True
            assert control.cancel_active_runs("sess_control") is True
            with pytest.raises(asyncio.CancelledError):
                await control_task
        finally:
            control.unregister_active_control_task("sess_control", control_task)
            if not control_task.done():
                release.set()
                await control_task

        assert control.active_runs("sess_control") == ()
        assert control.has_active_tasks("sess_control") is False

    asyncio.run(scenario())


@pytest.mark.parametrize("control_owner", [False, True])
def test_repeated_interruption_preserves_active_owner_cleanup(control_owner: bool) -> None:
    control = SessionControl[object](session_store=InMemorySessionStore())

    async def scenario() -> None:
        started = asyncio.Event()
        cleanup_started = asyncio.Event()
        release_cleanup = asyncio.Event()
        cleanup_completed = asyncio.Event()

        async def owner() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleanup_started.set()
                await release_cleanup.wait()
                cleanup_completed.set()

        task = asyncio.create_task(owner())
        if control_owner:
            control.register_active_control_task("sess_repeat_interrupt", task)
        else:
            control.register_active_task(
                "sess_repeat_interrupt", task, task_id=None, task_started=True, task_finished=False
            )
        try:
            await asyncio.wait_for(started.wait(), timeout=10)
            assert control.cancel_active_runs("sess_repeat_interrupt") is True
            await asyncio.wait_for(cleanup_started.wait(), timeout=10)
            assert control.cancel_active_runs("sess_repeat_interrupt") is True
            assert task.cancelling() == 1
            release_cleanup.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert cleanup_completed.is_set()
        finally:
            release_cleanup.set()
            await asyncio.gather(task, return_exceptions=True)
            control.unregister_active_task("sess_repeat_interrupt", task)
            control.unregister_active_control_task("sess_repeat_interrupt", task)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("known_by", "cancelled"),
    [
        ("nothing", 1),
        ("a_publication_before_it_was_stored", 1),
        ("a_publication_once_stored", 0),
        ("its_own_name", 0),
        ("another_stops_name", 1),
    ],
)
def test_a_stop_cancels_a_run_until_its_publication_begins(known_by: str, cancelled: int) -> None:
    control = SessionControl[object](session_store=InMemorySessionStore())

    async def scenario() -> None:
        async def publish(session_id: str) -> None:
            control.begin_emitting_interrupted(session_id)
            control.end_emitting_interrupted(session_id)

        # The run is registered under a task that lets another one publish.
        task = asyncio.create_task(asyncio.Event().wait())
        control.register_active_task(
            "sess_late", task, task_id=None, task_started=True, task_finished=False
        )
        control.record_stop("sess_late", "late")
        control.record_stop("sess_other", "other")
        try:
            if known_by == "a_publication_before_it_was_stored":
                await asyncio.create_task(publish("sess_late"))
            control.hold_events_until_stopped("sess_late")
            await asyncio.create_task(publish("sess_other"))
            if known_by == "a_publication_once_stored":
                await asyncio.create_task(publish("sess_late"))
            elif known_by == "its_own_name":
                control.take_up_stop("late")
            elif known_by == "another_stops_name":
                control.take_up_stop("other")
            # It stays a target: the caller waits for the publication either way.
            assert control.cancel_for_stop("sess_late", "late") is True
            assert task.cancelling() == cancelled
            control.forget_stop("late")
            control.forget_stop("other")
            assert not control._requested_stops and control._cancelling_for is None
        finally:
            control.unregister_active_task("sess_late", task)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_active_run_cancellation_precedes_control_supervisor_cancellation() -> None:
    control = SessionControl[object](session_store=InMemorySessionStore())

    async def scenario() -> None:
        run_release = asyncio.Event()
        supervisor_release = asyncio.Event()
        run_task = asyncio.create_task(run_release.wait())
        supervisor_task = asyncio.create_task(supervisor_release.wait())
        control.register_active_task(
            "sess_hierarchical_cancellation",
            run_task,
            task_id=None,
            task_started=False,
            task_finished=False,
        )
        control.register_active_control_task(
            "sess_hierarchical_cancellation",
            supervisor_task,
        )
        try:
            assert control.cancel_active_runs("sess_hierarchical_cancellation") is True
            with pytest.raises(asyncio.CancelledError):
                await run_task
            assert supervisor_task.done() is False

            assert control.cancel_active_runs("sess_hierarchical_cancellation") is True
            with pytest.raises(asyncio.CancelledError):
                await supervisor_task
        finally:
            control.unregister_active_task("sess_hierarchical_cancellation", run_task)
            control.unregister_active_control_task(
                "sess_hierarchical_cancellation",
                supervisor_task,
            )
            if not run_task.done():
                run_release.set()
                await run_task
            if not supervisor_task.done():
                supervisor_release.set()
                await supervisor_task

        assert control.has_active_tasks("sess_hierarchical_cancellation") is False

    asyncio.run(scenario())


def test_ending_one_interruption_of_a_task_leaves_its_other_one() -> None:
    control = SessionControl[object](session_store=_CountingSessionStore())

    async def scenario() -> None:
        task = asyncio.current_task()

        async def end_one() -> None:
            control.end_emitting_interrupted("sess_twice", task=task)

        control.begin_emitting_interrupted("sess_twice")
        control.begin_emitting_interrupted("sess_twice")
        await asyncio.create_task(end_one())
        assert control.is_emitting_interrupted("sess_twice", task=task)
        await asyncio.create_task(end_one())
        assert not control.is_emitting_interrupted("sess_twice")

    asyncio.run(scenario())


def test_interruption_markers_keep_active_wait_alive_until_terminal_event(
    monkeypatch,
) -> None:
    monkeypatch.setattr(session_control_module, "ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 2)
    monkeypatch.setattr(session_control_module, "ACTIVE_INTERRUPTED_EVENT_WAIT_INTERVAL_S", 0.0)
    store = _CountingSessionStore()
    control = SessionControl[object](session_store=store)

    async def scenario() -> None:
        await _create_session(store, "sess_wait", status=SessionStatus.INTERRUPTING)
        control.begin_interruption_request("sess_wait")
        control.begin_emitting_interrupted("sess_wait")
        try:
            assert control.is_interruption_request_active("sess_wait") is True
            assert control.is_emitting_interrupted("sess_wait") is True
            assert control.is_emitting_interrupted("sess_wait", task=asyncio.current_task())

            async def check_other_task() -> None:
                # Another finalizer's marker must not acknowledge this task's
                # deferred cancellation.
                assert not control.is_emitting_interrupted("sess_wait", task=asyncio.current_task())
                control.begin_emitting_interrupted("sess_wait")
                try:
                    assert control.is_emitting_interrupted("sess_wait", task=asyncio.current_task())
                finally:
                    control.end_emitting_interrupted("sess_wait")

            await asyncio.create_task(check_other_task())
            assert control.is_emitting_interrupted("sess_wait", task=asyncio.current_task())
            assert await control.wait_for_active_interrupted_event("sess_wait") is None
            assert len(store.event_queries) == 2
        finally:
            control.end_emitting_interrupted("sess_wait")
            control.end_interruption_request("sess_wait")

        assert control.is_interruption_request_active("sess_wait") is False
        assert control.is_emitting_interrupted("sess_wait") is False

    asyncio.run(scenario())


def test_wait_for_interrupted_event_matches_durable_request_identity() -> None:
    store = InMemorySessionStore()
    control = SessionControl[object](session_store=store)

    async def scenario() -> None:
        await _create_session(store, "sess_wait_identity", status=SessionStatus.INTERRUPTED)
        event = Event(
            type=EventType.SESSION_INTERRUPTED,
            session_id="sess_wait_identity",
            payload={"interruption_request_id": "request-1"},
        )
        await store.append_events("sess_wait_identity", [event])

        matched = await control.wait_for_interrupted_event(
            "sess_wait_identity",
            interruption_request_id="request-1",
        )
        assert matched is not None
        assert matched.id == event.id

        assert (
            await control.wait_for_interrupted_event(
                "sess_wait_identity",
                interruption_request_id="request-2",
            )
            is None
        )

    asyncio.run(scenario())


def test_out_of_band_events_are_copied_and_drained_after_stream_events() -> None:
    control = SessionControl[object](session_store=InMemorySessionStore())

    async def scenario() -> list[Event]:
        current_task = asyncio.current_task()
        assert current_task is not None
        control.register_active_task(
            "sess_oob",
            current_task,
            task_id=None,
            task_started=False,
            task_finished=False,
        )
        queued = Event(
            type="custom.workflow.progress",
            session_id="sess_oob",
            payload={"progress": 1},
        )
        control.queue_out_of_band_event(queued)
        queued.payload["progress"] = 99

        async def source() -> AsyncIterator[Event]:
            yield Event(type=EventType.MODEL_STARTED, session_id="sess_oob")

        try:
            return [
                event
                async for event in control.stream_with_out_of_band_events(
                    "sess_oob",
                    source(),
                )
            ]
        finally:
            control.unregister_active_task("sess_oob", current_task)

    events = asyncio.run(scenario())

    assert [event.type for event in events] == [
        EventType.MODEL_STARTED,
        "custom.workflow.progress",
    ]
    assert events[1].payload == {"progress": 1}


class _UpstreamCloseAbort(BaseException):
    pass


@pytest.mark.parametrize(
    "close_failure",
    [
        pytest.param(RuntimeError("upstream close failed"), id="exception"),
        pytest.param(_UpstreamCloseAbort("upstream close aborted"), id="base-exception"),
    ],
)
def test_stream_cancellation_closes_upstream_iterator_once(
    close_failure: BaseException,
) -> None:
    class BlockingIterator:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.never = asyncio.Event()
            self.close_calls = 0

        def __aiter__(self):
            return self

        async def __anext__(self) -> Event:
            self.started.set()
            await self.never.wait()
            raise StopAsyncIteration

        async def aclose(self) -> None:
            self.close_calls += 1
            raise close_failure

    async def scenario() -> tuple[BaseException, int]:
        upstream = BlockingIterator()
        control = SessionControl[object](session_store=object())
        wrapped = control.stream_with_out_of_band_events("session-cancel", upstream)
        consumer = asyncio.create_task(anext(wrapped))
        await asyncio.wait_for(upstream.started.wait(), timeout=10)
        consumer.cancel()
        outcomes = await asyncio.wait_for(
            asyncio.gather(consumer, return_exceptions=True),
            timeout=1,
        )
        return outcomes[0], upstream.close_calls

    outcome, close_calls = asyncio.run(scenario())

    assert isinstance(outcome, asyncio.CancelledError)
    assert close_calls == 1
