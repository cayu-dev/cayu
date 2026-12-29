"""A run that is cancelled while it commits its ending lets the cancellation out."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator

import pytest
from tests.core.test_task_deferral import _hold_handler_clock

from cayu import AgentSpec, CayuApp, Tool, ToolEffect, ToolResult, ToolSpec
from cayu._owner_cancellation import (
    OwnerCancellation,
    active_signed_count,
    cancellation_delta,
    clear_run_stop_cancels,
    internal_cancel,
    internal_uncancel,
    keeps_owner_cancellation,
    note_owner_cancellation,
    note_run_stop_cancel,
    signed_timeout,
)
from cayu._task_wait import (
    consume_pending_task_cancellation,
    redeliver_task_cancellation,
    restore_task_cancellation_requests,
)
from cayu.budgets import RunLimits
from cayu.context import CheckpointCompactionContextPolicy, ModelCompactor
from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded, execution_deadline_scope
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import Event, EventType
from cayu.messages import Message
from cayu.providers.base import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.runtime._elapsed_limit import (
    ElapsedLimitExpired,
    elapsed_limit_call,
    elapsed_limit_stream,
)
from cayu.runtime._session_finalization import SessionFinalization
from cayu.sessions import InterruptSessionRequest, RunRequest, SessionStatus
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.outcomes import run_to_completion
from cayu.tasks import TaskCancellationSignal, TaskStopRequest

RUN_S, GIVE_UP_S = 5.0, 300.0
CLEANUP = "cayu-session-interruption-cleanup"


class Talking(ScriptedModelProvider):
    """Streams text for as long as it is read."""

    async def stream(self, request):
        while True:
            yield ModelStreamEvent.text_delta("more ")
            await asyncio.sleep(0)


async def _turns(count=5):
    for _ in range(count):
        await asyncio.sleep(0)


class Ending:
    """A run whose interruption is being committed, with the clock held."""

    def __init__(self, monkeypatch, stopped_by):
        self.advance = _hold_handler_clock(monkeypatch)
        self.stopped_by = stopped_by
        self.store = InMemorySessionStore()
        # The run's interruption cleanup waits here until ``release`` is set.
        self.settling, self.release = asyncio.Event(), asyncio.Event()
        settle = SessionFinalization.handle_session_interrupted

        async def held_settlement(finalization, **options):
            current = asyncio.current_task()
            if current is not None and current.get_name() == CLEANUP:
                self.settling.set()
                await self.release.wait()
            async for event in settle(finalization, **options):
                yield event

        monkeypatch.setattr(SessionFinalization, "handle_session_interrupted", held_settlement)
        self.app, self.operator = self._app(), self._app()
        self.signal = TaskCancellationSignal(ask=self._ask)
        self.request = RunRequest(
            agent_name="agent",
            session_id="run",
            messages=[Message.text("user", "go")],
            execution_deadline=ExecutionDeadline.after(RUN_S),
        )

    def _app(self):
        app = CayuApp(session_store=self.store, enable_logging=False)
        app.register_provider(Talking([]), default=True)
        app.register_agent(AgentSpec(name="agent", model="scripted"))
        return app

    async def _ask(self):
        return TaskStopRequest.CANCELLED if self.stopped_by == "its task" else None

    def start(self, consumer):
        async def run():
            with self.signal.bind():
                return await consumer(self.app, self.request)

        return asyncio.create_task(run())

    async def reach_settlement(self):
        """Wait until the run has its stop and is committing its interruption."""

        if self.stopped_by == "an operator":
            while (session := await self.store.load("run")) is None or (
                session.status is not SessionStatus.RUNNING
            ):
                await asyncio.sleep(0)

            async def interrupt():
                request = InterruptSessionRequest(session_id="run")
                return [event async for event in self.operator.interrupt_session(request)]

            self.interrupting = asyncio.create_task(interrupt())
        await self.settling.wait()

    async def finish(self, run):
        self.release.set()
        await asyncio.wait({run})
        if self.stopped_by == "an operator":
            await asyncio.gather(self.interrupting, return_exceptions=True)
        events = await self.store.load_events("run")
        ended = [event for event in events if event.type is EventType.SESSION_INTERRUPTED]
        assert len(ended) == 1
        session = await self.store.load("run")
        assert session is not None and session.status is SessionStatus.INTERRUPTED


def _run(scenario):
    async def bounded():
        async with asyncio.timeout(GIVE_UP_S):
            return await scenario()

    return asyncio.run(bounded())


@pytest.mark.parametrize("stopped_by", ["its task", "an operator"])
@pytest.mark.parametrize(
    "order",
    [("cancel",), ("cancel", "deadline"), ("deadline", "cancel"), ("cancel", "cancel")],
    ids="-then-".join,
)
def test_a_cancel_while_the_interruption_is_committed_reaches_the_caller(
    monkeypatch, stopped_by, order
):
    async def scenario():
        ending = Ending(monkeypatch, stopped_by)
        run = ending.start(run_to_completion)
        await ending.reach_settlement()
        for step in order:
            if step == "cancel":
                run.cancel()
            else:
                ending.advance(RUN_S)
            await _turns()
        if "deadline" not in order:
            ending.advance(0)
        await ending.finish(run)
        assert run.cancelled()

    _run(scenario)


@pytest.mark.parametrize("stopped_by", ["its task", "an operator"])
def test_a_deadline_alone_still_ends_the_run_with_its_own_error(monkeypatch, stopped_by):
    async def scenario():
        ending = Ending(monkeypatch, stopped_by)

        async def consume(app, request):
            outcome = await run_to_completion(app, request)
            # No cancellation is left behind for the caller's next await.
            await _turns()
            current = asyncio.current_task()
            assert current is not None
            return outcome, current.cancelling()

        run = ending.start(consume)
        await ending.reach_settlement()
        ending.advance(RUN_S)
        await _turns()
        await ending.finish(run)
        outcome, left = run.result()
        assert outcome.status is SessionStatus.FAILED and left == 0
        assert outcome.error.startswith("ExecutionDeadlineExceeded")

    _run(scenario)


@pytest.mark.parametrize("stopped_by", ["its task", "an operator"])
@pytest.mark.parametrize("cancelled", [False, True])
def test_a_consumer_that_stops_reading_early_is_still_cancelled(monkeypatch, stopped_by, cancelled):
    async def scenario():
        ending = Ending(monkeypatch, stopped_by)
        closed = []

        async def consume(app, request):
            stream = app.run(request)
            async for _ in stream:
                if ending.settling.is_set():
                    break
            try:
                await stream.aclose()
            finally:
                closed.append(True)
            await _turns()

        run = ending.start(consume)
        await ending.reach_settlement()
        if cancelled:
            run.cancel()
            await _turns()
        ending.advance(0)
        await ending.finish(run)
        assert closed and run.cancelled() == cancelled

    _run(scenario)


@pytest.mark.parametrize("cancelled", [False, True])
def test_a_timeout_around_the_run_tells_its_own_cancel_from_the_callers(monkeypatch, cancelled):
    async def scenario():
        ending = Ending(monkeypatch, "its task")

        async def consume(app, request):
            async with asyncio.timeout(RUN_S / 2):
                await run_to_completion(app, request)

        run = ending.start(consume)
        await ending.reach_settlement()
        ending.advance(RUN_S / 2)
        await _turns()
        if cancelled:
            run.cancel()
            await _turns()
        await ending.finish(run)
        if cancelled:
            assert run.cancelled()
        else:
            assert isinstance(run.exception(), TimeoutError) and run.cancelling() == 0

    _run(scenario)


class Finishing(ScriptedModelProvider):
    """Answers, or calls the tool each time so that the step limit ends the run."""

    def __init__(self, calls_tool):
        super().__init__([])
        self.calls_tool = calls_tool

    async def stream(self, request):
        await asyncio.sleep(0)
        if self.calls_tool:
            yield ModelStreamEvent.tool_call(name="look", arguments={})
        else:
            yield ModelStreamEvent.text_delta("done")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


class Look(Tool):
    spec = ToolSpec(name="look", description="Look.", effect=ToolEffect.NONE)

    async def run(self, ctx, args):
        await asyncio.sleep(0)
        return ToolResult(content="nothing")


@pytest.mark.parametrize(
    ("ends_at", "order"),
    [
        ("its answer", ("cancel", "deadline")),
        ("its answer", ("deadline", "cancel")),
        ("its step limit", ("cancel", "deadline")),
    ],
)
def test_a_cancel_near_the_deadline_is_never_lost(monkeypatch, ends_at, order):
    """Both arrive at each event-loop turn of the run in its turn."""

    async def cancelled_at(turn):
        with monkeypatch.context() as patch:
            advance = _hold_handler_clock(patch)
            app = CayuApp(enable_logging=False)
            app.register_provider(Finishing(ends_at == "its step limit"), default=True)
            app.register_agent(AgentSpec(name="agent", model="scripted"), tools=[Look()])
            request = RunRequest(
                agent_name="agent",
                messages=[Message.text("user", "go")],
                max_steps=1,
                execution_deadline=ExecutionDeadline.after(RUN_S),
            )
            run = asyncio.create_task(run_to_completion(app, request))
            await _turns(turn)
            for step in order:
                if step == "deadline":
                    advance(RUN_S)
                elif not run.cancel():
                    return False
                await _turns(2)
            await asyncio.wait({run})
            assert run.cancelled(), (turn, run.exception() or run.result())
            return True

    async def scenario():
        turn = 0
        while await cancelled_at(turn):
            turn += 1
        # The run was cancelled while it called its model and while it ended.
        assert turn > 20

    _run(scenario)


@pytest.mark.parametrize("cancels", [1, 2])
def test_a_cancel_arrives_once_and_nothing_around_the_run_takes_it_for_its_own(cancels):
    """At each event-loop turn of a run inside a timeout and a task group."""

    async def cancelled_at(turn):
        app = CayuApp(enable_logging=False)
        app.register_provider(Finishing(calls_tool=False), default=True)
        app.register_agent(AgentSpec(name="agent", model="scripted"))
        request = RunRequest(agent_name="agent", messages=[Message.text("user", "go")])
        arrived, went_on = [], []

        async def call():
            try:
                async with asyncio.timeout(GIVE_UP_S), asyncio.TaskGroup():
                    await run_to_completion(app, request)
                went_on.append(True)
            except asyncio.CancelledError:
                arrived.append(True)
                try:
                    await _turns()
                except asyncio.CancelledError:
                    arrived.append(True)
                raise

        run = asyncio.create_task(call())
        await _turns(turn)
        sent = 0
        # Only while the run goes on: the caller is asked again in its own cleanup otherwise.
        while sent < cancels and not arrived and run.cancel():
            sent += 1
            await _turns(1)
        await asyncio.wait({run})
        if sent:
            assert run.cancelled() and arrived == [True] and not went_on, turn
        return sent

    async def scenario():
        turn = 1  # The caller has started.
        while await cancelled_at(turn):
            turn += 1
        assert turn > 20

    _run(scenario)


def test_historical_cancelling_count_survives_deadline_expiry_during_settlement(monkeypatch):
    """Entering a run with task.cancelling() == 1 preserves that count on deadline expiry."""

    async def scenario():
        ending = Ending(monkeypatch, "its task")

        async def consume(app, request):
            current = asyncio.current_task()
            assert current is not None
            current.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            assert current.cancelling() == 1
            outcome = await run_to_completion(app, request)
            # No stale cancellation delivery remains pending for the caller's next await.
            await asyncio.sleep(0)
            return outcome, current.cancelling()

        run = ending.start(consume)
        await ending.reach_settlement()
        ending.advance(RUN_S)
        await _turns()
        await ending.finish(run)
        assert not run.cancelled()
        outcome, left = run.result()
        assert outcome.status is SessionStatus.FAILED
        assert outcome.error is not None
        assert outcome.error.startswith("ExecutionDeadlineExceeded")
        assert left == 1

    _run(scenario)


@pytest.mark.parametrize(
    "order",
    [("timeout",), ("timeout", "cancel"), ("cancel", "timeout")],
    ids="-then-".join,
)
def test_enclosing_timeout_and_cancel_during_compaction_termination(monkeypatch, order):
    """Enclosing asyncio.timeout keeps a concurrent external cancel during compaction cleanup."""

    class BlockingPartialProvider(ModelProvider):
        name = "fake"

        def __init__(self) -> None:
            self.partial_emitted = asyncio.Event()

        async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
            yield ModelStreamEvent.text_delta("partial summary")
            self.partial_emitted.set()
            await asyncio.Event().wait()

    async def scenario():
        advance = _hold_handler_clock(monkeypatch)
        store = InMemorySessionStore()
        compactor_provider = BlockingPartialProvider()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(Finishing(calls_tool=False), default=True)
        app.register_agent(
            AgentSpec(name="agent", model="scripted"),
            context_policy=CheckpointCompactionContextPolicy(
                compactor=ModelCompactor(provider=compactor_provider, model="summary-model"),
                max_user_turns=1,
                compact_after_messages=2,
            ),
        )
        persistence_started = asyncio.Event()
        allow_persistence = asyncio.Event()
        original_emit_many = app._event_writer.emit_many

        async def block_persistence(session_id: str, events: list[Event]) -> list[Event]:
            if any(event.type is EventType.CONTEXT_COMPACTION_FAILED for event in events):
                persistence_started.set()
                await allow_persistence.wait()
            return await original_emit_many(session_id, events)

        monkeypatch.setattr(app._event_writer, "emit_many", block_persistence)
        request = RunRequest(
            agent_name="agent",
            session_id="compaction-run",
            messages=[
                Message.text("user", "old"),
                Message.text("assistant", "old answer"),
                Message.text("user", "current"),
            ],
        )

        async def consume():
            async with asyncio.timeout(RUN_S):
                await run_to_completion(app, request)

        run = asyncio.create_task(consume())
        await compactor_provider.partial_emitted.wait()
        first = order[0]
        if first == "timeout":
            advance(RUN_S)
        else:
            run.cancel("external cancel")
        await persistence_started.wait()
        if len(order) > 1:
            second = order[1]
            if second == "timeout":
                advance(RUN_S)
            else:
                run.cancel("external cancel")
            await _turns()
        allow_persistence.set()
        await asyncio.wait({run})
        if "cancel" in order:
            assert run.cancelled()
            assert run.cancelling() == 1
        else:
            assert isinstance(run.exception(), TimeoutError)
            assert run.cancelling() == 0

    _run(scenario)


@pytest.mark.parametrize(
    "order",
    [("timeout",), ("timeout", "cancel"), ("cancel", "timeout")],
    ids="-then-".join,
)
def test_enclosing_timeout_and_cancel_during_interaction_transition_publication(monkeypatch, order):
    """Enclosing asyncio.timeout keeps a concurrent external cancel during interaction publication."""

    class BlockingTransitionStore(InMemorySessionStore):
        invocation_lifecycle_command_version = 1

        def __init__(self) -> None:
            super().__init__()
            self.publication_started = asyncio.Event()
            self.allow_publication = asyncio.Event()

        async def publish_interaction_transition(self, *args, **kwargs):
            self.publication_started.set()
            await self.allow_publication.wait()
            return await super().publish_interaction_transition(*args, **kwargs)

    async def scenario():
        advance = _hold_handler_clock(monkeypatch)
        store = BlockingTransitionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(Finishing(calls_tool=False), default=True)
        app.register_agent(AgentSpec(name="agent", model="scripted"))
        request = RunRequest(
            agent_name="agent",
            session_id="interaction-run",
            messages=[Message.text("user", "go")],
        )

        async def consume():
            async with asyncio.timeout(RUN_S):
                await run_to_completion(app, request)

        run = asyncio.create_task(consume())
        await store.publication_started.wait()
        for step in order:
            if step == "timeout":
                advance(RUN_S)
            else:
                run.cancel("external cancel")
            await _turns()
        store.allow_publication.set()
        await asyncio.wait({run})
        if "cancel" in order:
            assert run.cancelled()
            assert run.cancelling() == 1
        else:
            assert isinstance(run.exception(), TimeoutError)
            assert run.cancelling() == 0

    _run(scenario)


def test_external_cancel_consumed_before_deadline_fires_after_shield_is_preserved(monkeypatch):
    """External cancel consumed during shielded write survives a later run deadline expiry."""

    async def scenario():
        advance = _hold_handler_clock(monkeypatch)
        shield_started = asyncio.Event()
        release_shield = asyncio.Event()
        after_shield = asyncio.Event()

        async def shielded_body():
            async with execution_deadline_scope(ExecutionDeadline.after(RUN_S)):
                shield_started.set()
                try:
                    await release_shield.wait()
                except asyncio.CancelledError as exc:
                    consume_pending_task_cancellation(exc)
                    await release_shield.wait()
                # Shield ended with cancelling() == 0; now let the run deadline fire.
                after_shield.set()
                await asyncio.Event().wait()

        task = asyncio.create_task(shielded_body())
        await shield_started.wait()
        task.cancel("caller stop")
        await _turns()
        release_shield.set()
        await after_shield.wait()
        advance(RUN_S)
        await asyncio.wait({task})
        assert task.cancelled()
        assert task.cancelling() == 1

    _run(scenario)


@pytest.mark.parametrize("shield_consumes", [False, True])
@pytest.mark.parametrize("kind", ["stream", "call"])
def test_nested_execution_deadline_and_elapsed_limit_expiring_together(
    monkeypatch, kind, shield_consumes
):
    """An outer execution deadline expiring with an inner elapsed limit raises deadline error."""

    async def scenario():
        advance = _hold_handler_clock(monkeypatch)
        entered = asyncio.Event()

        async def inner_work():
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as exc:
                if shield_consumes:
                    consume_pending_task_cancellation(exc)
                raise

        async def inner_stream():
            entered.set()
            try:
                await asyncio.Event().wait()
                yield "never"
            except asyncio.CancelledError as exc:
                if shield_consumes:
                    consume_pending_task_cancellation(exc)
                raise

        async def run():
            async with execution_deadline_scope(ExecutionDeadline.after(RUN_S)):
                if kind == "call":
                    return await elapsed_limit_call(inner_work(), lambda: RUN_S)
                async for _ in elapsed_limit_stream(
                    inner_stream(), lambda: RUN_S, settled=lambda _: False
                ):
                    pass
                return None

        task = asyncio.create_task(run())
        await entered.wait()
        advance(RUN_S)
        await asyncio.wait({task})
        assert not task.cancelled()
        exc = task.exception()
        assert isinstance(exc, ExecutionDeadlineExceeded)
        assert not isinstance(exc, ElapsedLimitExpired)
        assert task.cancelling() == 0

    _run(scenario)


@pytest.mark.parametrize("mode", ["stop-only", "stop-and-cancel", "c0-one"])
def test_same_app_interrupt_between_yields_respects_caller_cancellation_and_c0(mode):
    """In-process interrupt_session between yields never drops caller cancel or historical c_0."""

    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(Talking([]), default=True)
        app.register_agent(AgentSpec(name="agent", model="scripted"))
        request = RunRequest(
            agent_name="agent",
            session_id="same-app-stop",
            messages=[Message.text("user", "go")],
        )
        paused = asyncio.Event()
        resume = asyncio.Event()

        async def consume():
            current = asyncio.current_task()
            assert current is not None
            if mode == "c0-one":
                current.cancel("earlier")
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.sleep(0)
                assert current.cancelling() == 1
            events = []
            async for event in app.run(request):
                events.append(event)
                if event.type is EventType.MODEL_TEXT_DELTA and not paused.is_set():
                    paused.set()
                    while not resume.is_set():
                        with contextlib.suppress(asyncio.CancelledError):
                            await resume.wait()
            await asyncio.sleep(0)
            return events, current.cancelling()

        run = asyncio.create_task(consume())
        await paused.wait()
        interrupt_task = asyncio.create_task(run_to_completion_interrupt(app, "same-app-stop"))
        await _turns()
        resume.set()
        if mode == "stop-and-cancel":
            await asyncio.sleep(0)
            run.cancel("caller stop")
            await _turns()
        await asyncio.wait({run, interrupt_task})
        if mode == "stop-and-cancel":
            assert run.cancelled()
            assert run.cancelling() == 1
        elif mode == "c0-one":
            assert not run.cancelled()
            events, left = run.result()
            assert any(event.type is EventType.SESSION_INTERRUPTED for event in events)
            assert left == 1
        else:
            assert not run.cancelled()
            events, left = run.result()
            assert any(event.type is EventType.SESSION_INTERRUPTED for event in events)
            assert left == 0

    _run(scenario)


async def run_to_completion_interrupt(app: CayuApp, session_id: str) -> list[Event]:
    request = InterruptSessionRequest(session_id=session_id)
    return [event async for event in app.interrupt_session(request)]


def test_cancel_immediately_before_stream_aclose_is_preserved():
    """A pending task.cancel() sent right before stream.aclose() escapes cleanly."""

    async def scenario():
        app = CayuApp(enable_logging=False)
        app.register_provider(Talking([]), default=True)
        app.register_agent(AgentSpec(name="agent", model="scripted"))
        request = RunRequest(
            agent_name="agent",
            session_id="close-after-cancel",
            messages=[Message.text("user", "go")],
        )

        async def consume():
            current = asyncio.current_task()
            assert current is not None
            stream = app.run(request)
            async for event in stream:
                if event.type is EventType.MODEL_TEXT_DELTA:
                    break
            current.cancel("cancel before aclose")
            await stream.aclose()
            await asyncio.sleep(0)

        task = asyncio.create_task(consume())
        await asyncio.wait({task})
        assert task.cancelled()
        assert task.cancelling() == 1

    _run(scenario)


def test_interleaved_streams_on_one_task_keep_cancellation_isolated():
    """Advancing two runs interleaved on one task delivers a cancel without corrupting the other."""

    async def scenario():
        app = CayuApp(enable_logging=False)
        app.register_provider(Finishing(calls_tool=False), default=True)
        app.register_agent(AgentSpec(name="agent", model="scripted"))
        req_a = RunRequest(
            agent_name="agent", session_id="interleaved-a", messages=[Message.text("user", "a")]
        )
        req_b = RunRequest(
            agent_name="agent", session_id="interleaved-b", messages=[Message.text("user", "b")]
        )

        async def consume():
            stream_a = app.run(req_a)
            stream_b = app.run(req_b)
            try:
                await anext(stream_a)
                await anext(stream_b)
                async for _ in stream_a:
                    pass
                async for _ in stream_b:
                    pass
            finally:
                await stream_b.aclose()
                await stream_a.aclose()

        task = asyncio.create_task(consume())
        await _turns(10)
        task.cancel("stop interleaved")
        await asyncio.wait({task})
        assert task.cancelled()
        assert task.cancelling() == 1

    _run(scenario)


def test_tool_with_unsigned_timeout_around_nested_run_does_not_cancel_outer_run():
    """A tool catching its own asyncio.timeout around a nested app.run leaves outer run intact."""

    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)

        class DispatchProvider(ScriptedModelProvider):
            def __init__(self) -> None:
                super().__init__([])
                self.outer_step = 0

            async def stream(self, request):
                if request.model == "inner":
                    while True:
                        yield ModelStreamEvent.text_delta("more ")
                        await asyncio.sleep(0)
                self.outer_step += 1
                if self.outer_step == 1:
                    yield ModelStreamEvent.tool_call(name="bounded_nested", arguments={})
                else:
                    yield ModelStreamEvent.text_delta("outer done")
                yield ModelStreamEvent.completed({"finish_reason": "stop"})

        class BoundedNestedTool(Tool):
            spec = ToolSpec(
                name="bounded_nested",
                description="Run a nested session under a local asyncio.timeout.",
                effect=ToolEffect.NONE,
            )

            async def run(self, ctx, args):
                try:
                    async with asyncio.timeout(0.02):
                        await run_to_completion(
                            app,
                            RunRequest(
                                agent_name="inner",
                                session_id="nested-timed-out",
                                messages=[Message.text("user", "talk")],
                            ),
                        )
                except TimeoutError:
                    return ToolResult(content="nested timed out cleanly")
                return ToolResult(content="unexpected")

        app.register_provider(DispatchProvider(), default=True)
        app.register_agent(
            AgentSpec(name="outer", model="outer"),
            tools=[BoundedNestedTool()],
        )
        app.register_agent(AgentSpec(name="inner", model="inner"))

        async def consume():
            outcome = await run_to_completion(
                app,
                RunRequest(
                    agent_name="outer",
                    session_id="outer-run",
                    messages=[Message.text("user", "go")],
                ),
            )
            await asyncio.sleep(0)
            current = asyncio.current_task()
            assert current is not None
            return outcome, current.cancelling()

        task = asyncio.create_task(consume())
        await asyncio.wait({task})
        assert not task.cancelled()
        outcome, left = task.result()
        assert outcome.status is SessionStatus.COMPLETED
        assert left == 0

    _run(scenario)


def test_outer_execution_deadline_survives_middle_asyncio_timeout_expiring_together(monkeypatch):
    """Outer execution_deadline_scope wins when a middle asyncio.timeout expires in the same turn."""

    async def scenario():
        advance = _hold_handler_clock(monkeypatch)
        started = asyncio.Event()

        class WaitingProvider(ScriptedModelProvider):
            async def stream(self, request):
                started.set()
                await asyncio.Event().wait()
                yield ModelStreamEvent.completed({"finish_reason": "stop"})

        app = CayuApp(enable_logging=False)
        app.register_provider(WaitingProvider([]), default=True)
        app.register_agent(AgentSpec(name="agent", model="scripted"))
        request = RunRequest(
            agent_name="agent",
            session_id="outer-deadline-middle-timeout",
            messages=[Message.text("user", "go")],
        )

        async def run():
            async with (
                execution_deadline_scope(ExecutionDeadline.after(RUN_S)),
                asyncio.timeout(RUN_S),
            ):
                await run_to_completion(app, request)

        task = asyncio.create_task(run())
        await started.wait()
        advance(RUN_S)
        await asyncio.wait({task})
        assert not task.cancelled()
        assert isinstance(task.exception(), ExecutionDeadlineExceeded)
        assert task.cancelling() == 0

    _run(scenario)


@pytest.mark.parametrize("consumes", [False, True])
def test_outer_execution_deadline_firing_as_watched_run_ends_normally_escapes(
    monkeypatch, consumes
):
    """A live outer execution_deadline_scope firing as a watched run ends still escapes."""

    async def scenario():
        advance = _hold_handler_clock(monkeypatch)
        ready = asyncio.Event()
        continued_past_deadline = False

        @keeps_owner_cancellation
        async def watched():
            yield "started"
            ready.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as exc:
                if consumes:
                    consume_pending_task_cancellation(exc)
                return

        async def run():
            nonlocal continued_past_deadline
            async with execution_deadline_scope(ExecutionDeadline.after(RUN_S)):
                async for _ in watched():
                    pass
                # Must never execute past the already-expired outer deadline.
                await asyncio.sleep(0)
                continued_past_deadline = True

        task = asyncio.create_task(run())
        await ready.wait()
        advance(RUN_S)
        await asyncio.wait({task})
        assert not continued_past_deadline
        assert not task.cancelled()
        assert isinstance(task.exception(), ExecutionDeadlineExceeded)
        assert task.cancelling() == 0

    _run(scenario)


def test_historical_c0_over_consumed_during_deadline_expiry_keeps_deadline_error(monkeypatch):
    """Restoring over-consumed historical c_0 > 0 on deadline expiry keeps ExecutionDeadlineExceeded."""

    async def scenario():
        advance = _hold_handler_clock(monkeypatch)
        ready = asyncio.Event()

        @keeps_owner_cancellation
        async def watched():
            async with execution_deadline_scope(ExecutionDeadline.after(RUN_S)):
                yield "started"
                ready.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError as exc:
                    # Default preserve_requests=0 drains both deadline and historical c_0.
                    consume_pending_task_cancellation(exc)
                    raise

        async def run():
            current = asyncio.current_task()
            assert current is not None
            current.cancel("historical")
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            assert current.cancelling() == 1
            with pytest.raises(ExecutionDeadlineExceeded):
                async for _ in watched():
                    pass
            # Historical c_0 is preserved without a stale pending delivery.
            await asyncio.sleep(0)
            return current.cancelling()

        task = asyncio.create_task(run())
        await ready.wait()
        advance(RUN_S)
        await asyncio.wait({task})
        assert not task.cancelled()
        assert task.result() == 1

    _run(scenario)


def test_tool_timeout_with_c0_one_does_not_leak_marker_or_cancel_completed_run(monkeypatch):
    """A tool timeout expiring right as a tool finishes at c_0 == 1 never leaks its marker."""
    from cayu.runtime._tool_execution import _ToolTimeoutOwner

    async def scenario():
        owners: list[_ToolTimeoutOwner] = []
        expired_calls = 0
        original_init = _ToolTimeoutOwner.__init__
        original_expire = _ToolTimeoutOwner._expire

        def capture_init(
            owner: _ToolTimeoutOwner, timeout_seconds: float, *, same_task: bool = False
        ) -> None:
            original_init(owner, timeout_seconds, same_task=same_task)
            owners.append(owner)

        def observe_expire(owner: _ToolTimeoutOwner) -> None:
            nonlocal expired_calls
            expired_calls += 1
            original_expire(owner)

        monkeypatch.setattr(_ToolTimeoutOwner, "__init__", capture_init)
        monkeypatch.setattr(_ToolTimeoutOwner, "_expire", observe_expire)

        class ToolCallOnceProvider(ScriptedModelProvider):
            def __init__(self) -> None:
                super().__init__([])
                self.step = 0

            async def stream(self, request):
                self.step += 1
                if self.step == 1:
                    yield ModelStreamEvent.tool_call(name="sync_finish", arguments={})
                else:
                    yield ModelStreamEvent.text_delta("done")
                yield ModelStreamEvent.completed({"finish_reason": "stop"})

        class SyncFinishTool(Tool):
            spec = ToolSpec(
                name="sync_finish",
                description="Triggers the tool timer right before returning without awaiting.",
                effect=ToolEffect.NONE,
            )

            async def run(self, ctx, args):
                assert owners
                # Fire the owner's timer right before returning with no further await,
                # so consume_request() uncancels 2 -> 1 while _must_cancel stays True.
                owners[-1]._expire()
                return ToolResult(content="ok")

        app = CayuApp(enable_logging=False)
        app.register_provider(ToolCallOnceProvider(), default=True)
        app.register_agent(AgentSpec(name="agent", model="scripted"), tools=[SyncFinishTool()])
        request = RunRequest(
            agent_name="agent",
            session_id="tool-timeout-c0-one",
            messages=[Message.text("user", "go")],
            limits=RunLimits(max_elapsed_seconds=60),
        )

        async def run():
            current = asyncio.current_task()
            assert current is not None
            current.cancel("historical")
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            assert current.cancelling() == 1
            outcome = await run_to_completion(app, request)
            await asyncio.sleep(0)
            return outcome, current.cancelling()

        task = asyncio.create_task(run())
        await asyncio.wait({task})
        assert not task.cancelled()
        outcome, left = task.result()
        assert expired_calls == 1
        assert owners[-1]._owned_request_uncancelled is True
        assert outcome.status is SessionStatus.COMPLETED
        assert left == 1

    _run(scenario)


def test_signed_timeout_firing_before_step_with_c0_one_keeps_deadline_error():
    """A SignedTimeout firing before step() entry at c_0 == 1 is not misclassified as external."""

    async def scenario():
        @keeps_owner_cancellation
        async def watched():
            async with execution_deadline_scope(ExecutionDeadline.after(RUN_S)) as timer:
                yield timer
                await asyncio.sleep(0)
                yield "unreachable"

        async def run():
            current = asyncio.current_task()
            assert current is not None
            current.cancel("historical")
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            assert current.cancelling() == 1
            async with contextlib.aclosing(watched()) as stream:
                timer = await anext(stream)
                # Fire the timer between yields so step() enters with active_signed == 1
                # and _must_cancel == True while c_0 == 1.
                timer._on_timeout()
                with pytest.raises(ExecutionDeadlineExceeded):
                    await anext(stream)
            await asyncio.sleep(0)
            return current.cancelling()

        task = asyncio.create_task(run())
        await asyncio.wait({task})
        assert not task.cancelled()
        assert task.result() == 1

    _run(scenario)


def test_stale_must_cancel_at_c0_one_is_absorbed_at_run_exit():
    """A stale _must_cancel left at c_0 == 1 is absorbed at run exit without losing c_0."""

    async def scenario():
        @keeps_owner_cancellation
        async def watched():
            current = asyncio.current_task()
            assert current is not None
            # Balance internal_cancel + internal_uncancel at c_0 == 1, which leaves
            # _must_cancel == True on both Python 3.11 and Python 3.14.
            internal_cancel(current)
            internal_uncancel(current)
            yield "done"

        async def run():
            current = asyncio.current_task()
            assert current is not None
            current.cancel("historical")
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            assert current.cancelling() == 1
            items = [item async for item in watched()]
            # Must not be ambushed by a stale pending cancellation.
            await asyncio.sleep(0)
            return items, current.cancelling()

        task = asyncio.create_task(run())
        await asyncio.wait({task})
        assert not task.cancelled()
        items, left = task.result()
        assert items == ["done"]
        assert left == 1

    _run(scenario)


def test_interleaved_streams_closed_cross_task_preserve_second_external_cancel():
    """Closing a first interleaved stream cross-task never suppresses a cancel on a second."""

    async def scenario():
        s1_waiting = asyncio.Event()
        s2_mid_waiting = asyncio.Event()
        s2_last_waiting = asyncio.Event()
        heard: list[str] = []

        @keeps_owner_cancellation
        async def stream_one():
            yield "open"
            s1_waiting.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                yield "last"

        @keeps_owner_cancellation
        async def stream_two():
            yield "open"
            s2_mid_waiting.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                # Creates s2's task boundary entry at cross_task_seq == 0.
                yield "mid"
            s2_last_waiting.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                yield "last"

        async def driver():
            s1 = stream_one()
            s2 = stream_two()
            assert await anext(s1) == "open"
            assert await anext(s2) == "open"
            assert await anext(s2) == "mid"
            assert await anext(s1) == "last"
            # Closing s1 cross-task redelivers the second cancel and bumps cross_task_seq.
            try:
                await asyncio.shield(s1.aclose())
            except asyncio.CancelledError:
                heard.append("cancel-s1")
            # Now s2 observes a fresh external cancel and is closed cross-task.
            assert await anext(s2) == "last"
            try:
                await asyncio.shield(s2.aclose())
            except asyncio.CancelledError:
                heard.append("cancel-s2")
            await _turns()

        task = asyncio.create_task(driver())
        await s2_mid_waiting.wait()
        task.cancel("initial-s2")
        await s1_waiting.wait()
        task.cancel("for-s1")
        await s2_last_waiting.wait()
        task.cancel("for-s2")
        await asyncio.wait({task})
        assert not task.cancelled()
        assert heard == ["cancel-s1", "cancel-s2"]

    _run(scenario)


def test_signed_timeout_uncancel_with_concurrent_external_cancel_at_c0_zero_preserves_external():
    """SignedTimeout uncancelling 2 -> 1 with external cancel active never masks that cancel."""

    async def scenario():
        async def run():
            current = asyncio.current_task()
            assert current is not None
            try:
                async with signed_timeout(0.0) as first:
                    try:
                        await asyncio.sleep(0)
                    except asyncio.CancelledError:
                        # A real external cancel arrives while the first timer is active,
                        # and the block exits normally so first.__aexit__ uncancels 2 -> 1.
                        current.cancel("real-external")
                assert first.expired() and not first.owns_cancellation
                assert current.cancelling() == 1
                # A second signed timer expiring must NOT treat "real-external" as stale.
                async with signed_timeout(0.0):
                    await asyncio.sleep(0)
            except TimeoutError as exc:
                return f"unexpected-timeout:{exc!r}"
            return "unexpected-return"

        task = asyncio.create_task(run())
        await asyncio.wait({task})
        assert task.cancelled()
        assert task.cancelling() == 1

    _run(scenario)


def test_stale_must_cancel_never_lingers_across_delivery_and_new_external_cancel():
    """A stale cancel delivered and uncancelled externally cannot mask a later external cancel."""

    async def scenario():
        async def run():
            current = asyncio.current_task()
            assert current is not None
            current.cancel("historical")
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            assert current.cancelling() == 1
            # Create a stale _must_cancel at c_0 == 1 via internal_cancel + internal_uncancel.
            internal_cancel(current)
            internal_uncancel(current)
            # Outside Cayu, the stale cancel is delivered and uncancelled down to 0.
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            current.uncancel()
            assert current.cancelling() == 0
            # Now a brand-new real external cancel arrives (0 -> 1).
            current.cancel("real-external")
            async with signed_timeout(0.0):
                await asyncio.sleep(0)
            return "unexpected-return"

        task = asyncio.create_task(run())
        await asyncio.wait({task})
        assert task.cancelled()
        assert task.cancelling() == 1

    _run(scenario)


def test_external_cancel_arriving_during_tool_timeout_stale_absorb_escapes_as_cancelled(
    monkeypatch,
):
    """A real external cancel arriving during _ToolTimeoutOwner.absorb_stale_cancellation escapes."""
    from cayu import _owner_cancellation as owner_cancel_mod
    from cayu.runtime._tool_execution import _ToolTimeoutOwner

    async def scenario():
        owners: list[_ToolTimeoutOwner] = []
        original_init = _ToolTimeoutOwner.__init__
        original_absorb = owner_cancel_mod.absorb_stale_must_cancel

        def capture_init(
            owner: _ToolTimeoutOwner, timeout_seconds: float, *, same_task: bool = False
        ) -> None:
            original_init(owner, timeout_seconds, same_task=same_task)
            owners.append(owner)

        async def cancel_during_absorb(task: asyncio.Task[object]) -> None:
            # Schedule a real external cancel to arrive during absorb's await asyncio.sleep(0).
            asyncio.get_running_loop().call_soon(task.cancel, "real-external-during-absorb")
            await original_absorb(task)

        monkeypatch.setattr(_ToolTimeoutOwner, "__init__", capture_init)
        monkeypatch.setattr(owner_cancel_mod, "absorb_stale_must_cancel", cancel_during_absorb)
        from cayu.runtime import _tool_execution as tool_exec_mod

        monkeypatch.setattr(tool_exec_mod, "absorb_stale_must_cancel", cancel_during_absorb)

        class ToolCallOnceProvider(ScriptedModelProvider):
            async def stream(self, request):
                yield ModelStreamEvent.tool_call(name="sync_finish", arguments={})
                yield ModelStreamEvent.completed({"finish_reason": "stop"})

        class SyncFinishTool(Tool):
            spec = ToolSpec(
                name="sync_finish",
                description="Triggers the tool timer right before returning.",
                effect=ToolEffect.NONE,
            )

            async def run(self, ctx, args):
                assert owners
                owners[-1]._expire()
                return ToolResult(content="ok")

        app = CayuApp(enable_logging=False)
        app.register_provider(ToolCallOnceProvider([]), default=True)
        app.register_agent(AgentSpec(name="agent", model="scripted"), tools=[SyncFinishTool()])
        request = RunRequest(
            agent_name="agent",
            session_id="tool-timeout-absorb-external",
            messages=[Message.text("user", "go")],
            limits=RunLimits(max_elapsed_seconds=60),
        )

        async def run():
            current = asyncio.current_task()
            assert current is not None
            current.cancel("historical")
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            assert current.cancelling() == 1
            return await run_to_completion(app, request)

        task = asyncio.create_task(run())
        await asyncio.wait({task})
        assert task.cancelled()
        assert task.cancelling() == 2
        assert owners[-1]._owned_request_uncancelled is True
        assert owners[-1].external_request_count() >= 1

    _run(scenario)


def test_owner_cancellation_settle_restores_all_tasks_when_current_raises_first():
    """OwnerCancellation.settle() restores every tracked task before awaiting on current."""

    async def scenario():
        oc = OwnerCancellation()
        b_ready, a_ready, release_a = asyncio.Event(), asyncio.Event(), asyncio.Event()
        b_can_settle = asyncio.Event()

        async def task_b_fn():
            with oc.step():
                b_ready.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError as exc:
                    consume_pending_task_cancellation(exc)
            await b_can_settle.wait()
            await oc.settle(None)

        async def task_a_fn():
            with oc.step():
                a_ready.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError as exc:
                    consume_pending_task_cancellation(exc)
            await release_a.wait()

        # Task B enters oc.step() first so it appears first in oc._tasks.
        task_b = asyncio.create_task(task_b_fn())
        await b_ready.wait()
        task_b.cancel("cancel-B")
        await _turns()

        task_a = asyncio.create_task(task_a_fn())
        await a_ready.wait()
        task_a.cancel("cancel-A")
        await _turns()
        assert task_a.cancelling() == 0

        b_can_settle.set()
        await asyncio.wait({task_b})
        assert task_b.cancelled()
        assert task_b.cancelling() == 1
        # Task A must also have been restored despite appearing after current (Task B).
        assert task_a.cancelling() == 1
        release_a.set()
        await asyncio.wait({task_a})
        assert task_a.cancelled()

    _run(scenario)


def test_owner_cancellation_settle_preserves_other_tasks_cancel_message():
    """OwnerCancellation.settle() restores a non-current task with its own cancel message."""

    async def scenario():
        oc = OwnerCancellation()
        a_ready, b_ready, release_a = asyncio.Event(), asyncio.Event(), asyncio.Event()
        b_can_settle = asyncio.Event()
        a_observed: list[tuple[object, ...]] = []

        async def task_a_fn():
            with oc.step():
                a_ready.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError as exc:
                    consume_pending_task_cancellation(exc)
            try:
                await release_a.wait()
            except asyncio.CancelledError as exc:
                a_observed.append(exc.args)
                raise

        async def task_b_fn():
            with oc.step():
                b_ready.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError as exc:
                    consume_pending_task_cancellation(exc)
                    failure = exc
            await b_can_settle.wait()
            await oc.settle(failure)
            raise failure

        task_a = asyncio.create_task(task_a_fn())
        await a_ready.wait()
        task_a.cancel("msg-A")
        await _turns()

        task_b = asyncio.create_task(task_b_fn())
        await b_ready.wait()
        task_b.cancel("msg-B")
        await _turns()

        b_can_settle.set()
        await asyncio.wait({task_b})
        release_a.set()
        await asyncio.wait({task_a})
        assert task_a.cancelled()
        assert a_observed == [("msg-A",)]

    _run(scenario)


def test_elapsed_limit_stream_with_stale_must_cancel_at_c0_one_keeps_elapsed_limit_error(
    monkeypatch,
):
    """elapsed_limit_stream does not misclassify a stale _must_cancel at c_0 == 1 as external."""

    async def scenario():
        advance = _hold_handler_clock(monkeypatch)
        waiting = asyncio.Event()

        async def producer():
            current = asyncio.current_task()
            assert current is not None
            waiting.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                yield "settled-1"
                # Leave a stale _must_cancel at c_0 == 1 across a settlement yield.
                internal_cancel(current)
                internal_uncancel(current)
                yield "settled-2"
                raise

        async def run():
            current = asyncio.current_task()
            assert current is not None
            current.cancel("historical")
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            assert current.cancelling() == 1
            seen: list[str] = []
            with pytest.raises(ElapsedLimitExpired):
                async for item in elapsed_limit_stream(
                    producer(), lambda: RUN_S, settled=lambda _: False
                ):
                    seen.append(item)
            await asyncio.sleep(0)
            return seen, current.cancelling()

        task = asyncio.create_task(run())
        await waiting.wait()
        advance(RUN_S)
        await asyncio.wait({task})
        assert not task.cancelled()
        seen, left = task.result()
        assert seen == ["settled-1", "settled-2"]
        assert left == 1

    _run(scenario)


def test_elapsed_limit_stream_external_cancel_during_multi_yield_cut_settlement_is_preserved(
    monkeypatch,
):
    """An external cancel arriving during a multi-yield cut settlement is not turned into ElapsedLimitExpired."""

    async def scenario():
        advance = _hold_handler_clock(monkeypatch)
        waiting = asyncio.Event()
        in_second_yield = asyncio.Event()
        continue_second_yield = asyncio.Event()

        async def producer():
            waiting.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                yield "settled-1"
                in_second_yield.set()
                try:
                    await continue_second_yield.wait()
                except asyncio.CancelledError:
                    yield "settled-2"
                    raise

        async def run():
            seen: list[str] = []
            async for item in elapsed_limit_stream(
                producer(), lambda: RUN_S, settled=lambda _: False
            ):
                seen.append(item)
            return seen

        task = asyncio.create_task(run())
        await waiting.wait()
        advance(RUN_S)
        await in_second_yield.wait()
        task.cancel("caller")
        await asyncio.wait({task})
        assert task.cancelled()
        assert task.cancelling() == 1

    _run(scenario)


def test_elapsed_limit_stream_and_signed_timeout_preserve_pre_cut_consumed_external_cancel():
    """Restoring a pre-entry consumed external cancel while signed_timeout(0.0) expires stays CancelledError."""

    async def scenario():
        # Part 1: direct SignedTimeout with pre-entry consumed external cancel.
        direct_timer_states: list[tuple[bool, bool]] = []

        async def direct_signed_timeout():
            current = asyncio.current_task()
            assert current is not None
            current.cancel("caller-direct")
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError as exc:
                consume_pending_task_cancellation(exc)
                assert current.cancelling() == 0
                timer = signed_timeout(0.0)
                try:
                    async with timer:
                        await redeliver_task_cancellation(1, cancellation=exc)
                        raise exc
                finally:
                    direct_timer_states.append((timer.expired(), timer.owns_cancellation))

        direct_task = asyncio.create_task(direct_signed_timeout())
        await asyncio.wait({direct_task})
        assert direct_task.cancelled()
        assert direct_task.cancelling() == 1
        assert direct_timer_states == [(True, False)]

        # Part 2: elapsed_limit_stream with pre-cut consumed external cancel then remaining == 0.0.
        waiting = asyncio.Event()
        remaining = [RUN_S]

        async def producer():
            waiting.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as exc:
                consume_pending_task_cancellation(exc)
                yield "partial"
                await redeliver_task_cancellation(1, cancellation=exc)
                raise exc

        async def run_stream():
            async for item in elapsed_limit_stream(
                producer(), lambda: remaining[0], settled=lambda _: False
            ):
                assert item == "partial"
                remaining[0] = 0.0

        stream_task = asyncio.create_task(run_stream())
        await waiting.wait()
        stream_task.cancel("caller-stream")
        await asyncio.wait({stream_task})
        assert stream_task.cancelled()
        assert stream_task.cancelling() == 1

    _run(scenario)


def test_elapsed_limit_stream_absorbs_stale_must_cancel_created_on_final_cut_iteration(
    monkeypatch,
):
    """A stale _must_cancel created on the final cut iteration before raising is absorbed."""

    async def scenario():
        advance = _hold_handler_clock(monkeypatch)
        waiting = asyncio.Event()

        async def producer():
            current = asyncio.current_task()
            assert current is not None
            waiting.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                yield "settled-1"
                # Stale _must_cancel created on the final iteration with no yield afterwards.
                internal_cancel(current)
                internal_uncancel(current)
                raise

        async def run():
            current = asyncio.current_task()
            assert current is not None
            current.cancel("historical")
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            assert current.cancelling() == 1
            seen: list[str] = []
            with pytest.raises(ElapsedLimitExpired):
                async for item in elapsed_limit_stream(
                    producer(), lambda: RUN_S, settled=lambda _: False
                ):
                    seen.append(item)
            await asyncio.sleep(0)
            return seen, current.cancelling()

        task = asyncio.create_task(run())
        await waiting.wait()
        advance(RUN_S)
        await asyncio.wait({task})
        assert not task.cancelled()
        seen, left = task.result()
        assert seen == ["settled-1"]
        assert left == 1

    _run(scenario)


def test_owner_cancellation_counted_excludes_stop_cancels_and_active_signed_timers():
    """OwnerCancellation does not inflate cancelling() when OwnerRequest overlaps stop or signed cancels."""

    async def scenario():
        # Case A: stop cancel active at step() entry, cleared before OwnerRequest arrives.
        async def with_stop_cancel():
            current = asyncio.current_task()
            assert current is not None
            token = note_run_stop_cancel(current)
            assert token is not None
            assert current.cancelling() == 1
            oc = OwnerCancellation()
            with oc.step():
                clear_run_stop_cancels(current, token=token)
                assert current.cancelling() == 0
                current.cancel("owner-a")
                note_owner_cancellation(current)
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.sleep(0)
                assert current.cancelling() == 1
            try:
                await oc.settle(None)
            except asyncio.CancelledError:
                return current.cancelling()
            raise AssertionError("Expected owner cancellation to be delivered")

        task_a = asyncio.create_task(with_stop_cancel())
        assert await task_a == 1

        # Case B: active signed timer at step() entry exits before OwnerRequest arrives.
        async def with_active_signed():
            current = asyncio.current_task()
            assert current is not None
            timer = signed_timeout(0.0)
            await timer.__aenter__()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            assert current.cancelling() == 1
            oc = OwnerCancellation()
            with oc.step():
                await timer.__aexit__(None, None, None)
                assert current.cancelling() == 0
                current.cancel("owner-b")
                note_owner_cancellation(current)
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.sleep(0)
                assert current.cancelling() == 1
            try:
                await oc.settle(None)
            except asyncio.CancelledError:
                return current.cancelling()
            raise AssertionError("Expected owner cancellation to be delivered")

        task_b = asyncio.create_task(with_active_signed())
        assert await task_b == 1

    _run(scenario)


def test_owner_cancellation_does_not_keep_sticky_pending_in_after_caller_handles_cancel():
    """A pending external cancel handled by the caller between steps is not re-delivered at settle()."""

    async def scenario():
        async def run():
            current = asyncio.current_task()
            assert current is not None
            oc = OwnerCancellation()
            current.cancel("handled-by-caller")
            # Step 1 observes pending_in=True but exits synchronously without awaiting.
            with oc.step():
                pass
            # Caller handles the cancel between steps, leaving historical c_0 == 1.
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            assert current.cancelling() == 1
            # Step 2 leaves a stale internal _must_cancel at c_0 == 1.
            with oc.step():
                internal_cancel(current)
                internal_uncancel(current)
            await oc.settle(None)
            await asyncio.sleep(0)
            return current.cancelling()

        task = asyncio.create_task(run())
        await asyncio.wait({task})
        assert not task.cancelled()
        assert task.result() == 1

    _run(scenario)


def test_tool_timeout_absorb_stale_preserves_pre_existing_undelivered_external_cancel():
    """_ToolTimeoutOwner.absorb_stale_cancellation preserves an undelivered external cancel from tool entry."""

    from cayu.runtime._tool_execution import _ToolTimeoutOwner

    async def scenario():
        async def run():
            current = asyncio.current_task()
            assert current is not None
            current.cancel("caller-before-tool")
            assert current.cancelling() == 1
            owner = _ToolTimeoutOwner(10.0, same_task=True)
            try:
                # Timeout fires while tool runs without awaiting; baseline == 1 so it dispatches.
                owner._expire()
                assert current.cancelling() == 2
            finally:
                owner.consume_request()
                await owner.absorb_stale_cancellation()
            assert current.cancelling() == 1
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError as exc:
                return exc.args, current.cancelling()
            raise AssertionError("Pre-existing external cancellation was swallowed")

        task = asyncio.create_task(run())
        args, left = await task
        assert args == ("caller-before-tool",)
        assert left == 1

    _run(scenario)


def test_prune_preserves_saved_cancel_msg_while_signed_timer_fires_and_exits():
    """Firing and exiting a signed timer while delta == -1 does not clear saved cancel_msg."""

    async def scenario():
        oc = OwnerCancellation()
        a_ready, release_a = asyncio.Event(), asyncio.Event()
        b_can_settle = asyncio.Event()
        a_observed: list[tuple[object, ...]] = []

        async def task_a_fn():
            with oc.step():
                a_ready.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError as exc:
                    consume_pending_task_cancellation(exc)
            # Signed timer fires (delta: -1 -> 0, active_signed: 0 -> 1) and exits cleanly.
            with contextlib.suppress(TimeoutError):
                async with signed_timeout(0.0):
                    await asyncio.Event().wait()
            try:
                await release_a.wait()
            except asyncio.CancelledError as exc:
                a_observed.append(exc.args)
                raise

        async def task_b_fn():
            await b_can_settle.wait()
            await oc.settle(None)

        task_a = asyncio.create_task(task_a_fn())
        await a_ready.wait()
        task_a.cancel("msg-A")
        await _turns()

        task_b = asyncio.create_task(task_b_fn())
        b_can_settle.set()
        await asyncio.wait({task_b})
        release_a.set()
        await asyncio.wait({task_a})
        assert task_a.cancelled()
        assert a_observed == [("msg-A",)]

    _run(scenario)


def test_signed_timeout_does_not_misclassify_clear_run_stop_cancels_reconciliation_as_external():
    """Reconciling a pre-entry consumed stop cancel inside SignedTimeout does not drop TimeoutError."""

    async def scenario():
        async def run():
            current = asyncio.current_task()
            assert current is not None
            token = note_run_stop_cancel(current)
            assert token is not None
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError as exc:
                consume_pending_task_cancellation(exc)
            assert current.cancelling() == 0

            with pytest.raises(TimeoutError):
                async with signed_timeout(0.0):
                    clear_run_stop_cancels(current, token=token)
                    await asyncio.Event().wait()
            return current.cancelling()

        task = asyncio.create_task(run())
        assert await task == 0

    _run(scenario)


def test_elapsed_limit_stream_does_not_misclassify_clear_run_stop_cancels_reconciliation_as_external(
    monkeypatch,
):
    """Reconciling a pre-entry consumed stop cancel in elapsed_limit_stream does not disarm the limit."""

    async def scenario():
        advance = _hold_handler_clock(monkeypatch)
        waiting = asyncio.Event()

        async def producer():
            current = asyncio.current_task()
            assert current is not None
            token = note_run_stop_cancel(current)
            assert token is not None
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError as exc:
                consume_pending_task_cancellation(exc)
            yield "after-consume"
            clear_run_stop_cancels(current, token=token)
            yield "after-clear"
            waiting.set()
            await asyncio.Event().wait()

        async def run():
            seen: list[str] = []
            with pytest.raises(ElapsedLimitExpired):
                async for item in elapsed_limit_stream(
                    producer(), lambda: RUN_S, settled=lambda _: False
                ):
                    seen.append(item)
            return seen

        task = asyncio.create_task(run())
        await waiting.wait()
        advance(RUN_S)
        await _turns()
        if not task.done():
            task.cancel()
            await asyncio.wait({task})
            raise AssertionError("elapsed_limit_stream disarmed max_elapsed_seconds")
        assert not task.cancelled()
        assert task.result() == ["after-consume", "after-clear"]

    _run(scenario)


def test_tool_timeout_absorb_stale_preserves_live_outer_signed_timeout():
    """_ToolTimeoutOwner.absorb_stale_cancellation does not swallow a live outer SignedTimeout."""

    from cayu.runtime._tool_execution import _ToolTimeoutOwner

    async def scenario():
        continued_past_deadline = False

        async def run_interleaving():
            nonlocal continued_past_deadline
            current = asyncio.current_task()
            assert current is not None
            outer = signed_timeout(10.0)
            with pytest.raises(TimeoutError):
                async with outer:
                    outer._on_timeout()
                    assert current.cancelling() == 1
                    owner = _ToolTimeoutOwner(10.0, same_task=True)
                    try:
                        owner._expire()
                        assert current.cancelling() == 2
                    finally:
                        owner.consume_request()
                        await owner.absorb_stale_cancellation()
                    assert current.cancelling() == 1
                    await asyncio.sleep(0)
                    continued_past_deadline = True
            return current.cancelling()

        task = asyncio.create_task(run_interleaving())
        assert await task == 0
        assert not continued_past_deadline

    _run(scenario)


def test_owner_cancellation_latches_delivery_counted_on_first_owner_request():
    """OwnerCancellation latches delivery_counted on the first OwnerRequest, not an earlier step."""

    async def scenario():
        # Case A: c_0 drops 1 -> 0 between step 1 (no OwnerRequest) and step 2 (OwnerRequest).
        async def drop_before_delivery():
            current = asyncio.current_task()
            assert current is not None
            current.cancel("historical")
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            assert current.cancelling() == 1
            oc = OwnerCancellation()
            with oc.step():
                # Create the _TaskBoundary entry via a stale internal cancel (no OwnerRequest).
                internal_cancel(current)
                internal_uncancel(current)
            # Caller uncancels c_0 to 0 between steps.
            current.uncancel()
            assert current.cancelling() == 0
            with oc.step():
                current.cancel("owner-drop")
                note_owner_cancellation(current)
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.sleep(0)
                assert current.cancelling() == 1
            try:
                await oc.settle(None)
            except asyncio.CancelledError:
                return current.cancelling()
            raise AssertionError("Expected owner cancellation to be delivered")

        assert await asyncio.create_task(drop_before_delivery()) == 1

        # Case B: c_0 rises 0 -> 1 between step 1 (no OwnerRequest) and step 2 (OwnerRequest).
        async def rise_before_delivery():
            current = asyncio.current_task()
            assert current is not None
            oc = OwnerCancellation()
            with oc.step():
                # Create the _TaskBoundary entry before c_0 rises (no OwnerRequest).
                internal_cancel(current)
                internal_uncancel(current)
            # Unrelated c_0 rises 0 -> 1 between steps.
            current.cancel("historical-rise")
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            assert current.cancelling() == 1
            with oc.step():
                current.cancel("owner-rise")
                note_owner_cancellation(current)
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.sleep(0)
                # Simulate an uncancelled/raw uncancel dropping the owner request.
                current.uncancel()
                assert current.cancelling() == 1
            try:
                await oc.settle(None)
            except asyncio.CancelledError:
                return current.cancelling()
            raise AssertionError("Expected owner cancellation to be delivered")

        assert await asyncio.create_task(rise_before_delivery()) == 2

    _run(scenario)


def test_in_scope_stop_consume_and_clear_with_timeout_leaves_zero_cancelling_and_delta():
    """In-scope stop cancel consumed and cleared before SignedTimeout expires leaks nothing."""

    async def scenario():
        async def run():
            current = asyncio.current_task()
            assert current is not None
            with pytest.raises(TimeoutError):
                async with signed_timeout(None) as timer:
                    token = note_run_stop_cancel(current)
                    assert token is not None
                    try:
                        await asyncio.sleep(0)
                    except asyncio.CancelledError as exc:
                        consume_pending_task_cancellation(exc)
                    clear_run_stop_cancels(current, token=token)
                    timer.reschedule(asyncio.get_running_loop().time())
                    await asyncio.Event().wait()
            return (
                current.cancelling(),
                cancellation_delta(current),
                active_signed_count(current),
            )

        task = asyncio.create_task(run())
        assert await task == (0, 0, 0)

    _run(scenario)


def test_in_scope_stop_consume_and_clear_does_not_mask_pre_entry_restored_external_cancel(
    monkeypatch,
):
    """In-scope stop consume+clear must not mask restoring a pre-entry consumed external cancel."""

    async def scenario():
        # Part 1: direct SignedTimeout.
        direct_timer_states: list[tuple[bool, bool]] = []

        async def direct_run():
            current = asyncio.current_task()
            assert current is not None
            current.cancel("caller-1b-direct")
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError as exc:
                consume_pending_task_cancellation(exc)
                assert current.cancelling() == 0
                timer = signed_timeout(None)
                try:
                    async with timer:
                        token = note_run_stop_cancel(current)
                        assert token is not None
                        try:
                            await asyncio.sleep(0)
                        except asyncio.CancelledError as stop_exc:
                            consume_pending_task_cancellation(stop_exc)
                        clear_run_stop_cancels(current, token=token)
                        timer.reschedule(asyncio.get_running_loop().time())
                        await redeliver_task_cancellation(1, cancellation=exc)
                        raise exc
                finally:
                    direct_timer_states.append((timer.expired(), timer.owns_cancellation))

        direct_task = asyncio.create_task(direct_run())
        await asyncio.wait({direct_task})
        assert direct_task.cancelled()
        assert direct_task.cancelling() == 1
        assert cancellation_delta(direct_task) == 0
        assert active_signed_count(direct_task) == 0
        assert direct_timer_states == [(True, False)]

        # Part 2: elapsed_limit_stream (pre-entry consumed external cancel before entering stream).
        advance = _hold_handler_clock(monkeypatch)

        async def stream_run():
            current = asyncio.current_task()
            assert current is not None
            current.cancel("caller-1b-stream")
            captured: asyncio.CancelledError | None = None
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError as exc:
                consume_pending_task_cancellation(exc)
                captured = exc
            assert captured is not None
            assert current.cancelling() == 0

            async def producer():
                token = note_run_stop_cancel(current)
                assert token is not None
                try:
                    await asyncio.sleep(0)
                except asyncio.CancelledError as stop_exc:
                    consume_pending_task_cancellation(stop_exc)
                clear_run_stop_cancels(current, token=token)
                advance(RUN_S)
                await redeliver_task_cancellation(1, cancellation=captured)
                raise captured
                yield  # pragma: no cover

            async for _ in elapsed_limit_stream(producer(), lambda: RUN_S, settled=lambda _: False):
                pass

        stream_task = asyncio.create_task(stream_run())
        await asyncio.wait({stream_task})
        assert stream_task.cancelled()
        assert stream_task.cancelling() == 1
        assert cancellation_delta(stream_task) == 0

    _run(scenario)


def test_pre_entry_consumed_stop_restored_inside_signed_timeout_keeps_timeout_and_stop():
    """Restoring a pre-entry consumed stop cancel inside SignedTimeout raises TimeoutError and keeps the stop."""

    async def scenario():
        async def run():
            current = asyncio.current_task()
            assert current is not None
            token = note_run_stop_cancel(current)
            assert token is not None
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError as exc:
                consume_pending_task_cancellation(exc)
            assert current.cancelling() == 0

            timer = signed_timeout(0.0)
            with pytest.raises(TimeoutError):
                async with timer:
                    restore_task_cancellation_requests(1)
                    await asyncio.Event().wait()
            assert timer.expired()
            after_timeout = (
                current.cancelling(),
                cancellation_delta(current),
                active_signed_count(current),
            )
            clear_run_stop_cancels(current, token=token)
            return after_timeout, current.cancelling()

        task = asyncio.create_task(run())
        after_timeout, after_clear = await task
        assert after_timeout == (1, 0, 0)
        assert after_clear == 0

    _run(scenario)


def test_owner_cancellation_preserves_process_control_and_non_cancel_failures_while_restoring_count():
    """settle() restores cancelling() without overwriting SystemExit, supervisory GeneratorExit, or RuntimeError."""

    async def scenario():
        @keeps_owner_cancellation
        async def raise_during_anext(error: BaseException, *, consume: bool):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as exc:
                if consume:
                    consume_pending_task_cancellation(exc)
                raise error from None
            yield "never"  # pragma: no cover

        for error, consume in [
            (SystemExit(23), False),
            (SystemExit(24), True),
            (GeneratorExit("supervisory"), False),
            (RuntimeError("cleanup crash"), True),
        ]:

            async def run_case(err: BaseException = error, do_consume: bool = consume):
                current = asyncio.current_task()
                assert current is not None
                try:
                    async for _ in raise_during_anext(err, consume=do_consume):
                        pass
                except BaseException as exc:
                    return exc, current.cancelling()
                raise AssertionError("Expected failure to propagate")

            task = asyncio.create_task(run_case())
            await _turns(2)
            task.cancel("caller-cancel")
            caught, count = await task
            assert caught is error
            assert count == 1
            assert not task.cancelled()

    _run(scenario)


def test_taskgroup_child_failure_caught_in_same_task_tool_completes_run():
    """A same-task tool catching ExceptionGroup from asyncio.TaskGroup completes normally."""

    async def scenario():
        class TaskGroupFallbackTool(Tool):
            spec = ToolSpec(
                name="tg_fallback",
                description="Runs a TaskGroup and catches its ExceptionGroup.",
                effect=ToolEffect.NONE,
            )

            async def run(self, ctx, args):
                async def fail_fast():
                    raise RuntimeError("child failed")

                async def sleep_briefly():
                    await asyncio.sleep(0.05)

                caught_error = False
                try:
                    async with asyncio.TaskGroup() as group:
                        group.create_task(fail_fast())
                        group.create_task(sleep_briefly())
                except* RuntimeError:
                    caught_error = True
                return ToolResult(content="fallback" if caught_error else "unexpected")

        app = CayuApp(enable_logging=False)
        app.register_provider(
            ScriptedModelProvider(
                [
                    [
                        ModelStreamEvent.tool_call(id="c1", name="tg_fallback", arguments={}),
                        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                    ],
                    [
                        ModelStreamEvent.text_delta("done"),
                        ModelStreamEvent.completed({"finish_reason": "stop"}),
                    ],
                ]
            ),
            default=True,
        )
        app.register_agent(
            AgentSpec(name="assistant", model="scripted"),
            tools=[TaskGroupFallbackTool()],
        )
        outcome = await run_to_completion(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="tg-fallback-same-task",
                messages=[Message.text("user", "run")],
            ),
        )
        assert outcome.status is SessionStatus.COMPLETED
        assert outcome.final_text == "done"

    _run(scenario)


def test_outer_deadline_already_delivered_to_consumer_is_not_redelivered_during_stream_aclose():
    """Closing a stream after an outer deadline already hit the consumer does not re-cancel cleanup."""

    async def scenario():
        cleanup_after_aclose = False
        aclose_completed = False

        @keeps_owner_cancellation
        async def producer():
            yield "first"
            await asyncio.Event().wait()

        async def run():
            nonlocal cleanup_after_aclose, aclose_completed
            with pytest.raises(ExecutionDeadlineExceeded):
                async with execution_deadline_scope(ExecutionDeadline.after(0.05)):
                    stream = producer()
                    try:
                        first = await anext(stream)
                        assert first == "first"
                        # Wait in consumer code until the outer deadline fires here.
                        await asyncio.Event().wait()
                    finally:
                        await stream.aclose()
                        aclose_completed = True
                        await asyncio.sleep(0)
                        cleanup_after_aclose = True
            return cleanup_after_aclose, aclose_completed

        task = asyncio.create_task(run())
        assert await task == (True, True)
        assert task.cancelling() == 0

    _run(scenario)


def test_timeout_around_watched_stream_preserves_finally_system_exit():
    """A SystemExit raised from cleanup inside a timed-out watched stream escapes as SystemExit."""

    async def scenario():
        @keeps_owner_cancellation
        async def stream_raising_system_exit():
            try:
                yield "started"
                await asyncio.Event().wait()
            finally:
                raise SystemExit(3)

        async def run():
            try:
                async with asyncio.timeout(0.05):
                    async for _ in stream_raising_system_exit():
                        pass
            except SystemExit as exc:
                return exc.code
            raise AssertionError("Expected SystemExit(3) to escape")

        task = asyncio.create_task(run())
        assert await task == 3

    _run(scenario)


def test_closing_stream_after_settlement_yield_preserves_uncancelled_external_cancel():
    """Closing a watched stream at a settlement yield after catching CancelledError still cancels the caller."""

    async def scenario():
        waiting = asyncio.Event()
        continued_after_close = False

        @keeps_owner_cancellation
        async def producer():
            waiting.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                yield "final-event"
                raise

        async def consumer():
            nonlocal continued_after_close
            stream = producer()
            event = await anext(stream)
            assert event == "final-event"
            await stream.aclose()
            await asyncio.sleep(0)
            continued_after_close = True

        task = asyncio.create_task(consumer())
        await waiting.wait()
        task.cancel("caller-cancel-at-yield")
        await asyncio.wait({task})
        assert task.cancelled()
        assert task.cancelling() == 1
        assert not continued_after_close

    _run(scenario)


@pytest.mark.parametrize("shutdown_message", ["shutdown", None])
@pytest.mark.parametrize("shielded_producer", [False, True])
def test_closing_stream_after_withdrawn_timeout_and_shutdown_cancel_does_not_interrupt_cleanup(
    shutdown_message: str | None,
    shielded_producer: bool,
):
    """After an enclosing timeout withdraws its request, a later shutdown cancel is not redelivered on aclose()."""

    async def scenario():
        timeout_exited = asyncio.Event()
        cleanup_finished = False
        aclose_interrupted = False

        @keeps_owner_cancellation
        async def producer():
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as exc:
                if shielded_producer:
                    consume_pending_task_cancellation(exc)
                    await asyncio.sleep(0)
                    restore_task_cancellation_requests(1, cancellation=exc)
                    with contextlib.suppress(asyncio.CancelledError):
                        await asyncio.sleep(0)
                yield "custom.final"
                raise

        async def consumer():
            nonlocal cleanup_finished, aclose_interrupted
            stream = producer()
            try:
                async with asyncio.timeout(0.02) as timer:
                    event = await anext(stream)
                    assert event == "custom.final"
                assert timer.expired()
                current = asyncio.current_task()
                assert current is not None
                assert current.cancelling() == 0
                timeout_exited.set()
                await asyncio.Event().wait()
            finally:
                try:
                    await stream.aclose()
                    await asyncio.sleep(0)
                    cleanup_finished = True
                except asyncio.CancelledError:
                    aclose_interrupted = True
                    raise

        task = asyncio.create_task(consumer())
        await timeout_exited.wait()
        if shutdown_message is None:
            task.cancel()
        else:
            task.cancel(shutdown_message)
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        assert not aclose_interrupted
        assert cleanup_finished
        assert task.cancelling() == 1
        if shutdown_message is None:
            assert exc_info.value.args == ()
        else:
            assert exc_info.value.args == (shutdown_message,)

    _run(scenario)


def test_closing_stream_after_withdrawn_timeout_with_historical_c0_one_does_not_cancel_cleanup():
    """With historical c_0 == 1 at stream entry, a withdrawn timeout never causes aclose() to cancel cleanup."""

    async def scenario():
        @keeps_owner_cancellation
        async def producer():
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                yield "custom.final"
                raise

        # Case 1: Immediate aclose() on the same turn right after timeout withdraws 2 -> 1.
        async def immediate_close_after_timeout():
            current = asyncio.current_task()
            assert current is not None
            current.cancel("historical")
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            assert current.cancelling() == 1

            stream = producer()
            async with asyncio.timeout(0.02) as timer:
                event = await anext(stream)
                assert event == "custom.final"
            assert timer.expired()
            assert current.cancelling() == 1
            await stream.aclose()
            await asyncio.sleep(0)
            return current.cancelling()

        assert await asyncio.create_task(immediate_close_after_timeout()) == 1

        # Case 2: Historical c_0 == 1, timeout withdraws 2 -> 1, then a shutdown cancel arrives (1 -> 2).
        timeout_exited = asyncio.Event()
        cleanup_finished = False

        async def shutdown_after_timeout():
            nonlocal cleanup_finished
            current = asyncio.current_task()
            assert current is not None
            current.cancel("historical")
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            assert current.cancelling() == 1

            stream = producer()
            try:
                async with asyncio.timeout(0.02) as timer:
                    event = await anext(stream)
                    assert event == "custom.final"
                assert timer.expired()
                assert current.cancelling() == 1
                timeout_exited.set()
                await asyncio.Event().wait()
            finally:
                await stream.aclose()
                await asyncio.sleep(0)
                cleanup_finished = True

        task = asyncio.create_task(shutdown_after_timeout())
        await timeout_exited.wait()
        task.cancel("shutdown")
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        assert cleanup_finished
        assert exc_info.value.args == ("shutdown",)
        assert task.cancelling() == 2

    _run(scenario)


def test_closing_stream_in_except_cancelled_after_withdrawn_timeout_completes_cleanup():
    """Catching a later shutdown cancel (even on the same turn) lets except-block aclose() finish cleanly."""

    async def scenario():
        @keeps_owner_cancellation
        async def producer():
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                yield "custom.final"
                raise

        async def same_turn_shutdown():
            current = asyncio.current_task()
            assert current is not None
            cleanup_finished = False
            stream = producer()
            try:
                async with asyncio.timeout(0.02) as timer:
                    event = await anext(stream)
                    assert event == "custom.final"
                assert timer.expired()
                assert current.cancelling() == 0
                current.cancel("shutdown")
                await asyncio.sleep(0)
            except asyncio.CancelledError as exc:
                assert exc.args == ("shutdown",)
                await stream.aclose()
                await asyncio.sleep(0)
                cleanup_finished = True
                return cleanup_finished, current.cancelling()
            raise AssertionError("Expected shutdown CancelledError")

        assert await asyncio.create_task(same_turn_shutdown()) == (True, 1)

    _run(scenario)
