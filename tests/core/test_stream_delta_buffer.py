from __future__ import annotations

import asyncio

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.context.thinking import ThinkingConfig
from cayu.deadlines import ExecutionDeadline
from cayu.environments import Environment, EnvironmentSpec, SyncBinding
from cayu.messages import TextPart, ThinkingPart
from cayu.observability.events import EventSink
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.providers._credential_boundary import (
    credential_safe_provider_cancellation,
    merge_provider_cancellations,
    provider_cancellation_admission_deadline,
    provider_cancellation_failures,
    stream_cleanup_cancelled_after_provider_failure,
)
from cayu.providers.chat_completions import ChatCompletionsProvider
from cayu.providers.deadlines import ProviderStreamDeadlineController
from cayu.providers.operations import ProviderOperationRecoveryMetadata
from cayu.runtime import _stream_delta_buffer as buffering
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._provider_stream import (
    _owned_model_provider_events,
    _ProviderStreamSelfCancellation,
)
from cayu.runtime._session_control import (
    SessionControl,
    SessionInterruptedByRequest,
    StreamInterruptPoll,
)
from cayu.sessions import InMemorySessionStore, InterruptSessionRequest, SessionStatus
from cayu.storage import SQLiteSessionStore
from cayu.workspaces import LocalWorkspace


class ReasoningTransport:
    async def stream_chat_completions(self, **kwargs):
        for _ in range(6000):
            yield {"choices": [{"delta": {"reasoning": "x"}}]}
        for _ in range(2000):
            yield {"choices": [{"delta": {"content": "y"}}]}
        yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("include_thinking", [True, False])
def test_chat_completions_reasoning_has_bounded_durable_events(
    backend, include_thinking, tmp_path, sqlite_resources
):
    async def scenario():
        async with sqlite_resources as resources:
            store = (
                resources.own(SQLiteSessionStore(tmp_path / "stream.sqlite"))
                if backend == "sqlite"
                else InMemorySessionStore()
            )
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(
                ChatCompletionsProvider(api_key="test", transport=ReasoningTransport()),
                default=True,
            )
            app.register_agent(
                AgentSpec(
                    name="test",
                    model="reasoner",
                    thinking=ThinkingConfig(include_in_transcript=include_thinking),
                )
            )
            events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="test",
                        session_id="stream",
                        messages=[Message.text("user", "run")],
                    )
                )
            ]
            assert events[-1].type is EventType.SESSION_COMPLETED
            for kind, expected in (
                (EventType.MODEL_THINKING_DELTA, "x" * 6000),
                (EventType.MODEL_TEXT_DELTA, "y" * 2000),
            ):
                deltas = [event for event in events if event.type is kind]
                assert len(deltas) <= 6
                assert "".join(event.payload["delta"] for event in deltas) == expected
                persisted = [
                    event for event in await store.load_events("stream") if event.type is kind
                ]
                assert [event.payload["delta"] for event in persisted] == [
                    event.payload["delta"] for event in deltas
                ]
            transcript = await store.load_transcript("stream")
            assert (
                "".join(part.text for part in transcript[-1].content if isinstance(part, TextPart))
                == "y" * 2000
            )
            thinking = [part for part in transcript[-1].content if isinstance(part, ThinkingPart)]
            assert "".join(part.text for part in thinking) == (
                "x" * 6000 if include_thinking else ""
            )

    asyncio.run(scenario())


async def collect(events):
    async def source():
        for event in events:
            yield event

    result = []
    async for event in buffering.coalesce_model_stream_deltas(source()):
        result.extend(
            [event.delta, event.completion]
            if isinstance(event, buffering.BufferedModelCompletion)
            else [event]
        )
    return result


def test_coalescing_preserves_semantic_boundaries_and_recovery_cursors():
    signed = ModelStreamEvent.thinking("signed", provider_state={"signature": "test"})
    recovered = ModelStreamEvent.thinking("recovered")
    recovered.recovery_metadata = ProviderOperationRecoveryMetadata(cursor=1)
    events = [
        ModelStreamEvent.thinking("a"),
        ModelStreamEvent.thinking("b"),
        ModelStreamEvent.thinking("c"),
        signed,
        ModelStreamEvent.text_delta("d"),
        ModelStreamEvent.text_delta("e"),
        recovered,
        ModelStreamEvent.completed(),
    ]
    result = asyncio.run(collect(events))
    assert [event.delta for event in result] == ["a", "bc", "signed", "d", "e", "recovered", ""]
    assert result[2].payload == signed.payload
    assert result[-2].recovery_metadata == recovered.recovery_metadata


def test_provider_cannot_supply_an_internal_completion_batch():
    batch = buffering.BufferedModelCompletion(
        ModelStreamEvent.text_delta("untrusted"), ModelStreamEvent.completed()
    )
    with pytest.raises(TypeError, match="must yield ModelStreamEvent instances"):
        asyncio.run(collect([batch]))


def test_coalescing_flushes_on_elapsed_arrival(monkeypatch):
    now = 0.0
    monkeypatch.setattr(buffering, "monotonic", lambda: now)

    async def scenario():
        async def source():
            nonlocal now
            yield ModelStreamEvent.thinking("first")
            yield ModelStreamEvent.thinking("second")
            now = 2.0
            yield ModelStreamEvent.thinking("third")
            raise RuntimeError("after flush")

        stream = buffering.coalesce_model_stream_deltas(source())
        assert (await anext(stream)).delta == "first"
        assert (await anext(stream)).delta == "secondthird"
        with pytest.raises(RuntimeError, match="after flush"):
            await anext(stream)

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", [RuntimeError("failed"), asyncio.CancelledError()])
def test_coalescing_flushes_accepted_text_before_source_failure(failure):
    async def scenario():
        closed = False

        async def source():
            nonlocal closed
            try:
                yield ModelStreamEvent.thinking("first")
                yield ModelStreamEvent.thinking("tail")
                raise failure
            finally:
                closed = True

        stream = buffering.coalesce_model_stream_deltas(source())
        assert (await anext(stream)).delta == "first"
        assert (await anext(stream)).delta == "tail"
        with pytest.raises(type(failure)):
            await anext(stream)
        assert closed

    asyncio.run(scenario())


def test_closing_coalescer_closes_source_without_yielding():
    async def scenario():
        closed = False

        async def source():
            nonlocal closed
            try:
                yield ModelStreamEvent.text_delta("first")
                yield ModelStreamEvent.text_delta("tail")
            finally:
                closed = True

        stream = buffering.coalesce_model_stream_deltas(source())
        await anext(stream)
        await stream.aclose()
        assert closed

    asyncio.run(scenario())


@pytest.mark.parametrize("session_interrupt", [False, True])
def test_runtime_cancellation_preserves_already_accepted_buffered_reasoning(session_interrupt):
    async def scenario():
        ready = asyncio.Event()
        closed = asyncio.Event()

        class Provider(ModelProvider):
            name = "cancel-buffer"

            async def stream(self, request):
                try:
                    yield ModelStreamEvent.thinking("first")
                    yield ModelStreamEvent.thinking("tail")
                    ready.set()
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    raise credential_safe_provider_cancellation(
                        "Provider operation cancelled",
                        preserve_empty_artifacts=False,
                        provider_cancellation_failures=(
                            {
                                "phase": "provider_stream_cleanup",
                                "error": "Provider stream cleanup did not complete normally.",
                                "error_type": "ProviderStreamCleanupError",
                            },
                        ),
                    ) from None
                finally:
                    closed.set()

        app = CayuApp(enable_logging=False)
        app.register_provider(Provider(), default=True)
        app.register_agent(AgentSpec(name="test", model="test"))

        async def run():
            return [
                event
                async for event in app.run(
                    RunRequest(
                        session_id="cancel",
                        agent_name="test",
                        messages=[Message.text("user", "run")],
                    )
                )
            ]

        task = asyncio.create_task(run())
        try:
            await asyncio.wait_for(ready.wait(), 10)
            if session_interrupt:
                receipt = [
                    event
                    async for event in app.interrupt_session(
                        InterruptSessionRequest(session_id="cancel", reason="stop")
                    )
                ]
                await asyncio.wait_for(task, 10)
                assert receipt[-1].type is EventType.SESSION_INTERRUPTED
            else:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 10)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        events = await app.session_store.load_events("cancel")
        assert (
            "".join(
                event.payload["delta"]
                for event in events
                if event.type is EventType.MODEL_THINKING_DELTA
            )
            == "firsttail"
        )
        assert closed.is_set()
        interrupted = next(event for event in events if event.type is EventType.SESSION_INTERRUPTED)
        (failure,) = interrupted.payload["provider_cancellation_failures"]
        assert failure["phase"] == "provider_stream_cleanup"

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["text", "thinking"])
@pytest.mark.parametrize("during_delivery", [False, True])
@pytest.mark.parametrize("session_interrupt", [False, True])
def test_boundary_flush_cancellation_preserves_completed_usage(
    kind, during_delivery, session_interrupt, monkeypatch
):
    async def scenario():
        flushing = asyncio.Event()
        completion_read = False
        provider_closed = False
        delta = ModelStreamEvent.text_delta if kind == "text" else ModelStreamEvent.thinking
        event_type = (
            EventType.MODEL_TEXT_DELTA if kind == "text" else EventType.MODEL_THINKING_DELTA
        )

        class Provider(ModelProvider):
            name = "completed-before-tail-flush"

            async def stream(self, request):
                nonlocal completion_read, provider_closed
                try:
                    yield delta("first")
                    yield delta("tail")
                    completion_read = True
                    yield ModelStreamEvent.completed(
                        {"finish_reason": "stop", "usage": {"input_tokens": 2, "output_tokens": 3}}
                    )
                finally:
                    provider_closed = True

        async def block_tail(event):
            if event.type is event_type and event.payload["delta"] == "tail":
                assert completion_read
                flushing.set()
                await asyncio.Event().wait()

        class Sink(EventSink):
            async def emit(self, event):
                await block_tail(event)

        original_emit = RuntimeEventWriter.emit

        async def emit(self, event):
            await block_tail(event)
            return await original_emit(self, event)

        if not during_delivery:
            monkeypatch.setattr(RuntimeEventWriter, "emit", emit)
        app = CayuApp(event_sinks=[Sink()] if during_delivery else [], enable_logging=False)
        app.register_provider(Provider(), default=True)
        app.register_agent(AgentSpec(name="test", model="test"))

        async def run():
            return [
                event
                async for event in app.run(
                    RunRequest(
                        session_id="boundary-cancel",
                        agent_name="test",
                        messages=[Message.text("user", "run")],
                    )
                )
            ]

        task = asyncio.create_task(run())
        try:
            await asyncio.wait_for(flushing.wait(), 10)
            if session_interrupt:
                async for _ in app.interrupt_session(
                    InterruptSessionRequest(session_id="boundary-cancel", reason="stop")
                ):
                    pass
                await asyncio.wait_for(task, 10)
            else:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 10)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        events = await app.session_store.load_events("boundary-cancel")
        completions = [event for event in events if event.type is EventType.MODEL_COMPLETED]
        assert len(completions) == 1
        assert completions[0].payload["usage"]["input_tokens"] == 2
        assert completions[0].payload["usage"]["output_tokens"] == 3
        assert completions[0].payload["step_classification"]["type"] == "failed"
        assert not any(event.type is EventType.SESSION_COMPLETED for event in events)
        assert provider_closed
        if during_delivery:
            assert (
                "".join(event.payload["delta"] for event in events if event.type is event_type)
                == "firsttail"
            )

    asyncio.run(scenario())


def test_interrupt_poll_preserves_primary_failure_when_buffer_source_close_fails(monkeypatch):
    polls = 0

    async def interrupt(self):
        nonlocal polls
        polls += 1
        if polls == 3:
            raise SessionInterruptedByRequest("poll-cleanup")

    monkeypatch.setattr(StreamInterruptPoll, "raise_if_interrupted", interrupt)

    class Provider(ModelProvider):
        name = "poll-cleanup-failure"

        async def stream(self, request):
            try:
                yield ModelStreamEvent.text_delta("first")
                yield ModelStreamEvent.text_delta("tail")
                yield ModelStreamEvent.text_delta("unaccepted")
            finally:
                raise RuntimeError("private provider cleanup failure")

    async def scenario():
        app = CayuApp(enable_logging=False)
        app.register_provider(Provider(), default=True)
        app.register_agent(AgentSpec(name="test", model="test"))
        events = [
            event
            async for event in app.run(
                RunRequest(
                    session_id="poll-cleanup",
                    agent_name="test",
                    messages=[Message.text("user", "run")],
                )
            )
        ]
        assert events[-1].type is EventType.SESSION_FAILED
        assert events[-1].payload["error_type"] == "ExceptionGroup"
        assert "SessionInterruptedByRequest" in events[-1].payload["error"]
        assert "ProviderStreamCleanupError" in events[-1].payload["error"]
        assert "private provider" not in events[-1].payload["error"]
        assert (
            "".join(
                event.payload["delta"]
                for event in events
                if event.type is EventType.MODEL_TEXT_DELTA
            )
            == "firsttail"
        )

    asyncio.run(scenario())


@pytest.mark.parametrize("blocked_delta", ["first", "tail"])
def test_cancelled_delta_delivery_does_not_wait_for_stalled_provider_close(blocked_delta):
    async def scenario():
        delivering = asyncio.Event()
        closing = asyncio.Event()
        release_close = asyncio.Event()
        closed = asyncio.Event()

        class Provider(ModelProvider):
            name = "stalled-completion-close"

            async def stream(self, request):
                try:
                    yield ModelStreamEvent.text_delta("first")
                    yield ModelStreamEvent.text_delta("tail")
                    yield ModelStreamEvent.completed(
                        {"finish_reason": "stop", "usage": {"output_tokens": 3}}
                    )
                finally:
                    closing.set()
                    await release_close.wait()
                    closed.set()

        class Sink(EventSink):
            async def emit(self, event):
                if (
                    event.type is EventType.MODEL_TEXT_DELTA
                    and event.payload["delta"] == blocked_delta
                ):
                    delivering.set()
                    await asyncio.Event().wait()

        app = CayuApp(event_sinks=[Sink()], enable_logging=False)
        app.register_provider(Provider(), default=True)
        app.register_agent(AgentSpec(name="test", model="test"))

        async def run():
            return [
                event
                async for event in app.run(
                    RunRequest(
                        session_id="stalled-close",
                        agent_name="test",
                        messages=[Message.text("user", "run")],
                    )
                )
            ]

        task = asyncio.create_task(run())
        try:
            await asyncio.wait_for(delivering.wait(), 10)
            task.cancel()
            # A wait_for timeout would issue a second cancellation and conceal
            # the regression: the first request must settle without that help.
            done, _ = await asyncio.wait({task}, timeout=10)
            assert task in done, "Caller cancellation waited for physical provider close."
            with pytest.raises(asyncio.CancelledError):
                await task
            assert closing.is_set()
            assert not closed.is_set()
            events = await app.session_store.load_events("stalled-close")
            completions = [event for event in events if event.type is EventType.MODEL_COMPLETED]
            assert len(completions) == (1 if blocked_delta == "tail" else 0)
            if completions:
                assert completions[0].payload["usage"]["output_tokens"] == 3
            interrupted = next(
                event for event in events if event.type is EventType.SESSION_INTERRUPTED
            )
            (failure,) = interrupted.payload["provider_cancellation_failures"]
            assert failure["phase"] == "provider_stream_cleanup"
        finally:
            release_close.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.wait_for(closed.wait(), 5)

    asyncio.run(scenario())


@pytest.mark.parametrize("completed", [False, True])
def test_buffering_preserves_owned_cancellation_evidence_and_terminal_handoff(completed):
    async def scenario():
        ready = asyncio.Event()
        accepted = []
        diagnostics = (
            {
                "phase": "provider_stream_cleanup",
                "error": "Provider stream cleanup did not complete normally.",
                "error_type": "ProviderStreamCleanupError",
            },
        )

        async def source():
            yield ModelStreamEvent.text_delta("first")
            yield ModelStreamEvent.text_delta("tail")
            ready.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                if completed:
                    yield ModelStreamEvent.completed(
                        {"finish_reason": "stop", "usage": {"output_tokens": 2}}
                    )
                raise credential_safe_provider_cancellation(
                    "Provider operation cancelled",
                    preserve_empty_artifacts=False,
                    provider_cancellation_failures=diagnostics,
                ) from None

        async def consume():
            stream = buffering.coalesce_model_stream_deltas(
                _owned_model_provider_events(
                    source,
                    cancellation_baseline=0,
                    max_concurrent_streams=64,
                )
            )
            try:
                async for event in stream:
                    accepted.extend(
                        [event.delta, event.completion]
                        if isinstance(event, buffering.BufferedModelCompletion)
                        else [event]
                    )
            except asyncio.CancelledError as failure:
                return provider_cancellation_failures(failure)
            raise AssertionError("Caller cancellation was lost.")

        task = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(ready.wait(), 10)
            task.cancel()
            retained = await asyncio.wait_for(task, 10)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert retained == diagnostics
        assert [event.delta for event in accepted] == (
            ["first", "tail", ""] if completed else ["first", "tail"]
        )
        if completed:
            assert accepted[-1].payload["usage"] == {"output_tokens": 2}

    asyncio.run(scenario())


def test_semantic_progress_observes_every_original_reasoning_chunk(monkeypatch):
    observed = []
    observe = ProviderStreamDeadlineController.observe_semantic

    def record(self, kind):
        observed.append(kind)
        return observe(self, kind)

    monkeypatch.setattr(ProviderStreamDeadlineController, "observe_semantic", record)

    class Provider(ModelProvider):
        name = "reasoner"

        async def stream(self, request):
            for _ in range(2000):
                yield ModelStreamEvent.thinking("x")
            yield ModelStreamEvent.text_delta("done")
            yield ModelStreamEvent.completed()

    async def scenario():
        app = CayuApp(enable_logging=False)
        app.register_provider(Provider(), default=True)
        app.register_agent(AgentSpec(name="test", model="reasoner"))
        events = [
            event
            async for event in app.run(
                RunRequest(agent_name="test", messages=[Message.text("user", "run")])
            )
        ]
        assert events[-1].type is EventType.SESSION_COMPLETED
        assert len([e for e in events if e.type is EventType.MODEL_THINKING_DELTA]) <= 3
        assert observed.count("reasoning") == 2000

    asyncio.run(scenario())


@pytest.mark.parametrize("text", ["bad\x00text", "bad\ud800text"])
def test_invalid_provider_delta_is_not_hidden_by_coalescing(text):
    async def scenario():
        async def source():
            yield ModelStreamEvent.thinking("first")
            yield ModelStreamEvent.thinking("accepted")
            yield ModelStreamEvent.thinking(text)

        stream = buffering.coalesce_model_stream_deltas(source())
        assert (await anext(stream)).delta == "first"
        assert (await anext(stream)).delta == "accepted"
        with pytest.raises(ValueError):
            await anext(stream)

    asyncio.run(scenario())


@pytest.mark.parametrize("entrypoint", ["run", "resume"])
def test_stop_between_model_deltas_ends_interrupted_and_copies_files_back(
    entrypoint, tmp_path, monkeypatch
):
    async def scenario():
        source = tmp_path / "source"
        target = tmp_path / "target"
        source.mkdir()
        target.mkdir()

        store = InMemorySessionStore()
        original_load_state = store.load_state
        original_poll = StreamInterruptPoll.raise_if_interrupted
        hold_status_read = False
        poll_task: asyncio.Task[object] | None = None
        status_read_open = asyncio.Event()
        release_status_read = asyncio.Event()
        poll_count = 0
        in_stopped_turn = entrypoint == "run"

        async def load_state(session_id: str):
            nonlocal hold_status_read
            if hold_status_read and asyncio.current_task() is poll_task:
                hold_status_read = False
                status_read_open.set()
                await release_status_read.wait()
            return await original_load_state(session_id)

        async def poll(self):
            nonlocal poll_count, hold_status_read, poll_task
            if in_stopped_turn:
                poll_count += 1
                if poll_count == 2:
                    self._last_poll = 0.0
                    poll_task = asyncio.current_task()
                    hold_status_read = True
            return await original_poll(self)

        monkeypatch.setattr(store, "load_state", load_state)
        monkeypatch.setattr(StreamInterruptPoll, "raise_if_interrupted", poll)

        class Provider(ModelProvider):
            name = "delta-stop"

            async def stream(self, request):
                if not in_stopped_turn:
                    yield ModelStreamEvent.text_delta("turn one")
                    yield ModelStreamEvent.completed()
                    return
                (target / "work.txt").write_text(f"saved during {entrypoint}")
                yield ModelStreamEvent.text_delta("first")
                yield ModelStreamEvent.text_delta("second")
                yield ModelStreamEvent.completed()

        environment = Environment(
            EnvironmentSpec(name="local"),
            workspace=LocalWorkspace(source, workspace_id="source"),
            binding=SyncBinding(target_workspace=LocalWorkspace(target, workspace_id="target")),
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_environment(environment, default=True)
        app.register_provider(Provider(), default=True)
        app.register_agent(AgentSpec(name="test", model="test"))

        session_id = f"delta-stop-{entrypoint}"
        if entrypoint == "resume":
            first_turn = [
                event
                async for event in app.run(
                    RunRequest(
                        session_id=session_id,
                        agent_name="test",
                        messages=[Message.text("user", "first")],
                    )
                )
            ]
            assert first_turn[-1].type is EventType.SESSION_COMPLETED
            in_stopped_turn = True

        async def drive():
            stream = (
                app.run(
                    RunRequest(
                        session_id=session_id,
                        agent_name="test",
                        messages=[Message.text("user", "run")],
                    )
                )
                if entrypoint == "run"
                else app.resume(
                    ResumeRequest(
                        session_id=session_id,
                        messages=[Message.text("user", "continue")],
                    )
                )
            )
            return [event async for event in stream]

        run_task = asyncio.create_task(drive())
        try:
            await asyncio.wait_for(status_read_open.wait(), 10)
            receipt = [
                event
                async for event in app.interrupt_session(
                    InterruptSessionRequest(session_id=session_id, reason="stop")
                )
            ]
            stream_events = await asyncio.wait_for(run_task, 10)
        finally:
            release_status_read.set()
            run_task.cancel()
            await asyncio.gather(run_task, return_exceptions=True)

        assert receipt[-1].type is EventType.SESSION_INTERRUPTED
        assert any(event.type is EventType.SESSION_INTERRUPTED for event in stream_events)
        persisted = await store.load(session_id)
        assert persisted is not None
        assert persisted.status is SessionStatus.INTERRUPTED
        assert (source / "work.txt").read_text() == f"saved during {entrypoint}"

    asyncio.run(scenario())


def test_stop_between_deltas_with_cooperative_interrupt_and_cancelled_close(tmp_path, monkeypatch):
    async def scenario():
        source = tmp_path / "source"
        target = tmp_path / "target"
        source.mkdir()
        target.mkdir()

        store = InMemorySessionStore()
        original_poll = StreamInterruptPoll.raise_if_interrupted
        original_cancel_for_stop = SessionControl.cancel_for_stop
        poll_count = 0
        at_second_delta = asyncio.Event()
        interrupt_persisted = asyncio.Event()
        closing_started = asyncio.Event()
        release_close = asyncio.Event()
        close_finished = asyncio.Event()
        cancel_delivered = asyncio.Event()
        cancel_tasks: list[asyncio.Task[None]] = []

        async def deliver_cancel(
            control: SessionControl[object], session_id: str, request_id: str
        ) -> None:
            await closing_started.wait()
            # Run the real stop-cancellation path from outside the run task so
            # cancellation lands during source.aclose() right after
            # before_accept() raised SessionInterruptedByRequest.
            assert original_cancel_for_stop(control, session_id, request_id)
            cancel_delivered.set()
            await asyncio.sleep(0)
            release_close.set()

        def defer_cancel_for_stop(self, session_id: str, request_id: str) -> bool:
            if not cancel_tasks:
                cancel_tasks.append(
                    asyncio.create_task(deliver_cancel(self, session_id, request_id))
                )
            interrupt_persisted.set()
            return True

        async def poll(self):
            nonlocal poll_count
            poll_count += 1
            if poll_count == 2:
                at_second_delta.set()
                await interrupt_persisted.wait()
                self._last_poll = 0.0
            return await original_poll(self)

        monkeypatch.setattr(SessionControl, "cancel_for_stop", defer_cancel_for_stop)
        monkeypatch.setattr(StreamInterruptPoll, "raise_if_interrupted", poll)

        class Provider(ModelProvider):
            name = "cooperative-plus-cancel"

            async def stream(self, request):
                try:
                    (target / "work.txt").write_text("saved on cooperative stop")
                    yield ModelStreamEvent.text_delta("first")
                    yield ModelStreamEvent.text_delta("second")
                    yield ModelStreamEvent.completed()
                finally:
                    closing_started.set()
                    await release_close.wait()
                    close_finished.set()

        environment = Environment(
            EnvironmentSpec(name="local"),
            workspace=LocalWorkspace(source, workspace_id="source"),
            binding=SyncBinding(target_workspace=LocalWorkspace(target, workspace_id="target")),
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_environment(environment, default=True)
        app.register_provider(Provider(), default=True)
        app.register_agent(AgentSpec(name="test", model="test"))

        async def drive():
            return [
                event
                async for event in app.run(
                    RunRequest(
                        session_id="coop-cancel",
                        agent_name="test",
                        messages=[Message.text("user", "run")],
                    )
                )
            ]

        task = asyncio.create_task(drive())
        try:
            await asyncio.wait_for(at_second_delta.wait(), 10)
            receipt = [
                event
                async for event in app.interrupt_session(
                    InterruptSessionRequest(session_id="coop-cancel", reason="stop")
                )
            ]
            stream_events = await asyncio.wait_for(task, 10)
            await asyncio.wait_for(close_finished.wait(), 5)
            await asyncio.gather(*cancel_tasks)
        finally:
            interrupt_persisted.set()
            closing_started.set()
            release_close.set()
            for cancel_task in cancel_tasks:
                cancel_task.cancel()
            task.cancel()
            await asyncio.gather(task, *cancel_tasks, return_exceptions=True)

        assert cancel_delivered.is_set()
        assert receipt[-1].type is EventType.SESSION_INTERRUPTED
        assert any(event.type is EventType.SESSION_INTERRUPTED for event in stream_events)
        persisted = await store.load("coop-cancel")
        assert persisted is not None
        assert persisted.status is SessionStatus.INTERRUPTED
        events = await store.load_events("coop-cancel")
        interrupted = next(event for event in events if event.type is EventType.SESSION_INTERRUPTED)
        (failure,) = interrupted.payload["provider_cancellation_failures"]
        assert failure["phase"] == "provider_stream_cleanup"
        assert (source / "work.txt").read_text() == "saved on cooperative stop"

    asyncio.run(scenario())


def test_stop_between_deltas_retains_provider_close_failure_diagnostics(monkeypatch):
    async def scenario():
        store = InMemorySessionStore()
        original_load_state = store.load_state
        original_poll = StreamInterruptPoll.raise_if_interrupted
        hold_status_read = False
        poll_task: asyncio.Task[object] | None = None
        status_read_open = asyncio.Event()
        release_status_read = asyncio.Event()
        poll_count = 0

        async def load_state(session_id: str):
            nonlocal hold_status_read
            if hold_status_read and asyncio.current_task() is poll_task:
                hold_status_read = False
                status_read_open.set()
                await release_status_read.wait()
            return await original_load_state(session_id)

        async def poll(self):
            nonlocal poll_count, hold_status_read, poll_task
            poll_count += 1
            if poll_count == 2:
                self._last_poll = 0.0
                poll_task = asyncio.current_task()
                hold_status_read = True
            return await original_poll(self)

        monkeypatch.setattr(store, "load_state", load_state)
        monkeypatch.setattr(StreamInterruptPoll, "raise_if_interrupted", poll)

        class Provider(ModelProvider):
            name = "delta-stop-close-failure"

            async def stream(self, request):
                try:
                    yield ModelStreamEvent.text_delta("first")
                    yield ModelStreamEvent.text_delta("second")
                    yield ModelStreamEvent.completed()
                finally:
                    raise RuntimeError("private provider close failure")

        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(Provider(), default=True)
        app.register_agent(AgentSpec(name="test", model="test"))

        async def drive():
            return [
                event
                async for event in app.run(
                    RunRequest(
                        session_id="delta-stop-close-fail",
                        agent_name="test",
                        messages=[Message.text("user", "run")],
                    )
                )
            ]

        run_task = asyncio.create_task(drive())
        try:
            await asyncio.wait_for(status_read_open.wait(), 10)
            receipt = [
                event
                async for event in app.interrupt_session(
                    InterruptSessionRequest(session_id="delta-stop-close-fail", reason="stop")
                )
            ]
            await asyncio.wait_for(run_task, 10)
        finally:
            release_status_read.set()
            run_task.cancel()
            await asyncio.gather(run_task, return_exceptions=True)

        assert receipt[-1].type is EventType.SESSION_INTERRUPTED
        persisted = await store.load("delta-stop-close-fail")
        assert persisted is not None
        assert persisted.status is SessionStatus.INTERRUPTED
        events = await store.load_events("delta-stop-close-fail")
        interrupted = next(event for event in events if event.type is EventType.SESSION_INTERRUPTED)
        (failure,) = interrupted.payload["provider_cancellation_failures"]
        assert failure["phase"] == "provider_stream_cleanup"
        assert failure["error_type"] == "ProviderStreamCleanupError"
        assert "private provider" not in str(interrupted.payload)

    asyncio.run(scenario())


def test_coalescing_keeps_exception_group_on_non_cancellation_close_failure():
    async def scenario():
        ready = asyncio.Event()

        async def source():
            try:
                yield ModelStreamEvent.text_delta("first")
                yield ModelStreamEvent.text_delta("second")
            finally:
                raise RuntimeError("close failed")

        async def before_accept():
            if not ready.is_set():
                return
            await asyncio.Event().wait()

        async def consume():
            stream = buffering.coalesce_model_stream_deltas(source(), before_accept=before_accept)
            assert (await anext(stream)).delta == "first"
            ready.set()
            await anext(stream)

        task = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(ready.wait(), 10)
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(BaseExceptionGroup) as exc_info:
                await asyncio.wait_for(task, 10)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        assert exc_info.value.message == "Model stream buffering and cleanup both failed."
        assert len(exc_info.value.exceptions) == 2
        assert isinstance(exc_info.value.exceptions[0], asyncio.CancelledError)
        assert isinstance(exc_info.value.exceptions[1], RuntimeError)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "case", ["primary_cancelled", "primary_interrupt", "primary_self", "unowned"]
)
def test_coalescing_does_not_merge_provider_self_cancellation(case):
    async def scenario():
        ready = asyncio.Event()

        async def source():
            try:
                yield ModelStreamEvent.text_delta("first")
                yield ModelStreamEvent.text_delta("second")
            finally:
                if case in {"primary_cancelled", "primary_interrupt"}:
                    raise _ProviderStreamSelfCancellation()
                if case == "primary_self":
                    raise credential_safe_provider_cancellation(
                        "Provider operation cancelled",
                        preserve_empty_artifacts=False,
                    )
                raise asyncio.CancelledError("unowned close cancel")

        async def before_accept():
            if not ready.is_set():
                return
            if case == "primary_cancelled":
                await asyncio.Event().wait()
            elif case == "primary_interrupt":
                raise SessionInterruptedByRequest("self-cancel")
            elif case == "primary_self":
                raise _ProviderStreamSelfCancellation()
            elif case == "unowned":
                raise asyncio.CancelledError("unowned primary cancel")

        async def consume():
            stream = buffering.coalesce_model_stream_deltas(source(), before_accept=before_accept)
            assert (await anext(stream)).delta == "first"
            ready.set()
            await anext(stream)

        task = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(ready.wait(), 10)
            if case == "primary_cancelled":
                await asyncio.sleep(0)
                task.cancel()
            with pytest.raises(BaseExceptionGroup) as exc_info:
                await asyncio.wait_for(task, 10)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        assert exc_info.value.message == "Model stream buffering and cleanup both failed."
        assert len(exc_info.value.exceptions) == 2

    asyncio.run(scenario())


def test_merge_provider_cancellations_preserves_authenticated_diagnostics():
    deadline = ExecutionDeadline()
    primary = credential_safe_provider_cancellation(
        "Provider operation cancelled",
        preserve_empty_artifacts=False,
        stream_cleanup_cancelled_after_failure=True,
        provider_cancellation_failures=(
            {
                "phase": "model_stream",
                "error": "Model provider stream failed before cancellation.",
                "error_type": "ModelProviderStreamError",
            },
        ),
    )
    cleanup = credential_safe_provider_cancellation(
        "Provider stream cleanup cancelled",
        preserve_empty_artifacts=False,
        native_admission_deadline=deadline,
        provider_cancellation_failures=(
            {
                "phase": "provider_stream_cleanup",
                "error": "Provider stream cleanup did not complete normally.",
                "error_type": "ProviderStreamCleanupError",
            },
        ),
    )
    merged = merge_provider_cancellations(primary, cleanup)
    assert type(merged) is asyncio.CancelledError
    assert stream_cleanup_cancelled_after_provider_failure(merged) is True
    assert provider_cancellation_admission_deadline(merged) is deadline
    assert [entry["phase"] for entry in provider_cancellation_failures(merged)] == [
        "model_stream",
        "provider_stream_cleanup",
    ]


def test_stop_on_third_delta_flushes_buffered_tail_without_exception_group(monkeypatch):
    async def scenario():
        store = InMemorySessionStore()
        original_load_state = store.load_state
        original_poll = StreamInterruptPoll.raise_if_interrupted
        hold_status_read = False
        poll_task: asyncio.Task[object] | None = None
        status_read_open = asyncio.Event()
        release_status_read = asyncio.Event()
        poll_count = 0

        async def load_state(session_id: str):
            nonlocal hold_status_read
            if hold_status_read and asyncio.current_task() is poll_task:
                hold_status_read = False
                status_read_open.set()
                await release_status_read.wait()
            return await original_load_state(session_id)

        async def poll(self):
            nonlocal poll_count, hold_status_read, poll_task
            poll_count += 1
            if poll_count == 3:
                self._last_poll = 0.0
                poll_task = asyncio.current_task()
                hold_status_read = True
            return await original_poll(self)

        monkeypatch.setattr(store, "load_state", load_state)
        monkeypatch.setattr(StreamInterruptPoll, "raise_if_interrupted", poll)

        class Provider(ModelProvider):
            name = "buffered-tail-stop"

            async def stream(self, request):
                yield ModelStreamEvent.text_delta("first")
                yield ModelStreamEvent.text_delta("second")
                yield ModelStreamEvent.text_delta("third")
                yield ModelStreamEvent.completed()

        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(Provider(), default=True)
        app.register_agent(AgentSpec(name="test", model="test"))

        async def drive():
            return [
                event
                async for event in app.run(
                    RunRequest(
                        session_id="buffered-tail-stop",
                        agent_name="test",
                        messages=[Message.text("user", "run")],
                    )
                )
            ]

        run_task = asyncio.create_task(drive())
        try:
            await asyncio.wait_for(status_read_open.wait(), 10)
            receipt = [
                event
                async for event in app.interrupt_session(
                    InterruptSessionRequest(session_id="buffered-tail-stop", reason="stop")
                )
            ]
            stream_events = await asyncio.wait_for(run_task, 10)
        finally:
            release_status_read.set()
            run_task.cancel()
            await asyncio.gather(run_task, return_exceptions=True)

        assert receipt[-1].type is EventType.SESSION_INTERRUPTED
        assert any(event.type is EventType.SESSION_INTERRUPTED for event in stream_events)
        events = await store.load_events("buffered-tail-stop")
        emitted_text = "".join(
            event.payload["delta"] for event in events if event.type is EventType.MODEL_TEXT_DELTA
        )
        assert emitted_text == "firstsecond"

    asyncio.run(scenario())
