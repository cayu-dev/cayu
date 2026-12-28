"""Credential-free native child deadlines over an owned loopback HTTP stream."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from tests.core.test_workflow_failure_evidence import Verifiers
from tests.lost_worker_lease import LoopTime

import cayu.deadlines as deadlines_module
import cayu.providers._credential_boundary as credential_boundary
import cayu.providers._http as provider_http
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.deadlines import ExecutionDeadline
from cayu.events import EventType
from cayu.providers.chat_completions import ChatCompletionsProvider
from cayu.providers.deadlines import ProviderDeadlineKind, ProviderStreamDeadlineController
from cayu.sessions.event_queries import EventQuery
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.workflows.models import StepError
from cayu.workflows.workflow import StepRunOptions, parallel, step


class DeadlineEndpoint:
    def __init__(self, *, output: bool) -> None:
        self.output = output
        self.requests: list[str] = []
        self.handlers: set[asyncio.Task] = set()
        self.errors: list[BaseException] = []
        self.first_frames = asyncio.Event()
        self.closed = asyncio.Event()
        self.expected_slow = 1
        self.slow_frames = 0
        self.slow_closed = 0

    async def __aenter__(self):
        self.server = await asyncio.start_server(self.handle, "127.0.0.1", 0)
        self.base_url = f"http://127.0.0.1:{self.server.sockets[0].getsockname()[1]}/v1"
        return self

    async def __aexit__(self, *args):
        self.server.close()
        await self.server.wait_closed()
        if self.handlers:
            await asyncio.wait_for(asyncio.gather(*self.handlers), 5)

    async def handle(self, reader, writer):
        task = asyncio.current_task()
        self.handlers.add(task)
        slow = False
        try:
            headers = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1").split("\r\n")
            length = next(
                int(line.partition(":")[2])
                for line in headers
                if line.lower().startswith("content-length:")
            )
            request = json.loads(await reader.readexactly(length))
            model = request["model"]
            self.requests.append(model)
            slow = model == "slow"
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            )

            async def send(payload):
                writer.write(f"{len(payload):X}\r\n".encode() + payload + b"\r\n")
                await writer.drain()

            if not slow:
                # Keep the surviving sibling active until deadline cancellation
                # has closed the slow response's socket.
                await self.closed.wait()
            if self.output or not slow:
                payload = {
                    "id": f"completion-{len(self.requests)}",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "partial" if slow else "sibling result"},
                            "finish_reason": None if slow else "stop",
                        }
                    ],
                }
                await send(f"data: {json.dumps(payload)}\n\n".encode())
            else:
                await send(b": response accepted, no semantic output\n\n")
            if slow:
                self.slow_frames += 1
                if self.slow_frames == self.expected_slow:
                    self.first_frames.set()
                # A client EOF proves this local response socket was released.
                assert await reader.read(1) == b""
            else:
                await send(b"data: [DONE]\n\n")
                writer.write(b"0\r\n\r\n")
                await writer.drain()
        except BaseException as error:
            self.errors.append(error)
        finally:
            writer.close()
            await writer.wait_closed()
            if slow:
                self.slow_closed += 1
                if self.slow_closed == self.expected_slow:
                    self.closed.set()
            self.handlers.remove(task)


def _watch_body_reads(monkeypatch) -> list[object]:
    """The provider streams whose open response is being read at this moment."""
    opened: list[object] = []
    reading: list[object] = []
    wait_for = ProviderStreamDeadlineController.wait_for

    async def watched(self, awaitable, *, kinds, **options):
        if ProviderDeadlineKind.TRANSPORT_IDLE not in kinds:
            return await wait_for(self, awaitable, kinds=kinds, **options)
        if self not in opened:
            # A stream's first wait connects and ends with the response headers.
            result = await wait_for(self, awaitable, kinds=kinds, **options)
            opened.append(self)
            return result
        reading.append(self)
        try:
            return await wait_for(self, awaitable, kinds=kinds, **options)
        finally:
            reading.remove(self)

    monkeypatch.setattr(ProviderStreamDeadlineController, "wait_for", watched)
    return reading


def _let_a_slow_close_finish(monkeypatch) -> None:
    """Give a cancelled response the longest time to close that the helper accepts.

    Usually the response has 50 ms and the stream around it 100, and a busy
    machine needs more; the close is then reported as pending, which is right,
    but not what this test is about.
    """
    aclosing = credential_boundary.aclosing_provider_stream

    def patient(source, *, cancellation_grace_s=0.0, **options):
        return aclosing(source, cancellation_grace_s=1 if cancellation_grace_s else 0, **options)

    monkeypatch.setattr(credential_boundary, "aclosing_provider_stream", patient)
    monkeypatch.setattr(provider_http, "aclosing_provider_stream", patient)


@pytest.mark.parametrize("output", [False, True])
@pytest.mark.parametrize("both_expire", [False, True])
def test_native_http_child_deadlines_preserve_terminal_and_sibling(
    tmp_path, output, both_expire, monkeypatch
):
    async def scenario():
        loop = asyncio.get_running_loop()
        # Deadlines take their time from the loop and from this clock.
        loop_time = LoopTime()
        monkeypatch.setattr(deadlines_module, "time", SimpleNamespace(monotonic=loop.time))
        body_reads = _watch_body_reads(monkeypatch)
        _let_a_slow_close_finish(monkeypatch)
        errors = []
        loop.set_exception_handler(lambda _loop, context: errors.append(context))
        path = tmp_path / "native-http-deadline.sqlite"
        store = SQLiteSessionStore(path)
        async with DeadlineEndpoint(output=output) as endpoint:
            endpoint.expected_slow = 2 if both_expire else 1
            provider = ChatCompletionsProvider(
                api_key="local-contract-key",
                base_url=endpoint.base_url,
                allow_http=True,
                stream_include_usage=False,
            )
            app = CayuApp(enable_logging=False, session_store=store)
            app.register_provider(provider, default=True)
            for model in ("fast", "slow"):
                app.register_agent(AgentSpec(name=model, model=model))
            ctx = Verifiers(app).context("http-deadlines")
            await ctx.start()
            deadlines = [
                ExecutionDeadline.after(30 if both_expire or i == 1 else None, scope=f"child-{i}")
                for i in range(2)
            ]
            result_task = asyncio.create_task(
                parallel(
                    [
                        step(
                            ctx,
                            agent="slow" if both_expire or i == 1 else "fast",
                            step_id=f"child-{i}",
                            prompt="local check",
                            run_options=StepRunOptions(execution_deadline=deadlines[i]),
                        )
                        for i in range(2)
                    ]
                )
            )
            try:
                # Dispatch is attested by parsed requests and drained first frames,
                # not inferred from elapsed time or an unentered provider coroutine.
                await asyncio.wait_for(endpoint.first_frames.wait(), 30)
                if output:
                    # The client must have taken the partial answer in as well.
                    async with asyncio.timeout(30):
                        while (
                            len(
                                {
                                    record.event.session_id
                                    for record in await store.query_events(
                                        EventQuery(event_type=EventType.MODEL_TEXT_DELTA)
                                    )
                                }
                            )
                            < endpoint.expected_slow
                        ):
                            await asyncio.sleep(0.01)
                # A deadline that falls between two reads closes a response that
                # nobody is reading, and that close is rightly reported as pending.
                # This test is about a read in flight, so both children must be in one;
                # one that still connects would run out of its connect timeout instead.
                async with asyncio.timeout(30):
                    while len(body_reads) < 2:
                        await asyncio.sleep(0.01)
                # Only now: a slow start must not use the deadlines up.
                loop_time.advance(30)
                result = await asyncio.wait_for(result_task, 30)
                await asyncio.wait_for(endpoint.closed.wait(), 30)
                assert len(result.failures) == endpoint.expected_slow
                assert len(result.successes) == (0 if both_expire else 1)
                if result.successes:
                    assert result.successes[0].text == "sibling result"
                terminals = {}
                for failure in result.failures:
                    evidence = failure.evidence
                    assert evidence.classification == "deadline"
                    assert evidence.deadline_phase == "in_flight"
                    expected = deadlines[int(failure.step_id[-1])]
                    assert evidence.deadline.expires_at == expected.expires_at
                    assert evidence.deadline.scope == expected.scope
                    assert evidence.deadline.source == expected.source
                    assert evidence.session_id == failure.session_id
                    assert evidence.run_epoch is not None
                    assert evidence.terminal_event_id is not None
                    assert evidence.settlement == "unknown"
                    assert not evidence.secondary_failures
                    events = await store.load_events(failure.session_id)
                    assert any(e.type == EventType.MODEL_TEXT_DELTA for e in events) is output
                    terminal = next(e for e in events if e.id == evidence.terminal_event_id)
                    assert not terminal.payload.get("provider_cancellation_failures")
                    terminals[failure.session_id] = terminal
                assert len(endpoint.requests) == 2
                await store.close()
                store = SQLiteSessionStore(path)
                replay_app = CayuApp(enable_logging=False, session_store=store)
                replay_app.register_provider(provider, default=True)
                replay_app.register_agent(AgentSpec(name="slow", model="slow"))
                replay_ctx = Verifiers(replay_app).context("http-deadlines")
                await replay_ctx.start()
                for failure in result.failures:
                    with pytest.raises(StepError) as raised:
                        await step(
                            replay_ctx, agent="slow", step_id=failure.step_id, prompt="check"
                        )
                    for field in (
                        "classification",
                        "deadline_phase",
                        "session_id",
                        "run_epoch",
                        "terminal_event_id",
                        "secondary_failures",
                        "settlement",
                    ):
                        assert getattr(raised.value.evidence, field) == getattr(
                            failure.evidence, field
                        )
                    assert (
                        raised.value.evidence.deadline.model_dump()
                        == failure.evidence.deadline.model_dump()
                    )
                    terminal = terminals[failure.session_id]
                    assert terminal in await store.load_events(failure.session_id)
                assert len(endpoint.requests) == 2
            finally:
                if not result_task.done():
                    result_task.cancel()
                    await asyncio.gather(result_task, return_exceptions=True)
                await provider.aclose()
                await store.close()
            assert endpoint.errors == []
        await loop.shutdown_asyncgens()
        await asyncio.sleep(0)
        assert endpoint.handlers == set()
        assert errors == []

    asyncio.run(scenario())
