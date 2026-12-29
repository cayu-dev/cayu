"""An external agent whose task was asked to stop: no further call, and an interrupted session."""

from __future__ import annotations

import asyncio
import json
import shlex
import socket
import sys
from contextlib import asynccontextmanager, nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from tests.core.test_no_model_call_after_task_cancellation import CallingProvider, Job, Work, _agent
from tests.external_agent_sdk import require_or_skip_vendor_sdk

import cayu.external_agents.recording as recording
from cayu import CayuApp, RunRequest, SessionStatus
from cayu.deadlines import ExecutionDeadline, execution_deadline_scope
from cayu.events import EventType
from cayu.external_agents import (
    CayuToolBridge,
    ClaudeAgentAdapter,
    CodexAgentAdapter,
    ExternalAgentError,
    ExternalAgentEvent,
    local_agent_launch,
    run_external_agent,
)
from cayu.external_agents.environment import join_cleanup
from cayu.external_agents.server import ExternalAgentGateway, ExternalModelRoute
from cayu.external_agents.tools import external_tool_scope
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCancellationSignal,
    TaskClaimLost,
    TaskQuery,
    TaskStatus,
    current_task_cancellation,
)
from cayu.tools.policy import AllowAllToolPolicy

# The CLI's own loop: one line for each model call, through the gateway when there is one.
_LOOP = """
import os, pathlib, sys, time, urllib.error, urllib.request
calls = pathlib.Path(os.environ["CALLS"])
for _ in range(400):
    with calls.open("a") as log:
        log.write("call\\n")
    if gateway := os.environ.get("GATEWAY"):
        request = urllib.request.Request(
            gateway + "/v1/responses",
            data=b'{"model": "test", "input": "go"}',
            headers={"authorization": "Bearer " + os.environ["TOKEN"]},
        )
        try:
            urllib.request.urlopen(request, timeout=20).read()
        except urllib.error.HTTPError:
            if os.environ["ON_REFUSAL"] == "exit":
                sys.exit(7)
    time.sleep(0.05)
"""


def _adapter(tmp_path, vendor, environment):
    """The vendor's adapter with a stand-in CLI that runs ``_LOOP`` before it answers."""

    require_or_skip_vendor_sdk(vendor)
    (tmp_path / "loop.py").write_text(_LOOP)
    fixture = Path(__file__).parents[1] / "fixtures/external_cli_exit.py"
    cli = tmp_path / vendor
    cli.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(fixture))} "$@"\n'
    )
    cli.chmod(0o755)
    launches = []

    @asynccontextmanager
    async def launch(context):
        launches.append(context.session_id)
        async with (
            environment(context) as extra,
            local_agent_launch(
                cli=str(cli),
                cwd=str(tmp_path),
                environment={
                    "CLI_EXIT": "0",
                    "CLI_WORK": str(tmp_path / "loop.py"),
                    "CALLS": str(tmp_path / "calls"),
                    **extra,
                },
            ) as prepared,
        ):
            yield prepared

    adapter = (ClaudeAgentAdapter if vendor == "claude" else CodexAgentAdapter)(
        model="test", launch=launch
    )
    return adapter, launches


@asynccontextmanager
async def _no_gateway(context):
    yield {}


@asynccontextmanager
async def _serving(gateway, answered=None):
    """The gateway behind a real socket, in a server that no task handler started."""

    surface = FastAPI()

    @surface.middleware("http")
    async def note_status(request, call_next):
        response = await call_next(request)
        if answered is not None:
            answered.append(response.status_code)
        return response

    surface.include_router(gateway.router)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(surface, log_level="warning"))
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            yield f"http://127.0.0.1:{listener.getsockname()[1]}"
        finally:
            server.should_exit = True
            await serving


class External:
    """A handler that runs one external agent and ignores how it ended."""

    def __init__(self, adapter, *, owned, before=None):
        self.adapter, self.owned, self.before = adapter, owned, before
        self.ended: list[BaseException] = []

    async def __call__(self, app, task, worker_id):
        if self.before is not None:
            await self.before()
        request = {"agent_name": "external", "messages": []}
        if self.owned:
            request |= {
                "task_id": task.id,
                "task_worker_id": worker_id,
                "task_lease_expires_at": task.lease_expires_at,
            }
        try:
            await run_external_agent(
                app,
                RunRequest(**request, execution_deadline=ExecutionDeadline.after(60)),
                self.adapter,
                prompt="go",
            )
        except ExternalAgentError as exc:
            self.ended.append(exc)


async def _assert_stopped(job, handler, done):
    """The task is cancelled, not failed or completed, and the session interrupted."""

    assert done.status is TaskStatus.CANCELLED and done.error == {"code": "stopped"}
    assert ["asked to stop" in str(exc) for exc in handler.ended] == [True]
    tasks = await job.store.list_tasks(TaskQuery())
    assert {task.status for task in tasks} == {TaskStatus.CANCELLED}
    assert len(tasks) == (1 if handler.owned else 2)
    (session_id,) = {task.session_id for task in tasks if task.session_id}
    assert (await job.app.session_store.load(session_id)).status is SessionStatus.INTERRUPTED
    (ended,) = await job.events(
        EventType.SESSION_INTERRUPTED,
        EventType.SESSION_FAILED,
        EventType.SESSION_COMPLETED,
        session_id=session_id,
    )
    assert ended.type is EventType.SESSION_INTERRUPTED
    assert ended.payload["reason"] == "task_cancellation_requested"


@pytest.mark.parametrize("owned", [True, False], ids=["its-own-task", "inside-another"])
@pytest.mark.parametrize("on_refusal", ["exit", "go-on"])
@pytest.mark.parametrize("vendor", ["claude", "codex"])
def test_the_gateway_refuses_the_next_model_call(tmp_path, vendor, on_refusal, owned):
    async def scenario():
        job = Job(InMemoryTaskStore())
        served, answered = [], []

        async def upstream(request):
            served.append(request.url.path)
            if len(served) == 1:
                await job.cancel()
            usage = {"input_tokens": 1, "output_tokens": 1}
            return httpx.Response(200, json={"model": "test", "usage": usage, "output": []})

        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
            gateway = ExternalAgentGateway(
                client=client,
                public_base_url="http://127.0.0.1",
                routes={"model": ExternalModelRoute("https://model.test", {}, ("/v1/responses",))},
            )
            async with _serving(gateway, answered) as address:

                @asynccontextmanager
                async def through_gateway(context):
                    async with gateway.grant(
                        context,
                        route="model",
                        models=frozenset({"test"}),
                        public_base_url=address,
                    ) as grant:
                        yield {
                            "GATEWAY": grant.model_base_url,
                            "TOKEN": grant.token,
                            "ON_REFUSAL": on_refusal,
                        }

                adapter, _ = _adapter(tmp_path, vendor, through_gateway)
                handler = External(adapter, owned=owned)
                done = await job.run(handler)
        # The call in flight was answered, and the next one never left the gateway.
        assert served == ["/v1/responses"]
        assert answered[:2] == [200, 403]
        await _assert_stopped(job, handler, done)

    asyncio.run(scenario())


async def _run_a_guest(job, stream, upstream=None, **worker):
    """One external agent that calls the gateway in this process, as ``stream(call)`` says."""

    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream or _never_called))
    async with client, httpx.AsyncClient(timeout=30) as guest:
        gateway = ExternalAgentGateway(
            client=client,
            public_base_url="http://127.0.0.1",
            routes={"model": ExternalModelRoute("https://model.test", {}, ("/v1/responses",))},
        )
        async with _serving(gateway) as address:

            class Adapter:
                name, provider_name, model = "guest", "test", "test"

                async def stream(self, context):
                    async with gateway.grant(
                        context, route="model", models=frozenset({"test"}), public_base_url=address
                    ) as grant:

                        async def call():
                            answer = await guest.post(
                                f"{grant.model_base_url}/v1/responses",
                                headers={"Authorization": f"Bearer {grant.token}"},
                                json={"model": "test", "input": "go"},
                            )
                            return answer.status_code

                        await stream(call)
                    yield ExternalAgentEvent("result", {"output": "done"}, "result")

            handler = External(Adapter(), owned=False)
            done = await job.run(handler, worker=worker)
    (session_id,) = {
        task.session_id for task in await job.store.list_tasks(TaskQuery()) if task.session_id
    }
    return handler, done, session_id


async def _never_called(request):
    raise AssertionError("A refused call reached the provider.")


def test_a_call_the_gateway_admitted_finishes_after_the_heartbeat(monkeypatch):
    async def scenario():
        job = Job(InMemoryTaskStore())
        looks, looked_twice = [], asyncio.Event()
        requested = recording._enclosing_task_cancellation_requested

        def looking():
            if found := requested():
                looks.append(found)
                if len(looks) == 2:
                    looked_twice.set()
            return found

        monkeypatch.setattr(recording, "_enclosing_task_cancellation_requested", looking)
        answers = []

        async def upstream(request):
            # The observer knows of the cancel, and looks again, while this call is out.
            await job.cancel()
            await looked_twice.wait()
            usage = {"input_tokens": 3, "output_tokens": 4}
            return httpx.Response(200, json={"model": "test", "usage": usage, "output": []})

        async def stream(call):
            answers.append(await call())

        handler, done, session_id = await _run_a_guest(
            job, stream, upstream, lease_seconds=60, interrupt_on_cancel=False
        )
        assert answers == [200]
        await _assert_stopped(job, handler, done)
        (paid,) = await job.events(EventType.MODEL_COMPLETED, session_id=session_id)
        usage = paid.payload["usage"]
        assert (usage["input_tokens"], usage["output_tokens"]) == (3, 4)

    asyncio.run(scenario())


@pytest.mark.parametrize("looks_every_turn", [False, True])
def test_the_time_limit_interrupts_an_external_agent_once(monkeypatch, looks_every_turn):
    async def scenario():
        if looks_every_turn:
            # Also between the limit and the turn in which its cancellation reaches the run.
            sleep = asyncio.sleep
            monkeypatch.setattr(asyncio, "sleep", lambda delay: sleep(0 if delay == 0.1 else delay))
        job = Job(InMemoryTaskStore())
        interrupts = []

        async def stream(call):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                interrupts.append(True)
                try:
                    # Cleanup that outlasts several looks of the observer.
                    await asyncio.sleep(0.5)
                except asyncio.CancelledError:
                    interrupts.append(True)
                raise

        _, done, session_id = await _run_a_guest(
            job, stream, execution_timeout_s=0.5, execution_grace_s=0
        )
        assert interrupts == [True]
        assert done.status is TaskStatus.FAILED
        assert done.error["error"] == "ExecutionDeadlineExceeded"
        session = await job.app.session_store.load(session_id)
        assert session.status is SessionStatus.INTERRUPTED
        (ended,) = await job.events(EventType.SESSION_INTERRUPTED, session_id=session_id)
        assert ended.payload.get("reason") != "task_cancellation_requested"

    asyncio.run(scenario())


def test_a_result_after_a_refusal_is_not_a_success(monkeypatch):
    async def scenario():
        # The observer never looks in time, so only the commit can tell.
        monkeypatch.setattr(recording, "cancel_run_once", lambda *args, **options: None)
        job = Job(InMemoryTaskStore())
        answers = []

        async def stream(call):
            await job.cancel()
            answers.append(await call())

        handler, done, _ = await _run_a_guest(job, stream)
        assert answers == [403]
        await _assert_stopped(job, handler, done)

    asyncio.run(scenario())


def test_a_result_committed_before_the_stop_stays(monkeypatch):
    async def scenario():
        job = Job(InMemoryTaskStore())
        sessions = job.app.session_store
        transition = sessions.transition_status

        async def stop_after_the_commit(session_id, **fields):
            session = await transition(session_id, **fields)
            if fields["to_status"] is SessionStatus.COMPLETED:
                await job.cancel()
                current_task_cancellation().request()
            return session

        monkeypatch.setattr(sessions, "transition_status", stop_after_the_commit)

        async def stream(call):
            pass

        handler, done, session_id = await _run_a_guest(job, stream)
        assert handler.ended == [] and done.status is TaskStatus.CANCELLED
        assert (await sessions.load(session_id)).status is SessionStatus.COMPLETED
        assert len(await job.events(EventType.SESSION_COMPLETED, session_id=session_id)) == 1
        (own,) = [t for t in await job.store.list_tasks(TaskQuery()) if t.session_id]
        assert own.status is TaskStatus.COMPLETED

    asyncio.run(scenario())


@pytest.mark.parametrize("interrupt_on_cancel", [True, False])
@pytest.mark.parametrize("vendor", ["claude", "codex"])
def test_a_cli_with_calls_of_its_own_is_stopped(tmp_path, vendor, interrupt_on_cancel):
    async def scenario():
        job = Job(InMemoryTaskStore())
        adapter, _ = _adapter(tmp_path, vendor, _no_gateway)
        calls = tmp_path / "calls"

        async def cancel_once_it_calls():
            while not calls.exists():
                await asyncio.sleep(0.02)
            await job.cancel()

        async def start_cancelling():
            cancelling.append(asyncio.create_task(cancel_once_it_calls()))

        cancelling = []
        handler = External(adapter, owned=False, before=start_cancelling)
        done = await job.run(
            handler, worker={"lease_seconds": 3, "interrupt_on_cancel": interrupt_on_cancel}
        )
        await cancelling[0]
        # The CLI is gone, so nothing writes any more.
        made = calls.read_text()
        await asyncio.sleep(0.3)
        assert calls.read_text() == made and made.count("call") < 400
        assert done.status is TaskStatus.CANCELLED
        assert len(handler.ended) == 1
        (session,) = [
            await job.app.session_store.load(task.session_id)
            for task in await job.store.list_tasks(TaskQuery())
            if task.session_id
        ]
        assert session.status is SessionStatus.INTERRUPTED
        if not interrupt_on_cancel:
            await _assert_stopped(job, handler, done)

    asyncio.run(scenario())


@pytest.mark.parametrize("owned", [True, False], ids=["its-own-task", "inside-another"])
def test_a_cli_is_not_launched_after_the_cancel(tmp_path, owned):
    async def scenario():
        job = Job(InMemoryTaskStore())
        adapter, launches = _adapter(tmp_path, "claude", _no_gateway)
        handler = External(adapter, owned=owned, before=job.cancel)
        done = await job.run(handler)
        assert launches == [] and not (tmp_path / "calls").exists()
        await _assert_stopped(job, handler, done)

    asyncio.run(scenario())


def test_a_native_tool_the_cli_calls_starts_no_model_call_either(tmp_path):
    """The tool runs in the gateway's request, and still belongs to the handler's task."""

    async def scenario():
        job = Job(InMemoryTaskStore())
        provider = CallingProvider(None)
        _agent(job, provider, name="helper")

        async def ask_a_helper(ctx):
            await job.cancel()
            await ctx.agents.run("helper", "go")

        bridge = CayuToolBridge(
            job.app, name="native", tools=[Work(ask_a_helper)], policy=AllowAllToolPolicy()
        )

        async with httpx.AsyncClient() as client:
            gateway = ExternalAgentGateway(
                client=client,
                public_base_url="http://127.0.0.1",
                routes={"model": ExternalModelRoute("https://model.test", {}, ("/v1/responses",))},
            )
            async with _serving(gateway) as address, httpx.AsyncClient(timeout=30) as guest:

                class Adapter:
                    name, provider_name, model = "guest", "test", "test"

                    async def stream(self, context):
                        async with (
                            external_tool_scope(
                                bridge,
                                session_id=context.session_id,
                                execution_deadline=context.execution_deadline,
                            ) as endpoint,
                            gateway.grant(
                                context,
                                route="model",
                                models=frozenset({"test"}),
                                tools=endpoint,
                                public_base_url=address,
                            ) as grant,
                        ):
                            call = {
                                "jsonrpc": "2.0",
                                "id": 1,
                                "method": "tools/call",
                                "params": {"name": "work", "arguments": {}},
                            }
                            await guest.post(
                                grant.mcp_url,
                                headers={"Authorization": f"Bearer {grant.token}"},
                                content=json.dumps(call),
                            )
                        yield ExternalAgentEvent("result", {"output": "done"}, "result")

                handler = External(Adapter(), owned=False)
                done = await job.run(handler)
        assert provider.calls == []
        await _assert_stopped(job, handler, done)

    asyncio.run(scenario())


_OUTER_LIMIT_S = 10
_INNER_LIMIT_S = 25


async def _in_a_wait_for(run):
    return await asyncio.wait_for(run, 300)


async def _in_a_task_group(run):
    async with asyncio.TaskGroup() as group:
        task = group.create_task(run)
    return task.result()


async def _with_a_deadline(run):
    async with execution_deadline_scope(ExecutionDeadline.after(_INNER_LIMIT_S)):
        return await run


async def _with_a_timeout(run):
    async with asyncio.timeout(_INNER_LIMIT_S):
        return await run


async def _with_a_limited_wait(run):
    return await asyncio.wait_for(run, _INNER_LIMIT_S)


async def _with_a_cancel(run):
    task = asyncio.create_task(run)
    await asyncio.wait({task}, timeout=_INNER_LIMIT_S)
    task.cancel()
    return await task


def _shielded(inner):
    async def wrap(run):
        child = asyncio.create_task(inner(run))
        try:
            return await asyncio.shield(child)
        finally:
            await asyncio.wait({child})

    return wrap


def _advanceable_clock(monkeypatch):
    """Move loop and deadline clocks forward on demand without freezing real time."""

    loop = asyncio.get_running_loop()
    real_time = loop.time
    ahead = 0.0

    def now():
        return real_time() + ahead

    def advance(seconds: float) -> None:
        nonlocal ahead
        ahead += seconds
        loop.call_soon(lambda: None)

    monkeypatch.setattr(loop, "time", now)
    monkeypatch.setattr("cayu.deadlines.time", SimpleNamespace(monotonic=now))
    monkeypatch.setattr(
        "cayu.deadlines.datetime",
        SimpleNamespace(now=lambda tz=UTC: datetime.now(tz) + timedelta(seconds=ahead)),
    )
    return advance


async def _stopped_in_a_wrapper(monkeypatch, wrap, stop, cleanup_s, *, cut_inner: bool = False):
    """What the run saw when its observer looks between the signal and the cancellation."""

    loop = asyncio.get_running_loop()
    advance = _advanceable_clock(monkeypatch)
    sleep, run, looked = (
        asyncio.sleep,
        run_external_agent,
        recording._enclosing_task_cancellation_requested,
    )
    job, seen = Job(InMemoryTaskStore()), []

    async def refused(*args, **options):
        raise TaskClaimLost("The task went to another worker.")

    def looking():
        if (found := looked()) and "looked" not in seen:
            seen.append("looked")
        return found

    # In every turn, up to the first look that finds the signal.
    monkeypatch.setattr(
        asyncio, "sleep", lambda delay: sleep(0 if delay == 0.1 and "looked" not in seen else delay)
    )
    monkeypatch.setattr(recording, "_enclosing_task_cancellation_requested", looking)
    monkeypatch.setitem(globals(), "run_external_agent", lambda *a, **k: wrap(run(*a, **k)))

    async def stream(call):
        if stop == "time limit":
            advance(_OUTER_LIMIT_S + 0.5)
        elif stop == "lost worker":
            monkeypatch.setattr(job.store, "heartbeat", refused)
            advance(1.5)
        elif stop == "cancelled task":
            await job.cancel()
            advance(1.5)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            seen.append("interrupted")
            if cut_inner:
                remaining = (
                    _INNER_LIMIT_S - _OUTER_LIMIT_S + 0.5
                    if stop == "time limit"
                    else _INNER_LIMIT_S + 0.5
                )
                loop.call_soon(advance, remaining)
            try:
                if cleanup_s is None:
                    await asyncio.Event().wait()
                else:
                    await sleep(cleanup_s)
                seen.append("cleaned up")
            except asyncio.CancelledError:
                seen.append("cut short")
            raise

    worker = {
        "time limit": {"execution_timeout_s": _OUTER_LIMIT_S, "execution_grace_s": 0},
        "lost worker": {"lease_seconds": 60},
        "cancelled task": {"lease_seconds": 60, "execution_grace_s": 0.3},
    }[stop]
    lost = pytest.raises(TaskClaimLost) if stop == "lost worker" else nullcontext()
    async with asyncio.timeout(90):
        with lost:
            await _run_a_guest(job, stream, **worker)
    return seen


@pytest.mark.parametrize("wrap", [_in_a_wait_for, _in_a_task_group])
@pytest.mark.parametrize("stop", ["time limit", "lost worker"])
def test_a_wrapped_run_hears_of_one_stop_once(monkeypatch, wrap, stop):
    seen = asyncio.run(_stopped_in_a_wrapper(monkeypatch, wrap, stop, 0.3))
    assert seen == ["looked", "interrupted", "cleaned up"]


@pytest.mark.parametrize("wrap", [_in_a_wait_for, _in_a_task_group])
def test_the_grace_of_a_cancelled_task_ends_a_cleanup_that_hangs(monkeypatch, wrap):
    # It is signalled first, and its handler cancelled only after its grace.
    seen = asyncio.run(_stopped_in_a_wrapper(monkeypatch, wrap, "cancelled task", None))
    assert seen == ["looked", "interrupted", "cut short"]


@pytest.mark.parametrize(
    "inner", [_with_a_deadline, _with_a_timeout, _with_a_limited_wait, _with_a_cancel]
)
@pytest.mark.parametrize("stop", ["time limit", "lost worker"])
def test_a_shielded_run_hears_of_whatever_its_caller_sends(monkeypatch, inner, stop):
    """The observer stops it. Any cancellation after that is another one, and gets through."""

    seen = asyncio.run(
        _stopped_in_a_wrapper(monkeypatch, _shielded(inner), stop, None, cut_inner=True)
    )
    assert seen == ["looked", "interrupted", "cut short"]


@pytest.mark.parametrize("caller_cancels_too", [False, True])
def test_the_stop_of_a_run_does_not_reach_its_caller(monkeypatch, caller_cancels_too):
    """The observer's stop lands while the adapter still cleans up after the CLI's end."""

    async def scenario():
        app = CayuApp(task_store=InMemoryTaskStore(), enable_logging=False)
        stopped = asyncio.Event()
        deliver = recording.cancel_run_once

        def observed(*args, **options):
            deliver(*args, **options)
            stopped.set()

        monkeypatch.setattr(recording, "cancel_run_once", observed)

        class Adapter:
            name, provider_name, model = "ended", "test", "test"

            async def stream(self, context):
                async def clean_up():
                    await stopped.wait()
                    if caller_cancels_too:
                        caller.cancel("the caller's own")

                signal.request()
                try:
                    raise ExternalAgentError("The CLI ended.")
                    yield
                finally:
                    await join_cleanup(clean_up())

        async def run():
            with signal.bind():
                try:
                    await run_external_agent(
                        app,
                        RunRequest(
                            agent_name="external",
                            messages=[],
                            execution_deadline=ExecutionDeadline.after(30),
                        ),
                        Adapter(),
                        prompt="go",
                    )
                except ExternalAgentError as exc:
                    # Nothing is left over for the caller's next step.
                    await asyncio.sleep(0)
                    return str(exc), asyncio.current_task().cancelling()

        signal = TaskCancellationSignal()
        caller = asyncio.create_task(run())
        async with asyncio.timeout(30):
            if caller_cancels_too:
                with pytest.raises(asyncio.CancelledError):
                    await caller
            else:
                said, cancelling = await caller
                assert "asked to stop" in said and cancelling == 0
        (task,) = await app.task_store.list_tasks(TaskQuery())
        assert task.status is TaskStatus.CANCELLED
        session = await app.session_store.load(task.session_id)
        assert session.status is SessionStatus.INTERRUPTED
        await app.aclose()

    asyncio.run(scenario())
