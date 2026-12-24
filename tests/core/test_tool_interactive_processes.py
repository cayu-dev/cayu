"""A tool runs an external agent through ``ctx.runner``, and it ends with the tool call."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from tests.core._workload_secret_support import FakeProvider, collect_events
from tests.core.test_external_agents import request as external_request
from tests.core.test_external_runner_launch import _LocalCapability, _run_shim, _Runner
from tests.egress.test_egress_interactive_processes import _Capability, _managed, _Process

from cayu._workspace_mutation import WorkspaceMutationProcessFence
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.configuration import CayuConfig, ToolExecutionConfig
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.events import EventType
from cayu.external_agents import run_external_agent, runner_agent_launch
from cayu.external_agents.base import ExternalAgentEvent
from cayu.messages import Message
from cayu.providers.base import ModelStreamEvent
from cayu.runners import ExecCommand, RunnerExecutionError, RunnerInteractiveProcessCapability
from cayu.runners._cleanup import runner_cancellation_failure
from cayu.runtime._tool_execution import run_tool
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.requests import RunRequest
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tools._redaction import InvocationRedactorSnapshot
from cayu.tools._resources import InvocationWorkspaceMutationOwner
from cayu.tools._runner import InvocationRunnerHandle
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.vaults.redaction import SecretRedactor

_VIRTUAL_CREDENTIAL = "cayu_vc_presented"
_SLEEP = ExecCommand.process(sys.executable, "-c", "import time\ntime.sleep(60)\n")


def _handle(tmp_path: Path, capability: RunnerInteractiveProcessCapability | None, **options: Any):
    return InvocationRunnerHandle(
        _Runner(tmp_path, capability),
        redactor_snapshot_provider=lambda: InvocationRedactorSnapshot(
            revision=0, redactor=SecretRedactor()
        ),
        **options,
    )


class _BodyTool(Tool):
    spec = ToolSpec(
        name="run_cli",
        description="Run a CLI in the session's sandbox.",
        input_schema={"type": "object", "properties": {}},
    )

    def __init__(self, body) -> None:
        self.body = body

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        return ToolResult(content=await self.body(ctx))


async def _call(body, runner: InvocationRunnerHandle, **options: Any):
    return await run_tool(
        tool=_BodyTool(body),
        effect=ToolEffect.EXTERNAL,
        ctx=ToolContext(session_id="session", agent_name="agent", runner=runner),
        arguments={},
        redactor=SecretRedactor,
        **options,
    )


def _app(tmp_path: Path, capability, body, *, tool_timeout: float | None = None):
    provider = FakeProvider(
        [
            [
                ModelStreamEvent.tool_call(id="call-cli", name="run_cli", arguments={}),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [
                ModelStreamEvent.text_delta("done"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
        ]
    )
    app = CayuApp(
        config=CayuConfig(tool_execution=ToolExecutionConfig(tool_timeout_seconds=tool_timeout)),
        session_store=InMemorySessionStore(),
        task_store=InMemoryTaskStore(),
        enable_logging=False,
    )
    app.register_provider(provider, default=True)
    app.register_environment(
        Environment(EnvironmentSpec(name="sandbox"), runner=_Runner(tmp_path, capability)),
        default=True,
    )
    app.register_agent(AgentSpec(name="assistant", model="fake-model"), tools=[_BodyTool(body)])
    return app


def _run_request() -> RunRequest:
    return RunRequest(agent_name="assistant", messages=[Message.text("user", "go")])


def test_a_tool_runs_an_external_agent_without_publishing_virtual_credentials(
    tmp_path: Path,
) -> None:
    local = _LocalCapability()
    managed, dispatches = _managed(local)
    vendor_sessions: list[str] = []
    script = f"print('model said {_VIRTUAL_CREDENTIAL}')\n"

    class Adapter:
        name = provider_name = "scripted-external"
        model = "test"

        def __init__(self, runner) -> None:
            self.runner = runner

        async def stream(self, context):
            async with runner_agent_launch(
                runner=self.runner, cli=sys.executable, environment={}
            ) as launch:
                assert _VIRTUAL_CREDENTIAL in launch.secret_values
                code, stdout = await _run_shim(
                    launch, "-c", script, stdin=b"", protect_secret=context.protect_secret
                )
            assert code == 0 and _VIRTUAL_CREDENTIAL in stdout.decode()
            yield ExternalAgentEvent("text", {"text": stdout.decode()}, "text")
            yield ExternalAgentEvent("result", {"output": stdout.decode()}, "result")

    async def scenario() -> None:
        async def body(ctx: ToolContext) -> str:
            result = await run_external_agent(
                app, external_request(), Adapter(ctx.runner), prompt="go"
            )
            vendor_sessions.append(result.session_id)
            return f"ran: {result.output}"

        app = _app(tmp_path, managed.interactive_process_capability(), body)
        events = await collect_events(app, _run_request())
        [completed] = [event for event in events if event.type is EventType.TOOL_CALL_COMPLETED]
        assert "ran: model said" in json.dumps(completed.payload)
        published = [
            *(event.model_dump_json() for event in events),
            *(
                event.model_dump_json()
                for event in await app.session_store.load_events(*vendor_sessions)
            ),
        ]
        assert any("model said" in text for text in published)
        assert not any(_VIRTUAL_CREDENTIAL in text for text in published)

        # The start is recorded like a command, without the CLI's arguments.
        [started] = [event for event in events if event.type is EventType.RUNNER_EXEC_STARTED]
        [ended] = [event for event in events if event.type is EventType.RUNNER_EXEC_COMPLETED]
        assert started.payload["execution_id"] == ended.payload["execution_id"]
        assert ended.payload["exit_code"] == 0
        # The process gives only its code, so a timeout or a stop isn't ruled out.
        assert not {"timed_out", "cancelled"} & ended.payload.keys()
        assert ended.payload["command"] == {"kind": "process", "arguments_state": "unavailable"}
        await app.aclose()

    asyncio.run(scenario())
    assert local.processes[0].closed == 1
    # The managed runner's own dispatch settled too.
    assert not dispatches.active and len(dispatches.finished) == 1


def test_a_runner_without_interactive_processes_is_refused_clearly(tmp_path: Path) -> None:
    class ExecOnly:
        async def exec(self, command, **options):
            raise AssertionError("not reached")

    handle = _handle(tmp_path, None)
    assert handle.interactive_process_capability() is None

    async def scenario() -> None:
        for runner in (handle, ExecOnly(), None):
            with pytest.raises(ValueError, match="cannot open interactive processes"):
                async with runner_agent_launch(runner=runner, cli=sys.executable, environment={}):
                    pass

    asyncio.run(scenario())


def test_a_process_left_running_ends_with_the_tool_call(tmp_path: Path) -> None:
    local = _LocalCapability()
    handle = _handle(tmp_path, local)
    kept: list[Any] = []

    async def body(ctx: ToolContext) -> str:
        capability = ctx.runner.interactive_process_capability()
        kept.extend((capability, await capability.open_interactive_process(_SLEEP)))
        return "left it running"

    async def scenario() -> None:
        outcome = await _call(body, handle)
        assert outcome.result.content == "left it running"
        assert local.processes[0].process.returncode is not None
        assert local.processes[0].closed == 1
        capability, process = kept
        for use in (process.read, process.wait, process.close_stdin, lambda: process.write(b"x")):
            with pytest.raises(RunnerExecutionError):
                await use()
        with pytest.raises(RunnerExecutionError):
            await capability.open_interactive_process(_SLEEP)
        assert len(local.opened) == 1
        await process.close()
        assert local.processes[0].closed == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("tool_timeout", [None, 0.5])
def test_cancellation_and_the_tool_timeout_end_the_process(
    tmp_path: Path, tool_timeout: float | None
) -> None:
    local = _LocalCapability()

    async def scenario() -> None:
        opened = asyncio.Event()

        async def body(ctx: ToolContext) -> str:
            await ctx.runner.interactive_process_capability().open_interactive_process(_SLEEP)
            opened.set()
            await asyncio.Event().wait()
            return "unreachable"

        app = _app(tmp_path, local, body, tool_timeout=tool_timeout)
        run = asyncio.create_task(collect_events(app, _run_request()))
        await asyncio.wait_for(opened.wait(), 30)
        if tool_timeout is None:
            run.cancel()
            await asyncio.wait({run}, timeout=30)
            assert run.done()
        else:
            events = await asyncio.wait_for(run, 30)
            [ended] = [event for event in events if event.type is EventType.RUNNER_EXEC_COMPLETED]
            assert ended.payload["cancelled"] is True
        assert local.processes[0].process.returncode is not None
        assert local.processes[0].closed == 1
        await app.aclose()

    asyncio.run(scenario())


def test_a_start_still_pending_when_the_tool_returns_is_stopped(tmp_path: Path) -> None:
    class SlowStart(_LocalCapability):
        async def open_interactive_process(self, command, **options):
            process = await super().open_interactive_process(command, **options)
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as cancellation:
                self.retain_failed_start(cancellation, process)
                raise

    async def scenario() -> None:
        nonlocal entered
        entered = asyncio.Event()
        starts: list[asyncio.Task[Any]] = []

        async def body(ctx: ToolContext) -> str:
            capability = ctx.runner.interactive_process_capability()
            starts.append(asyncio.create_task(capability.open_interactive_process(_SLEEP)))
            await entered.wait()
            return "returned"

        outcome = await asyncio.wait_for(_call(body, _handle(tmp_path, local)), 30)
        assert outcome.result.content == "returned"
        assert local.processes[0].closed == 1
        with pytest.raises(RunnerExecutionError):
            await starts[0]

    entered: asyncio.Event
    local = SlowStart()
    asyncio.run(scenario())


def test_an_unconfirmed_stop_fails_the_call_and_fences_the_workspace(tmp_path: Path) -> None:
    local = _LocalCapability()
    local.fail_close = 1
    evidence: list[tuple[str, dict[str, Any]]] = []

    async def observe(phase, payload, revision) -> None:
        evidence.append((phase, payload))

    async def body(ctx: ToolContext) -> str:
        await ctx.runner.interactive_process_capability().open_interactive_process(_SLEEP)
        return "looks fine"

    async def scenario() -> None:
        fence = WorkspaceMutationProcessFence()
        owner = InvocationWorkspaceMutationOwner(on_settlement_unproven=fence.fail_closed)
        handle = _handle(tmp_path, local, mutation_owner=owner, execution_observer=observe)
        outcome = await _call(body, handle)
        assert outcome.result.is_error
        assert "guest teardown not confirmed" in outcome.result.content
        assert [phase for phase, _ in evidence] == ["started", "completed"]
        assert evidence[1][1]["error_type"] == "RuntimeError"
        assert fence.has_uncertain_mutations()
        # The next use of the environment waits for a stop that is confirmed.
        await fence.wait_until_available()
        assert local.processes[0].closed == 1
        assert len(evidence) == 2

    asyncio.run(scenario())


def test_an_unconfirmed_stop_keeps_the_callers_cancellation(tmp_path: Path) -> None:
    local = _LocalCapability()
    local.fail_close = 1

    async def scenario() -> None:
        opened = asyncio.Event()

        async def body(ctx: ToolContext) -> str:
            await ctx.runner.interactive_process_capability().open_interactive_process(_SLEEP)
            opened.set()
            await asyncio.Event().wait()
            return "unreachable"

        call = asyncio.create_task(_call(body, _handle(tmp_path, local)))
        await opened.wait()
        call.cancel("stop")
        with pytest.raises(asyncio.CancelledError) as raised:
            await call
        assert isinstance(runner_cancellation_failure(raised.value), RunnerExecutionError)
        await local.processes[0].close()

    asyncio.run(scenario())


def test_a_supervisory_exit_hands_the_process_to_the_workspace_fence(tmp_path: Path) -> None:
    local = _LocalCapability()

    async def body(ctx: ToolContext) -> str:
        await ctx.runner.interactive_process_capability().open_interactive_process(_SLEEP)
        raise SystemExit(3)

    async def scenario() -> None:
        fence = WorkspaceMutationProcessFence()
        owner = InvocationWorkspaceMutationOwner(on_settlement_unproven=fence.fail_closed)
        with pytest.raises(SystemExit):
            await _call(body, _handle(tmp_path, local, mutation_owner=owner))
        assert local.processes[0].closed == 0
        await fence.wait_until_available()
        assert local.processes[0].closed == 1

    asyncio.run(scenario())


class _PendingStart(_LocalCapability):
    """Its process runs, but the start only returns by being cancelled."""

    async def open_interactive_process(self, command, **options):
        process = await super().open_interactive_process(command, **options)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as cancellation:
            self.retain_failed_start(cancellation, process)
            raise


async def _leave_running(ctx: ToolContext, local: _LocalCapability, starts: list[Any]) -> None:
    capability = ctx.runner.interactive_process_capability()
    starts.append(asyncio.create_task(capability.open_interactive_process(_SLEEP)))
    while not local.processes or (type(local) is _LocalCapability and not starts[0].done()):
        await asyncio.sleep(0.01)


@pytest.mark.parametrize("start", [_LocalCapability, _PendingStart])
def test_a_supervisory_exit_without_a_fence_leaves_the_stop_an_owner(tmp_path: Path, start) -> None:
    local = start()
    managed, dispatches = _managed(local)
    evidence: list[tuple[str, dict[str, Any]]] = []
    retained: set[Any] = set()
    starts: list[Any] = []

    async def observe(phase, payload, revision) -> None:
        evidence.append((phase, payload))

    async def body(ctx: ToolContext) -> str:
        await _leave_running(ctx, local, starts)
        raise SystemExit(3)

    async def scenario() -> None:
        handle = _handle(
            tmp_path,
            managed.interactive_process_capability(),
            execution_observer=observe,
            unconfirmed_stops=retained,
        )
        with pytest.raises(SystemExit):
            await _call(body, handle)
        # The signal didn't wait for the guest; the stop goes on under its new owner.
        assert local.processes[0].closed == 0 and len(dispatches.active) == 1
        [owner] = retained
        await asyncio.wait((owner.stopping,), timeout=30)
        await asyncio.gather(*starts, return_exceptions=True)
        assert local.processes[0].closed == 1
        assert not dispatches.active and len(dispatches.finished) == 1
        assert [phase for phase, _ in evidence] == ["started", "completed"]
        assert evidence[1][1]["cancelled"] is True
        assert not retained

    asyncio.run(scenario())


@pytest.mark.parametrize("start", [_LocalCapability, _PendingStart])
def test_the_application_waits_for_a_stop_left_by_a_supervisory_exit(tmp_path: Path, start) -> None:
    local = start()
    starts: list[Any] = []

    async def body(ctx: ToolContext) -> str:
        await _leave_running(ctx, local, starts)
        [process] = local.processes
        stop = process.close

        async def slow_stop() -> None:
            await asyncio.sleep(0.5)
            await stop()

        process.close = slow_stop
        raise SystemExit(3)

    app = _app(tmp_path, local, body)

    async def drain() -> None:
        assert await app.drain_environment_cleanups(timeout_s=30)
        assert local.processes[0].closed == 1
        await asyncio.gather(*starts, return_exceptions=True)

    # A host that catches the exit keeps its loop, unlike ``asyncio.run``.
    loop = asyncio.new_event_loop()
    try:
        with pytest.raises(SystemExit):
            loop.run_until_complete(collect_events(app, _run_request()))
        assert local.processes[0].closed == 0
        loop.run_until_complete(drain())
        loop.run_until_complete(app.aclose())
    finally:
        loop.close()


def _exits_with_an_open_process(local: _LocalCapability, gate: asyncio.Event | None = None):
    async def body(ctx: ToolContext) -> str:
        await ctx.runner.interactive_process_capability().open_interactive_process(_SLEEP)
        if gate is not None:
            process, stop = local.processes[-1], local.processes[-1].close

            async def gated_stop() -> None:
                await gate.wait()
                await stop()

            process.close = gated_stop
        raise SystemExit(3)

    return body


def _run_to_exit(loop: asyncio.AbstractEventLoop, app: CayuApp) -> None:
    with pytest.raises(SystemExit):
        loop.run_until_complete(collect_events(app, _run_request()))


def test_a_drain_is_incomplete_until_a_failed_stop_is_retried(tmp_path: Path) -> None:
    local = _LocalCapability()
    local.fail_close = 1
    gate = asyncio.Event()
    app = _app(tmp_path, local, _exits_with_an_open_process(local, gate))
    owners = app._tool_round_executor.invocation.resources._unconfirmed_process_stops

    async def drains() -> None:
        # The stop is under way: a drain joins it, and doesn't start another.
        assert not await app.drain_environment_cleanups(timeout_s=0.1)
        gate.set()
        assert not await app.drain_environment_cleanups(timeout_s=30)
        assert len(owners) == 1 and local.processes[0].process.returncode is None
        assert await app.drain_environment_cleanups(timeout_s=30)
        assert not owners and local.processes[0].closed == 1
        assert await app.drain_environment_cleanups(timeout_s=30)
        assert local.processes[0].closed == 1

    loop = asyncio.new_event_loop()
    try:
        _run_to_exit(loop, app)
        loop.run_until_complete(drains())
        assert loop.run_until_complete(app.aclose()).settled
    finally:
        loop.close()


def test_shutdown_stays_incomplete_while_a_stop_is_never_confirmed(tmp_path: Path) -> None:
    local = _LocalCapability()
    local.fail_close = 1_000
    app = _app(tmp_path, local, _exits_with_an_open_process(local))

    async def scenario() -> None:
        for _ in range(2):
            assert not await app.drain_environment_cleanups(timeout_s=30)
        outcome = await app.aclose()
        assert not outcome.settled
        [step] = [step for step in outcome.steps if step.subsystem == "environment_cleanups"]
        assert step.status == "incomplete"
        # A later attempt retries, and settles once the runner confirms the stop.
        local.processes[0].fail_close = 0
        assert (await app.aclose()).settled
        assert local.processes[0].closed == 1

    loop = asyncio.new_event_loop()
    try:
        _run_to_exit(loop, app)
        loop.run_until_complete(scenario())
    finally:
        loop.close()


def test_the_workspace_fence_and_the_application_share_one_stop(tmp_path: Path) -> None:
    local = _LocalCapability()
    local.fail_close = 1
    owners: set[Any] = set()

    async def body(ctx: ToolContext) -> str:
        await ctx.runner.interactive_process_capability().open_interactive_process(_SLEEP)
        return "looks fine"

    async def scenario() -> None:
        fence = WorkspaceMutationProcessFence()
        owner = InvocationWorkspaceMutationOwner(on_settlement_unproven=fence.fail_closed)
        # Another invocation's open process stays owned on its own.
        other = _LocalCapability()
        other.fail_close = 1
        assert (
            await _call(body, _handle(tmp_path, other, unconfirmed_stops=owners))
        ).result.is_error
        handle = _handle(tmp_path, local, mutation_owner=owner, unconfirmed_stops=owners)
        assert (await _call(body, handle)).result.is_error
        assert len(owners) == 2
        await fence.wait_until_available()
        [left] = owners
        assert local.processes[0].closed == 1 and other.processes[0].closed == 0
        await asyncio.wait((left.retry_stop(),))
        assert not owners and other.processes[0].closed == 1

    asyncio.run(scenario())


def test_proof_from_the_managed_runner_releases_an_unconfirmed_stop(tmp_path: Path) -> None:
    local = _LocalCapability()
    local.fail_close = 1_000
    app = _app(tmp_path, local, _exits_with_an_open_process(local))
    owners = app._tool_round_executor.invocation.resources._unconfirmed_process_stops

    async def scenario() -> None:
        assert not await app.drain_environment_cleanups(timeout_s=30)
        [owner] = owners
        owner.runner.workspace_mutations_quiescent = True
        assert await app.drain_environment_cleanups(timeout_s=30)
        assert not owners
        local.processes[0].fail_close = 0
        await local.processes[0].close()

    loop = asyncio.new_event_loop()
    try:
        _run_to_exit(loop, app)
        loop.run_until_complete(scenario())
        loop.run_until_complete(app.aclose())
    finally:
        loop.close()


class _GatedProcess(_Process):
    """Its close fails while ``fail_close`` is set, else waits for ``gate`` if there is one."""

    gate: asyncio.Event | None = None

    async def close(self) -> None:
        if self.gate is not None:
            await self.gate.wait()
        await super().close()


def _gated() -> tuple[_Capability, _GatedProcess]:
    capability = _Capability()
    capability.process = process = _GatedProcess()
    return capability, process


async def _opens(ctx: ToolContext) -> str:
    await ctx.runner.interactive_process_capability().open_interactive_process(_SLEEP)
    return "returned"


async def _unconfirmed(tmp_path: Path, capability: _Capability, process: _GatedProcess):
    """An owner whose first stop failed, in the application's set."""

    owners: set[Any] = set()
    process.fail_close = True
    outcome = await _call(_opens, _handle(tmp_path, capability, unconfirmed_stops=owners))
    assert outcome.result.is_error
    process.fail_close = False
    [owner] = owners
    assert not owner.running_tasks
    return owners, owner


def test_a_quiescent_sandbox_does_not_release_a_stop_still_running(tmp_path: Path) -> None:
    capability, process = _gated()
    process.fail_close = True
    app = _app(tmp_path, capability, _opens)
    resources = app._tool_round_executor.invocation.resources

    async def scenario() -> None:
        await collect_events(app, _run_request())
        [owner] = resources._unconfirmed_process_stops
        process.fail_close = False
        process.gate = asyncio.Event()
        # A drain that is cancelled, and one that times out, both leave the retry owned.
        drain = asyncio.create_task(app.drain_environment_cleanups(timeout_s=30))
        while not owner.running_tasks:
            await asyncio.sleep(0)
        owner.runner.workspace_mutations_quiescent = True
        drain.cancel()
        with pytest.raises(asyncio.CancelledError):
            await drain
        assert not await app.drain_environment_cleanups(timeout_s=0.1)
        owner.release_if_confirmed()
        assert resources._unconfirmed_process_stops == {owner}
        assert owner.stopping in resources.detached_environment_work()
        assert not (await app.aclose(timeout_s=0.5)).settled
        process.gate.set()
        assert (await app.aclose()).settled
        assert not resources._unconfirmed_process_stops and process.closes == 1

    asyncio.run(scenario())


def test_a_cancelled_stop_leaves_the_close_it_started_owned(tmp_path: Path) -> None:
    capability, process = _gated()

    async def scenario() -> None:
        owners, owner = await _unconfirmed(tmp_path, capability, process)
        process.gate = asyncio.Event()
        stopping = owner.retry_stop()
        await asyncio.sleep(0.01)
        owner.runner.workspace_mutations_quiescent = True
        stopping.cancel()
        await asyncio.wait((stopping,))
        # The close was shielded from that cancellation, so it still runs.
        [closing] = owner.running_tasks
        assert closing is not stopping and owners == {owner}
        # The fence joins it as well, and has its answer only once it ended.
        settled = asyncio.create_task(owner._settled())
        await asyncio.sleep(0.01)
        assert not settled.done()
        process.gate.set()
        assert await settled and not owners and process.closes == 1

    asyncio.run(scenario())


def test_a_start_that_outlives_its_cancellation_stays_owned(tmp_path: Path) -> None:
    capability, process = _gated()
    owners: set[Any] = set()

    async def scenario() -> None:
        entered, release = asyncio.Event(), asyncio.Event()
        starts: list[Any] = []

        async def slow_start(command, **options):
            entered.set()
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    continue
            return process

        capability.open_interactive_process = slow_start

        async def body(ctx: ToolContext) -> str:
            starts.append(asyncio.create_task(_opens(ctx)))
            await entered.wait()
            raise SystemExit(3)

        with pytest.raises(SystemExit):
            await _call(body, _handle(tmp_path, capability, unconfirmed_stops=owners))
        [owner] = owners
        owner.runner.workspace_mutations_quiescent = True
        await asyncio.sleep(0.01)
        owner.release_if_confirmed()
        assert owners == {owner} and len(owner.running_tasks) == 2
        release.set()
        await asyncio.wait(owner.running_tasks)
        await asyncio.gather(*starts, return_exceptions=True)
        assert not owners and process.closes == 1

    asyncio.run(scenario())


def test_a_close_after_the_owner_was_released_is_owned_again(tmp_path: Path) -> None:
    capability, process = _gated()

    async def scenario() -> None:
        owners, owner = await _unconfirmed(tmp_path, capability, process)
        [held] = owner.processes
        owner.runner.workspace_mutations_quiescent = True
        owner.release_if_confirmed()
        assert not owners
        process.gate = asyncio.Event()
        closing = asyncio.create_task(held.close())
        await asyncio.sleep(0.01)
        owner.release_if_confirmed()
        assert owners == {owner}
        process.gate.set()
        await closing
        assert not owners

    asyncio.run(scenario())


def test_a_stop_cut_off_by_its_event_loop_is_retried_on_the_next(tmp_path: Path) -> None:
    capability, process = _gated()

    async def body(ctx: ToolContext) -> str:
        process.gate = asyncio.Event()
        await _opens(ctx)
        raise SystemExit(3)

    app = _app(tmp_path, capability, body)
    owners = app._tool_round_executor.invocation.resources._unconfirmed_process_stops
    with pytest.raises(SystemExit):
        # ``asyncio.run`` cancels what is left before it closes its loop.
        asyncio.run(collect_events(app, _run_request()))
    assert process.closes == 0 and len(owners) == 1
    process.gate = None

    async def scenario() -> None:
        assert await app.drain_environment_cleanups(timeout_s=30)
        assert not owners and process.closes == 1

    asyncio.run(scenario())


def test_work_left_on_another_event_loop_is_never_reported_stopped(tmp_path: Path) -> None:
    capability, process = _gated()
    first = asyncio.new_event_loop()

    async def begin():
        owners, owner = await _unconfirmed(tmp_path, capability, process)
        process.gate = asyncio.Event()
        owner.retry_stop()
        await asyncio.sleep(0.01)
        owner.runner.workspace_mutations_quiescent = True
        return owners, owner

    async def elsewhere() -> None:
        assert owner.retry_stop() is None
        assert not await owner._settled()
        owner.release_if_confirmed()
        assert owners == {owner}

    try:
        owners, owner = first.run_until_complete(begin())
        asyncio.run(elsewhere())
        process.gate.set()
        first.run_until_complete(asyncio.wait(owner.running_tasks))
        assert not owners and process.closes == 1
    finally:
        first.close()
