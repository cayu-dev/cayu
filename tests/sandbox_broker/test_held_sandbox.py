"""``open_brokered_sandbox``: a sandbox held by its caller, and lent to runs."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.exceptions import EnvironmentInUse
from cayu.providers import ModelStreamEvent
from cayu.runners import ExecCommand
from cayu.sandbox_broker import (
    SandboxAllocationFailedError,
    SandboxLeaseKeeper,
    SandboxPlacesKeptFreeError,
    SandboxQuotaExceededError,
    open_brokered_sandbox,
)
from cayu.testing import FakeSandboxBroker
from cayu.tools import ListFilesTool, ReadFileTool
from cayu.workspaces import RunnerWorkspace


def test_a_held_sandbox_keeps_its_lease_and_ends_with_the_block(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        async with open_brokered_sandbox(
            broker.client(), egress_mode="none", labels={"role": "author"}, renew_every_s=0.05
        ) as runner:
            result = await runner.exec(ExecCommand.bash("echo hello"))
            assert result.stdout.strip() == "hello"
            assert runner.sandbox.labels == {"role": "author"}
            async with asyncio.timeout(5):
                while broker.renewals < 2:
                    await asyncio.sleep(0.02)
        assert broker.live() == []
        renewals = broker.renewals
        await asyncio.sleep(0.2)
        assert broker.renewals == renewals

    asyncio.run(scenario())


def test_it_is_destroyed_when_the_block_raises_or_it_never_gets_ready(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        with pytest.raises(LookupError):
            async with open_brokered_sandbox(broker.client(), egress_mode="none"):
                raise LookupError
        assert len(broker.sandboxes) == 1 and broker.live() == []

        broker.fail_allocation = True
        with pytest.raises(SandboxAllocationFailedError):
            async with open_brokered_sandbox(broker.client(), egress_mode="none"):
                raise AssertionError("never ready")
        assert len(broker.sandboxes) == 2 and broker.live() == []

        broker.fail_allocation = False
        waiting = asyncio.Event()

        async def hold() -> None:
            async with open_brokered_sandbox(broker.client(), egress_mode="none"):
                waiting.set()
                await asyncio.Event().wait()

        task = asyncio.create_task(hold())
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(broker.sandboxes) == 3 and broker.live() == []

    asyncio.run(scenario())


@pytest.mark.parametrize("method", ["POST", "DELETE"])
def test_a_cancellation_during_the_create_or_the_teardown_leaves_no_sandbox(
    tmp_path: Path, method: str
) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        answer, reached, release = broker.transport, asyncio.Event(), asyncio.Event()

        async def slow(request):
            if request.method != method:
                return await answer(request)
            # The broker has the create before its answer arrives, and the delete only after.
            response = await answer(request) if method == "POST" else None
            reached.set()
            await release.wait()
            return response or await answer(request)

        broker.transport = slow

        async def hold() -> None:
            async with open_brokered_sandbox(broker.client(), egress_mode="none"):
                assert method == "DELETE"

        task = asyncio.create_task(hold())
        await reached.wait()
        assert len(broker.live()) == 1
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0.01)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(broker.sandboxes) == 1 and broker.live() == []

    asyncio.run(scenario())


def test_stopping_a_lease_keeper_keeps_its_callers_cancellation(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        runner = await broker.runner()
        renewing = asyncio.Event()

        async def lingers(request):
            renewing.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0.05)

        broker.transport = lingers
        keeper = SandboxLeaseKeeper(
            broker.client(), runner.sandbox, lease_seconds=900, renew_every_s=0.01
        ).start()
        await renewing.wait()
        stopping = asyncio.create_task(keeper.stop())
        await asyncio.sleep(0.01)
        stopping.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stopping
        assert not keeper.running

    asyncio.run(scenario())


def test_refusals_pass_through(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        broker.agent_limit = 1
        client = broker.client()
        with pytest.raises(SandboxPlacesKeptFreeError):
            async with open_brokered_sandbox(client, egress_mode="none", keep_free=1):
                raise AssertionError("refused")
        async with open_brokered_sandbox(client, egress_mode="none"):
            with pytest.raises(SandboxQuotaExceededError):
                async with open_brokered_sandbox(client, egress_mode="none"):
                    raise AssertionError("refused")
            assert len(broker.sandboxes) == 1

    asyncio.run(scenario())


def test_a_sandbox_that_cant_be_destroyed_doesnt_replace_what_the_block_did(
    tmp_path: Path, caplog
) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        async with open_brokered_sandbox(
            broker.client(), egress_mode="none", renew_every_s=0.05
        ) as runner:
            broker.fail_destroy = True
        renewals = broker.renewals
        await asyncio.sleep(0.2)
        assert broker.renewals == renewals
        assert f"Destroying brokered sandbox {runner.sandbox_id} failed" in caplog.text

    asyncio.run(scenario())


def test_runs_share_a_held_sandbox_through_an_environment_registered_for_them(
    tmp_path: Path,
) -> None:
    def call(name: str, arguments: dict[str, str]) -> list[ModelStreamEvent]:
        return [
            ModelStreamEvent.tool_call(id="call", name=name, arguments=arguments),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    stop = [ModelStreamEvent.completed({"finish_reason": "stop"})]
    provider = ScriptedModelProvider(
        [
            call("read_file", {"path": "notes.txt"}),
            stop,
            call("list_files", {"pattern": "**/*"}),
            stop,
        ]
    )

    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        app = CayuApp(enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="reviewer", model="model"), tools=[ReadFileTool(), ListFilesTool()]
        )
        async with open_brokered_sandbox(broker.client(), egress_mode="none") as runner:
            await runner.exec(ExecCommand.bash("echo from-the-sandbox > notes.txt"))
            app.register_environment(
                Environment(
                    EnvironmentSpec(name="held-1"),
                    workspace=RunnerWorkspace(runner),
                    runner=runner,
                )
            )
            for expected in ("from-the-sandbox", "notes.txt"):
                stream = app.run(
                    RunRequest(
                        agent_name="reviewer",
                        environment_name="held-1",
                        messages=[Message.text("user", "Look")],
                    )
                )
                events = []
                async for event in stream:
                    events.append(event)
                    if event.type == "model.started":
                        with pytest.raises(EnvironmentInUse):
                            await app.unregister_environment("held-1")
                [done] = [event for event in events if event.type == "tool.call.completed"]
                assert expected in str(done.payload)
            # Neither run closed it.
            assert (await runner.exec(ExecCommand.bash("cat notes.txt"))).exit_code == 0
            await app.unregister_environment("held-1")
        assert len(broker.sandboxes) == 1 and broker.live() == []
        await app.aclose()

    asyncio.run(scenario())
