"""A command under the caller's own id is found again by a later caller and never run twice."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from cayu.runners import ExecCommand
from cayu.sandbox_broker import BrokeredSandboxRunner, SandboxBrokerRefusedError
from cayu.testing import FakeSandboxBroker


def _slow(name: str = "ran") -> ExecCommand:
    return ExecCommand.process("sh", "-c", f"echo once >> {name}.txt; sleep 1; echo finished")


async def _again(broker: FakeSandboxBroker, runner: BrokeredSandboxRunner) -> BrokeredSandboxRunner:
    """Another process's runner over the same sandbox."""

    client = broker.client()
    sandbox = await client.get(runner.sandbox_id)
    return BrokeredSandboxRunner(client, sandbox, poll_wait_seconds=1)


async def _until_running(broker: FakeSandboxBroker) -> None:
    while not broker.running():
        await asyncio.sleep(0.01)


def test_a_new_runner_gets_the_result_of_a_named_command_whose_caller_left(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        runner = await broker.runner()
        first = asyncio.create_task(runner.exec(_slow(), timeout_s=30, command_id="build:1"))
        await _until_running(broker)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        # The command goes on, and the runner still takes others.
        assert len(broker.running()) == 1
        assert (await runner.exec(ExecCommand.process("true"))).exit_code == 0

        later = await _again(broker, runner)
        for _ in range(2):
            result = await later.exec(_slow(), timeout_s=30, command_id="build:1")
            assert (result.exit_code, result.stdout) == (0, "finished\n")
            assert result.runner_command is not None and result.runner_command.id == "build:1"
        [sandbox] = broker.sandboxes.values()
        assert (sandbox.root / "ran.txt").read_text() == "once\n"

        # The id belongs to that command: another one under it is refused, and so is the
        # same one with another timeout.
        for command, timeout_s in ((_slow("other"), 30), (_slow(), 31)):
            with pytest.raises(SandboxBrokerRefusedError) as refused:
                await later.exec(command, timeout_s=timeout_s, command_id="build:1")
            assert refused.value.code == "command_id_conflict"
        assert (await later.exec(ExecCommand.process("true"))).exit_code == 0

    asyncio.run(scenario())


def test_a_named_command_is_found_when_less_of_the_lifetime_is_left(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        runner = await broker.runner()
        command = ExecCommand.process("echo", "finished")
        first = await runner.exec(command, timeout_s=60, command_id="build")
        [sandbox] = broker.sandboxes.values()
        assert sandbox.max_expires_at is not None
        # A minute is no longer left: the broker still knows the command.
        broker.clock_ahead_seconds = 10_000_000
        later = await _again(broker, runner)
        assert (await later.exec(command, timeout_s=60, command_id="build")).stdout == first.stdout
        # A new one is refused as it is, not run with a shorter timeout.
        with pytest.raises(SandboxBrokerRefusedError, match="remaining lifetime"):
            await later.exec(command, timeout_s=60, command_id="new")
        assert broker.lifetime_refusals == 1

    asyncio.run(scenario())


def test_a_start_whose_caller_left_before_the_answer_is_found_again(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        runner = await broker.runner()
        broker.start_delay = 0.2
        first = asyncio.create_task(runner.exec(_slow(), timeout_s=30, command_id="build"))
        await asyncio.sleep(0.05)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        result = await runner.exec(_slow(), timeout_s=30, command_id="build")
        assert result.stdout == "finished\n"
        [sandbox] = broker.sandboxes.values()
        assert (sandbox.root / "ran.txt").read_text() == "once\n"

    asyncio.run(scenario())


def test_an_unnamed_command_still_stops_with_its_caller(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        runner = await broker.runner()
        first = asyncio.create_task(runner.exec(_slow(), timeout_s=30))
        await _until_running(broker)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert broker.running() == []

    asyncio.run(scenario())


def test_a_named_command_needs_a_valid_id_and_a_timeout(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        runner = await broker.runner()
        for name in ("", "two words", "x" * 129):
            with pytest.raises(ValueError, match="command_id must be 1 to 128"):
                await runner.exec(ExecCommand.process("true"), timeout_s=5, command_id=name)
        with pytest.raises(ValueError, match="needs a timeout_s"):
            await runner.exec(ExecCommand.process("true"), command_id="build")
        assert broker.started == []

    asyncio.run(scenario())


def test_two_callers_that_start_one_id_together_share_one_run(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        runner = await broker.runner()
        both = await asyncio.gather(
            *(runner.exec(_slow(), timeout_s=30, command_id="build") for _ in range(2))
        )
        assert [result.stdout for result in both] == ["finished\n"] * 2
        [sandbox] = broker.sandboxes.values()
        assert (sandbox.root / "ran.txt").read_text() == "once\n"

    asyncio.run(scenario())
