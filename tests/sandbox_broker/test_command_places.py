"""Commands of one runner line up for the places its sandbox has."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

import cayu.sandbox_broker.runner as runner_module
from cayu.runners import ExecCommand
from cayu.sandbox_broker import SandboxBusyError, SandboxRecord
from cayu.testing import FakeSandboxBroker


def _starts(broker: FakeSandboxBroker) -> int:
    return sum(
        request.method == "POST" and request.url.path.endswith("/commands")
        for request in broker.requests
    )


@pytest.mark.parametrize("named", [True, False])
def test_more_commands_than_places_all_run_in_the_order_they_were_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named: bool
) -> None:
    # No patience at all: only the runner's own running commands keep the others waiting.
    monkeypatch.setattr(runner_module, "_BUSY_RETRY_SECONDS", 0.0)

    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        runner = await broker.runner()
        limit = runner.sandbox.max_running_commands
        assert limit == 4
        if not named:  # A Cloud that doesn't say; the queue works without the number.
            runner.sandbox = runner.sandbox.model_copy(update={"max_running_commands": None})

        async def run(index: int) -> str:
            result = await runner.exec(ExecCommand.process("sh", "-c", f"sleep 0.3; echo {index}"))
            return result.stdout.strip()

        count = 3 * limit
        assert await asyncio.gather(*map(run, range(count))) == [str(i) for i in range(count)]
        assert [argv[-1].split()[-1] for argv in broker.started] == [str(i) for i in range(count)]
        if named:
            # Each asked at most once before lining up, then only as a command ended.
            assert _starts(broker) <= 3 * count
        await runner.close()

    asyncio.run(scenario())


def test_places_only_interactive_processes_hold_are_not_waited_for_without_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module, "_BUSY_RETRY_SECONDS", 0.3)

    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        runner = await broker.runner()
        capability = runner.interactive_process_capability()
        assert capability is not None
        held = [
            await capability.open_interactive_process(ExecCommand.process("cat"), timeout_s=60)
            for _ in range(4)
        ]
        started = asyncio.get_running_loop().time()
        results = await asyncio.gather(
            *(runner.exec(ExecCommand.process("true")) for _ in range(5)), return_exceptions=True
        )
        assert all(isinstance(result, SandboxBusyError) for result in results)
        # Those behind the first don't each wait the whole time again.
        assert asyncio.get_running_loop().time() - started < 5 * 0.3
        await held.pop().close()
        assert (await runner.exec(ExecCommand.process("true"))).exit_code == 0
        for process in held:
            await process.close()
        await runner.close()

    asyncio.run(scenario())


def test_a_cancelled_waiter_starts_nothing_and_lets_the_next_one_go(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        runner = await broker.runner()
        long = [
            asyncio.create_task(runner.exec(ExecCommand.process("sleep", "0.5"))) for _ in "1234"
        ]
        while len(broker.started) < 4:
            await asyncio.sleep(0.01)
        first = asyncio.create_task(runner.exec(ExecCommand.process("echo", "first")))
        second = asyncio.create_task(runner.exec(ExecCommand.process("echo", "second")))
        await asyncio.sleep(0.1)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert (await second).stdout.strip() == "second"
        assert ["echo", "first"] not in broker.started
        assert runner.lifecycle_state == "reusable"
        await asyncio.gather(*long)
        await runner.close()

    asyncio.run(scenario())


def test_two_callers_of_one_named_command_hold_one_place(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        runner = await broker.runner()
        capability = runner.interactive_process_capability()
        assert capability is not None
        process = await capability.open_interactive_process(
            ExecCommand.process("cat"), timeout_s=60
        )
        sleep = ExecCommand.process("sleep", "30")
        long = [
            asyncio.create_task(runner.exec(sleep, command_id=name, timeout_s=60))
            for name in ("build", "build", "a", "b")
        ]
        while len(runner._running) < 3 or runner._running["build"] < 2:
            await asyncio.sleep(0.01)
        waiting = asyncio.create_task(runner.exec(ExecCommand.process("echo", "in")))
        await asyncio.sleep(0.1)
        assert not waiting.done()
        # Joining a command that runs needs no place, so it doesn't line up.
        long.append(asyncio.create_task(runner.exec(sleep, command_id="a", timeout_s=60)))
        async with asyncio.timeout(1):
            while runner._running["a"] < 2:
                await asyncio.sleep(0.01)
        assert not waiting.done()
        # The place that comes free isn't one of the runner's own commands'.
        await process.close()
        async with asyncio.timeout(10):
            assert (await waiting).stdout.strip() == "in"
        await runner.close()
        await asyncio.gather(*long, return_exceptions=True)

    asyncio.run(scenario())


def test_a_busy_answer_that_arrives_first_doesnt_go_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        runner = await broker.runner()
        ask, late = runner.broker.start_command, asyncio.Event()

        async def answered_late(sandbox_id, command_id, argv, **options):
            try:
                return await ask(sandbox_id, command_id, argv, **options)
            except SandboxBusyError:
                if argv == ["echo", "first"] and not late.is_set():
                    await late.wait()
                raise

        monkeypatch.setattr(runner.broker, "start_command", answered_late)
        broker.busy_responses = 2
        first = asyncio.create_task(runner.exec(ExecCommand.process("echo", "first")))
        second = asyncio.create_task(runner.exec(ExecCommand.process("echo", "second")))
        await asyncio.sleep(0.6)  # Longer than the first pause between two asks.
        assert broker.started == []
        late.set()
        await asyncio.gather(first, second)
        assert broker.started == [["echo", "first"], ["echo", "second"]]
        await runner.close()

    asyncio.run(scenario())


def test_a_command_without_a_timeout_asks_for_what_is_left_after_the_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        runner = await broker.runner()
        left = iter([1000, 900, 800])
        monkeypatch.setattr(runner, "_remaining_lifetime_seconds", lambda: next(left))
        broker.busy_responses = 2
        asked = []
        ask = runner.broker.start_command

        async def recorded(*args, **options):
            asked.append(options["timeout_seconds"])
            return await ask(*args, **options)

        monkeypatch.setattr(runner.broker, "start_command", recorded)
        assert (await runner.exec(ExecCommand.process("true"))).exit_code == 0
        margin = runner_module._LIFETIME_CLOCK_MARGIN_SECONDS
        assert asked == [1000 - margin, 900 - margin, 800 - margin]
        await runner.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("value", [0, True, "4", None])
def test_a_limit_of_another_shape_reads_as_unknown(value: object) -> None:
    record = {"id": "s", "image": "i", "egress": {"mode": "none"}, "status": "ready"}
    assert SandboxRecord.model_validate(record).max_running_commands is None
    named = SandboxRecord.model_validate({**record, "max_running_commands": value})
    assert named.max_running_commands is None
