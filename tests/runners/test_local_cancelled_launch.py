"""A local command cancelled while it is being launched is stopped with everything it started.

asyncio starts the process first and connects its pipes after that, over several turns of the
event loop. A command can run, and start others, before its launch has returned.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import pytest

from cayu.runners import ExecCommand
from cayu.runners import _subprocess as subprocess_module
from cayu.runners.base import runner_workspace_mutation_settlement
from cayu.runners.local import LocalRunner

pytestmark = pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX")

_STARTS_ANOTHER = "sleep 60 & echo $! > child.tmp; mv child.tmp child; wait"


def _runs(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rsplit(") ", 1)[1][0] not in "ZX"


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="reads /proc")
@pytest.mark.parametrize("cancels", [1, 2])
def test_a_command_cancelled_during_its_launch_leaves_nothing_running(
    tmp_path: Path, cancels: int
) -> None:
    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        connect = loop.connect_write_pipe
        child = tmp_path / "child"

        async def cancel_before_connecting(*args: Any) -> Any:
            async with asyncio.timeout(30):
                while not child.exists():
                    await asyncio.sleep(0.01)
            # The second one arrives while the first waits for the launch.
            for _ in range(cancels):
                running.cancel()
                await asyncio.sleep(0.02)
            return await connect(*args)

        loop.connect_write_pipe = cancel_before_connecting  # type: ignore[method-assign]
        runner = LocalRunner(tmp_path)
        running = asyncio.create_task(runner.exec(ExecCommand.bash(_STARTS_ANOTHER)))
        with pytest.raises(asyncio.CancelledError) as cancelled:
            await running
        pid = int(child.read_text())
        try:
            assert not _runs(pid)
        finally:
            if _runs(pid):
                os.kill(pid, 9)
        settled = runner_workspace_mutation_settlement(result=None, error=cancelled.value)
        assert settled != "uncertain"
        # The runner stays usable, since the stop is proven.
        loop.connect_write_pipe = connect  # type: ignore[method-assign]
        assert (await runner.exec(ExecCommand.bash("echo again"))).stdout == "again\n"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("failure", "settled"),
    [(FileNotFoundError("no program"), True), (RuntimeError("pipes"), False)],
)
def test_a_cancellation_during_a_launch_that_fails_is_still_a_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception, settled: bool
) -> None:
    async def scenario() -> None:
        launching = asyncio.Event()

        async def fails(*_args: Any, **_kwargs: Any) -> Any:
            launching.set()
            await asyncio.sleep(0.05)
            raise failure

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fails)
        runner = LocalRunner(tmp_path)
        running = asyncio.create_task(runner.exec(ExecCommand.process("program")))
        await launching.wait()
        running.cancel()
        with pytest.raises(asyncio.CancelledError) as cancelled:
            await running
        found = runner_workspace_mutation_settlement(result=None, error=cancelled.value)
        assert (found != "uncertain") is settled

    asyncio.run(scenario())


def test_a_launch_that_never_ends_does_not_hold_the_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess_module, "_DRAIN_AFTER_KILL_S", 0.3)

    async def scenario() -> None:
        launching = asyncio.Event()
        given_up = asyncio.Event()

        async def hangs(*_args: Any, **_kwargs: Any) -> Any:
            launching.set()
            try:
                await asyncio.Event().wait()
            finally:
                given_up.set()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", hangs)
        runner = LocalRunner(tmp_path)
        running = asyncio.create_task(runner.exec(ExecCommand.process("program")))
        await launching.wait()
        running.cancel()
        await asyncio.sleep(0.1)
        # A later cancellation neither ends the wait early nor starts it again.
        assert not running.done()
        running.cancel()
        async with asyncio.timeout(30):
            with pytest.raises(asyncio.CancelledError) as cancelled:
                await running
            await given_up.wait()
        # Nobody knows whether anything runs, so the runner takes no more commands.
        found = runner_workspace_mutation_settlement(result=None, error=cancelled.value)
        assert found == "uncertain"
        with pytest.raises(RuntimeError):
            await runner.exec(ExecCommand.process("program"))

    asyncio.run(scenario())
