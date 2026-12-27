"""The fake broker keeps hold of a command whose caller leaves while its process starts."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest

from cayu.runners import ExecCommand
from cayu.testing import FakeSandboxBroker


def _runs(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rsplit(") ", 1)[1][0] not in "ZX"


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="reads /proc")
def test_a_command_whose_start_is_cancelled_is_listed_and_can_be_stopped(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path / "cloud")
        runner = await broker.runner()
        await runner.exec(ExecCommand.process("true"))
        (earlier,) = [request for request in broker.requests if request.method == "POST"][-1:]
        script = "sleep 60 & echo $! > child.tmp; mv child.tmp child; wait"
        body = {
            **json.loads(earlier.content),
            "command_id": "cancelled",
            "argv": ["sh", "-c", script],
        }
        child = next(iter(broker.sandboxes.values())).root / "child"
        loop = asyncio.get_running_loop()
        connect = loop.connect_write_pipe

        async def cancel_before_connecting(*args: Any) -> Any:
            async with asyncio.timeout(30):
                while not child.exists():
                    await asyncio.sleep(0.01)
            starting.cancel()
            await asyncio.sleep(0.02)
            return await connect(*args)

        loop.connect_write_pipe = cancel_before_connecting  # type: ignore[method-assign]
        request = httpx.Request("POST", earlier.url, headers=earlier.headers, json=body)
        starting = asyncio.create_task(broker.handle(request))
        with pytest.raises(asyncio.CancelledError):
            await starting
        pid = int(child.read_text())
        try:
            assert len(broker.running()) == 1
            cancel = httpx.Request(
                "POST", f"{earlier.url}/cancelled/cancel", headers=earlier.headers
            )
            assert (await broker.handle(cancel)).status_code == 202
            async with asyncio.timeout(20):
                while _runs(pid):
                    await asyncio.sleep(0.02)
        finally:
            if _runs(pid):
                os.kill(pid, 9)

    asyncio.run(scenario())


async def _earlier_start(broker: FakeSandboxBroker) -> tuple[httpx.Request, dict[str, Any]]:
    """A command request of a real runner, to send again with another command."""

    runner = await broker.runner()
    await runner.exec(ExecCommand.process("true"))
    earlier = [request for request in broker.requests if request.method == "POST"][-1]
    return earlier, json.loads(earlier.content)


@pytest.mark.parametrize("turns", range(4))
def test_a_sandbox_destroyed_after_a_cancelled_start_runs_nothing(
    tmp_path: Path, turns: int
) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path / "cloud")
        earlier, body = await _earlier_start(broker)
        body.update(command_id="late", argv=["sleep", "60"])
        starting = asyncio.create_task(
            broker.handle(httpx.Request("POST", earlier.url, headers=earlier.headers, json=body))
        )
        for _ in range(turns):
            await asyncio.sleep(0)
        starting.cancel()
        sandbox = str(earlier.url).removesuffix("/commands")
        destroy = httpx.Request("DELETE", sandbox, headers=earlier.headers)
        assert (await broker.handle(destroy)).status_code == 202
        await asyncio.wait({starting})
        assert broker.running() == []

    asyncio.run(scenario())


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="reads /proc")
def test_cancelling_a_command_stops_what_it_left_running(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path / "cloud")
        earlier, body = await _earlier_start(broker)
        script = "sleep 60 & echo $! > child.tmp; mv child.tmp child"
        body.update(command_id="gone", argv=["sh", "-c", script])
        start = httpx.Request("POST", earlier.url, headers=earlier.headers, json=body)
        assert (await broker.handle(start)).status_code == 202
        [command] = broker.running()
        assert command.process is not None
        async with asyncio.timeout(30):
            while command.process.returncode is None:
                await asyncio.sleep(0.01)
        pid = int((next(iter(broker.sandboxes.values())).root / "child").read_text())
        try:
            assert command.status == "running" and _runs(pid)  # It holds the output open.
            cancel = httpx.Request("POST", f"{earlier.url}/gone/cancel", headers=earlier.headers)
            await broker.handle(cancel)
            async with asyncio.timeout(20):
                while _runs(pid):
                    await asyncio.sleep(0.02)
        finally:
            if _runs(pid):
                os.kill(pid, 9)

    asyncio.run(scenario())
