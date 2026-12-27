"""A stdio MCP server whose connection is cancelled while it starts ends with what it started.

asyncio starts the process first and connects its pipes after that. A launcher like ``npx`` or
``uv run`` can have started the real server before the connection's process handle exists.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from cayu.mcp import McpServerSpec
from cayu.mcp._exception_handoffs import mcp_session_close_task
from cayu.mcp._stdio_process import StdioMcpProcessLifetime
from cayu.mcp.stdio import StdioMcpClient

pytestmark = pytest.mark.skipif(
    not Path("/proc/self/stat").exists(), reason="reads /proc and uses POSIX pipes"
)

# The real server says that it runs, and ends when its input does, as every stdio server must.
_SERVER = (
    "import os, sys; open('server.new', 'w').write(str(os.getpid())); "
    "os.replace('server.new', 'server'); sys.stdin.read()"
)
_LAUNCHER = f"import subprocess, sys; subprocess.call([sys.executable, '-c', {_SERVER!r}])"


def _runs(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rsplit(") ", 1)[1][0] not in "ZX"


def _ends(pid: int) -> None:
    """Its input is closed by now; give the process the time to leave."""

    until = time.monotonic() + 20
    while _runs(pid):
        assert time.monotonic() < until, "The server still runs."
        time.sleep(0.02)


def _kill(server: Path) -> None:
    if server.exists() and _runs(int(server.read_text())):
        os.kill(int(server.read_text()), 9)


@pytest.mark.parametrize("cancels", [1, 2])
@pytest.mark.parametrize(
    # A contained server isn't started before its connection has the supervisor's handle.
    "lifetime",
    [StdioMcpProcessLifetime.GRACEFUL_CLEANUP, StdioMcpProcessLifetime.PERSISTENT_DETACHED],
)
def test_a_server_cancelled_while_it_starts_is_not_left_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lifetime: StdioMcpProcessLifetime,
    cancels: int,
) -> None:
    monkeypatch.chdir(tmp_path)
    server = tmp_path / "server"

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        connect = loop.connect_write_pipe

        async def cancel_before_connecting(*args: Any) -> Any:
            async with asyncio.timeout(30):
                while not server.exists():
                    await asyncio.sleep(0.01)
            # The second one arrives while the first waits for the launch.
            for _ in range(cancels):
                connecting.cancel()
                await asyncio.sleep(0.02)
            return await connect(*args)

        loop.connect_write_pipe = cancel_before_connecting  # type: ignore[method-assign]
        client = StdioMcpClient(process_lifetime=lifetime)
        spec = McpServerSpec(name="test", command=[sys.executable, "-c", _LAUNCHER])
        connecting = asyncio.create_task(client.connect(spec))
        with pytest.raises(asyncio.CancelledError):
            await connecting

    # The caller's loop ends as soon as the caller does.
    try:
        asyncio.run(scenario())
        _ends(int(server.read_text()))
    finally:
        _kill(server)


def test_closing_ends_a_server_whose_launcher_is_gone(tmp_path: Path) -> None:
    """The server inherited the launcher's pipes and waits for the end of its input."""

    script = tmp_path / "launcher.py"
    script.write_text(
        "import subprocess, sys\n"
        f"subprocess.Popen([sys.executable, '-c', {_SERVER!r}], cwd={str(tmp_path)!r})\n"
    )
    server = tmp_path / "server"

    async def scenario() -> None:
        client = StdioMcpClient(process_lifetime=StdioMcpProcessLifetime.GRACEFUL_CLEANUP)
        spec = McpServerSpec(name="test", command=[sys.executable, str(script)])
        connecting = asyncio.create_task(client.connect(spec))
        async with asyncio.timeout(30):
            while not server.exists():
                await asyncio.sleep(0.01)
        await asyncio.sleep(0.3)  # The launcher ends, and its exit is noticed.
        connecting.cancel()
        with pytest.raises(asyncio.CancelledError) as cancelled:
            await connecting
        closing = mcp_session_close_task(cancelled.value)
        assert closing is not None
        await asyncio.wait({closing})

    try:
        asyncio.run(scenario())
        _ends(int(server.read_text()))
    finally:
        _kill(server)
