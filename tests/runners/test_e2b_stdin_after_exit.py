"""An E2B command may exit before the runner has sent or closed its stdin."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest

from cayu.runners import E2BRunner, ExecCommand, RunnerExecutionError
from cayu.workspaces import E2BWorkspace, RunnerWorkspace

_Exits = Literal["send", "close", "no-close", "cut"]


class _ProcessNotFound(Exception):
    """What the SDK raises for a process that is gone."""


class _CommandExit(Exception):
    def __init__(self, stdout: str, stderr: str, exit_code: int) -> None:
        super().__init__("command exited")
        self.stdout, self.stderr, self.exit_code = stdout, stderr, exit_code


class _ProcessHandle:
    """A handle on a real process whose stdin calls fail once the process is gone.

    The process always exits before the call named by ``exits_before`` arrives, and its
    end reaches the client a little after that call was refused. With ``"no-close"``
    closing is refused at once, as the SDK does for a sandbox that can't close stdin.
    With ``"cut"`` sending delivers half the input, then ends the stream and fails.
    """

    def __init__(
        self,
        process: asyncio.subprocess.Process,
        options: dict[str, Any],
        exits_before: _Exits,
    ) -> None:
        self._process = process
        self._options = options
        self._exits_before = exits_before
        self._outcome = asyncio.create_task(self._read())

    async def _read(self) -> tuple[str, str]:
        assert self._process.stdout is not None and self._process.stderr is not None
        stdout, stderr = await asyncio.gather(
            self._process.stdout.read(), self._process.stderr.read()
        )
        await self._process.wait()
        await asyncio.sleep(0.05)
        if stdout:
            await self._options["on_stdout"](stdout.decode())
        if stderr:
            await self._options["on_stderr"](stderr.decode())
        return stdout.decode(), stderr.decode()

    async def _gone(self) -> None:
        await asyncio.wait_for(self._process.wait(), 30)
        raise _ProcessNotFound("process not found")

    async def send_stdin(self, data: str) -> None:
        if self._exits_before == "send":
            await self._gone()
        assert self._process.stdin is not None
        if self._exits_before == "cut":
            data = data[: len(data) // 2]
        self._process.stdin.write(data.encode())
        await self._process.stdin.drain()
        if self._exits_before == "cut":
            self._process.stdin.close()
            await self._gone()

    async def close_stdin(self) -> None:
        if self._exits_before == "no-close":
            raise RuntimeError("closing stdin is not supported")
        await self._gone()

    async def wait(self) -> Any:
        stdout, stderr = await self._outcome
        if self._process.returncode:
            raise _CommandExit(stdout, stderr, self._process.returncode)
        return SimpleNamespace(stdout=stdout, stderr=stderr, exit_code=0)

    async def kill(self) -> bool:
        if self._process.returncode is not None:
            return False
        self._process.kill()
        return True


def _process_runner(
    root: Path,
    *,
    exits_before: _Exits = "close",
    policy: Literal["command", "none", "sandbox"] = "command",
) -> E2BRunner:
    """A runner whose commands are local processes behind ``_ProcessHandle``."""

    async def run(script: str, **options: Any) -> _ProcessHandle:
        process = await asyncio.create_subprocess_exec(
            "/bin/bash",
            "-c",
            script,
            cwd=options["cwd"],
            stdin=asyncio.subprocess.PIPE if options["stdin"] else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        return _ProcessHandle(process, options, exits_before)

    sandbox = SimpleNamespace(
        sandbox_id="stdin-after-exit", commands=SimpleNamespace(run=run), files=None
    )
    return E2BRunner(
        sandbox,
        default_cwd=str(root),
        cancellation_cleanup=policy,
        e2b_module=SimpleNamespace(),
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("exits_before", "exit_code"),
    [("close", 0), ("close", 7), ("no-close", 0), ("no-close", 7)],
)
async def test_a_command_that_ended_after_a_complete_send_keeps_its_result(
    tmp_path: Path, exits_before: _Exits, exit_code: int
) -> None:
    runner = _process_runner(tmp_path, exits_before=exits_before)
    script = f"head -c 1 > /dev/null; echo out; echo err >&2; exit {exit_code}"
    result = await runner.exec(ExecCommand.bash(script), stdin="input")
    assert (result.stdout, result.stderr, result.exit_code) == ("out\n", "err\n", exit_code)
    assert not result.timed_out
    assert runner.lifecycle_state == "reusable"


@pytest.mark.anyio
@pytest.mark.parametrize("policy", ["command", "none", "sandbox"])
@pytest.mark.parametrize(
    ("exits_before", "script", "stdin"),
    [
        # Half the input has no matching line: exit 1, where all of it gives 0.
        ("cut", "grep -q xyz", "abc\nxyz\n"),
        # Half of this base64 is valid too: exit 0 and a short file.
        ("cut", "base64 -d > out.txt", "YWJjZGVm"),
        # Exit 0 without any input.
        ("send", "echo private-output-canary", "input"),
        ("send", "echo private-output-canary >&2; exit 7", "input"),
        ("send", "no-such-program", "input"),
    ],
)
async def test_a_failed_send_never_returns_a_result_but_keeps_the_runner(
    tmp_path: Path,
    exits_before: _Exits,
    script: str,
    stdin: str,
    policy: Literal["command", "none", "sandbox"],
) -> None:
    runner = _process_runner(tmp_path, exits_before=exits_before, policy=policy)
    with pytest.raises(RunnerExecutionError) as caught:
        await runner.exec(ExecCommand.bash(script), stdin=stdin)
    reported = f"{caught.value} {caught.value.artifacts}"
    assert "canary" not in reported and "process not found" not in reported
    assert "no-such-program" not in reported
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    # The command ended, so nothing is left to stop and the runner takes the next one.
    assert [artifact["type"] for artifact in caught.value.artifacts] == [
        "cayu.runner_execution_error.v1"
    ]
    assert runner.lifecycle_state == "reusable"
    assert (await runner.exec(ExecCommand.bash("echo next"))).stdout == "next\n"


@pytest.mark.anyio
@pytest.mark.parametrize("failing_call", ["send_stdin", "close_stdin"])
async def test_cancellation_while_waiting_for_the_end_kills_the_command(
    failing_call: str,
) -> None:
    waiting = asyncio.Event()
    killed: list[bool] = []

    async def accept(*args: Any) -> None:
        del args

    async def refuse(*args: Any) -> None:
        del args
        raise ConnectionResetError("private-transport-canary")

    async def wait() -> Any:
        waiting.set()
        await asyncio.Event().wait()

    async def kill() -> bool:
        killed.append(True)
        return True

    calls = {"send_stdin": accept, "close_stdin": accept, failing_call: refuse}
    handle = SimpleNamespace(wait=wait, kill=kill, **calls)

    async def run(script: str, **options: Any) -> Any:
        del script, options
        return handle

    sandbox = SimpleNamespace(sandbox_id="cancel", commands=SimpleNamespace(run=run), files=None)
    runner = E2BRunner(sandbox, cancel_timeout_s=30, e2b_module=SimpleNamespace())
    task = asyncio.create_task(runner.exec(ExecCommand.process("cat"), stdin="input"))
    await asyncio.wait_for(waiting.wait(), 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 10)
    assert killed == [True]
    assert runner.lifecycle_state == "reusable"


@pytest.mark.anyio
async def test_workspace_operations_end_before_their_stdin_is_closed(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_bytes(b"a")
    runner = _process_runner(tmp_path)
    workspace = RunnerWorkspace(runner, python_executable=sys.executable)
    assert (await workspace.list()).paths == ("a.txt",)
    await workspace.delete("a.txt")
    assert not (tmp_path / "a.txt").exists()
    assert runner.lifecycle_state == "reusable"


@pytest.mark.anyio
@pytest.mark.parametrize("exits_before", ["close", "no-close"])
async def test_guard_operations_end_before_their_stdin_is_closed(
    tmp_path: Path, exits_before: _Exits
) -> None:
    (tmp_path / "a.txt").write_bytes(b"a")
    runner = _process_runner(tmp_path, exits_before=exits_before)
    workspace = RunnerWorkspace(runner, python_executable=sys.executable)
    read = await workspace.read_bytes("a.txt")
    assert read.content == b"a" and read.revision is not None
    await workspace.require_absent("b.txt")
    await workspace.move_if_revision("a.txt", "b.txt", expected_source_revision=read.revision)
    await workspace.delete_if_revision("b.txt", expected_revision=read.revision)
    assert not list(tmp_path.glob("*.txt"))
    assert runner.lifecycle_state == "reusable"


@pytest.mark.anyio
async def test_a_guard_operation_without_python_fails_but_keeps_the_runner(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_bytes(b"a")
    runner = _process_runner(tmp_path, exits_before="send")
    workspace = RunnerWorkspace(runner, python_executable="python3-missing")
    # The program is the command's stdin, so the failed send hides why the guest exited.
    with pytest.raises(RunnerExecutionError):
        await workspace.read_bytes("a.txt")
    assert runner.lifecycle_state == "reusable"


@pytest.mark.anyio
@pytest.mark.parametrize("failing_call", ["send_stdin", "close_stdin"])
@pytest.mark.parametrize("stream", ["open", "broken"])
@pytest.mark.parametrize("timeout_s", [None, 60])
@pytest.mark.parametrize("kill_succeeds", [True, False])
async def test_a_stdin_call_that_fails_without_an_exit_is_a_transport_failure(
    failing_call: str, stream: str, timeout_s: int | None, kill_succeeds: bool
) -> None:
    killed: list[bool] = []

    async def accept(*args: Any) -> None:
        del args

    async def refuse(*args: Any) -> None:
        del args
        raise ConnectionResetError("private-transport-canary")

    async def wait() -> Any:
        if stream == "broken":
            raise ConnectionResetError("private-stream-canary")
        await asyncio.Event().wait()

    async def kill() -> bool:
        killed.append(True)
        return kill_succeeds

    calls = {"send_stdin": accept, "close_stdin": accept, failing_call: refuse}
    handle = SimpleNamespace(wait=wait, kill=kill, **calls)

    async def run(script: str, **options: Any) -> Any:
        del script, options
        return handle

    sandbox = SimpleNamespace(sandbox_id="alive", commands=SimpleNamespace(run=run), files=None)
    runner = E2BRunner(sandbox, cancel_timeout_s=0.05, e2b_module=SimpleNamespace())
    with pytest.raises(RunnerExecutionError) as caught:
        await asyncio.wait_for(
            runner.exec(ExecCommand.process("cat"), stdin="input", timeout_s=timeout_s), 10
        )
    assert "canary" not in str(caught.value)
    assert killed == [True]
    assert caught.value.artifacts[-1]["status"] == ("completed" if kill_succeeds else "failed")
    assert runner.lifecycle_state == ("reusable" if kill_succeeds else "poisoned")


class _StalledHandle:
    """A running command whose named stdin call does not return until released."""

    def __init__(self, stalled_call: str, *, cancel_error: Exception | None = None) -> None:
        self._stalled_call = stalled_call
        self._cancel_error = cancel_error
        self.stalled = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[str] = []

    async def _call(self, name: str) -> None:
        self.calls.append(name)
        if name != self._stalled_call:
            return
        self.stalled.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.calls.append("cancelled")
            if self._cancel_error is not None:
                raise self._cancel_error from None
            raise

    async def send_stdin(self, data: str) -> None:
        del data
        await self._call("send_stdin")

    async def close_stdin(self) -> None:
        await self._call("close_stdin")

    async def wait(self) -> Any:
        self.calls.append("wait")
        return SimpleNamespace(stdout="done", stderr="", exit_code=0)

    async def kill(self) -> bool:
        self.calls.append("kill")
        return True

    def runner(self) -> E2BRunner:
        async def run(script: str, **options: Any) -> _StalledHandle:
            del script, options
            return self

        sandbox = SimpleNamespace(
            sandbox_id="stalled", commands=SimpleNamespace(run=run), files=SimpleNamespace()
        )
        return E2BRunner(sandbox, e2b_module=SimpleNamespace())


_CALLS_BEFORE_STALL = {
    "send_stdin": ["send_stdin"],
    "close_stdin": ["send_stdin", "close_stdin"],
}


@pytest.mark.anyio
@pytest.mark.parametrize("stalled_call", ["send_stdin", "close_stdin"])
@pytest.mark.parametrize("cancel_error", [None, ConnectionResetError("reset")])
async def test_a_stdin_call_that_outlasts_the_deadline_times_the_command_out(
    stalled_call: str, cancel_error: Exception | None
) -> None:
    handle = _StalledHandle(stalled_call, cancel_error=cancel_error)
    runner = handle.runner()
    tasks = asyncio.all_tasks()
    # Well under the cancel timeout, so a wait for the command's end would show.
    result = await asyncio.wait_for(
        runner.exec(ExecCommand.process("cat"), stdin="input", timeout_s=1), 4
    )
    assert (result.timed_out, result.exit_code) == (True, -9)
    assert result.artifacts[-1]["status"] == "completed"
    # Never asked for a result: the deadline has passed.
    assert handle.calls == [*_CALLS_BEFORE_STALL[stalled_call], "cancelled", "kill"]
    assert runner.lifecycle_state == "reusable"
    await asyncio.sleep(0)
    assert asyncio.all_tasks() <= tasks


@pytest.mark.anyio
@pytest.mark.parametrize("stalled_call", ["send_stdin", "close_stdin"])
async def test_a_slow_stdin_call_is_not_cut_short_without_a_deadline(stalled_call: str) -> None:
    handle = _StalledHandle(stalled_call)
    task = asyncio.create_task(handle.runner().exec(ExecCommand.process("cat"), stdin="input"))
    await asyncio.wait_for(handle.stalled.wait(), 10)
    done, _ = await asyncio.wait({task}, timeout=0.1)
    assert not done
    handle.release.set()
    result = await asyncio.wait_for(task, 10)
    assert (result.stdout, result.exit_code, result.timed_out) == ("done", 0, False)
    assert handle.calls == ["send_stdin", "close_stdin", "wait"]


@pytest.mark.anyio
@pytest.mark.parametrize("operation", ["read_bytes", "delete"])
async def test_a_workspace_timeout_covers_sending_the_guard_program(operation: str) -> None:
    handle = _StalledHandle("send_stdin")
    workspace = E2BWorkspace(handle.runner(), request_timeout_s=1)
    with pytest.raises(RuntimeError, match="guard command timed out"):
        await asyncio.wait_for(getattr(workspace, operation)("a.txt"), 4)
    assert handle.calls == ["send_stdin", "cancelled", "kill"]
