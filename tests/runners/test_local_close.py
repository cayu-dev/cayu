"""LocalRunner.close() stops in-flight subprocesses and reports cleanup evidence."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr
from tests.provider_traceback_assertions import is_cayu_source_filename

from cayu.runners import ExecCommand, LocalRunner
from cayu.runners import _subprocess as subprocess_module
from cayu.runners.base import (
    RunnerClosedError,
    RunnerExecutionError,
    runner_workspace_mutation_settlement,
)
from cayu.tools._redaction import InvocationRedactorSnapshot
from cayu.tools._resources import InvocationWorkspaceMutationOwner
from cayu.tools._runner import invocation_runner_handle
from cayu.vaults.base import ResolvedSecret, SecretRef
from cayu.vaults.redaction import SecretRedactor

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")


def _process_alive(pid: int) -> bool:
    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.exists():
        try:
            state = proc_stat.read_text().rsplit(") ", 1)[1][0]
        except (FileNotFoundError, ProcessLookupError):
            return False
        return state not in "ZX"
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _force_kill(pid: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.kill(pid, signal.SIGKILL)


def test_close_stops_inflight_subprocess_promptly_with_confirmed_cleanup(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        pid_file = tmp_path / "pid"
        runner = LocalRunner(tmp_path)
        running = asyncio.create_task(
            runner.exec(ExecCommand.bash("echo $$ > pid.tmp && mv pid.tmp pid && exec sleep 60"))
        )
        pid: int | None = None
        try:
            async with asyncio.timeout(10):
                while not pid_file.exists():
                    assert not running.done()
                    await asyncio.sleep(0.01)
            pid = int(pid_file.read_text().strip())
            assert _process_alive(pid)

            await asyncio.wait_for(runner.close(), timeout=2.0)
            assert runner.is_closed is True
            assert runner.lifecycle_state == "closed"

            with pytest.raises(RunnerClosedError, match="LocalRunner is closed") as caught:
                await asyncio.wait_for(running, timeout=2.0)

            assert not _process_alive(pid)
            assert (
                runner_workspace_mutation_settlement(result=None, error=caught.value) == "complete"
            )
            artifacts = getattr(caught.value, "artifacts", None)
            assert isinstance(artifacts, list) and len(artifacts) == 1
            assert artifacts[0]["type"] == "cayu.runner_cleanup.v1"
            assert artifacts[0]["adapter"] == "local"
            assert artifacts[0]["action"] == "kill_command"
            assert artifacts[0]["status"] == "completed"

            with pytest.raises(RunnerClosedError, match="LocalRunner is closed"):
                await runner.exec(ExecCommand.bash("echo after-close"))
        finally:
            if not running.done():
                running.cancel()
            await asyncio.gather(running, return_exceptions=True)
            if pid is not None and _process_alive(pid):
                _force_kill(pid)

    asyncio.run(scenario())


def test_close_during_secret_resolution_prevents_spawn_and_raises_runner_closed(
    tmp_path: Path,
) -> None:
    secret_canary = "local-close-secret-resolution-canary"

    class _SlowResolver:
        def __init__(self) -> None:
            self.resolving = asyncio.Event()
            self.release = asyncio.Event()

        async def resolve(
            self,
            ref: SecretRef,
            *,
            scope: dict[str, Any] | None = None,
        ) -> ResolvedSecret:
            del scope
            self.resolving.set()
            await self.release.wait()
            return ResolvedSecret(
                name=ref.name,
                value=SecretStr(secret_canary),
            )

    async def scenario() -> None:
        resolver = _SlowResolver()
        runner = LocalRunner(
            tmp_path,
            secret_env={"API_TOKEN": SecretRef(name="api_token")},
            secret_resolver=resolver,
        )
        marker = tmp_path / "should_not_exist"
        running = asyncio.create_task(
            runner.exec(
                ExecCommand.bash("touch should_not_exist"),
                env={"EXTRA_TOKEN": secret_canary},
            )
        )
        try:
            await asyncio.wait_for(resolver.resolving.wait(), timeout=5.0)
            await asyncio.wait_for(runner.close(), timeout=2.0)
            resolver.release.set()

            with pytest.raises(RunnerClosedError) as caught:
                await asyncio.wait_for(running, timeout=2.0)

            assert not marker.exists()
            assert (
                runner_workspace_mutation_settlement(result=None, error=caught.value) == "complete"
            )
            tb = caught.value.__traceback__
            while tb is not None:
                if is_cayu_source_filename(tb.tb_frame.f_code.co_filename):
                    for value in tb.tb_frame.f_locals.values():
                        assert secret_canary not in repr(value)
                tb = tb.tb_next
        finally:
            resolver.release.set()
            if not running.done():
                running.cancel()
            await asyncio.gather(running, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="reads /proc")
def test_close_during_subprocess_launch_stops_launched_process_group(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        connect = loop.connect_write_pipe
        child = tmp_path / "child"
        close_task: asyncio.Task[None] | None = None

        async def close_before_connecting(*args: Any) -> Any:
            nonlocal close_task
            async with asyncio.timeout(10):
                while not child.exists():
                    await asyncio.sleep(0.01)
            close_task = asyncio.create_task(runner.close())
            await asyncio.sleep(0.02)
            return await connect(*args)

        loop.connect_write_pipe = close_before_connecting  # type: ignore[method-assign]
        runner = LocalRunner(tmp_path)
        running = asyncio.create_task(
            runner.exec(
                ExecCommand.bash("sleep 60 & echo $! > child.tmp; mv child.tmp child; wait")
            )
        )
        pid: int | None = None
        try:
            with pytest.raises(RunnerClosedError) as caught:
                await asyncio.wait_for(running, timeout=5.0)
            assert close_task is not None
            await asyncio.wait_for(close_task, timeout=5.0)
            pid = int(child.read_text().strip())
            assert not _process_alive(pid)
            assert (
                runner_workspace_mutation_settlement(result=None, error=caught.value) == "complete"
            )
        finally:
            loop.connect_write_pipe = connect  # type: ignore[method-assign]
            if not running.done():
                running.cancel()
            await asyncio.gather(running, return_exceptions=True)
            if close_task is not None and not close_task.done():
                await asyncio.gather(close_task, return_exceptions=True)
            if pid is not None and _process_alive(pid):
                _force_kill(pid)

    asyncio.run(scenario())


@pytest.mark.parametrize("order", ["close_first", "caller_first"])
def test_caller_cancellation_concurrent_with_close_preserves_cancelled_error(
    tmp_path: Path, order: str
) -> None:
    started = threading.Event()
    release = threading.Event()

    class _BlockingInput:
        def read(self, size: int) -> bytes:
            started.set()
            if not release.wait(10):
                raise TimeoutError("test stream not released")
            return b""

    async def scenario() -> None:
        runner = LocalRunner(tmp_path, inherit_env=False)
        running = asyncio.create_task(
            runner.exec_stream(
                ExecCommand.process(sys.executable, "-c", "import time; time.sleep(60)"),
                stdin=_BlockingInput(),
            )
        )
        close_task: asyncio.Task[None] | None = None
        try:
            async with asyncio.timeout(10):
                while not started.is_set():
                    assert not running.done()
                    await asyncio.sleep(0.01)

            if order == "close_first":
                close_task = asyncio.create_task(runner.close())
                await asyncio.sleep(0.05)
                assert not close_task.done()
                assert not running.done()
                running.cancel("caller cancellation")
                await asyncio.sleep(0.05)
            else:
                running.cancel("caller cancellation")
                await asyncio.sleep(0.05)
                assert not running.done()
                close_task = asyncio.create_task(runner.close())
                await asyncio.sleep(0.05)
                assert not close_task.done()

            release.set()
            with pytest.raises(asyncio.CancelledError, match="caller cancellation") as caught:
                await asyncio.wait_for(running, timeout=5.0)
            assert running.cancelled()
            assert (
                runner_workspace_mutation_settlement(result=None, error=caught.value) == "complete"
            )
            assert close_task is not None
            await asyncio.wait_for(close_task, timeout=5.0)
            assert runner.is_closed is True
            assert runner.lifecycle_state == "closed"
        finally:
            release.set()
            if not running.done():
                running.cancel()
            await asyncio.gather(running, return_exceptions=True)
            if close_task is not None:
                await asyncio.gather(close_task, return_exceptions=True)
            await runner.close()

    asyncio.run(scenario())


def test_concurrent_and_repeated_close_wait_for_cleanup_and_are_idempotent(
    tmp_path: Path,
) -> None:
    started = threading.Event()
    release = threading.Event()

    class _BlockingInput:
        def read(self, size: int) -> bytes:
            started.set()
            if not release.wait(10):
                raise TimeoutError("test stream not released")
            return b""

    async def scenario() -> None:
        runner = LocalRunner(tmp_path, inherit_env=False)
        running = asyncio.create_task(
            runner.exec_stream(
                ExecCommand.process(sys.executable, "-c", "import time; time.sleep(60)"),
                stdin=_BlockingInput(),
            )
        )
        first_close: asyncio.Task[None] | None = None
        second_close: asyncio.Task[None] | None = None
        try:
            async with asyncio.timeout(10):
                while not started.is_set():
                    assert not running.done()
                    await asyncio.sleep(0.01)

            first_close = asyncio.create_task(runner.close())
            second_close = asyncio.create_task(runner.close())
            await asyncio.sleep(0.05)
            assert not first_close.done()
            assert not second_close.done()
            assert runner.is_closed is False
            assert runner.lifecycle_state == "closing"

            release.set()
            await asyncio.wait_for(asyncio.gather(first_close, second_close), timeout=5.0)
            assert runner.is_closed is True
            assert runner.lifecycle_state == "closed"

            with pytest.raises(RunnerClosedError) as caught:
                await asyncio.wait_for(running, timeout=5.0)
            assert (
                runner_workspace_mutation_settlement(result=None, error=caught.value) == "complete"
            )

            # Repeated close after settlement is a clean no-op.
            await asyncio.wait_for(runner.close(), timeout=2.0)
            assert runner.is_closed is True
        finally:
            release.set()
            if not running.done():
                running.cancel()
            await asyncio.gather(running, return_exceptions=True)
            for task in (first_close, second_close):
                if task is not None:
                    await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_cancelled_close_still_stops_subprocess_and_redelivers_cancellation(
    tmp_path: Path,
) -> None:
    started = threading.Event()
    release = threading.Event()

    class _BlockingInput:
        def read(self, size: int) -> bytes:
            started.set()
            if not release.wait(10):
                raise TimeoutError("test stream not released")
            return b""

    async def scenario() -> None:
        runner = LocalRunner(tmp_path, inherit_env=False)
        running = asyncio.create_task(
            runner.exec_stream(
                ExecCommand.process(sys.executable, "-c", "import time; time.sleep(60)"),
                stdin=_BlockingInput(),
            )
        )
        close_task: asyncio.Task[None] | None = None
        try:
            async with asyncio.timeout(10):
                while not started.is_set():
                    assert not running.done()
                    await asyncio.sleep(0.01)

            close_task = asyncio.create_task(runner.close())
            await asyncio.sleep(0.05)
            assert not close_task.done()

            close_task.cancel("stop close wait")
            await asyncio.sleep(0.05)
            # Cleanup stays owned instead of stranding the subprocess.
            assert not close_task.done()
            assert runner.lifecycle_state == "closing"

            release.set()
            with pytest.raises(asyncio.CancelledError, match="stop close wait"):
                await asyncio.wait_for(close_task, timeout=5.0)
            assert close_task.cancelled()
            assert close_task.cancelling() == 1
            assert runner.is_closed is True
            assert runner.lifecycle_state == "closed"

            with pytest.raises(RunnerClosedError) as caught:
                await asyncio.wait_for(running, timeout=5.0)
            assert (
                runner_workspace_mutation_settlement(result=None, error=caught.value) == "complete"
            )
        finally:
            release.set()
            if not running.done():
                running.cancel()
            await asyncio.gather(running, return_exceptions=True)
            if close_task is not None:
                await asyncio.gather(close_task, return_exceptions=True)

    asyncio.run(scenario())


def test_close_with_unconfirmed_cleanup_propagates_uncertain_artifact_and_poisons_exec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_kill_and_wait = subprocess_module._kill_process_and_wait

    async def unconfirmed_kill_and_wait(*args: Any, **kwargs: Any) -> bool:
        await original_kill_and_wait(*args, **kwargs)
        return False

    monkeypatch.setattr(subprocess_module, "_kill_process_and_wait", unconfirmed_kill_and_wait)

    async def scenario() -> None:
        pid_file = tmp_path / "pid"
        runner = LocalRunner(tmp_path)
        running = asyncio.create_task(
            runner.exec(ExecCommand.bash("echo $$ > pid.tmp && mv pid.tmp pid && exec sleep 60"))
        )
        pid: int | None = None
        try:
            async with asyncio.timeout(10):
                while not pid_file.exists():
                    assert not running.done()
                    await asyncio.sleep(0.01)
            pid = int(pid_file.read_text().strip())

            await asyncio.wait_for(runner.close(), timeout=5.0)

            with pytest.raises(RunnerClosedError) as caught:
                await asyncio.wait_for(running, timeout=5.0)

            artifacts = getattr(caught.value, "artifacts", None)
            assert isinstance(artifacts, list) and len(artifacts) == 1
            assert artifacts[0]["status"] == "failed"
            assert (
                runner_workspace_mutation_settlement(result=None, error=caught.value) == "uncertain"
            )
            assert runner._exec_poisoned is True
            assert runner._exec_closed is True
        finally:
            if not running.done():
                running.cancel()
            await asyncio.gather(running, return_exceptions=True)
            if pid is not None and _process_alive(pid):
                _force_kill(pid)

    asyncio.run(scenario())


def test_close_does_not_retain_raw_environment_in_traceback(tmp_path: Path) -> None:
    secret_canary = "local-close-traceback-env-canary"
    resolved_secret_canary = "local-close-traceback-resolved-secret-canary"

    class _ImmediateResolver:
        async def resolve(
            self,
            ref: SecretRef,
            *,
            scope: dict[str, Any] | None = None,
        ) -> ResolvedSecret:
            del scope
            return ResolvedSecret(
                name=ref.name,
                value=SecretStr(resolved_secret_canary),
            )

    async def scenario() -> RunnerClosedError:
        pid_file = tmp_path / "pid"
        runner = LocalRunner(
            tmp_path,
            secret_env={"RESOLVED_SECRET_TOKEN": SecretRef(name="resolved_secret")},
            secret_resolver=_ImmediateResolver(),
        )
        running = asyncio.create_task(
            runner.exec(
                ExecCommand.bash("echo $$ > pid.tmp && mv pid.tmp pid && exec sleep 60"),
                env={"WORKLOAD_TOKEN": secret_canary},
            )
        )
        pid: int | None = None
        try:
            async with asyncio.timeout(10):
                while not pid_file.exists():
                    assert not running.done()
                    await asyncio.sleep(0.01)
            pid = int(pid_file.read_text().strip())
            await asyncio.wait_for(runner.close(), timeout=2.0)
            with pytest.raises(RunnerClosedError) as caught:
                await asyncio.wait_for(running, timeout=2.0)
            return caught.value
        finally:
            if not running.done():
                running.cancel()
            await asyncio.gather(running, return_exceptions=True)
            if pid is not None and _process_alive(pid):
                _force_kill(pid)

    error = asyncio.run(scenario())
    tb = error.__traceback__
    while tb is not None:
        if is_cayu_source_filename(tb.tb_frame.f_code.co_filename):
            for name, value in tb.tb_frame.f_locals.items():
                rendered = repr(value)
                assert secret_canary not in rendered, (
                    tb.tb_frame.f_code.co_filename,
                    tb.tb_frame.f_code.co_name,
                    name,
                )
                assert resolved_secret_canary not in rendered, (
                    tb.tb_frame.f_code.co_filename,
                    tb.tb_frame.f_code.co_name,
                    name,
                )
        tb = tb.tb_next


def test_close_stops_multiple_concurrent_subprocesses(tmp_path: Path) -> None:
    async def scenario() -> None:
        runner = LocalRunner(tmp_path)
        first_pid_file = tmp_path / "pid1"
        second_pid_file = tmp_path / "pid2"
        first = asyncio.create_task(
            runner.exec(ExecCommand.bash("echo $$ > pid1.tmp && mv pid1.tmp pid1 && exec sleep 60"))
        )
        second = asyncio.create_task(
            runner.exec(ExecCommand.bash("echo $$ > pid2.tmp && mv pid2.tmp pid2 && exec sleep 60"))
        )
        pids: list[int] = []
        try:
            async with asyncio.timeout(10):
                while not (first_pid_file.exists() and second_pid_file.exists()):
                    assert not first.done() and not second.done()
                    await asyncio.sleep(0.01)
            pids = [
                int(first_pid_file.read_text().strip()),
                int(second_pid_file.read_text().strip()),
            ]
            assert all(_process_alive(pid) for pid in pids)

            await asyncio.wait_for(runner.close(), timeout=2.0)
            assert runner.is_closed is True

            for task in (first, second):
                with pytest.raises(RunnerClosedError) as caught:
                    await asyncio.wait_for(task, timeout=2.0)
                assert (
                    runner_workspace_mutation_settlement(result=None, error=caught.value)
                    == "complete"
                )
            assert all(not _process_alive(pid) for pid in pids)
        finally:
            for task in (first, second):
                if not task.done():
                    task.cancel()
            await asyncio.gather(first, second, return_exceptions=True)
            for pid in pids:
                if _process_alive(pid):
                    _force_kill(pid)

    asyncio.run(scenario())


def test_close_before_scheduled_exec_runs_emits_no_warning(tmp_path: Path) -> None:
    async def scenario() -> None:
        runner = LocalRunner(tmp_path)
        marker = tmp_path / "never_created"
        running = asyncio.create_task(runner.exec(ExecCommand.bash("touch never_created")))
        async with asyncio.timeout(2.0):
            await runner.close()
        with pytest.raises(RunnerClosedError) as caught:
            await asyncio.wait_for(running, timeout=2.0)
        assert runner_workspace_mutation_settlement(result=None, error=caught.value) == "complete"
        assert not marker.exists()

    asyncio.run(scenario())


def test_close_after_yielding_before_queued_exec_starts_prevents_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawns = 0
    original_spawn = asyncio.create_subprocess_shell

    async def spy_spawn(*args: Any, **kwargs: Any) -> Any:
        nonlocal spawns
        spawns += 1
        return await original_spawn(*args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_shell", spy_spawn)

    async def scenario() -> None:
        runner = LocalRunner(tmp_path)
        marker = tmp_path / "marker"
        running = asyncio.create_task(runner.exec(ExecCommand.bash(": > marker")))
        # Let runner.exec() register its inner task without letting that task run yet.
        await asyncio.sleep(0)
        async with asyncio.timeout(2.0):
            await runner.close()
        with pytest.raises(RunnerClosedError) as caught:
            await asyncio.wait_for(running, timeout=2.0)
        assert runner_workspace_mutation_settlement(result=None, error=caught.value) == "complete"
        assert spawns == 0
        assert not marker.exists()
        assert runner.is_closed is True
        assert runner.lifecycle_state == "closed"
        assert runner._exec_poisoned is False

    asyncio.run(scenario())


def test_close_during_invocation_dispatch_before_exec_settles_cleanly(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        runner = LocalRunner(tmp_path)
        unproven: list[object] = []
        owner = InvocationWorkspaceMutationOwner(on_settlement_unproven=unproven.append)
        closed_during_observer = False

        async def observe(phase: str, payload: dict[str, Any], revision: int) -> None:
            nonlocal closed_during_observer
            del payload, revision
            if phase == "started" and not closed_during_observer:
                closed_during_observer = True
                await runner.close()

        handle = invocation_runner_handle(
            runner,
            redactor_snapshot_provider=lambda: InvocationRedactorSnapshot(
                revision=0,
                redactor=SecretRedactor(),
            ),
            mutation_owner=owner,
            execution_observer=observe,
        )
        assert handle is not None
        marker = tmp_path / "never_ran"
        with pytest.raises(RunnerExecutionError) as caught:
            await handle.exec(ExecCommand.bash("touch never_ran"))
        assert closed_during_observer is True
        assert caught.value.diagnostic["error_type"] == "RunnerClosedError"
        assert not marker.exists()
        await owner.seal_and_wait()
        assert unproven == []

    asyncio.run(scenario())
