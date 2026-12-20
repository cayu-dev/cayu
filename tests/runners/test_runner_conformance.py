from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from examples._runner_conformance import verify_bounded_output_drain
from tests.runners.conformance import (
    CapabilityClaim,
    ConformanceEvidence,
    RunnerCapabilities,
    RunnerConformanceRegistration,
    RunnerHarness,
)
from tests.runners.lambda_microvm_harness import (
    DEFAULT_SIDECAR_BOOT_ID,
    KUBERNETES_SANDBOX_TOKEN,
    ConformanceLambdaClient,
    KubernetesSupervisorTransport,
    OwnerFencedTransport,
    SupervisorTransport,
    guest_lifecycle_hook,
)

import cayu.runners
import cayu.runners as runners_module
from cayu.runners._cleanup import RunnerCleanupPolicy
from cayu.runners._sidecar_runner import SidecarLimits
from cayu.runners._sidecar_transport import SidecarEndpointTransientError, SidecarProtocolError
from cayu.runners._subprocess import SubprocessCommand, run_subprocess
from cayu.runners.aws_lambda_microvm import (
    LAMBDA_MICROVM_PROTOCOL_VERSION,
    LambdaMicroVMEndpointTransientError,
    LambdaMicroVMProtocolError,
    LambdaMicroVMRunner,
)
from cayu.runners.base import (
    ExecCommand,
    ExecResult,
    Runner,
    RunnerSystemExecutionMode,
    attach_cancellation_artifacts,
)
from cayu.runners.docker import DockerRunner
from cayu.runners.e2b import E2BRunner
from cayu.runners.kubernetes_sandbox import KubernetesSandboxRunner
from cayu.runners.launched import LaunchedRunner
from cayu.runners.local import LocalRunner

ORPHAN_WRITE_DELAY_SECONDS = 0.5
ORPHAN_OBSERVATION_DELAY_SECONDS = 0.6
SETSID_PROBE = "if setsid -w true >/dev/null 2>&1; then "


def _local_process_running(pid: int) -> bool:
    try:
        if sys.platform == "linux":
            state = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
            return state.rpartition(")")[2].split()[0] != "Z"
        os.kill(pid, 0)
    except (FileNotFoundError, ProcessLookupError):
        return False
    return True


async def _local_factory(root: Path, _monkeypatch: pytest.MonkeyPatch) -> RunnerHarness:
    return RunnerHarness(LocalRunner(root, inherit_env=False), root)


class _SystemLaneLocalRunner(LocalRunner):
    """Records system-lane commands that reach the wrapped runner directly."""

    def __init__(self, root: Path) -> None:
        super().__init__(root, inherit_env=False)
        self.system_lanes: list[str] = []

    async def exec_system(self, command: ExecCommand, **kwargs: Any) -> ExecResult:
        self.system_lanes.append("trusted")
        return await super().exec_system(command, **kwargs)


async def _launched_local_factory(root: Path, _monkeypatch: pytest.MonkeyPatch) -> RunnerHarness:
    inner = _SystemLaneLocalRunner(root)
    # ``env`` replaces itself with the command, like most launchers' final exec.
    return RunnerHarness(
        LaunchedRunner(inner, ("env",)), root, system_execution_profiles=inner.system_lanes
    )


async def _run_cli_guest_locally(command: SubprocessCommand, **kwargs: object):
    argv = command.argv
    assert argv is not None
    if len(argv) < 2 or argv[-2] != "-c":
        return await run_subprocess(
            SubprocessCommand(argv=[sys.executable, "-c", "pass"]),
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        )
    is_supervised_command = "-w" in argv
    cwd = argv[argv.index("-w") + 1] if is_supervised_command else "/"
    environment = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    if "--env-file" in argv:
        env_path = Path(argv[argv.index("--env-file") + 1])
        for line in env_path.read_text(encoding="utf-8").splitlines():
            key, value = line.split("=", 1)
            environment[key] = value
    assert argv[-2] == "-c"
    guest_script = argv[-1]
    if is_supervised_command:
        assert guest_script.count(SETSID_PROBE) == 1, (
            "CLI guest wrapper setsid probe drifted; update the deterministic fixture rewrite."
        )
        guest_script = guest_script.replace(SETSID_PROBE, "if false; then ", 1)
    # run_subprocess already owns a fresh host process group. Force the guest
    # wrapper's portable fallback so Linux `setsid` cannot fork away from that
    # group merely because this deterministic fixture is not a real container.
    return await run_subprocess(
        SubprocessCommand(shell=guest_script),
        cwd=cwd,
        env=environment,
        timeout_s=kwargs.get("timeout_s"),  # type: ignore[arg-type]
        stdin=kwargs.get("stdin"),  # type: ignore[arg-type]
        output_limit_bytes=kwargs.get("output_limit_bytes"),  # type: ignore[arg-type]
    )


async def _docker_factory(root: Path, monkeypatch: pytest.MonkeyPatch) -> RunnerHarness:
    return await _docker_cleanup_factory(root, monkeypatch, "command")


async def _docker_cleanup_factory(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    cleanup_policy: RunnerCleanupPolicy,
) -> RunnerHarness:
    monkeypatch.setattr("cayu.runners.docker.run_subprocess", _run_cli_guest_locally)
    return RunnerHarness(
        DockerRunner(
            "cayu-conformance",
            default_cwd=str(root),
            docker_path="/conformance/docker",
            close_action="none",
            cancellation_cleanup=cleanup_policy,
            timeout_cleanup=cleanup_policy,
        ),
        root,
    )


class _LocalE2BHandle:
    def __init__(self, script: str, options: dict[str, Any]) -> None:
        self.script = script
        self.options = options
        self.stdin_parts: list[str] = []
        self._process: asyncio.subprocess.Process | None = None
        self._start_task: asyncio.Task[asyncio.subprocess.Process] | None = None

    async def send_stdin(self, data: str) -> None:
        self.stdin_parts.append(data)

    async def close_stdin(self) -> None:
        return None

    async def wait(self) -> Any:
        environment = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            **self.options.get("envs", {}),
        }
        self._start_task = asyncio.create_task(
            asyncio.create_subprocess_shell(
                self.script,
                cwd=self.options["cwd"],
                env=environment,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        )
        # Cancellation can arrive after the child starts but before asyncio
        # hands back its handle. Keep that launch owned so kill() can join it.
        self._process = await asyncio.shield(self._start_task)
        if self._process.stdin is not None:
            if self.options.get("stdin"):
                self._process.stdin.write("".join(self.stdin_parts).encode("utf-8"))
                await self._process.stdin.drain()
            self._process.stdin.close()
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []

        async def pump(
            stream: asyncio.StreamReader | None,
            callback: Any,
            parts: list[str],
        ) -> None:
            if stream is None:
                return
            while chunk := await stream.read(8192):
                text = chunk.decode("utf-8", errors="replace")
                parts.append(text)
                if callback is not None:
                    await callback(text)

        stdout_task = asyncio.create_task(
            pump(self._process.stdout, self.options.get("on_stdout"), stdout_parts)
        )
        stderr_task = asyncio.create_task(
            pump(self._process.stderr, self.options.get("on_stderr"), stderr_parts)
        )
        try:
            exit_code = await self._process.wait()
            await asyncio.gather(stdout_task, stderr_task)
        except asyncio.CancelledError:
            _kill_local_process(self._process)
            await self._process.wait()
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
            raise
        return SimpleNamespace(
            stdout="".join(stdout_parts),
            stderr="".join(stderr_parts),
            exit_code=exit_code,
        )

    async def kill(self) -> bool:
        if self._start_task is not None:
            self._process = await asyncio.shield(self._start_task)
        if self._process is not None and self._process.returncode is None:
            _kill_local_process(self._process)
            await self._process.wait()
        return True


def test_e2b_fixture_cancellation_retains_launch_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        launched = asyncio.Event()
        handoff = asyncio.Event()
        process: asyncio.subprocess.Process | None = None
        real_create = asyncio.create_subprocess_shell

        async def delayed_create(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
            nonlocal process
            process = await real_create(*args, **kwargs)
            launched.set()
            await handoff.wait()
            return process

        monkeypatch.setattr(asyncio, "create_subprocess_shell", delayed_create)
        handle = _LocalE2BHandle("sleep 30", {"cwd": str(tmp_path)})
        waiter = asyncio.create_task(handle.wait())
        try:
            async with asyncio.timeout(10):
                await launched.wait()
                waiter.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiter
                cleanup = asyncio.create_task(handle.kill())
                await asyncio.sleep(0)
                handoff.set()
                await cleanup
                assert process is not None and process.returncode is not None
        finally:
            handoff.set()
            if process is not None:
                _kill_local_process(process)
                await process.wait()
            if not waiter.done():
                waiter.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await waiter

    asyncio.run(run())


class _LocalE2BCommands:
    async def run(self, script: str, **options: Any) -> Any:
        if options.get("background"):
            return _LocalE2BHandle(script, dict(options))
        result = await run_subprocess(
            SubprocessCommand(shell=script),
            cwd=options.get("cwd"),
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), **options.get("envs", {})},
        )
        return SimpleNamespace(
            stdout=result.stdout,
            stderr=result.stderr,
            exit_code=result.exit_code,
        )


class _LocalE2BSandbox:
    def __init__(self) -> None:
        self.sandbox_id = "conformance-e2b"
        self.commands = _LocalE2BCommands()
        self.files = object()

    async def kill(self) -> bool:
        return True


async def _e2b_factory(root: Path, _monkeypatch: pytest.MonkeyPatch) -> RunnerHarness:
    return await _e2b_cleanup_factory(root, _monkeypatch, "command")


async def _e2b_cleanup_factory(
    root: Path,
    _monkeypatch: pytest.MonkeyPatch,
    cleanup_policy: RunnerCleanupPolicy,
) -> RunnerHarness:
    return RunnerHarness(
        E2BRunner(
            _LocalE2BSandbox(),
            default_cwd=str(root),
            close_action="none",
            e2b_module=SimpleNamespace(),
            cancellation_cleanup=cleanup_policy,
            timeout_cleanup=cleanup_policy,
        ),
        root,
    )


def _kill_local_process(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    if os.name == "posix":
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
            return
    process.kill()


async def _lambda_microvm_factory(
    root: Path,
    _monkeypatch: pytest.MonkeyPatch,
) -> RunnerHarness:
    return await _lambda_microvm_cleanup_factory(root, _monkeypatch, "command")


async def _lambda_microvm_cleanup_factory(
    root: Path,
    _monkeypatch: pytest.MonkeyPatch,
    cleanup_policy: RunnerCleanupPolicy,
) -> RunnerHarness:
    transport = SupervisorTransport(root)
    return RunnerHarness(
        LambdaMicroVMRunner(
            ConformanceLambdaClient(),
            microvm_id="mvm-conformance",
            endpoint="conformance.lambda-microvm.invalid",
            image_identifier="arn:aws:lambda:us-east-1:123:microvm-image:conformance",
            region_name="us-east-1",
            default_cwd=str(root),
            close_action="none",
            endpoint_transport=transport,
            poll_interval_s=0,
            cancellation_cleanup=cleanup_policy,
            timeout_cleanup=cleanup_policy,
        ),
        root,
        system_execution_profiles=transport.execution_profiles,
    )


class _DelayedE2BCommands(_LocalE2BCommands):
    def __init__(self) -> None:
        self.start_received = asyncio.Event()
        self._delay_next_start = True

    async def run(self, script: str, **options: Any) -> Any:
        if options.get("background") and self._delay_next_start:
            self._delay_next_start = False
            self.start_received.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                await asyncio.sleep(0.15)
                return _LocalE2BHandle(script, dict(options))
        return await super().run(script, **options)


async def _probe_docker_ambiguous_start(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    accepted = asyncio.Event()
    release = asyncio.Event()

    async def remote() -> None:
        await release.wait()
        (root / "late-effect").write_text("original")

    remote_task = asyncio.create_task(remote())

    async def dispatch(*args: Any, **kwargs: Any) -> ExecResult:
        accepted.set()
        await asyncio.shield(remote_task)
        return ExecResult()

    async def probe(*args: Any, **kwargs: Any) -> ExecResult:
        return ExecResult(exit_code=1)

    monkeypatch.setattr("cayu.runners.docker.run_subprocess", dispatch)
    monkeypatch.setattr("cayu.runners.docker._run_docker", probe)
    runner = DockerRunner("owned", docker_path="docker", cancellation_cleanup="none")
    task = asyncio.create_task(runner.exec(ExecCommand.process("true")))
    try:
        await accepted.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled() and task.cancelling() == 1
        assert runner.lifecycle_state == "poisoned"
        with pytest.raises(RuntimeError):
            runner.reopen_exec()
        with pytest.raises(RuntimeError):
            await runner.exec(ExecCommand.process("true"))
        release.set()
        await remote_task
        assert (root / "late-effect").read_text() == "original"
        assert runner.lifecycle_state == "poisoned"
    finally:
        release.set()
        await asyncio.gather(task, remote_task, return_exceptions=True)


async def _probe_e2b_ambiguous_start(
    root: Path,
    _monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox = _LocalE2BSandbox()
    commands = _DelayedE2BCommands()
    sandbox.commands = commands
    runner = E2BRunner(
        sandbox,
        default_cwd=str(root),
        close_action="none",
        cancel_timeout_s=0.05,
        e2b_module=SimpleNamespace(),
    )
    task = asyncio.create_task(
        runner.exec(ExecCommand.process(sys.executable, "-c", "print('late')"))
    )
    await commands.start_received.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError) as exc_info:
        await task
    assert getattr(exc_info.value, "artifacts", [])[0]["status"] == "deferred"
    await asyncio.sleep(0.25)
    result = await runner.exec(ExecCommand.process(sys.executable, "-c", "print('safe')"))
    assert result.stdout == "safe\n"
    await runner.close()


class _DelayedSupervisorTransport(SupervisorTransport):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.start_received = asyncio.Event()
        self.release_start = asyncio.Event()
        self.late_start_tasks: list[asyncio.Task[Any]] = []
        self._delay_next_start = True

    async def start_command(self, *, command_id: str, payload: dict[str, Any], **kwargs: Any):
        if not self._delay_next_start:
            return await super().start_command(command_id=command_id, payload=payload, **kwargs)
        self._delay_next_start = False

        async def land_start() -> Any:
            await self.release_start.wait()
            return await super(_DelayedSupervisorTransport, self).start_command(
                command_id=command_id,
                payload=payload,
                **kwargs,
            )

        task = asyncio.create_task(land_start())
        self.late_start_tasks.append(task)
        self.start_received.set()
        return await asyncio.shield(task)

    async def cancel_command(self, *, command_id: str, **kwargs: Any):
        result = await super().cancel_command(command_id=command_id, **kwargs)
        self.release_start.set()
        return result


async def _assert_ambiguous_start_is_fenced(
    root: Path, runner: Runner, transport: _DelayedSupervisorTransport
) -> None:
    """A start cancelled before its answer never runs late, and the runner stays usable."""
    marker = root / "late.txt"
    task = asyncio.create_task(
        runner.exec(
            ExecCommand.process(
                sys.executable,
                "-c",
                "import pathlib; pathlib.Path('late.txt').write_text('late')",
            )
        )
    )
    await transport.start_received.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError) as exc_info:
        await task
    assert getattr(exc_info.value, "artifacts", [])[0]["status"] == "completed"
    await asyncio.gather(*transport.late_start_tasks)
    await asyncio.sleep(0.05)
    assert not marker.exists()
    result = await runner.exec(ExecCommand.process(sys.executable, "-c", "print('safe')"))
    assert result.stdout == "safe\n"
    await runner.close()


async def _probe_lambda_microvm_ambiguous_start(
    root: Path,
    _monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = _DelayedSupervisorTransport(root)
    runner = LambdaMicroVMRunner(
        ConformanceLambdaClient(),
        microvm_id="mvm-conformance-ambiguous",
        endpoint="conformance.lambda-microvm.invalid",
        default_cwd=str(root),
        close_action="none",
        endpoint_transport=transport,
        poll_interval_s=0,
    )
    await _assert_ambiguous_start_is_fenced(root, runner, transport)


class _ProtocolTransport(OwnerFencedTransport):
    def __init__(
        self,
        *,
        health: dict[str, Any] | None = None,
        command: dict[str, Any] | None = None,
    ) -> None:
        self.health_response = health or {
            "status": "ok",
            "protocol_version": LAMBDA_MICROVM_PROTOCOL_VERSION,
        }
        self.command_response = command or {"state": "not_found"}

    async def health(self, **_kwargs: Any) -> dict[str, Any]:
        return dict(self.health_response)

    async def start_command(self, *, command_id: str, **_kwargs: Any) -> dict[str, Any]:
        return {"command_id": command_id, "state": "accepted"}

    async def get_command(self, *, command_id: str, **_kwargs: Any) -> dict[str, Any]:
        return {"command_id": command_id, **self.command_response}

    async def cancel_command(self, *, command_id: str, **_kwargs: Any) -> dict[str, Any]:
        return {"command_id": command_id, "state": "cancelled"}


async def _probe_lambda_microvm_protocol(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, bool]:
    observed: dict[str, bool] = {}
    mismatch_client = ConformanceLambdaClient()
    try:
        await LambdaMicroVMRunner.create(
            "arn:aws:lambda:us-east-1:123:microvm-image:conformance",
            client=mismatch_client,
            endpoint_transport=_ProtocolTransport(health={"status": "ok", "protocol_version": "1"}),
            default_cwd=str(root),
            ready_timeout_s=0.2,
            poll_interval_s=0,
            cancel_timeout_s=0.2,
        )
    except LambdaMicroVMProtocolError as exc:
        observed["protocol_mismatch"] = "protocol version" in str(exc)
    else:
        observed["protocol_mismatch"] = False
    observed["protocol_mismatch_cleanup"] = mismatch_client.terminate_calls == 1

    for key, response, message in (
        ("unknown_command", {"state": "not_found"}, "unsupported state"),
        ("malformed_state", {"state": 3}, "state must be a string"),
        (
            "incomplete_terminal_snapshot",
            {"state": "completed"},
            "exit_code must be an integer",
        ),
    ):
        runner = LambdaMicroVMRunner(
            ConformanceLambdaClient(),
            microvm_id="mvm-conformance-protocol",
            endpoint="conformance.lambda-microvm.invalid",
            default_cwd=str(root),
            endpoint_transport=_ProtocolTransport(command=response),
            poll_interval_s=0,
        )
        try:
            await runner.exec(ExecCommand.process(sys.executable, "-c", "print('probe')"))
        except LambdaMicroVMProtocolError as exc:
            observed[key] = message in str(exc)
        else:
            observed[key] = False
        await runner.close()
    for scenario in ("transient_poll", "oversized_output"):

        class BoundaryTransport(_ProtocolTransport):
            polls = 0
            case = scenario

            async def get_command(self, *, command_id: str, **kwargs: Any) -> dict[str, Any]:
                self.polls += 1
                if self.case == "transient_poll" and self.polls < 3:
                    raise LambdaMicroVMEndpointTransientError("retryable read")
                return {
                    "command_id": command_id,
                    "state": "completed",
                    "exit_code": 0,
                    "stdout_base64": "" if self.case == "transient_poll" else "A" * 16,
                    "timed_out": False,
                    "cancelled": False,
                    "stderr_base64": "",
                    "stdout_bytes": 0 if self.case == "transient_poll" else 12,
                    "stderr_bytes": 0,
                    "stdout_truncated": False,
                    "stderr_truncated": False,
                }

        transport = BoundaryTransport()
        runner = LambdaMicroVMRunner(
            ConformanceLambdaClient(),
            microvm_id="mvm-conformance-bounds",
            endpoint="conformance.lambda-microvm.invalid",
            default_cwd=str(root),
            endpoint_transport=transport,
            request_timeout_s=1,
        )
        try:
            if scenario == "transient_poll":
                result = await runner.exec(ExecCommand.process("true"))
                observed[scenario] = result.exit_code == 0 and transport.polls == 3
            else:
                with monkeypatch.context() as scoped:
                    scoped.setattr(
                        "cayu.runners.aws_lambda_microvm.LAMBDA_MICROVM_MAX_ENCODED_OUTPUT_BYTES",
                        12,
                    )
                    with pytest.raises(LambdaMicroVMProtocolError, match="byte ceiling"):
                        await runner.exec(ExecCommand.process("true"))
                observed[scenario] = transport.polls == 1
        finally:
            await runner.close()
    return observed


class _FailFirstSuspendClient(ConformanceLambdaClient):
    def __init__(self) -> None:
        super().__init__()
        self._fail_suspend = True

    def suspend_microvm(self, **kwargs: Any) -> dict[str, Any]:
        self.suspend_calls += 1
        if self._fail_suspend:
            self._fail_suspend = False
            raise RuntimeError("transient suspend failure")
        self.state = "SUSPENDED"
        guest_lifecycle_hook("suspend")
        return {}


async def _probe_lambda_microvm_lifecycle(
    root: Path,
    _monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FailFirstSuspendClient()
    runner = LambdaMicroVMRunner(
        client,
        microvm_id="mvm-conformance-lifecycle",
        endpoint="conformance.lambda-microvm.invalid",
        default_cwd=str(root),
        close_action="terminate",
        endpoint_transport=_ProtocolTransport(),
        poll_interval_s=0,
    )
    with pytest.raises(RuntimeError, match="transient suspend failure"):
        await runner.suspend()
    assert runner.lifecycle_state == "poisoned"
    with pytest.raises(RuntimeError):
        await runner.suspend()
    with pytest.raises(RuntimeError, match="poisoned"):
        runner.reopen_exec()
    await runner.close()
    assert client.terminate_calls == 1

    client = ConformanceLambdaClient()
    runner = LambdaMicroVMRunner(
        client,
        microvm_id="mvm-conformance-lifecycle",
        endpoint="conformance.lambda-microvm.invalid",
        default_cwd=str(root),
        close_action="terminate",
        endpoint_transport=_ProtocolTransport(),
        poll_interval_s=0,
    )
    await asyncio.gather(runner.suspend(), runner.suspend())
    assert client.suspend_calls == 1
    await asyncio.gather(runner.resume(), runner.resume())
    assert client.resume_calls == 1
    await runner.close()
    await runner.close()
    assert client.terminate_calls == 1


def _kubernetes_sandbox_runner(
    root: Path, transport: Any, **options: Any
) -> KubernetesSandboxRunner:
    return KubernetesSandboxRunner(
        endpoint="https://sandbox.conformance.invalid:8080",
        token=KUBERNETES_SANDBOX_TOKEN,
        sandbox=("conformance", "sandbox"),
        endpoint_transport=transport,
        default_cwd=str(root),
        **options,
    )


async def _kubernetes_sandbox_factory(
    root: Path,
    _monkeypatch: pytest.MonkeyPatch,
) -> RunnerHarness:
    return await _kubernetes_sandbox_cleanup_factory(root, _monkeypatch, "command")


async def _kubernetes_sandbox_cleanup_factory(
    root: Path,
    _monkeypatch: pytest.MonkeyPatch,
    cleanup_policy: RunnerCleanupPolicy,
) -> RunnerHarness:
    return RunnerHarness(
        _kubernetes_sandbox_runner(
            root,
            KubernetesSupervisorTransport(root),
            poll_interval_s=0,
            cancellation_cleanup=cleanup_policy,
            timeout_cleanup=cleanup_policy,
        ),
        root,
    )


class _DelayedKubernetesSupervisorTransport(
    KubernetesSupervisorTransport, _DelayedSupervisorTransport
):
    pass


async def _probe_kubernetes_sandbox_ambiguous_start(
    root: Path,
    _monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = _DelayedKubernetesSupervisorTransport(root)
    runner = _kubernetes_sandbox_runner(root, transport, poll_interval_s=0)
    await _assert_ambiguous_start_is_fenced(root, runner, transport)


class _KubernetesProtocolTransport(_ProtocolTransport):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.health_response.setdefault("capabilities", ["bearer_auth", "boot_id"])
        self.health_response.setdefault("boot_id", DEFAULT_SIDECAR_BOOT_ID)
        self.started = 0

    async def start_command(self, *, command_id: str, **kwargs: Any) -> dict[str, Any]:
        self.started += 1
        return await super().start_command(command_id=command_id, **kwargs)


async def _probe_kubernetes_sandbox_protocol(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, bool]:
    observed: dict[str, bool] = {}
    mismatch = _KubernetesProtocolTransport(health={"status": "ok", "protocol_version": "1"})
    runner = _kubernetes_sandbox_runner(root, mismatch, poll_interval_s=0)
    try:
        await runner.exec(ExecCommand.process(sys.executable, "-c", "print('probe')"))
    except SidecarProtocolError as exc:
        observed["protocol_mismatch"] = "protocol version" in str(exc)
    else:
        observed["protocol_mismatch"] = False
    # The control plane owns the pod: refusing its sidecar must start no command.
    observed["protocol_mismatch_cleanup"] = mismatch.started == 0
    await runner.close()

    for key, response, message in (
        ("unknown_command", {"state": "not_found"}, "unsupported state"),
        ("malformed_state", {"state": 3}, "state must be a string"),
        (
            "incomplete_terminal_snapshot",
            {"state": "completed"},
            "exit_code must be an integer",
        ),
    ):
        runner = _kubernetes_sandbox_runner(
            root, _KubernetesProtocolTransport(command=response), poll_interval_s=0
        )
        try:
            await runner.exec(ExecCommand.process(sys.executable, "-c", "print('probe')"))
        except SidecarProtocolError as exc:
            observed[key] = message in str(exc)
        else:
            observed[key] = False
        await runner.close()
    for scenario in ("transient_poll", "oversized_output"):

        class BoundaryTransport(_KubernetesProtocolTransport):
            polls = 0
            case = scenario

            async def get_command(self, *, command_id: str, **kwargs: Any) -> dict[str, Any]:
                self.polls += 1
                if self.case == "transient_poll" and self.polls < 3:
                    raise SidecarEndpointTransientError("retryable read")
                return {
                    "command_id": command_id,
                    "state": "completed",
                    "exit_code": 0,
                    "stdout_base64": "" if self.case == "transient_poll" else "A" * 16,
                    "timed_out": False,
                    "cancelled": False,
                    "stderr_base64": "",
                    "stdout_bytes": 0 if self.case == "transient_poll" else 12,
                    "stderr_bytes": 0,
                    "stdout_truncated": False,
                    "stderr_truncated": False,
                }

        transport = BoundaryTransport()
        runner = _kubernetes_sandbox_runner(root, transport, request_timeout_s=1)
        try:
            if scenario == "transient_poll":
                result = await runner.exec(ExecCommand.process("true"))
                observed[scenario] = result.exit_code == 0 and transport.polls == 3
            else:
                with monkeypatch.context() as scoped:
                    scoped.setattr(
                        runner,
                        "_sidecar_limits",
                        lambda: SidecarLimits(max_encoded_output_bytes=12),
                    )
                    with pytest.raises(SidecarProtocolError, match="byte ceiling"):
                        await runner.exec(ExecCommand.process("true"))
                observed[scenario] = transport.polls == 1
        finally:
            await runner.close()
    return observed


LOCAL = RunnerConformanceRegistration(
    name="local",
    runner_type=LocalRunner,
    factory=_local_factory,
    system_execution_mode="shared",
    capabilities=RunnerCapabilities(
        command_cleanup=CapabilityClaim.not_applicable(
            "LocalRunner owns and kills its subprocess directly."
        ),
        sandbox_cleanup=CapabilityClaim.not_applicable("LocalRunner has no sandbox lifecycle."),
        no_cleanup=CapabilityClaim.not_applicable(
            "LocalRunner cannot intentionally leave a cancelled subprocess running."
        ),
        ambiguous_start=CapabilityClaim.not_applicable(
            "Local subprocess creation has no remote acknowledgement phase."
        ),
        remote_protocol=CapabilityClaim.not_applicable(
            "LocalRunner does not cross a Cayu-owned remote protocol."
        ),
        suspend_resume=CapabilityClaim.not_applicable(
            "LocalRunner does not own a suspendable sandbox."
        ),
    ),
)


LAUNCHED_LOCAL = RunnerConformanceRegistration(
    name="launched-local",
    runner_type=LaunchedRunner,
    factory=_launched_local_factory,
    system_execution_mode="separate",
    capabilities=LOCAL.capabilities,
)


CLI_CAPABILITIES = RunnerCapabilities(
    command_cleanup=CapabilityClaim.supported(),
    sandbox_cleanup=CapabilityClaim.supported(),
    no_cleanup=CapabilityClaim.supported(),
    ambiguous_start=CapabilityClaim.supported(),
    remote_protocol=CapabilityClaim.not_applicable(
        "The runner uses an installed CLI rather than a Cayu-owned remote protocol."
    ),
    suspend_resume=CapabilityClaim.not_applicable(
        "The CLI runner does not expose suspend/resume lifecycle operations."
    ),
)

DOCKER = RunnerConformanceRegistration(
    name="docker",
    runner_type=DockerRunner,
    factory=_docker_factory,
    system_execution_mode="shared",
    capabilities=CLI_CAPABILITIES,
    cleanup_factory=_docker_cleanup_factory,
    ambiguous_start_probe=_probe_docker_ambiguous_start,
)

REMOTE_SANDBOX_CAPABILITIES = RunnerCapabilities(
    command_cleanup=CapabilityClaim.supported(),
    sandbox_cleanup=CapabilityClaim.supported(),
    no_cleanup=CapabilityClaim.supported(),
    ambiguous_start=CapabilityClaim.supported(),
    remote_protocol=CapabilityClaim.not_applicable(
        "The vendor SDK is tested separately and is not a Cayu-owned command protocol."
    ),
    suspend_resume=CapabilityClaim.not_applicable(
        "The adapter does not expose suspend/resume through the Runner interface."
    ),
)

E2B = RunnerConformanceRegistration(
    name="e2b",
    runner_type=E2BRunner,
    factory=_e2b_factory,
    system_execution_mode="shared",
    capabilities=REMOTE_SANDBOX_CAPABILITIES,
    cleanup_factory=_e2b_cleanup_factory,
    ambiguous_start_probe=_probe_e2b_ambiguous_start,
)

LAMBDA_MICROVM = RunnerConformanceRegistration(
    name="lambda-microvm",
    runner_type=LambdaMicroVMRunner,
    factory=_lambda_microvm_factory,
    system_execution_mode="separate",
    capabilities=RunnerCapabilities(
        command_cleanup=CapabilityClaim.supported(),
        sandbox_cleanup=CapabilityClaim.supported(),
        no_cleanup=CapabilityClaim.supported(),
        ambiguous_start=CapabilityClaim.supported(),
        remote_protocol=CapabilityClaim.supported(),
        suspend_resume=CapabilityClaim.supported(),
    ),
    cleanup_factory=_lambda_microvm_cleanup_factory,
    ambiguous_start_probe=_probe_lambda_microvm_ambiguous_start,
    remote_protocol_probe=_probe_lambda_microvm_protocol,
    suspend_resume_probe=_probe_lambda_microvm_lifecycle,
)

KUBERNETES_SANDBOX = RunnerConformanceRegistration(
    name="kubernetes-sandbox",
    runner_type=KubernetesSandboxRunner,
    factory=_kubernetes_sandbox_factory,
    system_execution_mode="shared",
    capabilities=RunnerCapabilities(
        command_cleanup=CapabilityClaim.supported(),
        sandbox_cleanup=CapabilityClaim.not_applicable(
            "The control plane, not the runner, owns the sandbox pod's lifecycle."
        ),
        no_cleanup=CapabilityClaim.supported(),
        ambiguous_start=CapabilityClaim.supported(),
        remote_protocol=CapabilityClaim.supported(),
        suspend_resume=CapabilityClaim.not_applicable(
            "The control plane suspends and resumes the sandbox pod, not the runner."
        ),
    ),
    cleanup_factory=_kubernetes_sandbox_cleanup_factory,
    ambiguous_start_probe=_probe_kubernetes_sandbox_ambiguous_start,
    remote_protocol_probe=_probe_kubernetes_sandbox_protocol,
)

REGISTRATIONS = (LOCAL, LAUNCHED_LOCAL, DOCKER, E2B, LAMBDA_MICROVM, KUBERNETES_SANDBOX)
OVERLAY_REGISTRATIONS = (DOCKER, E2B, LAMBDA_MICROVM)
CLEANUP_CASES = tuple(
    (registration, policy)
    for registration in REGISTRATIONS
    for policy, claim in (
        ("command", registration.capabilities.command_cleanup),
        ("sandbox", registration.capabilities.sandbox_cleanup),
        ("none", registration.capabilities.no_cleanup),
    )
    if claim.state == "supported"
)
AMBIGUOUS_START_REGISTRATIONS = tuple(
    registration
    for registration in REGISTRATIONS
    if registration.capabilities.ambiguous_start.state == "supported"
)
REMOTE_PROTOCOL_REGISTRATIONS = tuple(
    registration
    for registration in REGISTRATIONS
    if registration.capabilities.remote_protocol.state == "supported"
)
SUSPEND_RESUME_REGISTRATIONS = tuple(
    registration
    for registration in REGISTRATIONS
    if registration.capabilities.suspend_resume.state == "supported"
)


def test_runner_conformance_registry_covers_every_exported_builtin_runner() -> None:
    registered = {registration.runner_type for registration in REGISTRATIONS}
    exported = {
        value
        for name in runners_module.__all__
        if isinstance((value := getattr(runners_module, name)), type)
        and value is not Runner
        and issubclass(value, Runner)
    }

    assert registered == exported
    assert len({registration.name for registration in REGISTRATIONS}) == len(REGISTRATIONS)


def test_runner_contract_declares_shared_or_separate_system_execution() -> None:
    assert cayu.runners.RunnerSystemExecutionMode is RunnerSystemExecutionMode
    assert Runner.system_execution_mode == "shared"
    assert LocalRunner.system_execution_mode == "shared"
    assert LambdaMicroVMRunner.system_execution_mode == "separate"
    assert KubernetesSandboxRunner.system_execution_mode == "shared"


@pytest.mark.parametrize("registration", REGISTRATIONS, ids=lambda item: item.name)
@pytest.mark.anyio
async def test_runner_conformance_exec_system_preserves_public_command_contract(
    registration: RunnerConformanceRegistration,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = ConformanceEvidence(
        "system-execution",
        registration.name,
        registration.system_execution_mode,
    )
    with evidence.reporting():
        harness = await registration.factory(tmp_path, monkeypatch)
        try:
            evidence.observed = harness.runner.system_execution_mode
            assert harness.runner.system_execution_mode == registration.system_execution_mode
            result = await harness.runner.exec_system(
                ExecCommand.process(
                    sys.executable,
                    "-c",
                    "import os,sys; print(os.environ['CAYU_LANE']); print(sys.stdin.read())",
                ),
                cwd=str(tmp_path),
                env={"CAYU_LANE": "system"},
                stdin="forwarded",
                timeout_s=5,
                output_limit_bytes=64,
            )
            evidence.observed = result.model_dump(mode="json")
            assert result.exit_code == 0
            assert result.stdout == "system\nforwarded\n"
            assert not result.timed_out
            assert not result.cancelled
            if registration.system_execution_mode == "separate":
                assert harness.system_execution_profiles == ["trusted"]
            else:
                assert harness.system_execution_profiles is None
        finally:
            await harness.aclose()


def test_runner_capability_claims_require_bounded_skip_reasons() -> None:
    with pytest.raises(ValueError, match="require a reason"):
        CapabilityClaim.unsupported(" ")
    with pytest.raises(ValueError, match="cannot define"):
        CapabilityClaim("supported", "silently skipped")
    with pytest.raises(ValueError, match="at most 240"):
        CapabilityClaim.unsupported("x" * 241)


@pytest.mark.parametrize(
    "guest_script",
    (
        "if command -v setsid; then :; fi",
        "printf wrapper-without-probe",
    ),
)
def test_cli_guest_fixture_rejects_setsid_wrapper_drift(
    tmp_path: Path,
    guest_script: str,
) -> None:
    command = SubprocessCommand(
        argv=[
            "/conformance/cli",
            "exec",
            "-w",
            str(tmp_path),
            "runner",
            "sh",
            "-c",
            guest_script,
        ]
    )

    with pytest.raises(AssertionError, match="setsid probe drifted"):
        asyncio.run(_run_cli_guest_locally(command))


def test_runner_conformance_failure_output_carries_required_evidence() -> None:
    evidence = ConformanceEvidence(
        "seeded-scenario",
        "seeded-adapter",
        "supported",
        observed={"state": "wrong"},
        cleanup_artifact={"status": "failed"},
    )
    with pytest.raises(AssertionError) as exc_info, evidence.reporting():
        raise AssertionError("seeded failure")

    message = str(exc_info.value)
    assert "scenario=seeded-scenario" in message
    assert "adapter=seeded-adapter" in message
    assert "capability=supported" in message
    assert "observed={'state': 'wrong'}" in message
    assert "cleanup_artifact={'status': 'failed'}" in message


@pytest.mark.parametrize(
    "registration",
    AMBIGUOUS_START_REGISTRATIONS,
    ids=lambda item: item.name,
)
def test_runner_conformance_ambiguous_start_proves_cleanup_or_latches_closed(
    registration: RunnerConformanceRegistration,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert registration.ambiguous_start_probe is not None
    evidence = ConformanceEvidence(
        "ambiguous-start",
        registration.name,
        registration.capabilities.ambiguous_start.state,
    )
    with evidence.reporting():
        asyncio.run(registration.ambiguous_start_probe(tmp_path, monkeypatch))
        evidence.observed = "cleanup proved or exec path latched"


@pytest.mark.parametrize(
    "registration",
    REMOTE_PROTOCOL_REGISTRATIONS,
    ids=lambda item: item.name,
)
def test_runner_conformance_remote_protocol_failures_are_explicit(
    registration: RunnerConformanceRegistration,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert registration.remote_protocol_probe is not None
    evidence = ConformanceEvidence(
        "remote-protocol-failures",
        registration.name,
        registration.capabilities.remote_protocol.state,
    )
    with evidence.reporting():
        observed = asyncio.run(registration.remote_protocol_probe(tmp_path, monkeypatch))
        evidence.observed = observed
        assert set(observed) == {
            "protocol_mismatch",
            "protocol_mismatch_cleanup",
            "unknown_command",
            "malformed_state",
            "incomplete_terminal_snapshot",
            "transient_poll",
            "oversized_output",
        }
        assert all(observed.values())


@pytest.mark.parametrize(
    "registration",
    SUSPEND_RESUME_REGISTRATIONS,
    ids=lambda item: item.name,
)
def test_runner_conformance_lifecycle_is_serialized_idempotent_and_retryable(
    registration: RunnerConformanceRegistration,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert registration.suspend_resume_probe is not None
    evidence = ConformanceEvidence(
        "serialized-lifecycle",
        registration.name,
        registration.capabilities.suspend_resume.state,
    )
    with evidence.reporting():
        asyncio.run(registration.suspend_resume_probe(tmp_path, monkeypatch))
        evidence.observed = "retry, serialization, idempotency, and termination passed"


@pytest.mark.parametrize("registration", REGISTRATIONS, ids=lambda item: item.name)
def test_runner_conformance_preserves_process_argv_and_intentional_shell_expansion(
    registration: RunnerConformanceRegistration,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = ConformanceEvidence("process-vs-shell", registration.name, "required")

    async def run() -> None:
        harness = await registration.factory(tmp_path, monkeypatch)
        try:
            literal = "$CAYU_CONFORMANCE_VALUE;printf injected"
            process_result = await harness.runner.exec(
                ExecCommand.process(
                    sys.executable,
                    "-c",
                    "import sys; print(sys.argv[1])",
                    literal,
                ),
                env={"CAYU_CONFORMANCE_VALUE": "expanded"},
            )
            shell_result = await harness.runner.exec(
                ExecCommand.bash('printf "%s" "$CAYU_CONFORMANCE_VALUE"'),
                env={"CAYU_CONFORMANCE_VALUE": "expanded"},
            )
            evidence.observed = {
                "process": process_result.model_dump(),
                "shell": shell_result.model_dump(),
            }

            assert process_result.exit_code == 0
            assert process_result.stdout == f"{literal}\n"
            assert shell_result.exit_code == 0
            assert shell_result.stdout == "expanded"
        finally:
            await harness.aclose()

    with evidence.reporting():
        asyncio.run(run())


@pytest.mark.parametrize("registration", REGISTRATIONS, ids=lambda item: item.name)
def test_runner_conformance_passes_empty_and_blank_arguments_through(
    registration: RunnerConformanceRegistration,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = ConformanceEvidence("empty-arguments", registration.name, "required")

    async def run() -> None:
        harness = await registration.factory(tmp_path, monkeypatch)
        try:
            result = await harness.runner.exec(
                ExecCommand.process(
                    sys.executable,
                    "-c",
                    "import json, sys; print(json.dumps(sys.argv[1:]))",
                    "--tools",
                    "",
                    " ",
                    "",
                ),
            )
            evidence.observed = result.model_dump()

            assert result.exit_code == 0
            assert json.loads(result.stdout) == ["--tools", "", " ", ""]
        finally:
            await harness.aclose()

    with evidence.reporting():
        asyncio.run(run())


@pytest.mark.parametrize("registration", REGISTRATIONS, ids=lambda item: item.name)
def test_runner_conformance_executes_each_submitted_command_once(
    registration: RunnerConformanceRegistration,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = ConformanceEvidence("execute-once", registration.name, "required")

    async def run() -> None:
        harness = await registration.factory(tmp_path, monkeypatch)
        try:
            result = await harness.runner.exec(
                ExecCommand.process(
                    sys.executable,
                    "-c",
                    (
                        "import pathlib; "
                        "path=pathlib.Path('count.txt'); "
                        "count=int(path.read_text()) + 1 if path.exists() else 1; "
                        "path.write_text(str(count)); "
                        "print(count)"
                    ),
                )
            )
            evidence.observed = {
                "result": result.model_dump(),
                "side_effect": (tmp_path / "count.txt").read_text(encoding="utf-8"),
            }
            assert result.stdout == "1\n"
            assert (tmp_path / "count.txt").read_text(encoding="utf-8") == "1"
        finally:
            await harness.aclose()

    with evidence.reporting():
        asyncio.run(run())


@pytest.mark.parametrize("registration", REGISTRATIONS, ids=lambda item: item.name)
def test_runner_conformance_resolves_cwd_idempotently_and_rejects_escape(
    registration: RunnerConformanceRegistration,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = tmp_path / "nested"
    work.mkdir()
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    evidence = ConformanceEvidence("canonical-cwd", registration.name, "required")

    async def run() -> None:
        harness = await registration.factory(tmp_path, monkeypatch)
        try:
            canonical = harness.runner.resolve_cwd("nested")
            evidence.observed = {
                "default": harness.runner.resolve_cwd(),
                "canonical": canonical,
            }
            assert canonical == str(work)
            assert harness.runner.resolve_cwd(canonical) == canonical
            with pytest.raises(ValueError, match="escapes the runner root"):
                harness.runner.resolve_cwd("../outside")
            with pytest.raises(ValueError, match="outside the runner root"):
                harness.runner.resolve_cwd(str(outside))
        finally:
            await harness.aclose()

    with evidence.reporting():
        asyncio.run(run())


@pytest.mark.parametrize("registration", REGISTRATIONS, ids=lambda item: item.name)
def test_runner_conformance_reports_success_failure_cwd_env_stdin_and_output(
    registration: RunnerConformanceRegistration,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CAYU_CONFORMANCE_HOST_SECRET", "must-not-leak")
    work = tmp_path / "nested"
    work.mkdir()
    evidence = ConformanceEvidence("core-exec-result", registration.name, "required")

    async def run() -> None:
        harness = await registration.factory(tmp_path, monkeypatch)
        try:
            script = (
                "import os,pathlib,sys; "
                "print(pathlib.Path.cwd().name); "
                "print(os.environ['VISIBLE']); "
                "print(os.environ.get('CAYU_CONFORMANCE_HOST_SECRET', '')); "
                "print(sys.stdin.read()); "
                "print('warning', file=sys.stderr); "
                "sys.exit(7)"
            )
            result = await harness.runner.exec(
                ExecCommand.process(sys.executable, "-c", script),
                cwd="nested",
                env={"VISIBLE": "explicit"},
                stdin="input",
            )
            evidence.observed = result.model_dump()

            assert result.exit_code == 7
            assert result.timed_out is False
            assert result.stdout == "nested\nexplicit\n\ninput\n"
            assert result.stderr == "warning\n"
            assert result.stdout_bytes == len(b"nested\nexplicit\n\ninput\n")
            assert result.stderr_bytes == len(b"warning\n")
        finally:
            await harness.aclose()

    with evidence.reporting():
        asyncio.run(run())


@pytest.mark.parametrize("registration", REGISTRATIONS, ids=lambda item: item.name)
def test_runner_conformance_removes_explicit_environment_authority(
    registration: RunnerConformanceRegistration,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        harness = await registration.factory(tmp_path, monkeypatch)
        try:
            result = await harness.runner.exec(
                ExecCommand.process(
                    sys.executable,
                    "-c",
                    "import os; print(os.environ.get('REMOVE_ME', 'absent'))",
                ),
                env={"REMOVE_ME": "present"},
                env_remove=("REMOVE_ME",),
            )
            assert result.exit_code == 0
            assert result.stdout == "absent\n"
        finally:
            await harness.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("registration", REGISTRATIONS, ids=lambda item: item.name)
def test_runner_conformance_rejects_invalid_environment_names_before_dispatch(
    registration: RunnerConformanceRegistration,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    canary = "runner-conformance-invalid-name-canary"
    invalid_names = (
        " ",
        f" {canary}",
        f"{canary} ",
        f"{canary}\x00",
        f"{canary}\ud800",
        f"{canary}=value",
        f"{canary}\nvalue",
    )
    marker = tmp_path / "invalid-environment-dispatched"

    async def run() -> None:
        harness = await registration.factory(tmp_path, monkeypatch)
        try:
            command = ExecCommand.process(
                sys.executable,
                "-c",
                f"from pathlib import Path; Path({str(marker)!r}).touch()",
            )
            for invalid_name in invalid_names:
                with pytest.raises(ValueError) as raised:
                    await harness.runner.exec(command, env={invalid_name: "value"})
                assert canary not in f"{raised.value!s} {raised.value!r}"
                assert not marker.exists()

                with pytest.raises(ValueError) as raised:
                    await harness.runner.exec(command, env_remove=(invalid_name,))
                assert canary not in f"{raised.value!s} {raised.value!r}"
                assert not marker.exists()
        finally:
            await harness.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("registration", REGISTRATIONS, ids=lambda item: item.name)
def test_runner_conformance_rejects_transport_invalid_scalars_before_dispatch(
    registration: RunnerConformanceRegistration,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = tmp_path / "transport-invalid-dispatched"

    async def run() -> None:
        harness = await registration.factory(tmp_path, monkeypatch)
        try:
            valid_command = ExecCommand.process(
                sys.executable,
                "-c",
                f"from pathlib import Path; Path({str(marker)!r}).touch()",
            )
            for invalid_value in (
                "invalid\x00value",
                "invalid\ud800value",
            ):
                with pytest.raises(ValueError):
                    await harness.runner.exec(valid_command, env={"VALUE": invalid_value})
                assert not marker.exists()

            for invalid_cwd in ("invalid\x00cwd", "invalid\ud800cwd"):
                with pytest.raises(ValueError):
                    await harness.runner.exec(valid_command, cwd=invalid_cwd)
                assert not marker.exists()

            for command_kind in ("process", "shell"):
                for invalid_text in ("invalid\x00command", "invalid\ud800command"):
                    command = (
                        ExecCommand.process(sys.executable, "--version")
                        if command_kind == "process"
                        else ExecCommand.bash("true")
                    )
                    if command_kind == "process":
                        assert command.argv is not None
                        command.argv[-1] = invalid_text
                    else:
                        command.shell = invalid_text
                    with pytest.raises(ValueError):
                        await harness.runner.exec(command)
                    assert not marker.exists()
        finally:
            await harness.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("registration", OVERLAY_REGISTRATIONS, ids=lambda item: item.name)
@pytest.mark.parametrize(
    "invalid_overlay",
    (
        {"INVALID\x00NAME": "value"},
        {"VALUE": "invalid\ud800value"},
    ),
)
def test_runner_conformance_revalidates_stored_overlay_before_dispatch(
    registration: RunnerConformanceRegistration,
    invalid_overlay: dict[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = tmp_path / "invalid-overlay-dispatched"

    async def run() -> None:
        harness = await registration.factory(tmp_path, monkeypatch)
        try:
            overlay_runner: Any = harness.runner
            overlay_runner.env_overlay = invalid_overlay
            command = ExecCommand.process(
                sys.executable,
                "-c",
                f"from pathlib import Path; Path({str(marker)!r}).touch()",
            )
            with pytest.raises(ValueError):
                await harness.runner.exec(command)
            assert not marker.exists()
        finally:
            await harness.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("registration", REGISTRATIONS, ids=lambda item: item.name)
def test_runner_conformance_bounds_output_and_retains_total_byte_counts(
    registration: RunnerConformanceRegistration,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        harness = await registration.factory(tmp_path, monkeypatch)
        try:
            await verify_bounded_output_drain(
                harness.runner,
                adapter=registration.name,
            )
        finally:
            await harness.aclose()

    evidence = ConformanceEvidence("bounded-output-drain", registration.name, "required")
    with evidence.reporting():
        asyncio.run(run())
        evidence.observed = "pipe-scale output drained with bounded capture and exact totals"


@pytest.mark.parametrize("registration", REGISTRATIONS, ids=lambda item: item.name)
def test_runner_conformance_times_out_with_honest_partial_result(
    registration: RunnerConformanceRegistration,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = ConformanceEvidence("honest-timeout", registration.name, "required")

    async def run() -> None:
        harness = await registration.factory(tmp_path, monkeypatch)
        try:
            result = await harness.runner.exec(
                ExecCommand.process(
                    sys.executable,
                    "-c",
                    "import time; print('before', flush=True); time.sleep(30)",
                ),
                timeout_s=1,
                output_limit_bytes=20,
            )
            evidence.observed = result.model_dump()
            evidence.cleanup_artifact = result.artifacts

            assert result.timed_out is True
            assert result.exit_code != 0
            assert result.stdout == "before\n"
            assert result.stdout_bytes == len(b"before\n")
            if registration.capabilities.command_cleanup.state == "supported":
                assert result.artifacts
                assert result.artifacts[-1]["type"] == "cayu.runner_cleanup.v1"
        finally:
            await harness.aclose()

    with evidence.reporting():
        asyncio.run(run())


@pytest.mark.parametrize("registration", REGISTRATIONS, ids=lambda item: item.name)
def test_runner_conformance_cancellation_cannot_leave_command_running(
    registration: RunnerConformanceRegistration,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = ConformanceEvidence("cancellation-no-orphan", registration.name, "required")

    async def run() -> None:
        harness = await registration.factory(tmp_path, monkeypatch)
        started = tmp_path / "started.txt"
        orphan = tmp_path / "orphan.txt"
        release = tmp_path / "release.txt"
        try:
            task = asyncio.create_task(
                harness.runner.exec(
                    ExecCommand.process(
                        sys.executable,
                        "-c",
                        (
                            "import os,pathlib,time\n"
                            "pathlib.Path('started.txt').write_text(str(os.getpid()))\n"
                            "while not pathlib.Path('release.txt').exists():\n"
                            "    time.sleep(0.01)\n"
                            "pathlib.Path('orphan.txt').write_text('orphan')\n"
                        ),
                    )
                )
            )
            async with asyncio.timeout(10):
                while not started.exists() or not started.read_text(encoding="utf-8"):
                    await asyncio.sleep(0.02)
            child_pid = int(started.read_text(encoding="utf-8"))
            assert _local_process_running(child_pid)
            task.cancel()
            with pytest.raises(asyncio.CancelledError) as exc_info:
                await task
            evidence.cleanup_artifact = getattr(exc_info.value, "artifacts", None)
            # The child cannot perform its mutation before cancellation, however
            # long the parent is descheduled. SIGKILL can still be pending on a
            # descendant after its shell exits, so wait for its terminal state
            # before releasing the gate. Missing cleanup still times out here.
            async with asyncio.timeout(5):
                while _local_process_running(child_pid):
                    await asyncio.sleep(0.01)
            evidence.observed = {
                "started": started.exists(),
                "child_running": _local_process_running(child_pid),
                "orphan": orphan.exists(),
            }
            assert not evidence.observed["child_running"]
            release.touch()
            assert not orphan.exists()

            after = await harness.runner.exec(
                ExecCommand.process(sys.executable, "-c", "print('reusable')")
            )
            evidence.observed = {
                "started": started.exists(),
                "orphan": orphan.exists(),
                "reuse": after.model_dump(),
            }
            assert after.stdout == "reusable\n"
        finally:
            release.touch()
            await harness.aclose()

    with evidence.reporting():
        asyncio.run(run())


@pytest.mark.parametrize("registration", REGISTRATIONS, ids=lambda item: item.name)
def test_runner_conformance_close_is_bounded_idempotent_and_terminal(
    registration: RunnerConformanceRegistration,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = ConformanceEvidence("bounded-idempotent-close", registration.name, "required")

    async def run() -> None:
        harness = await registration.factory(tmp_path, monkeypatch)
        await asyncio.wait_for(harness.runner.close(), timeout=2)
        await asyncio.wait_for(harness.runner.close(), timeout=2)
        with pytest.raises(RuntimeError, match="closed"):
            await harness.runner.exec(
                ExecCommand.process(sys.executable, "-c", "print('must not run')")
            )
        if harness.finalize is not None:
            await harness.finalize()
        evidence.observed = "two closes completed and post-close exec was rejected"

    with evidence.reporting():
        asyncio.run(run())


@pytest.mark.parametrize("registration", OVERLAY_REGISTRATIONS, ids=lambda item: item.name)
@pytest.mark.anyio
async def test_remote_runner_conformance_close_binds_action_before_scheduling(
    registration, tmp_path, monkeypatch
):
    harness = await registration.factory(tmp_path, monkeypatch)
    runner = harness.runner
    observed = []

    async def close_owned(action, **kwargs):
        observed.append(action)

    monkeypatch.setattr(runner, "_close_owned", close_owned)
    task = asyncio.create_task(runner.close())
    await asyncio.sleep(0)
    runner.close_action = {
        "docker": "remove",
        "e2b": "kill",
        "lambda-microvm": "terminate",
    }[registration.name]
    try:
        await task
        assert observed == ["none"]
        assert runner.lifecycle_state == "closed"
    finally:
        await harness.aclose()


@pytest.mark.parametrize("registration", OVERLAY_REGISTRATIONS, ids=lambda item: item.name)
@pytest.mark.parametrize("invalid_timeout", [0, float("nan"), float("inf")])
@pytest.mark.anyio
async def test_remote_runner_conformance_rejects_configuration_before_allocation(
    registration, invalid_timeout, monkeypatch
):
    calls = 0

    async def allocate(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise AssertionError("invalid construction must not allocate")

    with pytest.raises(ValueError):
        if registration is DOCKER:
            monkeypatch.setattr("cayu.runners.docker.run_subprocess", allocate)
            await DockerRunner.create("conformance-invalid", cancel_timeout_s=invalid_timeout)
        elif registration is E2B:
            await E2BRunner.create(
                e2b_module=SimpleNamespace(AsyncSandbox=SimpleNamespace(create=allocate)),
                cancel_timeout_s=invalid_timeout,
            )
        else:
            assert registration is LAMBDA_MICROVM

            def allocate_sync(**kwargs):
                nonlocal calls
                calls += 1
                raise AssertionError("invalid construction must not allocate")

            await LambdaMicroVMRunner.create(
                "conformance-image",
                client=SimpleNamespace(run_microvm=allocate_sync),
                cancel_timeout_s=invalid_timeout,
            )
    assert calls == 0


@pytest.mark.parametrize("registration", OVERLAY_REGISTRATIONS, ids=lambda item: item.name)
@pytest.mark.anyio
async def test_remote_runner_conformance_teardown_failure_never_grants_reuse(
    registration, tmp_path, monkeypatch
):
    harness = await registration.factory(tmp_path, monkeypatch)
    runner = harness.runner
    calls = 0

    def mutate_sync(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("terminal mutation rejected")
        if registration is E2B:
            return True
        if registration is LAMBDA_MICROVM:
            runner._client.state = "TERMINATED"
        return SimpleNamespace(exit_code=0, timed_out=False)

    async def mutate(*args, **kwargs):
        return mutate_sync()

    if registration is DOCKER:
        runner.close_action = "remove"
        monkeypatch.setattr("cayu.runners.docker._run_docker", mutate)
    elif registration is E2B:
        runner.close_action = "kill"
        monkeypatch.setattr(runner._sandbox, "kill", mutate)
    else:
        assert registration is LAMBDA_MICROVM
        runner.close_action = "terminate"
        monkeypatch.setattr(runner._client, "terminate_microvm", mutate_sync)
    try:
        with pytest.raises(RuntimeError, match="terminal mutation rejected"):
            await runner.close()
        assert runner.lifecycle_state == "poisoned"
        with pytest.raises(RuntimeError):
            await runner.exec(ExecCommand.process("true"))
        with pytest.raises(RuntimeError):
            runner.reopen_exec()
        await runner.close()
        assert runner.lifecycle_state == "closed"
        await runner.close()
        assert calls == 2
    finally:
        await harness.aclose()


@pytest.mark.parametrize("registration", OVERLAY_REGISTRATIONS, ids=lambda item: item.name)
@pytest.mark.parametrize("lost_acknowledgement", [False, True])
@pytest.mark.anyio
async def test_remote_runner_conformance_second_cancel_retains_cleanup_owner(
    registration: RunnerConformanceRegistration,
    lost_acknowledgement: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert registration.cleanup_factory is not None
    harness = await registration.cleanup_factory(tmp_path, monkeypatch, "command")
    # The module whose code runs the runner's command cleanup, which may be a base class's.
    adapter_module = next(
        module
        for cls in registration.runner_type.__mro__
        if hasattr(module := sys.modules[cls.__module__], "cleanup_runner_command_with_diagnostic")
    )
    original_cleanup = adapter_module.cleanup_runner_command_with_diagnostic
    cleaning = asyncio.Event()
    release = asyncio.Event()

    async def delayed_cleanup(*args: Any, **kwargs: Any):
        cleaning.set()
        await release.wait()
        result = await original_cleanup(*args, **kwargs)
        if lost_acknowledgement:
            raise RuntimeError("cleanup acknowledgement unavailable")
        return result

    monkeypatch.setattr(adapter_module, "cleanup_runner_command_with_diagnostic", delayed_cleanup)
    started = tmp_path / "second-cancel-started"
    task = asyncio.create_task(
        harness.runner.exec(
            ExecCommand.process(
                sys.executable,
                "-c",
                f"import pathlib,time; pathlib.Path({str(started)!r}).touch(); time.sleep(2)",
            )
        )
    )
    try:
        async with asyncio.timeout(2):
            while not started.exists():
                await asyncio.sleep(0.01)
        task.cancel("original cancellation")
        await asyncio.wait_for(cleaning.wait(), 2)
        task.cancel("second cancellation")
        await asyncio.sleep(0)
        assert not task.done()
        assert harness.runner.lifecycle_state == "closing"
        with pytest.raises(RuntimeError):
            await harness.runner.exec(ExecCommand.process(sys.executable, "-c", "pass"))
        release.set()
        with pytest.raises(asyncio.CancelledError) as captured:
            await asyncio.wait_for(task, 2)
        assert task.cancelled()
        assert task.cancelling() == 2
        assert captured.value.args == ("original cancellation",)
        artifacts = getattr(captured.value, "artifacts", [])
        assert len(artifacts) == 1
        assert artifacts[0]["status"] == ("failed" if lost_acknowledgement else "completed")
        if lost_acknowledgement:
            assert harness.runner.lifecycle_state == "poisoned"
            with pytest.raises(RuntimeError):
                harness.runner.reopen_exec()
        else:
            assert harness.runner.lifecycle_state == "reusable"
            result = await harness.runner.exec(
                ExecCommand.process(sys.executable, "-c", "print('reused')")
            )
            assert result.stdout == "reused\n"
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await harness.aclose()


@pytest.mark.parametrize(
    ("registration", "cleanup_policy"),
    CLEANUP_CASES,
    ids=lambda item: item.name if isinstance(item, RunnerConformanceRegistration) else item,
)
def test_runner_conformance_cleanup_policies_have_distinct_observable_outcomes(
    registration: RunnerConformanceRegistration,
    cleanup_policy: RunnerCleanupPolicy,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capability = {
        "command": registration.capabilities.command_cleanup,
        "sandbox": registration.capabilities.sandbox_cleanup,
        "none": registration.capabilities.no_cleanup,
    }[cleanup_policy]
    evidence = ConformanceEvidence(
        "cancellation-cleanup-policy",
        registration.name,
        capability.state,
    )

    async def run() -> None:
        assert registration.cleanup_factory is not None
        harness = await registration.cleanup_factory(tmp_path, monkeypatch, cleanup_policy)
        started = tmp_path / f"started-{cleanup_policy}.txt"
        try:
            task = asyncio.create_task(
                harness.runner.exec(
                    ExecCommand.process(
                        sys.executable,
                        "-c",
                        (
                            "import pathlib,time; "
                            f"pathlib.Path({started.name!r}).write_text('started'); "
                            "time.sleep(0.3)"
                        ),
                    )
                )
            )
            for _ in range(100):
                if started.exists():
                    break
                await asyncio.sleep(0.01)
            assert started.exists()
            task.cancel()
            with pytest.raises(asyncio.CancelledError) as exc_info:
                await task

            artifacts = getattr(exc_info.value, "artifacts", None)
            evidence.cleanup_artifact = artifacts
            assert isinstance(artifacts, list) and len(artifacts) == 1
            artifact = artifacts[0]
            evidence.observed = {
                "policy": cleanup_policy,
                "action": artifact.get("action"),
                "status": artifact.get("status"),
            }
            assert artifact["type"] == "cayu.runner_cleanup.v1"
            assert (
                artifact["action"]
                == {
                    "command": "kill_command",
                    "sandbox": "kill_sandbox",
                    "none": "none",
                }[cleanup_policy]
            )
            assert artifact["status"] == ("skipped" if cleanup_policy == "none" else "completed")

            if cleanup_policy == "none":
                await asyncio.sleep(0.4)
            if cleanup_policy == "sandbox":
                with pytest.raises(RuntimeError, match="closed"):
                    await harness.runner.exec(
                        ExecCommand.process(sys.executable, "-c", "print('closed')")
                    )
            else:
                after = await harness.runner.exec(
                    ExecCommand.process(sys.executable, "-c", "print('open')")
                )
                assert after.stdout == "open\n"
        finally:
            await harness.aclose()

    with evidence.reporting():
        asyncio.run(run())


@pytest.mark.parametrize(
    ("registration", "cleanup_policy"),
    CLEANUP_CASES,
    ids=lambda item: item.name if isinstance(item, RunnerConformanceRegistration) else item,
)
def test_runner_conformance_timeout_cleanup_policies_have_distinct_observable_outcomes(
    registration: RunnerConformanceRegistration,
    cleanup_policy: RunnerCleanupPolicy,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capability = {
        "command": registration.capabilities.command_cleanup,
        "sandbox": registration.capabilities.sandbox_cleanup,
        "none": registration.capabilities.no_cleanup,
    }[cleanup_policy]
    evidence = ConformanceEvidence(
        "timeout-cleanup-policy",
        registration.name,
        capability.state,
    )

    async def run() -> None:
        assert registration.cleanup_factory is not None
        harness = await registration.cleanup_factory(tmp_path, monkeypatch, cleanup_policy)
        try:
            result = await harness.runner.exec(
                ExecCommand.process(
                    sys.executable,
                    "-c",
                    "import sys,time; print('partial', flush=True); time.sleep(30)",
                ),
                timeout_s=1,
            )
            evidence.observed = {
                "timed_out": result.timed_out,
                "stdout": result.stdout,
                "exit_code": result.exit_code,
            }
            evidence.cleanup_artifact = result.artifacts
            assert result.timed_out is True
            assert result.stdout == "partial\n"
            assert len(result.artifacts) == 1
            artifact = result.artifacts[0]
            assert artifact["type"] == "cayu.runner_cleanup.v1"
            assert (
                artifact["action"]
                == {
                    "command": "kill_command",
                    "sandbox": "kill_sandbox",
                    "none": "none",
                }[cleanup_policy]
            )
            assert artifact["status"] == ("skipped" if cleanup_policy == "none" else "completed")

            if cleanup_policy == "sandbox":
                with pytest.raises(RuntimeError, match="closed"):
                    await harness.runner.exec(
                        ExecCommand.process(sys.executable, "-c", "print('closed')")
                    )
            else:
                after = await harness.runner.exec(
                    ExecCommand.process(sys.executable, "-c", "print('open')")
                )
                assert after.stdout == "open\n"
        finally:
            await harness.aclose()

    with evidence.reporting():
        asyncio.run(run())


class _BrokenFixtureRunner(Runner):
    isolation = "broken-fixture"

    def __init__(self, root: Path, failure: str) -> None:
        self.root = root
        self.failure = failure
        self.delegate = LocalRunner(root, inherit_env=False)
        self._closed = False
        self._exec_closed = False
        self._exec_closed_reason = None
        self._background: set[asyncio.Task[None]] = set()

    async def exec(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = 1024 * 1024,
    ):
        if self.failure == "duplicate_start":
            await self.delegate.exec(
                command,
                cwd=cwd,
                env=env,
                timeout_s=timeout_s,
                stdin=stdin,
                output_limit_bytes=output_limit_bytes,
            )
            return await self.delegate.exec(
                command,
                cwd=cwd,
                env=env,
                timeout_s=timeout_s,
                stdin=stdin,
                output_limit_bytes=output_limit_bytes,
            )
        if self.failure == "output_overflow":
            return runners_module.ExecResult(
                stdout="abcdef",
                stderr="uvwxyz",
                exit_code=0,
                stdout_bytes=6,
                stderr_bytes=6,
            )
        if self.failure == "dishonest_timeout":
            return runners_module.ExecResult(
                stdout="before\n",
                exit_code=0,
                timed_out=False,
                stdout_bytes=7,
                stderr_bytes=0,
            )
        if self.failure in {"lost_cancellation", "false_cleanup_completion"}:
            (self.root / "started.txt").write_text("started", encoding="utf-8")

            async def leave_orphan() -> None:
                await asyncio.sleep(ORPHAN_WRITE_DELAY_SECONDS)
                (self.root / "orphan.txt").write_text("orphan", encoding="utf-8")

            background = asyncio.create_task(leave_orphan())
            self._background.add(background)
            background.add_done_callback(self._background.discard)
            try:
                return await asyncio.shield(background)
            except asyncio.CancelledError as exc:
                if self.failure == "false_cleanup_completion":
                    attach_cancellation_artifacts(
                        exc,
                        [
                            {
                                "type": "cayu.runner_cleanup.v1",
                                "adapter": "broken-fixture",
                                "action": "kill_command",
                                "status": "completed",
                                "timeout_s": 1.0,
                            }
                        ],
                    )
                raise
        return await self.delegate.exec(
            command,
            cwd=cwd,
            env=env,
            timeout_s=timeout_s,
            stdin=stdin,
            output_limit_bytes=output_limit_bytes,
        )

    async def close(self) -> None:
        if self.failure == "close_race":
            return
        await self.delegate.close()
        self._closed = True
        for task in tuple(self._background):
            if not task.done():
                task.cancel()
        await asyncio.gather(*self._background, return_exceptions=True)


def _broken_registration(failure: str) -> RunnerConformanceRegistration:
    async def factory(root: Path, _monkeypatch: pytest.MonkeyPatch) -> RunnerHarness:
        runner = _BrokenFixtureRunner(root, failure)
        return RunnerHarness(runner, root)

    return RunnerConformanceRegistration(
        name=f"broken-{failure}",
        runner_type=_BrokenFixtureRunner,
        factory=factory,
        system_execution_mode="shared",
        capabilities=RunnerCapabilities(
            command_cleanup=CapabilityClaim.not_applicable("Seeded broken fixture."),
            sandbox_cleanup=CapabilityClaim.not_applicable("Seeded broken fixture."),
            no_cleanup=CapabilityClaim.not_applicable("Seeded broken fixture."),
            ambiguous_start=CapabilityClaim.not_applicable("Seeded broken fixture."),
            remote_protocol=CapabilityClaim.not_applicable("Seeded broken fixture."),
            suspend_resume=CapabilityClaim.not_applicable("Seeded broken fixture."),
        ),
    )


class _CollapsedSystemExecutionRunner(Runner):
    """Seeded wrapper that declares two lanes but inherits the collapsing fallback."""

    isolation = "collapsed-system-execution-fixture"
    system_execution_mode = "separate"

    def __init__(self, root: Path) -> None:
        self.delegate = LocalRunner(root, inherit_env=False)
        self.system_execution_profiles: list[str] = []

    async def exec(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = 1024 * 1024,
    ):
        self.system_execution_profiles.append("agent")
        return await self.delegate.exec(
            command,
            cwd=cwd,
            env=env,
            timeout_s=timeout_s,
            stdin=stdin,
            output_limit_bytes=output_limit_bytes,
        )

    async def close(self) -> None:
        await self.delegate.close()
        self._closed = True


def _collapsed_system_execution_registration() -> RunnerConformanceRegistration:
    async def factory(root: Path, _monkeypatch: pytest.MonkeyPatch) -> RunnerHarness:
        runner = _CollapsedSystemExecutionRunner(root)
        return RunnerHarness(
            runner,
            root,
            system_execution_profiles=runner.system_execution_profiles,
        )

    return RunnerConformanceRegistration(
        name="broken-collapsed-system-execution",
        runner_type=_CollapsedSystemExecutionRunner,
        factory=factory,
        system_execution_mode="separate",
        capabilities=RunnerCapabilities(
            command_cleanup=CapabilityClaim.not_applicable("Seeded broken fixture."),
            sandbox_cleanup=CapabilityClaim.not_applicable("Seeded broken fixture."),
            no_cleanup=CapabilityClaim.not_applicable("Seeded broken fixture."),
            ambiguous_start=CapabilityClaim.not_applicable("Seeded broken fixture."),
            remote_protocol=CapabilityClaim.not_applicable("Seeded broken fixture."),
            suspend_resume=CapabilityClaim.not_applicable("Seeded broken fixture."),
        ),
    )


def test_runner_conformance_guard_detects_duplicate_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(AssertionError):
        test_runner_conformance_executes_each_submitted_command_once(
            _broken_registration("duplicate_start"), tmp_path, monkeypatch
        )


@pytest.mark.anyio
async def test_runner_conformance_guard_detects_collapsed_system_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(AssertionError, match="system-execution"):
        await test_runner_conformance_exec_system_preserves_public_command_contract(
            _collapsed_system_execution_registration(),
            tmp_path,
            monkeypatch,
        )


def test_runner_conformance_guard_detects_output_overflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(AssertionError):
        test_runner_conformance_bounds_output_and_retains_total_byte_counts(
            _broken_registration("output_overflow"), tmp_path, monkeypatch
        )


def test_runner_conformance_guard_detects_dishonest_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(AssertionError):
        test_runner_conformance_times_out_with_honest_partial_result(
            _broken_registration("dishonest_timeout"), tmp_path, monkeypatch
        )


def test_runner_conformance_guard_detects_orphaned_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(AssertionError):
        test_runner_conformance_cancellation_cannot_leave_command_running(
            _broken_registration("lost_cancellation"), tmp_path, monkeypatch
        )


def test_runner_conformance_guard_detects_cleanup_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(AssertionError):
        test_runner_conformance_cancellation_cannot_leave_command_running(
            _broken_registration("false_cleanup_completion"), tmp_path, monkeypatch
        )


def test_runner_conformance_guard_detects_protocol_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def broken_protocol_probe(
        _root: Path,
        _monkeypatch: pytest.MonkeyPatch,
    ) -> dict[str, bool]:
        return {
            "protocol_mismatch": False,
            "protocol_mismatch_cleanup": False,
            "unknown_command": False,
            "malformed_state": False,
            "incomplete_terminal_snapshot": False,
        }

    registration = RunnerConformanceRegistration(
        name="broken-protocol-mismatch",
        runner_type=_BrokenFixtureRunner,
        factory=_broken_registration("protocol_mismatch").factory,
        system_execution_mode="shared",
        capabilities=RunnerCapabilities(
            command_cleanup=CapabilityClaim.not_applicable("Seeded broken fixture."),
            sandbox_cleanup=CapabilityClaim.not_applicable("Seeded broken fixture."),
            no_cleanup=CapabilityClaim.not_applicable("Seeded broken fixture."),
            ambiguous_start=CapabilityClaim.not_applicable("Seeded broken fixture."),
            remote_protocol=CapabilityClaim.supported(),
            suspend_resume=CapabilityClaim.not_applicable("Seeded broken fixture."),
        ),
        remote_protocol_probe=broken_protocol_probe,
    )
    with pytest.raises(AssertionError):
        test_runner_conformance_remote_protocol_failures_are_explicit(
            registration,
            tmp_path,
            monkeypatch,
        )


def test_runner_conformance_guard_detects_close_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(BaseException, match="DID NOT RAISE"):
        test_runner_conformance_close_is_bounded_idempotent_and_terminal(
            _broken_registration("close_race"), tmp_path, monkeypatch
        )
