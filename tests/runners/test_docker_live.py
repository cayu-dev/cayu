from __future__ import annotations

import asyncio
import io
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from examples._runner_conformance import verify_bounded_output_drain

from cayu.immutable_inputs import ImmutableInputStore, inspect_local_immutable_input
from cayu.runners.base import ExecCommand
from cayu.runners.docker import DockerRunner
from cayu.runners.docker_workload import (
    DockerImageIdentity,
    DockerTmpfsMount,
    DockerWorkloadRestrictions,
)
from cayu.tools.base import ToolContext
from cayu.tools.search import SearchTextTool

_REQUIRE_DOCKER_RUNNER_ENV_VAR = "CAYU_REQUIRE_DOCKER_RUNNER"
_SEARCH_TEXT_IMAGE = "cayu-search-text-live:local"

pytestmark = pytest.mark.process


class _FailingBinarySink(io.BytesIO):
    def write(self, content: Any, /) -> int:
        del content
        raise OSError("intentional live Docker sink failure")


def _docker_path_or_skip() -> str:
    docker_path = os.environ.get("CAYU_DOCKER_PATH") or shutil.which("docker")
    if docker_path is None:
        _docker_unavailable("docker CLI not found")
    try:
        subprocess.run(
            [docker_path, "info"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=20,
        )
    except Exception as exc:
        _docker_unavailable(f"docker daemon unavailable: {exc}")
    return docker_path


def _docker_unavailable(reason: str) -> None:
    if os.environ.get(_REQUIRE_DOCKER_RUNNER_ENV_VAR):
        pytest.fail(reason)
    pytest.skip(reason)


def _provisioned(docker_path: str, image: str) -> str:
    """Have ``image`` locally, pulling it with retries when Docker lacks it.

    `docker run` pulls a missing image itself but gives up on the first failed
    registry request. Provision separately from the command under test: registry
    outages may retry here; execution and its assertions must run exactly once.
    """

    inspected = subprocess.run(
        [docker_path, "image", "inspect", image], capture_output=True, timeout=20
    )
    if inspected.returncode == 0:
        return image
    error = ""
    for attempt in range(3):
        try:
            pulled = subprocess.run(
                [docker_path, "pull", image], capture_output=True, text=True, timeout=120
            )
        except subprocess.TimeoutExpired:
            error = "image pull timed out"
        else:
            if pulled.returncode == 0:
                return image
            error = pulled.stderr
        if attempt < 2:
            time.sleep(2 * (attempt + 1))
    pytest.fail(f"Docker test image {image} unavailable after three attempts: {error}")


def _live_image(docker_path: str) -> str:
    """The image live runner tests start, unless CAYU_DOCKER_LIVE_IMAGE names one."""

    configured = os.environ.get("CAYU_DOCKER_LIVE_IMAGE")
    if configured is not None:
        return configured
    return _provisioned(docker_path, "alpine:3.20")


def _search_text_image(docker_path: str) -> str:
    configured = os.environ.get("CAYU_SEARCH_TEXT_DOCKER_IMAGE")
    if configured is not None:
        return configured

    dockerfile = Path(__file__).with_name("search_text_live.Dockerfile")
    try:
        subprocess.run(
            [
                docker_path,
                "build",
                "--file",
                str(dockerfile),
                "--tag",
                _SEARCH_TEXT_IMAGE,
                str(dockerfile.parent),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=120,
        )
    except Exception as exc:
        _docker_unavailable(f"search-text Docker image unavailable: {exc}")
    return _SEARCH_TEXT_IMAGE


def test_real_docker_runner_executes_and_cleans_up_timed_out_command() -> None:
    docker_path = _docker_path_or_skip()
    image = _live_image(docker_path)
    name = f"cayu-docker-live-{uuid4().hex[:12]}"

    async def run() -> None:
        async with await DockerRunner.create(
            name,
            image=image,
            docker_path=docker_path,
            replace=True,
            close_action="remove",
        ) as runner:
            ok = await runner.exec(ExecCommand.process("sh", "-c", "printf docker-live-ok"))
            empty_arguments = await runner.exec(
                ExecCommand.process("sh", "-c", 'printf "[%s]" "$@"', "sh", "--tools", "", "x", "")
            )
            assert empty_arguments.stdout == "[--tools][][x][]"
            assert ok.exit_code == 0
            assert ok.stdout == "docker-live-ok"
            assert ok.timed_out is False

            stream_payload = b"binary\x00payload\xff"
            stream_output = io.BytesIO()
            streamed = await runner.exec_stream(
                ExecCommand.process("cat"),
                stdin=io.BytesIO(stream_payload),
                stdout=stream_output,
                stdout_limit_bytes=len(stream_payload),
            )
            assert streamed.exit_code == 0
            assert streamed.stdout == ""
            assert streamed.stdout_bytes == len(stream_payload)
            assert stream_output.getvalue() == stream_payload

            marker = f"/tmp/cayu-stream-failure-{uuid4().hex}.pid"
            with pytest.raises(
                OSError, match="intentional live Docker sink failure"
            ) as stream_failure:
                await runner.exec_stream(
                    ExecCommand.process(
                        "sh",
                        "-c",
                        f"echo $$ > {marker}; printf x; while :; do sleep 1; done",
                    ),
                    stdout=_FailingBinarySink(),
                    stdout_limit_bytes=1,
                )
            assert getattr(stream_failure.value, "artifacts", None) == [
                {
                    "type": "cayu.runner_cleanup.v1",
                    "adapter": "docker",
                    "action": "kill_command",
                    "status": "completed",
                    "timeout_s": 5.0,
                }
            ]
            settled = await runner.exec(
                ExecCommand.process(
                    "sh",
                    "-c",
                    (
                        f"if ! test -f {marker}; then exit 0; fi; "
                        f"pid=$(cat {marker}); "
                        'if ! kill -0 "$pid" 2>/dev/null; then exit 0; fi; '
                        "state=$(awk '{print $3}' \"/proc/$pid/stat\"); "
                        'test "$state" = Z'
                    ),
                )
            )
            assert settled.exit_code == 0
            await runner.exec(ExecCommand.process("rm", "-f", marker))

            shell_failure = await runner.exec(
                ExecCommand.bash("printf 'validation failed\\n'; exit 23")
            )
            assert shell_failure.exit_code == 23
            assert shell_failure.stdout == "validation failed\n"
            assert shell_failure.timed_out is False

            process_failure = await runner.exec(ExecCommand.process("sh", "-c", "exit 17"))
            assert process_failure.exit_code == 17
            assert process_failure.timed_out is False

            await verify_bounded_output_drain(runner, adapter="docker")

            timed_out = await runner.exec(ExecCommand.process("sh", "-c", "sleep 30"), timeout_s=1)
            assert timed_out.timed_out is True
            assert timed_out.exit_code != 0
            assert timed_out.artifacts == [
                {
                    "type": "cayu.runner_cleanup.v1",
                    "adapter": "docker",
                    "action": "kill_command",
                    "status": "completed",
                    "timeout_s": 5.0,
                }
            ]

    asyncio.run(run())


def test_100_real_docker_runners_share_one_immutable_input(tmp_path: Path) -> None:
    docker_path = _docker_path_or_skip()
    image = _live_image(docker_path)
    try:
        image_id = subprocess.run(
            [docker_path, "image", "inspect", "--format", "{{.Id}}", image],
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
    except Exception as exc:
        _docker_unavailable(f"Docker image unavailable for immutable fan-out: {exc}")
    source_root = tmp_path / "source"
    source_root.mkdir()
    expected = b"one physical immutable input\n"
    (source_root / "input.txt").write_bytes(expected)
    source = inspect_local_immutable_input(
        source_root,
        target_path="/opt/cayu/inputs/runtime",
        policy_fingerprint="sha256:" + ("a" * 64),
        runtime_compatibility_fingerprint="sha256:" + ("b" * 64),
        authorization_scope_fingerprint="sha256:" + ("c" * 64),
    )
    store = ImmutableInputStore(tmp_path / "managed")
    restrictions = DockerWorkloadRestrictions(
        pids_limit=16,
        memory_bytes=32 * 1024 * 1024,
        memory_swap_bytes=32 * 1024 * 1024,
        shm_size_bytes=1024 * 1024,
        tmpfs=(
            DockerTmpfsMount(
                target="/tmp",
                size_bytes=1024 * 1024,
                mode=0o1777,
                noexec=False,
            ),
            DockerTmpfsMount(
                target="/workspace",
                size_bytes=1024 * 1024,
                mode=0o750,
                noexec=False,
            ),
        ),
    )
    image_identity = DockerImageIdentity(reference=image, content_digest=image_id)

    async def run() -> None:
        attachments = await asyncio.gather(
            *(
                store.attach(
                    source,
                    attachment_id=f"live-docker:{index}",
                    owner_id=f"live-session:{index}",
                )
                for index in range(100)
            )
        )
        runners: list[DockerRunner] = []
        create_slots = asyncio.Semaphore(10)

        async def create_one(index: int) -> None:
            async with create_slots:
                runner = await DockerRunner.create(
                    f"cayu-immutable-live-{uuid4().hex[:12]}",
                    image=image,
                    image_identity=image_identity,
                    workload_restrictions=restrictions,
                    immutable_input_mounts=(attachments[index].docker_mount(),),
                    network="none",
                    replace=False,
                    close_action="remove",
                    credential_mode="trusted_tool",
                    allow_raw_secret_env=False,
                    cancellation_cleanup="sandbox",
                    timeout_cleanup="sandbox",
                    docker_path=docker_path,
                )
                runners.append(runner)

        try:
            outcomes = await asyncio.gather(
                *(create_one(index) for index in range(100)),
                return_exceptions=True,
            )
            failures = [value for value in outcomes if isinstance(value, BaseException)]
            if len(failures) == 1:
                raise failures[0]
            if failures:
                raise BaseExceptionGroup("Docker immutable fan-out failed.", failures)
            io_slots = asyncio.Semaphore(10)

            async def read_one(runner: DockerRunner):
                async with io_slots:
                    return await runner.exec(
                        ExecCommand.process(
                            "sh",
                            "-c",
                            'test "$(cat /opt/cayu/inputs/runtime/input.txt)" = '
                            '"one physical immutable input"',
                        )
                    )

            reads = await asyncio.gather(*(read_one(runner) for runner in runners))
            assert all(result.exit_code == 0 for result in reads)
            assert all(
                runner.execution_capability_evidence().claim_for("read_only_host_inputs").state
                == "live_verified"
                for runner in runners
            )
            diagnostic = store.inspect()[0]
            assert diagnostic.reference_count == 100
            assert diagnostic.reuse_count == 99
            assert len(tuple((store.root / "objects").iterdir())) == 1
        finally:
            close_slots = asyncio.Semaphore(10)

            async def close_one(runner: DockerRunner) -> None:
                async with close_slots:
                    await runner.close()

            await asyncio.gather(*(close_one(runner) for runner in runners))
            await asyncio.gather(*(store.release(item.attachment_id) for item in attachments))

    asyncio.run(run())

    diagnostic = store.inspect()[0]
    assert diagnostic.reference_count == 0
    assert diagnostic.cleanup_state == "eligible"


def test_search_text_tool_bounds_a_minified_line_in_real_docker_runner() -> None:
    docker_path = _docker_path_or_skip()
    image = _search_text_image(docker_path)
    name = f"cayu-search-text-live-{uuid4().hex[:12]}"

    async def run() -> None:
        async with await DockerRunner.create(
            name,
            image=image,
            docker_path=docker_path,
            replace=True,
            close_action="remove",
        ) as runner:
            fixture = await runner.exec(
                ExecCommand.process(
                    "python3",
                    "-c",
                    (
                        "from pathlib import Path; "
                        "Path('src').mkdir(); "
                        "Path('src/app.js').write_text('MATCH' + 'x' * 1_100_000 + '\\n')"
                    ),
                )
            )
            assert fixture.exit_code == 0

            result = await SearchTextTool(
                max_preview_bytes=80,
                max_result_bytes=200,
            ).run(
                ToolContext(session_id="docker-search-text", runner=runner),
                {"pattern": "MATCH", "mode": "content"},
            )

            assert runner.isolation == "docker"
            assert result.is_error is False
            assert len(result.content.encode("utf-8")) <= 200
            assert result.structured is not None
            match = result.structured["matches"][0]
            assert match["path"] == "src/app.js"
            assert match["line"] == 1
            assert len(match["preview"].encode("utf-8")) <= 80
            assert match["preview"].endswith("[match preview truncated]")
            assert result.structured["stdout_bytes"] < 1_024
            assert result.structured["truncation_reasons"] == ["line"]

    asyncio.run(run())


def test_real_docker_failure_diagnostics_survive_durable_tool_evidence(tmp_path, monkeypatch):
    import errno

    from tests.core.test_runner_failure_diagnostics import verify_durable_failure

    import cayu.runners._subprocess as subprocess_module

    docker_path = _docker_path_or_skip()
    name = f"cayu-diagnostics-{uuid4().hex[:12]}"
    runner = asyncio.run(
        DockerRunner.create(
            name,
            image=_live_image(docker_path),
            docker_path=docker_path,
            close_action="remove",
        )
    )
    original_read = subprocess_module._read_limited
    observed_output = []

    async def fail_after_output(stream, capture):
        # Reading guest output proves command execution began before this failure.
        chunk = await stream.read(4096)
        if b"diagnostics-started" in chunk:
            observed_output.append(chunk)
            raise OSError(errno.ENOSPC, "secret-failure-canary /private/output")
        if chunk:
            capture.append(chunk)
        await original_read(stream, capture)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(subprocess_module, "_read_limited", fail_after_output)
            verify_durable_failure(
                tmp_path,
                runner,
                ExecCommand.process("sh", "-c", "printf diagnostics-started; sleep 2"),
                errno.ENOSPC,
                "stream_handling",
            )
        assert len(observed_output) == 1
    finally:
        asyncio.run(runner.close())
    inspected = subprocess.run(
        [docker_path, "container", "inspect", name],
        capture_output=True,
        timeout=10,
    )
    assert inspected.returncode != 0


@pytest.fixture(scope="module")
def python_transport_image():
    docker_path = _docker_path_or_skip()
    return docker_path, _provisioned(docker_path, "python:3.12-slim")


@pytest.mark.parametrize("mode", ["fallback", "no_setsid", "direct", "shell"])
def test_quote_heavy_transport_on_linux(mode, python_transport_image):
    import json
    import shlex

    from cayu.runners.docker import _build_docker_exec_argv

    docker_path, image = python_transport_image
    payload = ["alpha'beta"] * 1000
    raw = (
        "import json, os, sys; print(json.dumps(["
        + repr(payload)
        + ", sys.stdin.read(), os.getcwd(), os.environ['CANARY'], sys.argv[1:]]))"
    )
    extra = ["plain", "space quote' double\" newline\n$HOME; false"]
    command = ExecCommand.process("python3", "-c", raw, *extra)
    if mode == "shell":
        command = ExecCommand.bash(shlex.join(command.argv))
    argv = _build_docker_exec_argv(
        docker_path,
        "synthetic",
        command,
        cwd="/tmp",
        env_file=None,
        has_stdin=True,
        pid_file="/tmp/synthetic.pid",
        python_supervisor=mode == "direct",
    )
    guest = argv[argv.index("synthetic") + 1 :]
    if mode == "no_setsid":
        guest[-1] = "setsid() { return 1; }; " + guest[-1]
    result = subprocess.run(
        [
            docker_path,
            "run",
            "--rm",
            "--network=none",
            "-i",
            "-w",
            "/tmp",
            "-e",
            "CANARY=environment-canary",
            image,
            *guest,
        ],
        input="stdin-canary",
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [
        payload,
        "stdin-canary",
        "/tmp",
        "environment-canary",
        extra,
    ]


@pytest.mark.parametrize(
    ("cancel_phase", "child_deadline", "configured_binding"),
    [
        ("workspace_terminal", False, True),
        ("runner_terminal", False, True),
        ("workspace_terminal", True, True),
        ("workspace_terminal", True, False),
    ],
)
def test_real_docker_native_child_completed_result_survives_cancellation(
    tmp_path, monkeypatch, cancel_phase, child_deadline, configured_binding
):
    from tests.core.test_workspace_mutation_receipts import (
        DeterministicWorkspaceBinding,
        _ScriptedProvider,
    )
    from tests.core.test_workspace_settlement_cancellation import (
        test_cancel_before_workspace_terminal,
    )

    from cayu.providers.base import ModelStreamEvent

    host_ownership = (
        f" && chown {os.getuid()}:{os.getgid()} shell.txt" if os.name == "posix" else ""
    )

    class ContainerProvider(_ScriptedProvider):
        async def stream(self, request):
            self.requests += 1
            if self.requests == 1:
                yield ModelStreamEvent.tool_call(
                    id="call-shell",
                    name="exec_command",
                    # Give the exact bind-mounted file back to the host test
                    # identity, which overwrites it to detect stale replay.
                    arguments={
                        "argv": [
                            "sh",
                            "-c",
                            "printf created > shell.txt" + host_ownership,
                        ]
                    },
                )
                yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            else:
                yield ModelStreamEvent.text_delta("done")
                yield ModelStreamEvent.completed({"finish_reason": "stop"})

    docker_path = _docker_path_or_skip()
    # Container truncation preserves host ownership, allowing the recovery
    # probe to replace the output with a sentinel on Linux bind mounts.
    (tmp_path / "shell.txt").write_text("")
    runner = asyncio.run(
        DockerRunner.create(
            f"cayu-publication-{uuid4().hex[:12]}",
            image=_live_image(docker_path),
            docker_path=docker_path,
            mount_path=str(tmp_path),
            close_action="remove",
        )
    )
    try:
        test_cancel_before_workspace_terminal(
            tmp_path,
            monkeypatch,
            cancel=True,
            backend="sqlite",
            native_child=True,
            cancel_phase=cancel_phase,
            runner_factory=lambda root: runner,
            provider_factory=ContainerProvider,
            child_deadline=child_deadline,
            # Container startup and publication are setup, not the speed SLA
            # under test. Expiry must reach the retained terminal barrier.
            child_deadline_seconds=30,
            binding_factory=DeterministicWorkspaceBinding if configured_binding else lambda: None,
        )
    finally:
        asyncio.run(runner.close())


def test_real_docker_full_tmp_keeps_the_result_and_the_sandbox(python_transport_image) -> None:
    from tests.runners.test_docker_durable_commands import prepare

    from cayu.vaults import SecretRedactor

    docker_path, image = python_transport_image
    content_digest = subprocess.run(
        [docker_path, "image", "inspect", "--format", "{{.Id}}", image],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    ).stdout.strip()
    fill = (
        "f = open('{0}/fill', 'ab', buffering=0)\n"
        "try:\n"
        "    while f.write(b'0' * 65536): pass\n"
        "except OSError as error: print('full', error.errno)\n"
    )

    async def run() -> None:
        runner = await DockerRunner.create(
            f"cayu-docker-full-{uuid4().hex[:12]}",
            image=image,
            image_identity=DockerImageIdentity(reference=image, content_digest=content_digest),
            workload_restrictions=DockerWorkloadRestrictions(),
            required_executables=("python3",),
            network="none",
            replace=False,
            close_action="remove",
            credential_mode="trusted_tool",
            allow_raw_secret_env=False,
            cancellation_cleanup="sandbox",
            timeout_cleanup="sandbox",
            default_cwd="/workspace",
            docker_path=docker_path,
        )

        async def execute(operation: str, script: str):
            command = ExecCommand.process("python3", "-c", script)
            identity, receipt = prepare(runner, command, operation=operation)
            result = await runner.exec_with_receipt(
                command,
                receipt=receipt,
                redactor=SecretRedactor(),
                cwd=None,
                env=None,
                timeout_s=5,
                stdin=None,
                output_limit_bytes=1024,
            )
            assert await runner.observe_command_receipt(identity, receipt) == result
            return result.exit_code, result.stdout

        try:
            assert await execute("1", fill.format("/tmp")) == (0, "full 28\n")
            # The disk is full before this command starts, and stays full.
            assert await execute("2", "print('still running')") == (0, "still running\n")
            assert await execute("3", fill.format("/dev/shm")) == (0, "full 28\n")
            # Cayu's own commands, through either supervisor, need no space.
            assert (await runner.exec(ExecCommand.process("true"))).exit_code == 0
            await runner.refresh_execution_admission()
            # With no space anywhere, a command that frees some still settles.
            free = "import os; os.unlink('/tmp/fill'); print('freed')"
            assert await execute("4", free) == (0, "freed\n")
            assert await execute("5", fill.format("/tmp")) == (0, "full 28\n")
            assert runner.lifecycle_state == "reusable"

            with pytest.raises(OSError, match="sandbox's disk was full"):
                # Neither filesystem can hold a reservation, and this takes what is left.
                await execute("6", fill.format("/tmp") + fill.format("/dev/shm"))
            assert runner.container_removed
            assert runner.loss_reason == "sandbox_disk_full"
        finally:
            await runner.close()

    asyncio.run(run())
