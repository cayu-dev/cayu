"""Real Docker proof that a command timeout stops its tree and keeps the container."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import shutil
import subprocess
import sys
from typing import Any
from uuid import uuid4

import pytest
from tests.runners.test_docker_durable_commands import prepare

from cayu.runners.base import ExecCommand
from cayu.runners.docker import DOCKER_COMMAND_STATE_DIR, DockerRunner
from cayu.runners.docker_workload import DockerImageIdentity, DockerWorkloadRestrictions
from cayu.vaults import SecretRedactor

pytestmark = pytest.mark.process

_REQUIRE_DOCKER_RUNNER_ENV_VAR = "CAYU_REQUIRE_DOCKER_RUNNER"
_IMAGE = os.environ.get("CAYU_DOCKER_PYTHON_LIVE_IMAGE", "python:3.12-slim")
_PIDS = "/tmp/cayu-tree-pids"

# A foreground child, a setsid daemon that leaves the process group, and a
# double-forked orphan. Each records its PID before it blocks.
_TREE_SCRIPT = (
    f"setsid sh -c 'echo $$ >> {_PIDS}; exec sleep 300' & "
    f"(sh -c 'echo $$ >> {_PIDS}; exec sleep 300' &); "
    f"echo $$ >> {_PIDS}; "
    f'while test "$(wc -l < {_PIDS})" -lt 3; do sleep 0.05; done; '
    "sleep 300"
)


def _unavailable(reason: str) -> None:
    if os.environ.get(_REQUIRE_DOCKER_RUNNER_ENV_VAR):
        pytest.fail(reason)
    pytest.skip(reason)


def _docker_and_image() -> tuple[str, DockerImageIdentity]:
    docker = os.environ.get("CAYU_DOCKER_PATH") or shutil.which("docker")
    if docker is None:
        _unavailable("docker CLI not found")
    assert docker is not None
    try:
        subprocess.run(
            [docker, "info"], check=True, capture_output=True, timeout=20, stdin=subprocess.DEVNULL
        )
        inspected = subprocess.run(
            [docker, "image", "inspect", "--format", "{{.Id}}", _IMAGE],
            capture_output=True,
            text=True,
            timeout=20,
            stdin=subprocess.DEVNULL,
        )
        if inspected.returncode != 0:
            subprocess.run([docker, "pull", _IMAGE], check=True, capture_output=True, timeout=300)
            inspected = subprocess.run(
                [docker, "image", "inspect", "--format", "{{.Id}}", _IMAGE],
                check=True,
                capture_output=True,
                text=True,
                timeout=20,
            )
    except Exception as exc:
        _unavailable(f"Docker or {_IMAGE} unavailable: {exc}")
    return docker, DockerImageIdentity(reference=_IMAGE, content_digest=inspected.stdout.strip())


def _container_exists(docker: str, container_id: str) -> bool:
    return (
        subprocess.run(
            [docker, "container", "inspect", container_id],
            capture_output=True,
            timeout=20,
            stdin=subprocess.DEVNULL,
        ).returncode
        == 0
    )


async def _strict_runner(
    docker: str,
    image_identity: DockerImageIdentity,
    restrictions: DockerWorkloadRestrictions | None = None,
) -> DockerRunner:
    return await DockerRunner.create(
        f"cayu-tree-cleanup-live-{uuid4().hex[:12]}",
        image=image_identity.reference,
        image_identity=image_identity,
        # Read-only root, nonroot user, all capabilities dropped,
        # no-new-privileges, and pids/memory limits.
        workload_restrictions=restrictions or DockerWorkloadRestrictions(),
        required_executables=("python3", "setsid", "sh", "sleep"),
        network="none",
        replace=False,
        close_action="remove",
        credential_mode="trusted_tool",
        allow_raw_secret_env=False,
        cancellation_cleanup="command_or_sandbox",
        timeout_cleanup="command_or_sandbox",
        default_cwd="/workspace",
        docker_path=docker,
    )


async def _recorded_pids_are_gone(runner: DockerRunner) -> None:
    observed = await runner.exec(
        ExecCommand.bash(
            f'test "$(wc -l < {_PIDS})" -eq 3 || exit 2; '
            f'while read pid; do test -e "/proc/$pid" && exit 3; done < {_PIDS}; '
            f"rm -f {_PIDS}"
        ),
        timeout_s=10,
    )
    assert (observed.exit_code, observed.stderr) == (0, "")


@pytest.mark.parametrize("kind", ["shell", "process"])
def test_timed_out_command_tree_is_stopped_and_container_is_kept(kind: str) -> None:
    docker, image_identity = _docker_and_image()
    command = (
        ExecCommand.bash(_TREE_SCRIPT)
        if kind == "shell"
        else ExecCommand.process("sh", "-c", _TREE_SCRIPT)
    )

    async def run() -> None:
        runner = await _strict_runner(docker, image_identity)
        try:
            written = await runner.exec(
                ExecCommand.bash("printf kept > /workspace/marker"), timeout_s=10
            )
            assert written.exit_code == 0

            timed_out = await runner.exec(command, timeout_s=2)

            assert timed_out.timed_out is True
            assert [(item["action"], item["status"]) for item in timed_out.artifacts] == [
                ("kill_command", "completed")
            ]
            assert runner.lifecycle_state == "reusable"
            assert runner.container_id is not None
            assert _container_exists(docker, runner.container_id)
            await _recorded_pids_are_gone(runner)
            kept = await runner.exec(ExecCommand.process("cat", "/workspace/marker"))
            assert (kept.exit_code, kept.stdout) == (0, "kept")
            claim = runner.execution_capability_evidence().claim_for("confirmed_cancellation")
            assert claim is not None
            assert {detail.name: detail.value for detail in claim.adapter_details} == {
                "container_cleanup": True,
                "command_tree_cleanup": True,
                "receipt_command_tree_cleanup": True,
                "exact_container_owner": True,
            }
        finally:
            await runner.close()
        assert runner.container_id is not None
        assert not _container_exists(docker, runner.container_id)

    asyncio.run(run())


async def _exec_with_receipt(runner: DockerRunner, script: str, *, timeout_s: int):
    command = ExecCommand.process("sh", "-c", script)
    _, receipt = prepare(runner, command, timeout_s=timeout_s)
    return await runner.exec_with_receipt(
        command,
        receipt=receipt,
        redactor=SecretRedactor(),
        cwd=None,
        env=None,
        timeout_s=timeout_s,
        stdin=None,
        output_limit_bytes=1024,
    )


@pytest.mark.parametrize("cancel", [False, True])
def test_interrupted_receipt_command_tree_is_stopped_and_container_is_kept(cancel: bool) -> None:
    docker, image_identity = _docker_and_image()

    async def run() -> None:
        runner = await _strict_runner(docker, image_identity)
        try:
            script = f"echo partial; {_TREE_SCRIPT}"
            if cancel:
                task = asyncio.create_task(_exec_with_receipt(runner, script, timeout_s=60))
                started = ExecCommand.bash(
                    f'while test "$(cat {_PIDS} 2>/dev/null | wc -l)" -lt 3; do sleep 0.05; done'
                )
                assert (await runner.exec(started, timeout_s=20)).exit_code == 0
                task.cancel()
                with pytest.raises(asyncio.CancelledError) as cancelled:
                    await task
                artifacts = cancelled.value.artifacts  # type: ignore[attr-defined]
            else:
                timed_out = await _exec_with_receipt(runner, script, timeout_s=2)
                assert timed_out.timed_out is True
                assert timed_out.stdout == "partial\n"
                artifacts = timed_out.artifacts

            assert {(item["action"], item["status"]) for item in artifacts} == {
                ("kill_command", "completed")
            }
            assert "evidence" not in artifacts[-1]  # The host's own check, not the receipt's.
            assert runner.lifecycle_state == "reusable"
            assert runner.container_id is not None
            assert _container_exists(docker, runner.container_id)
            await _recorded_pids_are_gone(runner)
        finally:
            await runner.close()

    asyncio.run(run())


def test_receipt_command_that_kills_its_supervisor_loses_the_container() -> None:
    docker, image_identity = _docker_and_image()

    async def run() -> None:
        runner = await _strict_runner(docker, image_identity)
        try:
            with pytest.raises(RuntimeError, match="terminal evidence is unavailable") as failed:
                await _exec_with_receipt(
                    runner, "setsid sleep 300 & kill -KILL $PPID; sleep 300", timeout_s=20
                )
            artifacts = failed.value.artifacts  # type: ignore[attr-defined]
            assert [(item["action"], item["status"]) for item in artifacts] == [
                ("kill_command", "failed"),
                ("kill_sandbox", "completed"),
            ]
            assert runner.lifecycle_state == "closed"
            assert runner.container_id is not None
            assert not _container_exists(docker, runner.container_id)
        finally:
            await runner.close()

    asyncio.run(run())


async def _reconnect(
    docker: str, image_identity: DockerImageIdentity, container_id: str, cleanup: Any
) -> DockerRunner:
    return await DockerRunner.reconnect_strict(
        f"cayu-tree-cleanup-live-{container_id[:12]}",
        container_id=container_id,
        image_identity=image_identity,
        workload_restrictions=DockerWorkloadRestrictions(),
        required_executables=("python3", "setsid", "sh", "sleep"),
        docker_path=docker,
        cancellation_cleanup=cleanup,
        timeout_cleanup=cleanup,
    )


async def _run_worker(launch: dict[str, Any]) -> None:
    runner = await _reconnect(
        launch["docker"],
        DockerImageIdentity.model_validate(launch["image"]),
        launch["receipt"]["container_id"],
        launch["cleanup"],
    )
    await runner.exec_with_receipt(
        ExecCommand.process("sh", "-c", _TREE_SCRIPT),
        receipt=launch["receipt"],
        redactor=SecretRedactor(),
        cwd=None,
        env=None,
        timeout_s=launch["receipt"]["timeout_seconds"],
        stdin=None,
        output_limit_bytes=1024,
    )


@pytest.mark.parametrize(
    ("cleanup", "survivor"),
    [
        # The supervisor still waits to be verified.
        ("command_or_sandbox", False),
        # It has exited; only its signed identity is left.
        ("sandbox", False),
        # A process that started after it is still running.
        ("command_or_sandbox", True),
    ],
)
def test_recovery_verifies_the_timeout_of_a_killed_worker(cleanup: str, survivor: bool) -> None:
    docker, image_identity = _docker_and_image()

    async def run() -> None:
        runner = await _strict_runner(docker, image_identity)
        container_id = runner.container_id
        assert container_id is not None
        worker = None
        try:
            identity, receipt = prepare(
                runner, ExecCommand.process("sh", "-c", _TREE_SCRIPT), timeout_s=4
            )
            launch = {
                "docker": docker,
                "image": image_identity.model_dump(mode="json"),
                "receipt": receipt,
                "cleanup": cleanup,
            }
            worker = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "tests.runners.test_docker_command_tree_cleanup_live",
                    json.dumps(launch),
                ],
                stdin=subprocess.DEVNULL,
            )
            started = ExecCommand.bash(
                f'while test "$(cat {_PIDS} 2>/dev/null | wc -l)" -lt 3; do sleep 0.05; done'
            )
            assert (await runner.exec(started, timeout_s=30)).exit_code == 0
            worker.kill()
            worker.wait(timeout=10)

            async with asyncio.timeout(20):
                while (observed := await runner.observe_command_receipt(identity, receipt)) is None:
                    await asyncio.sleep(0.2)
            assert observed.timed_out is True
            assert observed.artifacts == []
            if survivor:
                subprocess.run(
                    [docker, "exec", container_id, "sh", "-c", "sleep 300 >/dev/null 2>&1 &"],
                    check=True,
                    timeout=20,
                    stdin=subprocess.DEVNULL,
                )

            successor = await _reconnect(docker, image_identity, container_id, cleanup)
            existed = []

            async def before_removal() -> None:
                existed.append(_container_exists(docker, container_id))

            artifacts = await successor.settle_timed_out_command(
                identity, receipt, before_removal=before_removal
            )

            steps = [(item["action"], item["status"]) for item in artifacts]
            if survivor:
                assert steps == [("kill_command", "failed"), ("kill_sandbox", "completed")]
                assert existed == [True]
                assert successor.lifecycle_state == "closed"
                assert not _container_exists(docker, container_id)
            else:
                assert steps == [("kill_command", "completed")]
                assert existed == []
                assert successor.lifecycle_state == "reusable"
                await _recorded_pids_are_gone(successor)
        finally:
            if worker is not None and worker.poll() is None:
                worker.kill()
                worker.wait(timeout=10)
            await runner.close()

    asyncio.run(run())


# Points the guest-writable state file at a decoy that acknowledges a stop
# and exits, while the real tree keeps running.
_DECOY = """
import os, signal, sys, time
state = sys.argv[1]
def stop(*_):
    open(state + ".stopped", "w").close()
    os.unlink(state)
    os._exit(0)
signal.signal(signal.SIGTERM, stop)
os.symlink(f"{os.getpid()} 2", state + ".decoy")
os.rename(state + ".decoy", state)
time.sleep(300)
"""
_DECOY_SCRIPT = (
    f"state=$(ls {DOCKER_COMMAND_STATE_DIR}/*.pid); "
    'original=$(readlink "$state"); '
    f'python3 -c {shlex.quote(_DECOY)} "$state" & '
    f"echo $! >> {_PIDS}; "
    f"sleep 300 & echo $! >> {_PIDS}; "
    'while test "$(readlink "$state")" = "$original"; do sleep 0.05; done; '
    f"echo $$ >> {_PIDS}; "
    "sleep 300"
)


def test_forged_state_file_cannot_fake_a_stop() -> None:
    docker, image_identity = _docker_and_image()

    async def run() -> None:
        runner = await _strict_runner(docker, image_identity)
        try:
            timed_out = await runner.exec(ExecCommand.bash(_DECOY_SCRIPT), timeout_s=3)

            assert timed_out.timed_out is True
            # Cayu signals the supervisor it observed, not the decoy, so the
            # real tree stops; otherwise it would have to remove the container.
            assert [(item["action"], item["status"]) for item in timed_out.artifacts] == [
                ("kill_command", "completed")
            ]
            assert runner.lifecycle_state == "reusable"
            await _recorded_pids_are_gone(runner)
        finally:
            await runner.close()

    asyncio.run(run())


def test_supervised_shell_keeps_the_environment_it_was_given() -> None:
    docker, image_identity = _docker_and_image()

    async def run() -> None:
        runner = await _strict_runner(docker, image_identity)
        try:
            # Under the C locale CPython coerces LC_CTYPE in its own
            # environment; the supervised shell must not inherit that.
            observed = await runner.exec(
                ExecCommand.bash('printf "%s|" "${LC_CTYPE-unset}"; printf "\\303\\251" | wc -m'),
                env={"LANG": "C"},
                timeout_s=10,
            )
            assert observed.exit_code == 0, observed.stderr
            assert observed.stdout.split() == ["unset|2"]
        finally:
            await runner.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("script", "environment", "expected"),
    [
        ("while :; do printf x; done | head -c 1", {}, "x"),
        ('printf "%s" "$PATH"', {"PATH": "/usr/bin:/bin"}, "/usr/bin:/bin"),
    ],
)
def test_supervised_shell_preserves_signals_and_command_path(script, environment, expected):
    docker, image_identity = _docker_and_image()

    async def run() -> None:
        runner = await _strict_runner(docker, image_identity)
        try:
            for _ in range(2):
                result = await runner.exec(ExecCommand.bash(script), env=environment, timeout_s=3)
                assert not result.timed_out
                assert result.exit_code == 0, result.stderr
                assert result.stdout == expected
        finally:
            await runner.close()

    asyncio.run(run())


def test_deleted_state_file_does_not_defeat_cleanup() -> None:
    docker, image_identity = _docker_and_image()

    async def run() -> None:
        runner = await _strict_runner(docker, image_identity)
        try:
            # Cleanup never reads the guest-writable state file, so deleting
            # it neither fakes nor prevents a verified stop.
            timed_out = await runner.exec(
                ExecCommand.bash(f"rm -f {DOCKER_COMMAND_STATE_DIR}/*.pid; sleep 300"),
                timeout_s=2,
            )

            assert timed_out.timed_out is True
            assert [(item["action"], item["status"]) for item in timed_out.artifacts] == [
                ("kill_command", "completed")
            ]
            assert runner.lifecycle_state == "reusable"
        finally:
            await runner.close()

    asyncio.run(run())


def test_unverifiable_command_tree_falls_back_to_container_removal() -> None:
    docker, image_identity = _docker_and_image()

    async def run() -> None:
        # A writable root lets the command replace files the observer would
        # run, so this runner cannot verify a stop and removes the container.
        runner = await _strict_runner(
            docker, image_identity, DockerWorkloadRestrictions(read_only_root=False)
        )
        try:
            timed_out = await runner.exec(ExecCommand.bash("sleep 300"), timeout_s=2)

            assert timed_out.timed_out is True
            command_cleanup, container_cleanup = timed_out.artifacts
            assert (command_cleanup["action"], command_cleanup["status"]) == (
                "kill_command",
                "failed",
            )
            assert (container_cleanup["action"], container_cleanup["status"]) == (
                "kill_sandbox",
                "completed",
            )
            assert runner.lifecycle_state == "closed"
            assert runner.container_id is not None
            assert not _container_exists(docker, runner.container_id)
        finally:
            await runner.close()

    asyncio.run(run())


if __name__ == "__main__":
    asyncio.run(_run_worker(json.loads(sys.argv[1])))
