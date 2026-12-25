from __future__ import annotations

import asyncio
import copy
import errno
import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from cayu.runners import _docker_command_receipt as command_receipt
from cayu.runners import docker
from cayu.runners._subprocess import SubprocessCommand, run_subprocess
from cayu.runners.base import ExecCommand, ExecResult
from cayu.runners.docker import DockerRunner, _DockerRuntimeEvidence
from cayu.runners.docker_workload import DockerImageIdentity, DockerWorkloadRestrictions
from cayu.tools._runner import _durable_runner_resource_identity
from cayu.vaults import SecretRedactor

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux guest supervisor")
CONTAINER = "c" * 64


def make_runner(root, *, cleanup="sandbox"):
    now = datetime.now(UTC)
    evidence = _DockerRuntimeEvidence(
        container_id=CONTAINER,
        image_id="sha256:" + "a" * 64,
        image_reference="test@sha256:" + "a" * 64,
        network_mode="none",
        default_cwd=str(root),
        runtime=None,
        seccomp_profile_sha256=None,
        restrictions=DockerWorkloadRestrictions(),
        image_identity=DockerImageIdentity(reference="test@sha256:" + "a" * 64),
        toolchain_profile_fingerprint=None,
        required_executables=("python3",),
        executable_availability=(("python3", True),),
        immutable_input_mounts=(),
        observed_at=now,
        valid_until=now + timedelta(hours=1),
    )
    return DockerRunner(
        CONTAINER,
        _container_id=CONTAINER,
        docker_path="/usr/bin/true",
        default_cwd=str(root),
        cancellation_cleanup=cleanup,
        timeout_cleanup=cleanup,
        _runtime_evidence=evidence,
    )


def install_transport(monkeypatch, root):
    """Controlled Docker transport only; run the shipped guest program for real."""
    calls = []
    monkeypatch.setattr(docker, "DOCKER_COMMAND_STATE_DIR", str(root / "receipts"))
    monkeypatch.setattr(docker, "_DOCKER_RECEIPT_FALLBACK_PREFIX", str(root / "fallback-"))

    async def transport(command, **kwargs):
        argv = command.argv
        calls.append(tuple(argv))
        if argv[1:3] == ["container", "ls"]:
            return ExecResult(stdout=CONTAINER)
        assert argv[1] == "exec", "Unexpected mutation outside the requested command"
        guest = argv[argv.index(CONTAINER) + 1 :]
        options = dict(kwargs)
        options["env"] = dict(os.environ)
        if "-w" in argv:
            options["cwd"] = argv[argv.index("-w") + 1]
        if "--env-file" in argv:
            with open(argv[argv.index("--env-file") + 1]) as stream:
                for line in stream:
                    name, value = line.rstrip("\n").split("=", 1)
                    options["env"][name] = value
        return await run_subprocess(SubprocessCommand(argv=guest), **options)

    monkeypatch.setattr(docker, "run_subprocess", transport)
    return calls


def prepare(runner, command, *, operation="b", timeout_s=5):
    identity = {
        "schema": "cayu.durable_runner_operation.v1",
        **{field: "sha256:" + "b" * 64 for field in command_receipt.IDENTITY_FIELDS},
    }
    identity["operation_id"] = "sha256:" + operation * 64
    identity["runner_resource_identity"] = _durable_runner_resource_identity(runner)
    receipt = runner.prepare_command_receipt(
        identity, command=command, cwd=None, env=None, timeout_s=timeout_s, output_limit_bytes=1024
    )
    assert receipt is not None
    return identity, receipt


def test_docker_runner_reopens_authenticated_result_without_redispatch(tmp_path, monkeypatch):
    calls = install_transport(monkeypatch, tmp_path)
    runner = make_runner(tmp_path)
    command = ExecCommand.process(sys.executable, "-c", "print('finished')")
    identity, receipt = prepare(runner, command)

    async def run():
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
        assert result.stdout == "finished\n"
        replacement = make_runner(tmp_path)
        retained = json.loads(json.dumps(receipt))
        recovered = await replacement.observe_command_receipt(identity, retained)
        assert recovered == result
        from tests.docker_toolchain import docker_toolchain_profile

        from cayu.environments import DockerCodingEnvironmentFactory
        from cayu.workspaces import LocalWorkspace

        factory = DockerCodingEnvironmentFactory(
            source_workspace=LocalWorkspace(tmp_path),
            toolchain_profile=docker_toolchain_profile(
                image_identity=DockerImageIdentity(reference="test@sha256:" + "a" * 64)
            ),
            docker_path="/usr/bin/true",
        )
        before = len(calls)
        assert await factory.observe_command_receipt(identity, retained) == result
        assert len(calls) == before + 1
        assert "-i" not in calls[-1]  # Read only: no supervisor launch or reconnect.
        assert sum("-i" in call for call in calls) == 1
        assert all(receipt["key"] not in str(call) for call in calls)
        retained["key"] = "d" * 64
        assert await replacement.observe_command_receipt(identity, retained) is None

    asyncio.run(run())


def test_large_capture_keeps_ordinary_execution_without_receipt(tmp_path):
    from cayu.runners._docker_command_receipt import MAX_OUTPUT_BYTES

    runner = make_runner(tmp_path)
    command = ExecCommand.process(sys.executable, "-c", "print('large')")
    identity, _ = prepare(runner, command)
    assert (
        runner.prepare_command_receipt(
            identity,
            command=command,
            cwd=None,
            env=None,
            timeout_s=5,
            output_limit_bytes=MAX_OUTPUT_BYTES + 1,
        )
        is None
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("command", ExecCommand.process(sys.executable, "-c", "print('different')")),
        ("env", {"CHANGED": "1"}),
        ("timeout_s", 4),
        ("output_limit_bytes", 512),
        ("stdin", "unexpected"),
    ],
)
def test_prepared_request_conflict_refuses_before_dispatch(tmp_path, monkeypatch, field, value):
    calls = install_transport(monkeypatch, tmp_path)
    runner = make_runner(tmp_path)
    command = ExecCommand.process(sys.executable, "-c", "print('original')")
    _, receipt = prepare(runner, command)
    arguments = dict(
        command=command,
        receipt=receipt,
        redactor=SecretRedactor(),
        cwd=None,
        env=None,
        timeout_s=5,
        stdin=None,
        output_limit_bytes=1024,
    )
    arguments[field] = value
    with pytest.raises(ValueError, match="prepared authority"):
        asyncio.run(runner.exec_with_receipt(**arguments))
    assert calls == []


def test_runner_redacts_incomplete_secret_prefix_after_signed_capture(tmp_path, monkeypatch):
    install_transport(monkeypatch, tmp_path)
    runner = make_runner(tmp_path)
    secret = "sensitive-secret"
    command = ExecCommand.process(sys.executable, "-c", f"print({'x' * 1018 + secret!r})")
    _, receipt = prepare(runner, command)
    result = asyncio.run(
        runner.exec_with_receipt(
            command,
            receipt=copy.deepcopy(receipt),
            redactor=SecretRedactor(secret),
            cwd=None,
            env=None,
            timeout_s=5,
            stdin=None,
            output_limit_bytes=1024,
        )
    )
    assert "sensit" not in result.stdout
    assert result.stdout_truncated


def test_full_sandbox_disk_is_named_as_the_cause(tmp_path, monkeypatch):
    calls = install_transport(monkeypatch, tmp_path)
    runner = make_runner(tmp_path)
    command = ExecCommand.process(sys.executable, "-c", "print('finished')")
    _, receipt = prepare(runner, command)
    program = command_receipt.guest_program()
    publish = "    os.link("
    assert program.count(publish) == 1
    full = program.replace(publish, "    raise OSError(errno.ENOSPC, 'full')\n" + publish)
    monkeypatch.setattr(command_receipt, "guest_program", lambda: full)
    removed = []

    async def docker_cli(_docker_path, args, **_kwargs):
        removed.append(args[0])
        return ExecResult(stdout="running\n")

    monkeypatch.setattr(docker, "_run_docker", docker_cli)
    with pytest.raises(OSError, match="sandbox's disk was full") as raised:
        asyncio.run(
            runner.exec_with_receipt(
                command,
                receipt=receipt,
                redactor=SecretRedactor(),
                cwd=None,
                env=None,
                timeout_s=5,
                stdin=None,
                output_limit_bytes=1024,
            )
        )
    assert raised.value.errno == errno.ENOSPC
    assert sum("-i" in call for call in calls) == 1
    assert removed == ["container", "rm"]
    assert runner.loss_reason == "sandbox_disk_full"


@pytest.mark.parametrize(
    ("verified", "published"),
    [(True, "in time"), (False, "in time"), (True, "late"), (True, "never")],
)
def test_timed_out_receipt_keeps_its_output_and_is_recovered_without_redispatch(
    tmp_path, monkeypatch, verified, published
):
    calls = install_transport(monkeypatch, tmp_path)
    runner = make_runner(tmp_path, cleanup="command_or_sandbox")
    dispatches = tmp_path / "dispatches"
    command = ExecCommand.process(
        sys.executable,
        "-c",
        f"import time; open({str(dispatches)!r}, 'a').write('once\\n'); "
        "print('partial', flush=True); time.sleep(30)",
    )
    identity, receipt = prepare(runner, command, timeout_s=1)
    attached = docker.run_subprocess
    guests = []
    reads = []
    supervisor = []
    removed = []

    async def transport(request, **kwargs):
        """A timed-out Docker CLI goes away and leaves the guest running."""

        if "-i" not in request.argv:
            reads.append(request)
            if published == "never" or (published == "late" and len(reads) == 1):
                return ExecResult(exit_code=1)
            return await attached(request, **kwargs)
        calls.append(tuple(request.argv))
        guest = await asyncio.create_subprocess_exec(
            *request.argv[request.argv.index(CONTAINER) + 1 :], stdin=asyncio.subprocess.PIPE
        )
        guests.append(guest)
        assert guest.stdin is not None
        guest.stdin.write(kwargs["stdin"].encode())
        await guest.stdin.drain()
        try:
            return ExecResult(exit_code=await asyncio.wait_for(guest.wait(), kwargs["timeout_s"]))
        except TimeoutError:
            return ExecResult(timed_out=True, exit_code=-9, stdout="from the client")

    monkeypatch.setattr(docker, "run_subprocess", transport)

    async def docker_cli(_docker_path, args, **_kwargs):
        """Answer the observer from the host's own /proc; signal for real."""

        if args[0] == "rm":
            removed.append(args)
            return ExecResult()
        if docker._COMMAND_TREE_OBSERVER not in args:
            return await run_subprocess(
                SubprocessCommand(argv=args[args.index(CONTAINER) + 1 :]), env=dict(os.environ)
            )
        if "find" in args:
            token = args[args.index("find") + 1]
            supervisor.extend(
                entry.name
                for entry in Path("/proc").iterdir()
                if entry.name.isdigit() and _last_argument(entry) == token
            )
            assert len(supervisor) == 1
            return ExecResult(stdout=f"{supervisor[0]} 1\n")
        assert _last_argument(Path("/proc") / supervisor[0]) is None
        return ExecResult(exit_code=0 if verified else 1)

    monkeypatch.setattr(docker, "_run_docker", docker_cli)

    async def run():
        result = await runner.exec_with_receipt(
            command,
            receipt=receipt,
            redactor=SecretRedactor(),
            cwd=None,
            env=None,
            timeout_s=1,
            stdin=None,
            output_limit_bytes=1024,
        )
        assert result.timed_out is True
        steps = [(item["action"], item["status"]) for item in result.artifacts]
        if published == "never":
            assert runner.lifecycle_state == "reusable"
            assert steps == [("kill_command", "completed")]
            # Incomplete, and never the Docker client's own output.
            assert (result.stdout, result.stdout_truncated) == ("", True)
            assert (result.stderr, result.stderr_truncated) == ("", True)
            assert dispatches.read_text() == "once\n"
            return
        assert (result.stdout, result.stdout_truncated) == ("partial\n", False)
        # What the guest signed never keeps the container by itself.
        assert bool(removed) is not verified
        assert runner.lifecycle_state == ("reusable" if verified else "closed")
        assert steps == (
            [("kill_command", "completed")]
            if verified
            else [("kill_command", "failed"), ("kill_sandbox", "completed")]
        )
        # A worker that restarts reads the same outcome from the kept container.
        recovered = await make_runner(tmp_path).observe_command_receipt(identity, receipt)
        assert recovered is not None
        assert recovered.artifacts == []  # Reading proves nothing about the stop.
        assert recovered.model_copy(update={"artifacts": []}) == result.model_copy(
            update={"artifacts": []}
        )
        assert dispatches.read_text() == "once\n"
        assert sum("-i" in call for call in calls) == 1
        assert await guests[0].wait() == 0

    asyncio.run(run())


def test_normal_receipt_after_a_client_timeout_does_not_keep_the_container(tmp_path, monkeypatch):
    """The Docker client can time out just as the command finishes normally."""

    install_transport(monkeypatch, tmp_path)
    runner = make_runner(tmp_path, cleanup="command_or_sandbox")
    command = ExecCommand.process(sys.executable, "-c", "print('finished')")
    _, receipt = prepare(runner, command)
    attached = docker.run_subprocess
    states = []
    removed = []

    async def transport(request, **kwargs):
        if "-i" not in request.argv:
            states.append(runner.lifecycle_state)
        result = await attached(request, **kwargs)
        if "-i" in request.argv:
            assert result.exit_code == 0
            return ExecResult(timed_out=True, exit_code=-9, stdout="from the client")
        return result

    async def docker_cli(_docker_path, args, **_kwargs):
        if args[0] == "rm":
            removed.append(args)
            return ExecResult()
        # The supervisor has already exited, so nothing can verify its tree.
        return ExecResult(exit_code=1)

    monkeypatch.setattr(docker, "run_subprocess", transport)
    monkeypatch.setattr(docker, "_run_docker", docker_cli)
    result = asyncio.run(
        runner.exec_with_receipt(
            command,
            receipt=receipt,
            redactor=SecretRedactor(),
            cwd=None,
            env=None,
            timeout_s=5,
            stdin=None,
            output_limit_bytes=1024,
        )
    )
    # No other command can start between the timeout and the cleanup.
    assert states and "reusable" not in states
    # The receipt gives the outcome; only a verified stop may keep the container.
    assert (result.timed_out, result.exit_code, result.stdout) == (False, 0, "finished\n")
    assert len(removed) == 1
    assert runner.lifecycle_state == "closed"
    assert [(item["action"], item["status"]) for item in result.artifacts][-2:] == [
        ("kill_command", "failed"),
        ("kill_sandbox", "completed"),
    ]


def _last_argument(process):
    try:
        arguments = (process / "cmdline").read_bytes().split(b"\0")
    except OSError:
        return None
    return arguments[-2].decode(errors="replace") if len(arguments) > 1 else None
