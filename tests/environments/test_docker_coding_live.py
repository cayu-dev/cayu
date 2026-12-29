from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest
from tests.docker_toolchain import docker_toolchain_profile

from cayu.environments.admission import ExecutionRequirements
from cayu.environments.docker_coding import (
    DockerCodingEnvironmentFactory,
    DockerCodingWorkspaceBinding,
)
from cayu.environments.factory import (
    EnvironmentFactoryOperation,
    EnvironmentFactoryReleaseAction,
    EnvironmentFactoryRequest,
    EnvironmentFactoryResult,
)
from cayu.immutable_inputs import ImmutableInputStore, inspect_local_immutable_input
from cayu.runners.base import ExecCommand
from cayu.runners.docker_workload import DockerImageIdentity
from cayu.workspaces.local import LocalWorkspace
from cayu.workspaces.revisions import (
    WorkspaceRevisionObservationLimits,
    observe_deterministic_workspace,
)

_REQUIRE_ENV = "CAYU_REQUIRE_DOCKER_CODING"
_IMAGE_ENV = "CAYU_DOCKER_CODING_IMAGE"

pytestmark = pytest.mark.process


def _configuration_or_skip() -> tuple[str, str, str]:
    docker_path = os.environ.get("CAYU_DOCKER_PATH") or shutil.which("docker")
    image = os.environ.get(_IMAGE_ENV)
    if docker_path is None or image is None:
        _unavailable(f"docker CLI and {_IMAGE_ENV} are required")
    try:
        subprocess.run(
            [docker_path, "info"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=20,
        )
        inspected = subprocess.run(
            [docker_path, "image", "inspect", "--format", "{{.Id}}", image],
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
    except Exception as exc:
        _unavailable(f"Docker coding image unavailable: {exc}")
    if not inspected.startswith("sha256:") or len(inspected) != 71:
        _unavailable("Docker image inspection did not return an exact content digest")
    return docker_path, image, inspected


def _unavailable(reason: str) -> None:
    if os.environ.get(_REQUIRE_ENV) == "1":
        pytest.fail(reason)
    pytest.skip(reason)


def test_real_docker_revision_observation_uses_one_guest_operation(tmp_path: Path) -> None:
    docker_path, image, image_id = _configuration_or_skip()
    for index in range(600):
        (tmp_path / f"file-{index}.txt").write_text(f"content {index}\n")
    source = LocalWorkspace(tmp_path, workspace_id="bulk-revision-source")
    factory = DockerCodingEnvironmentFactory(
        source_workspace=source,
        toolchain_profile=docker_toolchain_profile(
            image_identity=DockerImageIdentity(reference=image, content_digest=image_id),
            platform_architecture=subprocess.check_output(
                [docker_path, "image", "inspect", "--format", "{{.Architecture}}", image], text=True
            ).strip(),
        ),
        docker_path=docker_path,
    )
    request = EnvironmentFactoryRequest(
        session_id=f"bulk-revision-test-{uuid4().hex[:12]}",
        agent_name="coding-agent",
        environment_name="coding",
    )

    async def run() -> None:
        result = await factory.create(request)
        environment = result.environment
        runner, binding = environment.runner, environment.binding
        assert runner is not None and binding is not None
        try:
            bound = await binding.bind(source, runner, session_id=request.session_id)
            original_exec = runner.exec
            calls = 0

            async def counted_exec(*args, **kwargs):
                nonlocal calls
                calls += 1
                return await original_exec(*args, **kwargs)

            runner.exec = counted_exec
            started = time.monotonic()
            observed = await asyncio.wait_for(binding.observe_revision(bound), timeout=30)
            elapsed = time.monotonic() - started
            assert calls == 1
            runner.exec = original_exec
            reference = await observe_deterministic_workspace(
                source, observer="reference", limits=WorkspaceRevisionObservationLimits()
            )
            assert observed.status == "supported"
            assert observed.revision == reference.revision
            assert observed.paths == reference.paths and observed.total_paths == 600
            print(f"600-file Docker revision: {elapsed:.3f}s; {calls} guest operation")
            await binding.finalize(bound, outcome="completed")
        finally:
            await runner.close()

    asyncio.run(run())


def test_real_docker_coding_round_trip_is_bounded_and_excludes_host_git(
    tmp_path: Path,
) -> None:
    docker_path, image, image_id = _configuration_or_skip()
    (tmp_path / ".git" / "objects").mkdir(parents=True)
    (tmp_path / ".git" / "objects" / "host-only").write_text(
        "host metadata",
        encoding="utf-8",
    )
    (tmp_path / "edit.txt").write_text("before", encoding="utf-8")
    source = LocalWorkspace(tmp_path, workspace_id="live-docker-source")
    factory = DockerCodingEnvironmentFactory(
        source_workspace=source,
        toolchain_profile=docker_toolchain_profile(
            image_identity=DockerImageIdentity(reference=image, content_digest=image_id),
            platform_architecture=subprocess.check_output(
                [docker_path, "image", "inspect", "--format", "{{.Architecture}}", image], text=True
            ).strip(),
        ),
        docker_path=docker_path,
    )
    request = EnvironmentFactoryRequest(
        session_id=f"live-docker-coding-{uuid4().hex[:12]}",
        agent_name="coding-agent",
        environment_name="coding",
        execution_requirements=ExecutionRequirements.trusted(
            real_secret_visibility="non_possession",
            network_access="deny_by_default",
            guest_privilege="unprivileged",
            host_filesystem="isolated",
            cancellation="confirmed",
            cleanup="confirmed",
            required_executables=("git", "python3"),
        ),
    )

    async def run() -> None:
        result = await factory.create(request)
        environment = result.environment
        assert environment.runner is not None
        assert environment.binding is not None
        bound = await environment.binding.bind(
            environment.workspace,
            environment.runner,
            session_id=request.session_id,
            agent_name=request.agent_name,
            environment_name=request.environment_name,
        )
        try:
            inspection = await environment.runner.exec(
                ExecCommand.process(
                    "python3",
                    "-c",
                    "from pathlib import Path; "
                    "assert Path('.git').is_dir(); "
                    "assert not Path('.git/objects/host-only').exists(); "
                    "Path('edit.txt').write_text('after', encoding='utf-8'); "
                    "Path('new.txt').write_text('new', encoding='utf-8')",
                )
            )
            assert inspection.exit_code == 0
            network_probe = await environment.runner.exec(
                ExecCommand.process(
                    "python3",
                    "-c",
                    "import socket; "
                    "\ntry: socket.create_connection(('1.1.1.1', 53), timeout=0.2)"
                    "\nexcept OSError: raise SystemExit(0)"
                    "\nraise SystemExit(70)",
                )
            )
            assert network_probe.exit_code == 0
            snapshot = await environment.binding.finalize(bound, outcome="completed")
            assert snapshot is not None
            assert environment.runner._closed is True
        finally:
            await environment.runner.close()

        timeout_result = await factory.create(request)
        timeout_runner = timeout_result.environment.runner
        assert timeout_runner is not None
        try:
            timed_out = await timeout_runner.exec(
                ExecCommand.process("python3", "-c", "import time; time.sleep(60)"),
                timeout_s=1,
            )
            assert timed_out.timed_out is True
            assert timeout_runner._closed is True
        finally:
            await timeout_runner.close()

        cancellation_result = await factory.create(request)
        cancellation_runner = cancellation_result.environment.runner
        assert cancellation_runner is not None
        try:
            task = asyncio.create_task(
                cancellation_runner.exec(
                    ExecCommand.process(
                        "python3",
                        "-c",
                        "import time; time.sleep(60)",
                    )
                )
            )
            await asyncio.sleep(0.2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert cancellation_runner._closed is True
        finally:
            await cancellation_runner.close()

    asyncio.run(run())

    assert (tmp_path / "edit.txt").read_text(encoding="utf-8") == "after"
    assert (tmp_path / "new.txt").read_text(encoding="utf-8") == "new"
    assert (tmp_path / ".git" / "objects" / "host-only").read_text(
        encoding="utf-8"
    ) == "host metadata"


def test_100_real_docker_environments_share_one_immutable_input(
    tmp_path: Path,
) -> None:
    docker_path, image, image_id = _configuration_or_skip()
    workspace_root = tmp_path / "workspace"
    input_root = tmp_path / "runtime"
    workspace_root.mkdir()
    input_root.mkdir()
    expected = b"shared immutable runtime\n"
    (input_root / "runtime.txt").write_bytes(expected)
    image_identity = DockerImageIdentity(reference=image, content_digest=image_id)
    runtime_compatibility = image_identity.fingerprint
    immutable_input = inspect_local_immutable_input(
        input_root,
        target_path="/opt/cayu/inputs/runtime",
        policy_fingerprint="sha256:" + ("a" * 64),
        runtime_compatibility_fingerprint=runtime_compatibility,
        authorization_scope_fingerprint="sha256:" + ("c" * 64),
    )
    store = ImmutableInputStore(tmp_path / "managed")
    factory = DockerCodingEnvironmentFactory(
        source_workspace=LocalWorkspace(workspace_root),
        toolchain_profile=docker_toolchain_profile(
            image_identity=image_identity,
            platform_architecture=subprocess.check_output(
                [docker_path, "image", "inspect", "--format", "{{.Architecture}}", image], text=True
            ).strip(),
        ),
        immutable_inputs=(immutable_input,),
        immutable_input_store=store,
        immutable_input_runtime_compatibility_fingerprint=runtime_compatibility,
        docker_path=docker_path,
    )

    run_id = uuid4().hex[:12]

    async def run() -> None:
        results: list[EnvironmentFactoryResult] = []

        async def create_one(index: int) -> None:
            result = await factory.create(
                EnvironmentFactoryRequest(
                    session_id=f"live-immutable-{run_id}-{index}",
                    agent_name="coding-agent",
                    environment_name="coding",
                )
            )
            results.append(result)

        try:
            outcomes = await asyncio.gather(
                *(create_one(index) for index in range(100)),
                return_exceptions=True,
            )
            failures = [value for value in outcomes if isinstance(value, BaseException)]
            if len(failures) == 1:
                raise failures[0]
            if failures:
                raise BaseExceptionGroup("Docker fan-out creation failed.", failures)
            runners = [result.environment.runner for result in results]
            assert all(runner is not None for runner in runners)
            reads = await asyncio.gather(
                *(
                    runner.exec(  # type: ignore[union-attr]
                        ExecCommand.process(
                            "python3",
                            "-c",
                            "from pathlib import Path; "
                            "raise SystemExit("
                            "Path('/opt/cayu/inputs/runtime/runtime.txt').read_bytes() "
                            f"!= {expected!r})",
                        )
                    )
                    for runner in runners
                )
            )
            assert all(read.exit_code == 0 for read in reads)
            diagnostic = store.inspect()[0]
            assert diagnostic.reference_count == 100
            assert diagnostic.reuse_count == 99
            assert len(tuple((store.root / "objects").iterdir())) == 1
        finally:
            releases = [result.release for result in results]
            assert all(release is not None for release in releases)
            await asyncio.gather(
                *(
                    release(EnvironmentFactoryReleaseAction.DISCARD)  # type: ignore[misc]
                    for release in releases
                )
            )

    asyncio.run(run())

    diagnostic = store.inspect()[0]
    assert diagnostic.reference_count == 0
    assert diagnostic.cleanup_state == "eligible"
    assert store.collect(immutable_input.projection.fingerprint) is True


def test_real_coding_home_initializes_uv_is_private_and_reconstructs(tmp_path: Path) -> None:
    docker_path, image, image_id = _configuration_or_skip()
    profile = docker_toolchain_profile(
        image_identity=DockerImageIdentity(reference=image, content_digest=image_id),
        platform_architecture=subprocess.check_output(
            [docker_path, "image", "inspect", "--format", "{{.Architecture}}", image], text=True
        ).strip(),
    )
    factory = DockerCodingEnvironmentFactory(
        source_workspace=LocalWorkspace(tmp_path, workspace_id="home-source"),
        toolchain_profile=profile,
        docker_path=docker_path,
    )
    run_id = uuid4().hex[:12]
    request = EnvironmentFactoryRequest(
        session_id=f"home-contract-{run_id}",
        agent_name="agent",
        environment_name="coding",
    )
    probe = """
import errno, os, pathlib, subprocess, sys
home = pathlib.Path.home()
assert os.getuid() == 1000 and os.getgid() == 1000
assert home == pathlib.Path('/tmp/cayu-home')
assert home.stat().st_mode & 0o777 == 0o700
assert not (home / '.ssh').exists()
assert not (home / 'private-marker').exists()
for key in ('HOME', 'XDG_CACHE_HOME', 'XDG_CONFIG_HOME', 'XDG_DATA_HOME', 'XDG_STATE_HOME', 'UV_CACHE_DIR'):
    path = pathlib.Path(os.environ[key])
    assert path.resolve().is_relative_to(home)
    (path / 'python-probe').write_text('private tool state')
try:
    pathlib.Path('/cayu-root-write-probe').write_text('forbidden')
except OSError as exc:
    assert exc.errno in (errno.EROFS, errno.EACCES)
else:
    raise AssertionError('root filesystem is writable')
subprocess.run(['uv', 'venv', '--offline', '--no-python-downloads', '--python', sys.executable,
                str(home / 'venv')], check=True)
assert (pathlib.Path(os.environ['UV_CACHE_DIR']) / 'CACHEDIR.TAG').is_file()
(home / 'private-marker').write_text('candidate-only')
"""

    async def run() -> None:
        first = await factory.create(request)
        runner = first.environment.runner
        assert runner is not None
        second = None
        try:
            result = await runner.exec(ExecCommand.process("python3", "-c", probe))
            assert result.exit_code == 0, result.stderr
            second = await factory.create(
                replace(request, session_id=f"home-other-candidate-{run_id}")
            )
            assert second.environment.runner is not None
            result = await second.environment.runner.exec(
                ExecCommand.process("python3", "-c", probe)
            )
            assert result.exit_code == 0, result.stderr
            recovered = await factory.create(
                replace(
                    request,
                    operation=EnvironmentFactoryOperation.RECONNECT,
                    reconnect_metadata=first.reconnect_metadata,
                )
            )
            assert recovered.environment.runner is not None
            result = await recovered.environment.runner.exec(
                ExecCommand.process(
                    "python3",
                    "-c",
                    "from pathlib import Path; assert (Path.home() / 'private-marker').read_text() == 'candidate-only'",
                )
            )
            assert result.exit_code == 0, result.stderr
            environment = first.environment
            assert environment.binding is not None
            bound = await environment.binding.bind(
                environment.workspace,
                runner,
                session_id=request.session_id,
                agent_name=request.agent_name,
                environment_name=request.environment_name,
            )
            result = await runner.exec(
                ExecCommand.process("sh", "-c", "echo published > result.txt")
            )
            assert result.exit_code == 0
            await environment.binding.finalize(bound, outcome="completed")
            assert (tmp_path / "result.txt").read_text().strip() == "published"
            assert not (tmp_path / "private-marker").exists()
            assert not (tmp_path / ".cache").exists()
        finally:
            await runner.close()
            if second is not None and second.environment.runner is not None:
                await second.environment.runner.close()
        fresh = await factory.create(request)
        assert fresh.environment.runner is not None
        try:
            result = await fresh.environment.runner.exec(
                ExecCommand.process("python3", "-c", probe)
            )
            assert result.exit_code == 0, result.stderr
        finally:
            await fresh.environment.runner.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("sync_back", "outcome", "scratch", "publishes"),
    [
        ("never", "completed", False, False),
        ("never", "completed", True, False),
        ("never", "failed", True, False),
        ("never", "cancelled", True, False),
        ("on_success", "failed", True, False),
        ("on_success", "completed", True, True),
        ("always", "completed", True, True),
    ],
)
def test_real_docker_ignored_scratch_obeys_copy_back_policy(
    tmp_path: Path,
    sync_back,
    outcome,
    scratch,
    publishes,
) -> None:
    docker_path, image, image_id = _configuration_or_skip()
    (tmp_path / ".gitignore").write_bytes(b"scratch/\n")
    (tmp_path / "candidate.py").write_bytes(b"value = 1\n")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    architecture = subprocess.check_output(
        [docker_path, "image", "inspect", "--format", "{{.Architecture}}", image],
        text=True,
    ).strip()
    assert architecture in ("amd64", "arm64")
    factory = DockerCodingEnvironmentFactory(
        source_workspace=LocalWorkspace(tmp_path),
        toolchain_profile=docker_toolchain_profile(
            image_identity=DockerImageIdentity(reference=image, content_digest=image_id),
            platform_architecture="arm64" if architecture == "arm64" else "amd64",
        ),
        docker_path=docker_path,
    )
    request = EnvironmentFactoryRequest(
        session_id=f"ignored-scratch-policy-{uuid4().hex[:12]}",
        agent_name="agent",
        environment_name="coding",
    )

    async def run() -> None:
        result = await factory.create(request)
        assert result.release is not None
        container_id = result.metadata["container_id"]
        try:
            environment = result.environment
            binding = environment.binding
            assert isinstance(binding, DockerCodingWorkspaceBinding)
            binding.sync_back = sync_back
            bound = await binding.bind(
                environment.workspace,
                environment.runner,
                session_id=request.session_id,
                agent_name=request.agent_name,
                environment_name=request.environment_name,
            )
            assert bound.workspace is not None
            await bound.workspace.write_bytes("candidate.py", b"value = 2\n")
            if scratch:
                await bound.workspace.write_bytes("scratch/note.txt", b"fixture")
            if publishes:
                for _ in range(2):
                    with pytest.raises(RuntimeError, match="Git would omit a source path"):
                        await binding.finalize(bound, outcome=outcome)
            else:
                assert await binding.finalize(bound, outcome=outcome) is None
                # A retired generation cannot silently acquire publication authority.
                with pytest.raises(RuntimeError, match="lost its admitted authority"):
                    await binding.finalize(bound, outcome=outcome)
            assert binding.abandon(bound) is True
            assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
        finally:
            await result.release(EnvironmentFactoryReleaseAction.DISCARD)
            await result.release(EnvironmentFactoryReleaseAction.DISCARD)
        inspection = subprocess.run(
            [docker_path, "container", "inspect", container_id],
            capture_output=True,
            text=True,
        )
        assert inspection.returncode != 0
        assert "No such container" in inspection.stderr or "No such object" in inspection.stderr

    asyncio.run(run())


@pytest.mark.parametrize("shared_input,new_session", [(False, False), (True, True), (True, False)])
def test_real_docker_reallocate_after_confirmed_disposal(
    tmp_path: Path,
    shared_input: bool,
    new_session: bool,
    record_property,
) -> None:
    """A new incarnation must not reuse a released attachment."""
    docker_path, image, image_id = _configuration_or_skip()
    source = tmp_path / "input"
    source.mkdir()
    (source / "evidence.txt").write_text("immutable evidence\n")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    identity = DockerImageIdentity(reference=image, content_digest=image_id)
    projection = inspect_local_immutable_input(
        source,
        target_path="/evidence",
        policy_fingerprint="sha256:" + "1" * 64,
        runtime_compatibility_fingerprint=identity.fingerprint,
        authorization_scope_fingerprint="sha256:" + "3" * 64,
    )
    store = ImmutableInputStore(tmp_path / "inputs")

    def factory() -> DockerCodingEnvironmentFactory:
        return DockerCodingEnvironmentFactory(
            source_workspace=LocalWorkspace(workspace),
            toolchain_profile=docker_toolchain_profile(
                image_identity=identity,
                platform_architecture=subprocess.check_output(
                    [docker_path, "image", "inspect", "--format", "{{.Architecture}}", image],
                    text=True,
                ).strip(),
            ),
            immutable_inputs=(projection,) if shared_input else (),
            immutable_input_store=store if shared_input else None,
            immutable_input_runtime_compatibility_fingerprint=(
                identity.fingerprint if shared_input else None
            ),
        )

    def assert_absent(container_id: str) -> None:
        assert (
            subprocess.check_output(
                [
                    docker_path,
                    "ps",
                    "-a",
                    "--no-trunc",
                    "--filter",
                    f"id={container_id}",
                    "--format",
                    "{{.ID}}",
                ],
                text=True,
                timeout=15,
            ).strip()
            == ""
        )

    async def run() -> None:
        request = EnvironmentFactoryRequest(
            session_id=f"recreation-{uuid4().hex[:12]}",
            agent_name="worker",
            environment_name="coding",
        )
        first = await factory().create(request)
        assert first.release is not None
        await first.release(EnvironmentFactoryReleaseAction.DISCARD)
        assert_absent(first.metadata["container_id"])
        if shared_input:
            assert store.inspect()[0].reference_count == 0
        next_request = (
            replace(request, session_id=request.session_id + "-other") if new_session else request
        )
        second = await factory().create(next_request)
        assert second.release is not None
        try:
            assert second.metadata["container_id"] != first.metadata["container_id"]
            if shared_input:
                assert (
                    second.metadata["immutable_inputs"][0]["attachment_id"]
                    != first.metadata["immutable_inputs"][0]["attachment_id"]
                )
                assert second.metadata["immutable_inputs"][0]["reused"] is True
                assert store.inspect()[0].reference_count == 1
                # Repeating stale cleanup cannot touch the successor's reference.
                await first.release(EnvironmentFactoryReleaseAction.DISCARD)
                assert store.inspect()[0].reference_count == 1
                with pytest.raises(RuntimeError, match="referenced"):
                    store.collect(projection.projection.fingerprint)
        finally:
            await second.release(EnvironmentFactoryReleaseAction.DISCARD)
        assert_absent(second.metadata["container_id"])
        if shared_input:
            assert store.inspect()[0].reference_count == 0
            assert store.collect(projection.projection.fingerprint)

    asyncio.run(run())
    record_property("remaining_owned_containers", 0)
    record_property("immutable_input_references", 0)
