"""Unit tests for staging setup_files in VirtualEgressEnvironmentFactory."""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
from tests.core.test_environment_allocation_recovery import _create_session, _resolve
from tests.egress.agent_broker_cloud import (
    ORIGIN_HOST,
    FakeOrigin,
    FakeUpstreamEntry,
)
from tests.egress.test_aws_lambda_microvm_adapter import (
    _broker_and_grant as _lambda_broker_and_grant,
)
from tests.egress.test_aws_lambda_microvm_adapter import (
    _FakeLambdaRunner,
)
from tests.egress.test_aws_lambda_microvm_adapter import (
    _FakeProxyServer as _LambdaFakeProxyServer,
)
from tests.egress.test_aws_lambda_microvm_adapter import (
    _PrivateExposure as _LambdaPrivateExposure,
)
from tests.egress.test_cloud_agent_broker_adapter import (
    _cloud as _cloud_broker,
)
from tests.egress.test_cloud_agent_broker_adapter import (
    _policies as _cloud_policies,
)
from tests.egress.test_cloud_agent_broker_adapter import (
    _upstream as _cloud_upstream,
)
from tests.egress.test_docker_reconnect import CID, NID, TOKEN
from tests.egress.test_docker_reconnect import setup as _docker_reconnect_setup
from tests.egress.test_e2b_adapter import (
    _FakeExposure as _E2BFakeExposure,
)
from tests.egress.test_e2b_adapter import (
    _FakeProxyServer as _E2BFakeProxyServer,
)
from tests.egress.test_kubernetes_sandbox_adapter import (
    _adapter as _k8s_adapter,
)
from tests.egress.test_kubernetes_sandbox_adapter import (
    _EgressRelaySidecar,
    _PodModel,
)

import cayu.egress.agent_broker as agent_broker_module
import cayu.egress.aws_lambda_microvm_adapter as lambda_adapter_module
import cayu.egress.cloud_agent_broker_adapter as cloud_adapter_module
import cayu.egress.kubernetes_sandbox_adapter as k8s_adapter_module
from cayu.egress import (
    ApprovedEgressDestination,
    CloudAgentBrokerEgressAdapter,
    DockerEgressReconnectError,
    EgressAdapterRegistry,
    EgressBinding,
    HttpEgressPolicy,
    InvalidEgressReconnectMetadataError,
    KubernetesSandboxEgressAdapter,
    SandboxCodingEnvironmentFactory,
    SandboxEgressAdapter,
    TransparentEgressBroker,
    UnsupportedEgressError,
    VirtualCredentialRegistry,
    VirtualCredentialSpec,
    VirtualEgressEnvironmentFactory,
    VirtualEgressRunnerRequest,
    _docker_reconnect,
)
from cayu.egress.aws_lambda_microvm_adapter import LambdaMicroVMEgressAdapter
from cayu.egress.docker_adapter import DockerEgressAdapter
from cayu.egress.e2b_adapter import E2BEgressAdapter
from cayu.environments import (
    EnvironmentFactoryOperation,
    EnvironmentFactoryReleaseAction,
    EnvironmentFactoryRequest,
)
from cayu.environments._setup_files import setup_files_entries_sha256, stage_setup_files
from cayu.runners.base import ExecCommand, ExecResult, Runner
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore
from cayu.vaults import SecretRef, StaticVault


def _policy() -> dict[str, HttpEgressPolicy]:
    return {
        "api": HttpEgressPolicy(
            name="api",
            allowed_hosts=["api.example.invalid"],
            allowed_endpoints=[("GET", "/v1/ping")],
        )
    }


def _approved() -> list[ApprovedEgressDestination]:
    return [ApprovedEgressDestination(destination="api.example.invalid", policy_name="api")]


def _factory(**kwargs: Any) -> VirtualEgressEnvironmentFactory:
    defaults: dict[str, Any] = {
        "policies": _policy(),
        "approved_destinations": _approved(),
        "runner_kind": "docker",
    }
    defaults.update(kwargs)
    return VirtualEgressEnvironmentFactory(**defaults)


class _NoStageAdapter(SandboxEgressAdapter):
    runner_kind = "custom-no-stage"
    process_external_allocation = False

    async def prepare(
        self,
        *,
        session_id: str,
        grants: Sequence[Any],
        broker: TransparentEgressBroker,
    ) -> EgressBinding:
        raise AssertionError("prepare should not be called")

    async def create_runner(self, request: VirtualEgressRunnerRequest) -> Runner:
        raise AssertionError("create_runner should not be called")


def _extract_workspace_write_payload(stdin: str) -> dict[str, Any]:
    marker = '{"path":'
    index = stdin.rfind(marker)
    assert index != -1, "expected JSON payload in workspace stdin"
    return json.loads(stdin[index:])


# ---------------------------------------------------------------------------
# Construction validation & API surface
# ---------------------------------------------------------------------------


def test_only_virtual_egress_factory_accepts_setup_files() -> None:
    assert "setup_files" in inspect.signature(VirtualEgressEnvironmentFactory.__init__).parameters
    assert (
        "setup_files" not in inspect.signature(SandboxCodingEnvironmentFactory.__init__).parameters
    )


def test_adapter_supports_setup_files_declarations() -> None:
    assert SandboxEgressAdapter.supports_setup_files is False
    assert _NoStageAdapter.supports_setup_files is False
    assert DockerEgressAdapter.supports_setup_files is True
    assert LambdaMicroVMEgressAdapter.supports_setup_files is True
    assert E2BEgressAdapter.supports_setup_files is True
    assert KubernetesSandboxEgressAdapter.supports_setup_files is True
    assert CloudAgentBrokerEgressAdapter.supports_setup_files is True


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        ".",
        "./",
        "..",
        "../outside.txt",
        "sub/../../outside.txt",
        "a/../b.txt",
        "/etc/passwd",
        "/workspace/file.txt",
        "dir/",
        "sub/dir/",
        "C:\\wheels\\pkg.whl",
        "C:requirements.txt",
        "./C:requirements.txt",
        "./   ",
        "a/   /b.txt",
        "wheels/.",
        "wheels\\pkg.whl",
        "bad\x00name.txt",
        "foo\nbar.txt",
        "foo\x7fbar.txt",
    ],
)
def test_refuses_invalid_setup_file_paths_at_construction(bad_path: str) -> None:
    with pytest.raises(ValueError):
        _factory(setup_files={bad_path: b"data"})


def test_setup_files_entries_sha256_and_runner_request_normalize_keys() -> None:
    assert setup_files_entries_sha256({"./a.txt": b"1"}) == setup_files_entries_sha256(
        {"a.txt": b"1"}
    )
    request = VirtualEgressRunnerRequest(
        name="req",
        runner_kind="docker",
        image="python:3.12-slim",
        binding=EgressBinding(network="egress-net-test", runner_kind="docker"),
        env_overlay={},
        ca_cert_host_path="/ca.pem",
        guest_ca_path="/etc/cayu/ca.pem",
        setup_commands=(),
        setup_files={"./wheels/demo.whl": b"wheel"},
        egress_destinations=("api.example.invalid",),
    )
    assert dict(request.setup_files) == {"wheels/demo.whl": b"wheel"}


def test_subclass_overriding_create_runner_fails_closed_for_setup_files() -> None:
    class _OverridingDockerAdapter(DockerEgressAdapter):
        async def create_runner(self, request: VirtualEgressRunnerRequest) -> Runner:
            raise AssertionError("should not be called")

    assert _OverridingDockerAdapter.supports_setup_files is False
    with pytest.raises(UnsupportedEgressError, match="staging setup_files"):
        VirtualEgressEnvironmentFactory(
            policies=_policy(),
            approved_destinations=_approved(),
            adapter=_OverridingDockerAdapter(),
            setup_files={"requirements.txt": b"demo==0.1.0\n"},
        )


def test_refuses_duplicate_normalized_paths_and_prefix_collisions() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        _factory(setup_files={"a/b.txt": b"1", "./a/b.txt": b"2"})

    with pytest.raises(ValueError, match="duplicate"):
        _factory(setup_files={"a//b.txt": b"1", "a/b.txt": b"2"})

    with pytest.raises(ValueError, match="conflicts with parent directory"):
        _factory(setup_files={"wheels": b"1", "wheels/demo.whl": b"2"})


def test_refuses_non_mapping_or_invalid_value_types() -> None:
    with pytest.raises(TypeError, match="mapping"):
        _factory(setup_files=[("a.txt", b"1")])  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="bytes or pathlib.Path"):
        _factory(setup_files={"a.txt": "not-bytes"})  # type: ignore[dict-item]


def test_refuses_missing_or_directory_host_path(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.whl"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        _factory(setup_files={"wheels/demo.whl": missing})

    directory = tmp_path / "subdir"
    directory.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        _factory(setup_files={"wheels/demo.whl": directory})


def test_refuses_setup_files_with_host_workspace_path_or_factory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="host_workspace_path"):
        _factory(
            host_workspace_path=str(tmp_path),
            setup_files={"requirements.txt": b"pkg==1.0\n"},
        )

    with pytest.raises(ValueError, match="host_workspace_path_factory"):
        _factory(
            host_workspace_path_factory=lambda _req: str(tmp_path),
            setup_files={"requirements.txt": b"pkg==1.0\n"},
        )

    # Empty setup_files does not conflict with host mounts.
    _factory(host_workspace_path=str(tmp_path), setup_files={})


def test_refuses_adapter_that_does_not_stage_files() -> None:
    with pytest.raises(UnsupportedEgressError, match="supports_setup_files|staging setup_files"):
        VirtualEgressEnvironmentFactory(
            policies=_policy(),
            approved_destinations=_approved(),
            adapter=_NoStageAdapter(),
            setup_files={"requirements.txt": b"pkg==1.0\n"},
        )

    registry = EgressAdapterRegistry()
    registry.register(_NoStageAdapter())
    with pytest.raises(UnsupportedEgressError, match="staging setup_files"):
        VirtualEgressEnvironmentFactory(
            policies=_policy(),
            approved_destinations=_approved(),
            adapter_registry=registry,
            runner_kind="custom-no-stage",
            setup_files={"requirements.txt": b"pkg==1.0\n"},
        )

    # Without setup_files, the adapter is still accepted.
    VirtualEgressEnvironmentFactory(
        policies=_policy(),
        approved_destinations=_approved(),
        adapter=_NoStageAdapter(),
    )


# ---------------------------------------------------------------------------
# Identity & snapshot stability
# ---------------------------------------------------------------------------


def test_factory_identity_unchanged_without_setup_files_and_changes_on_file_change(
    tmp_path: Path,
) -> None:
    profile = ExecutionProfileBehaviorIdentity(
        name="tests:egress-setup-files",
        behavior_version="1",
        implementation_version="2026.1",
    )
    baseline = _factory(execution_profile_identity=profile)
    empty_dict = _factory(execution_profile_identity=profile, setup_files={})
    assert empty_dict.execution_profile_identity == baseline.execution_profile_identity
    assert (
        empty_dict.execution_environment_authority().profile_identity
        == baseline.execution_environment_authority().profile_identity
    )

    req_file = tmp_path / "requirements.txt"
    req_file.write_bytes(b"demo==0.1.0\n")
    with_v1 = _factory(
        execution_profile_identity=profile,
        setup_files={"requirements.txt": req_file},
    )
    with_v1_bytes = _factory(
        execution_profile_identity=profile,
        setup_files={"./requirements.txt": b"demo==0.1.0\n"},
    )
    assert with_v1.execution_profile_identity != baseline.execution_profile_identity
    assert with_v1.execution_profile_identity == with_v1_bytes.execution_profile_identity
    assert (
        with_v1.execution_environment_authority().profile_identity
        == with_v1_bytes.execution_environment_authority().profile_identity
    )

    # Mutating host file on disk changes a newly constructed factory's identity,
    # while the earlier factory keeps its snapshotted bytes.
    req_file.write_bytes(b"demo==0.2.0\n")
    with_v2 = _factory(
        execution_profile_identity=profile,
        setup_files={"requirements.txt": req_file},
    )
    assert with_v2.execution_profile_identity != with_v1.execution_profile_identity
    assert (
        with_v2.execution_environment_authority().profile_identity
        != with_v1.execution_environment_authority().profile_identity
    )
    assert with_v1._setup_files == {"requirements.txt": b"demo==0.1.0\n"}
    assert with_v2._setup_files == {"requirements.txt": b"demo==0.2.0\n"}


# ---------------------------------------------------------------------------
# Split-write staging for runners with small max_exec_stdin_bytes
# ---------------------------------------------------------------------------


def test_stage_setup_files_splits_large_files_by_max_exec_stdin_bytes(tmp_path: Path) -> None:
    class _SplitExecRunner(Runner):
        isolation = "fake-split"

        def __init__(self, root: Path, max_stdin: int) -> None:
            self.root = root
            self.default_cwd = str(root)
            self._max_stdin = max_stdin
            self.operations: list[str] = []

        @property
        def max_exec_stdin_bytes(self) -> int | None:
            return self._max_stdin

        async def exec(
            self,
            command: ExecCommand,
            *,
            cwd: str | None = None,
            env: dict[str, str] | None = None,
            env_remove: tuple[str, ...] = (),
            timeout_s: int | None = None,
            stdin: str | None = None,
            output_limit_bytes: int | None = None,
        ) -> ExecResult:
            assert command.argv is not None
            op = command.argv[-1]
            self.operations.append(op)
            assert stdin is not None
            assert len(stdin.encode("utf-8")) <= self._max_stdin
            proc = await asyncio.create_subprocess_exec(
                *command.argv,
                cwd=self.resolve_cwd(cwd),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, err = await proc.communicate(stdin.encode("utf-8"))
            return ExecResult(
                stdout=out.decode("utf-8"),
                stderr=err.decode("utf-8"),
                exit_code=proc.returncode or 0,
            )

    payload = b"wheel-binary-chunk-" * 1000
    from cayu.workspaces.runner import _RUNNER_WORKSPACE_PROGRAM, _split_write_program

    program_size = len(_split_write_program(_RUNNER_WORKSPACE_PROGRAM).encode("utf-8"))
    runner = _SplitExecRunner(tmp_path, max_stdin=program_size + 4096)

    asyncio.run(
        stage_setup_files(
            runner,
            {"wheels/demo.whl": payload},
            label="test setup file",
            timeout_s=30,
        )
    )

    assert runner.operations.count("write_part") >= 2
    assert (tmp_path / "wheels" / "demo.whl").read_bytes() == payload


# ---------------------------------------------------------------------------
# Adapter 1: DockerEgressAdapter (direct + reconnect)
# ---------------------------------------------------------------------------


def test_docker_adapter_stages_files_before_setup_commands_and_removes_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    container_id = "d" * 64
    secret_content = b"UNIQUE_SETUP_FILE_BODY_NEVER_IN_ERROR_42"

    def run_case(*, fail_write: bool) -> tuple[list[dict[str, Any]], Exception | None]:
        events: list[dict[str, Any]] = []

        async def fake_run_subprocess(command: Any, **kwargs: Any) -> ExecResult:
            argv = list(command.argv)
            stdin = kwargs.get("stdin")
            events.append({"argv": argv, "stdin": stdin})
            if argv[1] == "run":
                return ExecResult(stdout=container_id + "\n")
            if argv[1] == "exec" and stdin is not None and '{"path":' in stdin:
                payload = _extract_workspace_write_payload(stdin)
                if fail_write:
                    return ExecResult(
                        exit_code=1,
                        stderr=f"disk full while writing {secret_content.decode('ascii')}",
                    )
                return ExecResult(
                    stdout=json.dumps(
                        {"ok": True, "bytes": len(base64.b64decode(payload["content_base64"]))}
                    )
                )
            return ExecResult()

        monkeypatch.setattr("cayu.runners.docker.run_subprocess", fake_run_subprocess)
        adapter = DockerEgressAdapter()
        ca = tmp_path / "ca.pem"
        ca.write_bytes(b"ca")
        request = VirtualEgressRunnerRequest(
            name="docker-stage-test",
            runner_kind="docker",
            image="python:3.12-slim",
            binding=EgressBinding(network="egress-net-test", runner_kind="docker"),
            env_overlay={"HTTPS_PROXY": "http://sidecar:8080"},
            ca_cert_host_path=str(ca),
            guest_ca_path="/etc/cayu/ca.pem",
            setup_commands=("pip install --no-index -r requirements.txt",),
            setup_files={
                "requirements.txt": b"demo==0.1.0\n",
                "wheels/demo.whl": secret_content,
            },
            egress_destinations=("api.example.invalid",),
        )

        async def run() -> None:
            await adapter.create_runner(request)

        caught: Exception | None = None
        try:
            asyncio.run(run())
        except Exception as exc:
            caught = exc
        return events, caught

    # Success path: staged files are written through docker exec before setup_commands.
    ok_events, ok_err = run_case(fail_write=False)
    assert ok_err is None
    write_indices = [
        idx
        for idx, item in enumerate(ok_events)
        if item["stdin"] is not None and '{"path":' in item["stdin"]
    ]
    setup_indices = [
        idx
        for idx, item in enumerate(ok_events)
        if item["argv"][1] == "exec"
        and item["argv"][-1] == "pip install --no-index -r requirements.txt"
    ]
    assert len(write_indices) == 2
    assert len(setup_indices) == 1
    assert max(write_indices) < setup_indices[0]
    written = {
        payload["path"]: base64.b64decode(payload["content_base64"])
        for payload in (
            _extract_workspace_write_payload(ok_events[i]["stdin"]) for i in write_indices
        )
    }
    assert written == {
        "requirements.txt": b"demo==0.1.0\n",
        "wheels/demo.whl": secret_content,
    }
    # Setup command runs in /workspace so relative paths match staged files.
    setup_argv = ok_events[setup_indices[0]]["argv"]
    assert "-w" in setup_argv and setup_argv[setup_argv.index("-w") + 1] == "/workspace"

    # Failure path: container is removed, error names path and NEVER leaks content.
    fail_events, fail_err = run_case(fail_write=True)
    assert isinstance(fail_err, RuntimeError)
    message = str(fail_err)
    assert "requirements.txt" in message or "wheels/demo.whl" in message
    assert secret_content.decode("ascii") not in message
    assert base64.b64encode(secret_content).decode("ascii") not in message
    assert any(item["argv"][1:4] == ["rm", "-f", container_id] for item in fail_events)
    assert not any(
        item["argv"][1] == "exec"
        and item["argv"][-1] == "pip install --no-index -r requirements.txt"
        for item in fail_events
    )


def test_docker_reconnect_matches_setup_files_and_writes_nothing_on_reconnect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        _docker, _, manager, identity = _docker_reconnect_setup(tmp_path)
        claim = manager.claim(TOKEN)
        claim.read()
        binding = EgressBinding(network=NID)
        files_v1 = {"requirements.txt": b"demo==0.1.0\n"}
        files_v2 = {"requirements.txt": b"demo==0.2.0\n"}

        # Empty setup_files keeps runner_configuration byte-for-byte identical to today.
        assert _docker_reconnect._digest(
            ["docker", "python:3.12-slim", (), None, "/ca.pem"]
        ) == _docker_reconnect._digest(
            [
                "docker",
                "python:3.12-slim",
                (),
                None,
                "/ca.pem",
                *([] if not {} else [{"setup_files": setup_files_entries_sha256({})}]),
            ]
        )

        # Configure journal with files_v1 runner_configuration.
        identity["runner_configuration"] = _docker_reconnect._digest(
            [
                "docker",
                "python:3.12-slim",
                ("echo hi",),
                None,
                "/ca.pem",
                {"setup_files": setup_files_entries_sha256(files_v1)},
            ]
        )
        claim.write(identity=identity, image="python:3.12-slim", state="recovering")
        manager.bindings[id(binding)] = claim

        async def ok_preflight(*_args: Any, **_kwargs: Any) -> datetime:
            return datetime.now(UTC)

        monkeypatch.setattr(_docker_reconnect, "run_enforcement_preflight", ok_preflight)

        # Changed file refuses reconnect with configuration_mismatch before any write.
        changed_request = VirtualEgressRunnerRequest(
            name="fixture",
            runner_kind="docker",
            image="python:3.12-slim",
            binding=binding,
            env_overlay={},
            ca_cert_host_path="/fixture",
            guest_ca_path="/ca.pem",
            setup_commands=("echo hi",),
            setup_files=files_v2,
            egress_destinations=("api.example.invalid",),
            session_id="session",
            environment_name="environment",
        )
        with pytest.raises(DockerEgressReconnectError, match="configuration_mismatch"):
            await manager.create_runner(changed_request)

        # Matching setup_files reconnects cleanly and writes NOTHING again.
        matching_request = VirtualEgressRunnerRequest(
            name="fixture",
            runner_kind="docker",
            image="python:3.12-slim",
            binding=binding,
            env_overlay={},
            ca_cert_host_path="/fixture",
            guest_ca_path="/ca.pem",
            setup_commands=("echo hi",),
            setup_files=files_v1,
            egress_destinations=("api.example.invalid",),
            session_id="session",
            environment_name="environment",
        )
        docker_create_called = False

        async def forbid_create(*_args: Any, **_kwargs: Any) -> Any:
            nonlocal docker_create_called
            docker_create_called = True
            raise AssertionError("reconnect must not recreate container or restage files")

        monkeypatch.setattr(_docker_reconnect._OwnedDockerRunner, "create", forbid_create)
        runner = await manager.create_runner(matching_request)
        assert not docker_create_called
        assert runner.container_id == CID
        claim.close()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Adapter 2: LambdaMicroVMEgressAdapter (stage before setup, failure cleanup,
#            reconnect writes nothing)
# ---------------------------------------------------------------------------


class _StagingLambdaRunner(_FakeLambdaRunner):
    fail_setup_write = False
    leaked_stderr = ""

    async def exec(self, command: ExecCommand, **kwargs: Any) -> ExecResult:
        self.calls.append({"lane": "agent", "command": command, **kwargs})
        stdin = kwargs.get("stdin")
        if stdin is not None and '{"path":' in stdin:
            if type(self).fail_setup_write:
                return ExecResult(exit_code=1, stderr=type(self).leaked_stderr)
            payload = _extract_workspace_write_payload(stdin)
            return ExecResult(
                stdout=json.dumps(
                    {"ok": True, "bytes": len(base64.b64decode(payload["content_base64"]))}
                )
            )
        return ExecResult(exit_code=0)

    async def exec_system(self, command: ExecCommand, **kwargs: Any) -> ExecResult:
        self.calls.append({"lane": "system", "command": command, **kwargs})
        return ExecResult(exit_code=0)


def test_lambda_adapter_stages_as_agent_before_setup_cleans_up_on_fail_and_skips_on_reconnect(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(lambda_adapter_module, "LambdaMicroVMRunner", _StagingLambdaRunner)
    secret_bytes = b"LAMBDA_STAGED_SECRET_PAYLOAD_99"
    ca_path = tmp_path / "ca.pem"

    def make_adapter() -> LambdaMicroVMEgressAdapter:
        return LambdaMicroVMEgressAdapter(
            region_name="us-east-1",
            egress_network_connector_arn="connector-arn",
            exposure=_LambdaPrivateExposure(),
            client=object(),
            proxy_server_factory=cast("Any", _LambdaFakeProxyServer),
        )

    async def create_fresh() -> _StagingLambdaRunner:
        _StagingLambdaRunner.fail_setup_write = False
        _StagingLambdaRunner.created = []
        _StagingLambdaRunner.attached = []
        broker, grant = _lambda_broker_and_grant()
        adapter = make_adapter()
        binding = await adapter.prepare(session_id="session-1", grants=[grant], broker=broker)
        ca_path.write_bytes(binding.ca_cert_pem or b"")
        runner = await adapter.create_runner(
            VirtualEgressRunnerRequest(
                name="sandbox-1",
                runner_kind="lambda-microvm",
                image="image-arn",
                binding=binding,
                env_overlay={**binding.env, "INTERNAL_TOKEN": grant.presented_value},
                ca_cert_host_path=str(ca_path),
                guest_ca_path="/etc/cayu/ca.pem",
                setup_commands=("pip install --no-index -r requirements.txt",),
                setup_files={"requirements.txt": secret_bytes},
                egress_destinations=("receiver.internal",),
            )
        )
        await binding.close()
        assert isinstance(runner, _StagingLambdaRunner)
        return runner

    runner = asyncio.run(create_fresh())
    # Call order: 0=CA install (system), 1=setup file write (agent!), 2=setup command (system), 3=preflight
    assert runner.calls[0]["lane"] == "system"
    assert runner.calls[1]["lane"] == "agent"
    assert _extract_workspace_write_payload(runner.calls[1]["stdin"]) == {
        "path": "requirements.txt",
        "content_base64": base64.b64encode(secret_bytes).decode("ascii"),
    }
    assert runner.calls[2]["lane"] == "system"
    assert runner.calls[2]["command"] == ExecCommand.bash(
        "pip install --no-index -r requirements.txt"
    )

    # Failure during file write terminates & closes the VM and never leaks content.
    async def create_failing() -> tuple[_FakeLambdaRunner, Exception]:
        _StagingLambdaRunner.fail_setup_write = True
        _StagingLambdaRunner.leaked_stderr = f"boom: {secret_bytes.decode('ascii')}"
        broker, grant = _lambda_broker_and_grant()
        adapter = make_adapter()
        binding = await adapter.prepare(session_id="session-1", grants=[grant], broker=broker)
        ca_path.write_bytes(binding.ca_cert_pem or b"")
        with pytest.raises(RuntimeError) as raised:
            await adapter.create_runner(
                VirtualEgressRunnerRequest(
                    name="sandbox-fail",
                    runner_kind="lambda-microvm",
                    image="image-arn",
                    binding=binding,
                    env_overlay=binding.env,
                    ca_cert_host_path=str(ca_path),
                    guest_ca_path="/etc/cayu/ca.pem",
                    setup_commands=("must-not-run",),
                    setup_files={"wheels/demo.whl": secret_bytes},
                    egress_destinations=("receiver.internal",),
                )
            )
        failed_runner = _StagingLambdaRunner.last_instance
        assert failed_runner is not None
        await binding.close()
        return failed_runner, raised.value

    failed_runner, err = asyncio.run(create_failing())
    _StagingLambdaRunner.fail_setup_write = False
    assert failed_runner.terminated is True
    assert failed_runner.closed is True
    assert "wheels/demo.whl" in str(err)
    assert secret_bytes.decode("ascii") not in str(err)
    assert not any(
        call["command"] == ExecCommand.bash("must-not-run") for call in failed_runner.calls
    )

    # Reconnect to existing MicroVM writes NOTHING again and runs no setup commands.
    async def reconnect_existing() -> _StagingLambdaRunner:
        _StagingLambdaRunner.created = []
        _StagingLambdaRunner.attached = []
        broker, grant = _lambda_broker_and_grant()
        adapter = make_adapter()
        binding = await adapter.prepare(session_id="session-1", grants=[grant], broker=broker)
        ca_path.write_bytes(binding.ca_cert_pem or b"")
        reconnected = await adapter.create_runner(
            VirtualEgressRunnerRequest(
                name="sandbox-1",
                runner_kind="lambda-microvm",
                image="image-arn",
                binding=binding,
                env_overlay=binding.env,
                ca_cert_host_path=str(ca_path),
                guest_ca_path="/etc/cayu/ca.pem",
                setup_commands=("must-not-run-on-reconnect",),
                setup_files={"requirements.txt": secret_bytes},
                egress_destinations=("receiver.internal",),
                session_id="session-1",
                reconnect_metadata={
                    "microvm_id": "mvm-123",
                    "endpoint": "mvm.internal",
                    "region": "us-east-1",
                    "image_identifier": "image-arn",
                    "image_version": "7",
                    "session_id": "session-1",
                },
            )
        )
        await binding.close()
        assert isinstance(reconnected, _StagingLambdaRunner)
        return reconnected

    reconnected = asyncio.run(reconnect_existing())
    assert len(_StagingLambdaRunner.attached) == 1
    assert not any(
        call.get("stdin") is not None and '{"path":' in call["stdin"] for call in reconnected.calls
    )
    assert not any(
        call["command"] == ExecCommand.bash("must-not-run-on-reconnect")
        for call in reconnected.calls
    )


# ---------------------------------------------------------------------------
# Adapter 3: E2BEgressAdapter (stages before setup, kills sandbox on failure)
# ---------------------------------------------------------------------------


def test_e2b_adapter_stages_files_before_setup_and_kills_sandbox_on_failure(
    tmp_path: Path,
) -> None:
    secret_bytes = b"E2B_STAGED_SECRET_PAYLOAD_77"

    class _StdinResult:
        def __init__(self, *, exit_code: int = 0, stdout: str = "", stderr: str = "") -> None:
            self.exit_code = exit_code
            self.stdout = stdout
            self.stderr = stderr

    class _StdinHandle:
        def __init__(self, commands: Any, command: str, kwargs: dict[str, Any]) -> None:
            self._commands = commands
            self._command = command
            self._kwargs = kwargs
            self._stdin = ""

        async def send_stdin(self, text: str) -> None:
            self._stdin += text

        async def close_stdin(self) -> None:
            return None

        async def wait(self) -> _StdinResult:
            self._commands.completed.append(
                {
                    "command": self._command,
                    "user": self._kwargs.get("user"),
                    "stdin": self._stdin,
                }
            )
            if '{"path":' in self._stdin:
                if self._commands.fail_write:
                    on_stderr = self._kwargs.get("on_stderr")
                    if on_stderr is not None:
                        await on_stderr(f"write failed: {secret_bytes.decode('ascii')}")
                    return _StdinResult(
                        exit_code=1,
                        stderr=f"write failed: {secret_bytes.decode('ascii')}",
                    )
                payload = _extract_workspace_write_payload(self._stdin)
                out = json.dumps(
                    {"ok": True, "bytes": len(base64.b64decode(payload["content_base64"]))}
                )
                on_stdout = self._kwargs.get("on_stdout")
                if on_stdout is not None:
                    await on_stdout(out)
                return _StdinResult(exit_code=0, stdout=out)
            return _StdinResult(exit_code=0)

    class _E2BScriptedCommands:
        def __init__(self, *, fail_write: bool) -> None:
            self.fail_write = fail_write
            self.completed: list[dict[str, Any]] = []

        async def run(self, command: str, **kwargs: Any) -> Any:
            if kwargs.get("background"):
                return _StdinHandle(self, command, kwargs)
            self.completed.append({"command": command, "user": kwargs.get("user"), "stdin": ""})
            return _StdinResult(exit_code=0)

    class _E2BScriptedFiles:
        async def write(self, path: str, data: bytes, **kwargs: Any) -> None:
            del path, data, kwargs

    class _E2BScriptedSandbox:
        def __init__(self, *, fail_write: bool) -> None:
            self.sandbox_id = "e2b-setup-files-1"
            self.commands = _E2BScriptedCommands(fail_write=fail_write)
            self.files = _E2BScriptedFiles()
            self.killed = False

        async def kill(self) -> bool:
            self.killed = True
            return True

    def run_e2b(*, fail_write: bool) -> tuple[_E2BScriptedSandbox, Exception | None]:
        sandboxes: list[_E2BScriptedSandbox] = []

        class _AsyncSandbox:
            @classmethod
            async def create(cls, **_kwargs: Any) -> _E2BScriptedSandbox:
                sb = _E2BScriptedSandbox(fail_write=fail_write)
                sandboxes.append(sb)
                return sb

        class _Module:
            AsyncSandbox = _AsyncSandbox

        adapter = E2BEgressAdapter(
            exposure=_E2BFakeExposure(),
            e2b_module=_Module,
            proxy_server_factory=cast("Any", _E2BFakeProxyServer),
        )
        registry = VirtualCredentialRegistry()
        grant = registry.mint(
            session_id="e2b-session",
            env_name="API_KEY",
            secret=SecretRef(name="api-key"),
            destinations=["api.example.invalid"],
            policy_name="api",
            credential_kind="stripe_bearer",
        )
        broker = TransparentEgressBroker(
            registry=registry,
            resolver=StaticVault({"api-key": "sk_test_placeholder"}),
            policies=_policy(),
            require_test_mode_credentials=False,
        )
        ca = tmp_path / "e2b-ca.pem"

        async def scenario() -> None:
            binding = await adapter.prepare(session_id="e2b-session", grants=[grant], broker=broker)
            ca.write_bytes(binding.ca_cert_pem or b"")
            try:
                runner = await adapter.create_runner(
                    VirtualEgressRunnerRequest(
                        name="e2b-1",
                        runner_kind="e2b",
                        image="python-template",
                        binding=binding,
                        env_overlay={**binding.env, "API_KEY": grant.presented_value},
                        ca_cert_host_path=str(ca),
                        guest_ca_path="/etc/cayu/ca.pem",
                        setup_commands=("pip install --no-index -r requirements.txt",),
                        setup_files={"requirements.txt": secret_bytes},
                        egress_destinations=("api.example.invalid",),
                    )
                )
                await runner.close()
            finally:
                await binding.close()

        caught: Exception | None = None
        try:
            asyncio.run(scenario())
        except Exception as exc:
            caught = exc
        assert len(sandboxes) == 1
        return sandboxes[0], caught

    ok_sandbox, ok_err = run_e2b(fail_write=False)
    assert ok_err is None
    write_idx = next(
        idx for idx, call in enumerate(ok_sandbox.commands.completed) if '{"path":' in call["stdin"]
    )
    setup_idx = next(
        idx
        for idx, call in enumerate(ok_sandbox.commands.completed)
        if "pip install --no-index -r requirements.txt" in call["command"]
    )
    assert write_idx < setup_idx
    assert ok_sandbox.commands.completed[write_idx]["user"] == "user"
    assert _extract_workspace_write_payload(ok_sandbox.commands.completed[write_idx]["stdin"]) == {
        "path": "requirements.txt",
        "content_base64": base64.b64encode(secret_bytes).decode("ascii"),
    }

    fail_sandbox, fail_err = run_e2b(fail_write=True)
    assert isinstance(fail_err, RuntimeError)
    assert fail_sandbox.killed is True
    assert "requirements.txt" in str(fail_err)
    assert secret_bytes.decode("ascii") not in str(fail_err)
    assert not any(
        "pip install --no-index -r requirements.txt" in call["command"]
        for call in fail_sandbox.commands.completed
    )


# ---------------------------------------------------------------------------
# Adapter 4: KubernetesSandboxEgressAdapter (real files staged before setup,
#            pod deleted on failure)
# ---------------------------------------------------------------------------


def test_kubernetes_adapter_stages_files_before_setup_and_deletes_pod_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    async def ok_preflight(*_args: Any, **_kwargs: Any) -> datetime:
        return datetime.now(UTC)

    async def ok_privilege(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(k8s_adapter_module, "run_enforcement_preflight", ok_preflight)
    monkeypatch.setattr(k8s_adapter_module, "verify_agent_privilege_boundary", ok_privilege)

    secret_bytes = b"K8S_STAGED_SECRET_PAYLOAD_88"
    workspace = tmp_path / "k8s-ws"
    workspace.mkdir()
    model = _PodModel(workspace_root=str(workspace))
    sidecar = _EgressRelaySidecar(workspace)
    adapter = _k8s_adapter(model, sidecar)

    def make_k8s_factory(
        k8s_adapter: KubernetesSandboxEgressAdapter,
        *,
        setup_files: dict[str, bytes],
        setup_commands: list[str],
    ) -> VirtualEgressEnvironmentFactory:
        return VirtualEgressEnvironmentFactory(
            resolver=StaticVault({"api-key": "sk_test_placeholder"}),
            policies=_policy(),
            credentials=[
                VirtualCredentialSpec(
                    env_name="API_KEY",
                    secret=SecretRef(name="api-key"),
                    destinations=("api.example.invalid",),
                    policy_name="api",
                )
            ],
            adapter=k8s_adapter,
            image="registry.example/agent@sha256:" + "a" * 64,
            setup_files=setup_files,
            setup_commands=setup_commands,
        )

    async def run_success_clean() -> None:
        store = InMemorySessionStore()
        session = await _create_session(store)
        factory = make_k8s_factory(
            adapter,
            setup_files={"wheels/info.txt": b"staged-first\n"},
            setup_commands=["cat wheels/info.txt > seen-by-setup.txt"],
        )
        resolution = await _resolve(
            store, session, factory, operation=EnvironmentFactoryOperation.CREATE
        )
        assert resolution.error is None
        assert (workspace / "wheels" / "info.txt").read_bytes() == b"staged-first\n"
        assert (workspace / "seen-by-setup.txt").read_bytes() == b"staged-first\n"
        [runner] = list(adapter._runner_pods)
        await adapter.finalize_runner(runner, outcome="completed")
        assert model.pods == {}

    asyncio.run(run_success_clean())

    # Failure: make target path unwritable (existing directory at file path) -> pod deleted, no leak.
    fail_ws = tmp_path / "k8s-fail-ws"
    (fail_ws / "blocked.txt").mkdir(parents=True)
    fail_model = _PodModel(workspace_root=str(fail_ws))
    fail_sidecar = _EgressRelaySidecar(fail_ws)
    fail_adapter = _k8s_adapter(fail_model, fail_sidecar)

    async def run_failure() -> BaseException:
        store = InMemorySessionStore()
        session = await _create_session(store)
        factory = make_k8s_factory(
            fail_adapter,
            setup_files={"blocked.txt": secret_bytes},
            setup_commands=["printf ran > setup-ran.txt"],
        )
        resolution = await _resolve(
            store, session, factory, operation=EnvironmentFactoryOperation.CREATE
        )
        assert resolution.error is not None
        return resolution.error

    err = asyncio.run(run_failure())
    assert "blocked.txt" in str(err)
    assert secret_bytes.decode("ascii") not in str(err)
    assert len(fail_model.deleted) == 1
    assert not (fail_ws / "setup-ran.txt").exists()


# ---------------------------------------------------------------------------
# Adapter 5: CloudAgentBrokerEgressAdapter (real files staged before setup,
#            sandbox destroyed on failure)
# ---------------------------------------------------------------------------


def test_cloud_agent_broker_adapter_stages_files_before_setup_and_destroys_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    real_non_public = agent_broker_module.non_public_ipv4

    def allow_loopback(value: object) -> str:
        return "127.0.0.1" if value == "127.0.0.1" else real_non_public(value)

    async def ok_preflight(*_args: Any, **_kwargs: Any) -> datetime:
        return datetime.now(UTC)

    monkeypatch.setattr(agent_broker_module, "non_public_ipv4", allow_loopback)
    monkeypatch.setattr(cloud_adapter_module, "run_enforcement_preflight", ok_preflight)

    secret_bytes = b"CLOUD_BROKER_STAGED_SECRET_66"

    async def run_scenario() -> None:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry("127.0.0.1", "", origin) as entry,
        ):
            cloud = _cloud_broker(tmp_path / "cloud-ok", entry)
            client = cloud.client()
            adapter = CloudAgentBrokerEgressAdapter(
                client=client,
                listener_host="127.0.0.1",
            )
            factory = VirtualEgressEnvironmentFactory(
                policies=_cloud_policies(),
                approved_destinations=[
                    ApprovedEgressDestination(destination=ORIGIN_HOST, policy_name="docs")
                ],
                adapter=adapter,
                image="coding-python",
                upstream=_cloud_upstream(origin),
                setup_files={"wheels/note.txt": b"staged-in-cloud\n"},
                setup_commands=["cat wheels/note.txt > copied-by-setup.txt"],
            )
            try:
                result = await factory.create(
                    EnvironmentFactoryRequest(
                        session_id="cloud-ok",
                        agent_name="agent",
                        environment_name="sandbox",
                    )
                )
                runner = result.environment.runner
                assert runner is not None
                read = await runner.exec(
                    ExecCommand.process("cat", "copied-by-setup.txt"),
                    timeout_s=15,
                )
                assert read.exit_code == 0
                assert read.stdout == "staged-in-cloud\n"
                assert result.release is not None
                await result.release(EnvironmentFactoryReleaseAction.DISCARD)
            finally:
                await client.aclose()

            # Failure during staging destroys the sandbox and never leaks content.
            fail_cloud = _cloud_broker(tmp_path / "cloud-fail", entry)
            fail_client = fail_cloud.client()
            fail_adapter = CloudAgentBrokerEgressAdapter(
                client=fail_client,
                listener_host="127.0.0.1",
            )
            from cayu.workspaces.runner import RunnerWorkspace

            async def failing_write(
                self: RunnerWorkspace,
                path: str,
                content: bytes,
                **_kwargs: Any,
            ) -> None:
                raise OSError(f"cannot write {content!r}")

            monkeypatch.setattr(RunnerWorkspace, "_write_bytes", failing_write)
            fail_factory = VirtualEgressEnvironmentFactory(
                policies=_cloud_policies(),
                approved_destinations=[
                    ApprovedEgressDestination(destination=ORIGIN_HOST, policy_name="docs")
                ],
                adapter=fail_adapter,
                image="coding-python",
                upstream=_cloud_upstream(origin),
                setup_files={"wheels/demo.whl": secret_bytes},
                setup_commands=["echo must-not-run"],
            )
            try:
                with pytest.raises(RuntimeError) as raised:
                    await fail_factory.create(
                        EnvironmentFactoryRequest(
                            session_id="cloud-fail",
                            agent_name="agent",
                            environment_name="sandbox",
                        )
                    )
                assert "wheels/demo.whl" in str(raised.value)
                assert secret_bytes.decode("ascii") not in str(raised.value)
                assert fail_cloud.live() == []
            finally:
                await fail_client.aclose()

    asyncio.run(run_scenario())


# ---------------------------------------------------------------------------
# Regression tests: split-write timeout, non-root Docker image, Lambda
# reconnect digest, and E2B probe timeout cap
# ---------------------------------------------------------------------------


def test_stage_setup_files_split_write_timeout_terminates_without_discard_hang(
    tmp_path: Path,
) -> None:
    from cayu.workspaces.runner import _RUNNER_WORKSPACE_PROGRAM, _split_write_program

    program_size = len(_split_write_program(_RUNNER_WORKSPACE_PROGRAM).encode("utf-8"))

    class _HangingSplitRunner(Runner):
        isolation = "fake-hanging-split"

        def __init__(self, root: Path, max_stdin: int) -> None:
            self.default_cwd = str(root)
            self._max_stdin = max_stdin
            self.operations: list[str] = []

        @property
        def max_exec_stdin_bytes(self) -> int | None:
            return self._max_stdin

        async def exec(
            self,
            command: ExecCommand,
            *,
            cwd: str | None = None,
            env: dict[str, str] | None = None,
            env_remove: tuple[str, ...] = (),
            timeout_s: int | None = None,
            stdin: str | None = None,
            output_limit_bytes: int | None = None,
        ) -> ExecResult:
            del cwd, env, env_remove, timeout_s, stdin, output_limit_bytes
            assert command.argv is not None
            op = command.argv[-1]
            self.operations.append(op)
            if op in {"write_part", "discard_write"}:
                await asyncio.sleep(60)
            return ExecResult(stdout=json.dumps({"ok": True}))

    runner = _HangingSplitRunner(tmp_path, max_stdin=program_size + 4096)
    payload = b"wheel-chunk-" * 1000

    async def run() -> None:
        loop = asyncio.get_running_loop()
        started = loop.time()
        with pytest.raises(RuntimeError) as raised:
            await stage_setup_files(
                runner,
                {"wheels/demo.whl": payload},
                label="test setup file",
                timeout_s=0.1,
            )
        elapsed = loop.time() - started
        assert elapsed < 2.0
        assert "timed out writing 'wheels/demo.whl' after 0.1 seconds" in str(raised.value)
        assert "discard_write" not in runner.operations

    asyncio.run(run())


def test_stage_setup_files_inner_timeout_error_not_misattributed(tmp_path: Path) -> None:
    class _InnerTimeoutRunner(Runner):
        isolation = "fake-inner-timeout"

        def __init__(self, root: Path) -> None:
            self.default_cwd = str(root)

        async def exec(
            self,
            command: ExecCommand,
            *,
            cwd: str | None = None,
            env: dict[str, str] | None = None,
            env_remove: tuple[str, ...] = (),
            timeout_s: int | None = None,
            stdin: str | None = None,
            output_limit_bytes: int | None = None,
        ) -> ExecResult:
            del command, cwd, env, env_remove, timeout_s, stdin, output_limit_bytes
            raise TimeoutError("transport stall")

    runner = _InnerTimeoutRunner(tmp_path)

    with pytest.raises(RuntimeError) as raised_none:
        asyncio.run(
            stage_setup_files(
                runner,
                {"a.txt": b"secret-content"},
                label="test setup file",
                timeout_s=None,
            )
        )
    assert str(raised_none.value) == "test setup file failed to write 'a.txt' (TimeoutError)."
    assert "None seconds" not in str(raised_none.value)

    with pytest.raises(RuntimeError) as raised_bounded:
        asyncio.run(
            stage_setup_files(
                runner,
                {"a.txt": b"secret-content"},
                label="test setup file",
                timeout_s=30,
            )
        )
    assert str(raised_bounded.value) == "test setup file failed to write 'a.txt' (TimeoutError)."
    assert "after 30 seconds" not in str(raised_bounded.value)


def test_docker_create_chowns_new_workspace_for_nonroot_image_without_restrictions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.runners.docker import DockerRunner

    container_id = "e" * 64
    issued: list[list[str]] = []

    async def fake_run_subprocess(command: Any, **kwargs: Any) -> ExecResult:
        argv = list(command.argv)
        stdin = kwargs.get("stdin")
        issued.append(argv)
        if argv[1] == "run":
            return ExecResult(stdout=container_id + "\n")
        if argv[1] == "exec" and argv[-1] == 'printf "%s:%s" "$(id -u)" "$(id -g)"':
            return ExecResult(stdout="1000:1000")
        if argv[1] == "exec" and stdin is not None and '{"path":' in stdin:
            payload = _extract_workspace_write_payload(stdin)
            return ExecResult(
                stdout=json.dumps(
                    {"ok": True, "bytes": len(base64.b64decode(payload["content_base64"]))}
                )
            )
        return ExecResult()

    monkeypatch.setattr("cayu.runners.docker.run_subprocess", fake_run_subprocess)

    asyncio.run(
        DockerRunner.create(
            "nonroot-img",
            docker_path="/usr/bin/docker",
            image="custom-nonroot:latest",
            setup_files={"requirements.txt": b"demo==0.1.0\n"},
            setup_commands=("echo ready",),
        )
    )

    mkdir_cmds = [argv[-1] for argv in issued if argv[1:4] == ["exec", "-u", "root"]]
    assert any("chown 1000:1000 /workspace" in cmd for cmd in mkdir_cmds)


def test_lambda_factory_reconnect_rejects_changed_setup_files_and_accepts_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_arn = "arn:aws:lambda:region:account:image:demo"

    class _ReconnectLambdaRunner(_StagingLambdaRunner):
        def __init__(self) -> None:
            super().__init__()
            self.image_identifier = image_arn

    monkeypatch.setattr(lambda_adapter_module, "LambdaMicroVMRunner", _ReconnectLambdaRunner)
    _ReconnectLambdaRunner.fail_setup_write = False

    def make_factory(setup_files: dict[str, bytes] | None) -> VirtualEgressEnvironmentFactory:
        adapter = LambdaMicroVMEgressAdapter(
            region_name="us-east-1",
            egress_network_connector_arn="connector-arn",
            exposure=_LambdaPrivateExposure(),
            client=object(),
            proxy_server_factory=cast("Any", _LambdaFakeProxyServer),
        )
        return VirtualEgressEnvironmentFactory(
            resolver=StaticVault({"api-key": "sk_test_placeholder"}),
            policies={
                "internal": HttpEgressPolicy(
                    name="internal",
                    allowed_hosts=["receiver.internal"],
                    allowed_endpoints=[("GET", "/v1/ping")],
                )
            },
            credentials=[
                VirtualCredentialSpec(
                    env_name="INTERNAL_TOKEN",
                    secret=SecretRef(name="api-key"),
                    destinations=("receiver.internal",),
                    policy_name="internal",
                )
            ],
            adapter=adapter,
            image=image_arn,
            setup_files=setup_files,
            setup_commands=("echo setup",),
            require_test_mode_credentials=False,
        )

    async def scenario() -> None:
        # Without setup_files, reconnect_metadata omits setup_files_sha256.
        plain_factory = make_factory(None)
        plain_res = await plain_factory._create(
            EnvironmentFactoryRequest(
                session_id="sess-plain",
                agent_name="agent",
                environment_name="sandbox",
            ),
            allocation=None,
        )
        assert "setup_files_sha256" not in plain_res.reconnect_metadata
        assert plain_res.release is not None
        await plain_res.release(EnvironmentFactoryReleaseAction.DISCARD)

        # With setup_files (and execution_profile_identity=None), reconnect_metadata
        # records setup_files_sha256.
        v1_factory = make_factory({"requirements.txt": b"demo==0.1.0\n"})
        v1_res = await v1_factory.create(
            EnvironmentFactoryRequest(
                session_id="sess-lambda-rc",
                agent_name="agent",
                environment_name="sandbox",
            )
        )
        assert "setup_files_sha256" in v1_res.reconnect_metadata
        reconnect_meta = dict(v1_res.reconnect_metadata)
        assert v1_res.release is not None
        await v1_res.release(EnvironmentFactoryReleaseAction.PRESERVE)

        # Reconnect with changed setup_files is refused BEFORE prepare_reconnect.
        v2_factory = make_factory({"requirements.txt": b"demo==0.2.0\n"})
        prepare_called = False

        async def forbid_prepare_reconnect(*_args: Any, **_kwargs: Any) -> Any:
            nonlocal prepare_called
            prepare_called = True
            raise AssertionError("prepare_reconnect must not run on setup_files mismatch")

        monkeypatch.setattr(v2_factory._adapter, "prepare_reconnect", forbid_prepare_reconnect)
        with pytest.raises(InvalidEgressReconnectMetadataError, match="setup_files"):
            await v2_factory.create(
                EnvironmentFactoryRequest(
                    session_id="sess-lambda-rc",
                    agent_name="agent",
                    environment_name="sandbox",
                    operation=EnvironmentFactoryOperation.RECONNECT,
                    reconnect_metadata=reconnect_meta,
                )
            )
        assert not prepare_called

        # Reconnect with unchanged setup_files succeeds and writes NOTHING again.
        v1_again = make_factory({"requirements.txt": b"demo==0.1.0\n"})
        reconnected = await v1_again.create(
            EnvironmentFactoryRequest(
                session_id="sess-lambda-rc",
                agent_name="agent",
                environment_name="sandbox",
                operation=EnvironmentFactoryOperation.RECONNECT,
                reconnect_metadata=reconnect_meta,
            )
        )
        inner = getattr(reconnected.environment.runner, "_runner", None)
        assert isinstance(inner, _StagingLambdaRunner)
        assert not any(
            call.get("stdin") is not None and '{"path":' in call["stdin"] for call in inner.calls
        )
        assert reconnected.release is not None
        await reconnected.release(EnvironmentFactoryReleaseAction.DISCARD)

    # Allow plain_factory._create without recoverable allocation for unit test.
    monkeypatch.setattr(
        VirtualEgressEnvironmentFactory,
        "_require_remote_allocation_supported",
        staticmethod(lambda *_args, **_kwargs: None),
    )
    asyncio.run(scenario())


def test_e2b_handoff_probes_stay_capped_when_setup_files_extend_handoff_timeout(
    tmp_path: Path,
) -> None:
    from cayu.runners.e2b import DEFAULT_E2B_HANDOFF_TIMEOUT_SECONDS

    recorded_timeouts: list[float] = []

    class _ProbeResult:
        def __init__(self, stdout: str = "") -> None:
            self.exit_code = 0
            self.stdout = stdout
            self.stderr = ""

    class _ProbeHandle:
        def __init__(self, kwargs: dict[str, Any]) -> None:
            self._kwargs = kwargs
            self._stdin = ""

        async def send_stdin(self, text: str) -> None:
            self._stdin += text

        async def close_stdin(self) -> None:
            return None

        async def wait(self) -> _ProbeResult:
            if '{"path":' in self._stdin:
                payload = _extract_workspace_write_payload(self._stdin)
                out = json.dumps(
                    {"ok": True, "bytes": len(base64.b64decode(payload["content_base64"]))}
                )
                on_stdout = self._kwargs.get("on_stdout")
                if on_stdout is not None:
                    await on_stdout(out)
                return _ProbeResult(stdout=out)
            return _ProbeResult()

    class _ProbeCommands:
        async def run(self, command: str, **kwargs: Any) -> Any:
            if kwargs.get("background"):
                return _ProbeHandle(kwargs)
            if "timeout" in kwargs:
                recorded_timeouts.append(float(kwargs["timeout"]))
            return _ProbeResult()

    class _ProbeFiles:
        async def write(self, path: str, data: bytes, **kwargs: Any) -> None:
            del path, data, kwargs

    class _ProbeSandbox:
        def __init__(self) -> None:
            self.sandbox_id = "e2b-probe-cap"
            self.commands = _ProbeCommands()
            self.files = _ProbeFiles()

        async def kill(self) -> bool:
            return True

    class _AsyncSandbox:
        @classmethod
        async def create(cls, **_kwargs: Any) -> _ProbeSandbox:
            return _ProbeSandbox()

    class _Module:
        AsyncSandbox = _AsyncSandbox

    adapter = E2BEgressAdapter(
        exposure=_E2BFakeExposure(),
        e2b_module=_Module,
        proxy_server_factory=cast("Any", _E2BFakeProxyServer),
    )
    registry = VirtualCredentialRegistry()
    grant = registry.mint(
        session_id="e2b-cap",
        env_name="API_KEY",
        secret=SecretRef(name="api-key"),
        destinations=["api.example.invalid"],
        policy_name="api",
        credential_kind="stripe_bearer",
    )
    broker = TransparentEgressBroker(
        registry=registry,
        resolver=StaticVault({"api-key": "sk_test_placeholder"}),
        policies=_policy(),
        require_test_mode_credentials=False,
    )
    ca = tmp_path / "e2b-cap-ca.pem"

    async def scenario() -> None:
        binding = await adapter.prepare(session_id="e2b-cap", grants=[grant], broker=broker)
        ca.write_bytes(binding.ca_cert_pem or b"")
        try:
            runner = await adapter.create_runner(
                VirtualEgressRunnerRequest(
                    name="e2b-cap",
                    runner_kind="e2b",
                    image="python-template",
                    binding=binding,
                    env_overlay={**binding.env, "API_KEY": grant.presented_value},
                    ca_cert_host_path=str(ca),
                    guest_ca_path="/etc/cayu/ca.pem",
                    setup_commands=(),
                    setup_files={f"wheels/w{i}.whl": b"wheel" for i in range(5)},
                    egress_destinations=("api.example.invalid",),
                )
            )
            await runner.close()
        finally:
            await binding.close()

    asyncio.run(scenario())
    assert recorded_timeouts
    assert all(t <= DEFAULT_E2B_HANDOFF_TIMEOUT_SECONDS for t in recorded_timeouts)

    # Direct E2BRunner.create_hardened callers retain their full caller-supplied handoff_timeout_s.
    from cayu.runners.e2b import E2BRunner

    direct_timeouts: list[float] = []

    class _DirectCommands:
        async def run(self, command: str, **kwargs: Any) -> Any:
            del command
            if kwargs.get("background"):
                return _ProbeHandle(kwargs)
            if "timeout" in kwargs:
                direct_timeouts.append(float(kwargs["timeout"]))
            return _ProbeResult()

    class _DirectSandbox:
        def __init__(self) -> None:
            self.sandbox_id = "e2b-direct-timeout"
            self.commands = _DirectCommands()
            self.files = _ProbeFiles()

        async def kill(self) -> bool:
            return True

    class _DirectAsyncSandbox:
        @classmethod
        async def create(cls, **_kwargs: Any) -> _DirectSandbox:
            return _DirectSandbox()

    class _DirectModule:
        AsyncSandbox = _DirectAsyncSandbox

    async def run_direct() -> None:
        runner = await E2BRunner.create_hardened(
            template="python-template",
            handoff_timeout_s=600.0,
            e2b_module=_DirectModule,
        )
        await runner.close()

    asyncio.run(run_direct())
    assert direct_timeouts
    assert all(t == 600.0 for t in direct_timeouts)


def test_lambda_reconnect_without_setup_files_still_runs_setup_commands(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(lambda_adapter_module, "LambdaMicroVMRunner", _StagingLambdaRunner)
    _StagingLambdaRunner.fail_setup_write = False
    _StagingLambdaRunner.created = []
    _StagingLambdaRunner.attached = []
    ca_path = tmp_path / "ca.pem"

    async def reconnect_without_files() -> _StagingLambdaRunner:
        broker, grant = _lambda_broker_and_grant()
        adapter = LambdaMicroVMEgressAdapter(
            region_name="us-east-1",
            egress_network_connector_arn="connector-arn",
            exposure=_LambdaPrivateExposure(),
            client=object(),
            proxy_server_factory=cast("Any", _LambdaFakeProxyServer),
        )
        binding = await adapter.prepare(session_id="session-1", grants=[grant], broker=broker)
        ca_path.write_bytes(binding.ca_cert_pem or b"")
        reconnected = await adapter.create_runner(
            VirtualEgressRunnerRequest(
                name="sandbox-1",
                runner_kind="lambda-microvm",
                image="image-arn",
                binding=binding,
                env_overlay=binding.env,
                ca_cert_host_path=str(ca_path),
                guest_ca_path="/etc/cayu/ca.pem",
                setup_commands=("cp /etc/cayu/ca.pem /tmp/app-ca.pem",),
                egress_destinations=("receiver.internal",),
                session_id="session-1",
                reconnect_metadata={
                    "microvm_id": "mvm-123",
                    "endpoint": "mvm.internal",
                    "region": "us-east-1",
                    "image_identifier": "image-arn",
                    "image_version": "7",
                    "session_id": "session-1",
                },
            )
        )
        await binding.close()
        assert isinstance(reconnected, _StagingLambdaRunner)
        return reconnected

    reconnected = asyncio.run(reconnect_without_files())
    assert len(_StagingLambdaRunner.attached) == 1
    assert any(
        call["command"] == ExecCommand.bash("cp /etc/cayu/ca.pem /tmp/app-ca.pem")
        for call in reconnected.calls
    )


def test_stage_setup_files_survives_staged_stdlib_shadowing_module(tmp_path: Path) -> None:
    from cayu.runners.local import LocalRunner

    runner = LocalRunner(str(tmp_path))
    asyncio.run(
        stage_setup_files(
            runner,
            {
                "base64.py": b"raise RuntimeError('base64 shadowed')\n",
                "json.py": b"raise RuntimeError('json shadowed')\n",
                "requirements.txt": b"foo==1.0\n",
            },
            label="test setup file",
            timeout_s=30,
        )
    )
    assert (tmp_path / "base64.py").read_bytes() == b"raise RuntimeError('base64 shadowed')\n"
    assert (tmp_path / "json.py").read_bytes() == b"raise RuntimeError('json shadowed')\n"
    assert (tmp_path / "requirements.txt").read_bytes() == b"foo==1.0\n"
