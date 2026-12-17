from __future__ import annotations

import asyncio
import contextlib
import io
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from tests.runners.lambda_microvm_harness import OwnerFencedTransport

import cayu.egress.aws_lambda_microvm_adapter as adapter_module
from cayu.egress import (
    HttpEgressPolicy,
    TransparentEgressBroker,
    UnsupportedEgressCapabilityError,
    UnsupportedEgressError,
    VirtualCredentialRegistry,
    VirtualEgressRunnerRequest,
)
from cayu.egress._remote_adapter import run_enforcement_preflight
from cayu.egress.aws_lambda_microvm_adapter import LambdaMicroVMEgressAdapter
from cayu.egress.proxy_exposure import ExposedProxy, VpcTaskProxyExposure
from cayu.environments import (
    ExecutionRequirements,
    ExecutionToolRequirement,
    evaluate_execution_admission,
)
from cayu.runners import ExecCommand, ExecResult, Runner
from cayu.vaults import SecretRef, StaticVault


class _FakeAuthority:
    def ca_cert_pem(self) -> bytes:
        return b"session-ca"


def test_lambda_microvm_adapter_takes_typed_runner_timeouts() -> None:
    common = {
        "region_name": "us-east-1",
        "egress_network_connector_arn": "arn:aws:lambda:us-east-1:123:network-connector:nc-1",
        "exposure": VpcTaskProxyExposure("10.0.0.5"),
        "client": object(),
    }
    assert LambdaMicroVMEgressAdapter(**common).runner_options == {}
    adapter = LambdaMicroVMEgressAdapter(
        **common,
        request_timeout_s=240,
        ready_timeout_s=300,
        lifecycle_timeout_s=90.5,
        runner_options={"poll_interval_s": 0},
    )
    assert adapter.runner_options == {
        "poll_interval_s": 0,
        "request_timeout_s": 240.0,
        "ready_timeout_s": 300.0,
        "lifecycle_timeout_s": 90.5,
    }
    # The untyped spelling still works, but one option has one source.
    assert LambdaMicroVMEgressAdapter(
        **common, runner_options={"request_timeout_s": 45}
    ).runner_options == {"request_timeout_s": 45}
    with pytest.raises(ValueError, match="either as an argument or in runner_options"):
        LambdaMicroVMEgressAdapter(
            **common, request_timeout_s=60, runner_options={"request_timeout_s": 45}
        )
    for invalid in (0, -1, float("inf"), True):
        with pytest.raises(ValueError, match="positive finite"):
            LambdaMicroVMEgressAdapter(**common, lifecycle_timeout_s=invalid)


def test_lambda_microvm_admission_reflects_metadata_isolation_mode() -> None:
    common = {
        "region_name": "us-east-1",
        "egress_network_connector_arn": ("arn:aws:lambda:us-east-1:123:network-connector:nc-1"),
        "exposure": VpcTaskProxyExposure("10.0.0.5"),
        "client": object(),
    }
    required = LambdaMicroVMEgressAdapter(**common)
    unverified = LambdaMicroVMEgressAdapter(
        **common,
        metadata_isolation="unverified",
    )
    cancellation_disabled = LambdaMicroVMEgressAdapter(
        **common,
        runner_options={"cancellation_cleanup": "none"},
    )

    admitted = evaluate_execution_admission(
        candidate="lambda-microvm",
        requirements=ExecutionRequirements.untrusted(),
        evidence=required.execution_capability_evidence(),
        stage="pre_create",
    )
    refused = evaluate_execution_admission(
        candidate="lambda-microvm",
        requirements=ExecutionRequirements.untrusted(),
        evidence=unverified.execution_capability_evidence(),
        stage="pre_create",
    )
    cancellation_refused = evaluate_execution_admission(
        candidate="lambda-microvm",
        requirements=ExecutionRequirements.untrusted(),
        evidence=cancellation_disabled.execution_capability_evidence(),
        stage="pre_create",
    )

    assert admitted.status == "admitted"
    assert (
        unverified.execution_capability_evidence().state_for("real_credential_non_possession")
        == "unverified"
    )
    network = next(
        item for item in refused.refusals if item.capability == "deny_by_default_network"
    )
    assert network.code == "unverified_capability"
    cancellation = next(
        item
        for item in cancellation_refused.refusals
        if item.capability == "confirmed_cancellation"
    )
    assert cancellation.code == "unsupported_capability"


def test_lambda_microvm_declares_planned_executable_checks_without_claiming_them() -> None:
    from cayu.tools.search import SearchTextTool

    adapter = LambdaMicroVMEgressAdapter(
        region_name="us-east-1",
        egress_network_connector_arn="arn:aws:lambda:us-east-1:123:network-connector:nc-1",
        exposure=VpcTaskProxyExposure("10.0.0.5"),
        client=object(),
    )
    requirements = ExecutionRequirements.model_validate(
        {
            **ExecutionRequirements.untrusted().model_dump(),
            "tool_requirements": [
                ExecutionToolRequirement(tool_name="search_text", requirement=requirement)
                for requirement in SearchTextTool.spec.execution_requirements
            ],
        }
    )

    evidence = adapter.execution_admission_evidence_for(requirements)

    assert evidence.tool_requirements is not None
    assert [
        (claim.executable, claim.state) for claim in evidence.tool_requirements.executables
    ] == [("rg", "declared")]
    # A planned check lets allocation proceed; only live guest evidence admits.
    assert (
        evaluate_execution_admission(
            candidate="lambda-microvm",
            requirements=requirements,
            evidence=evidence,
            stage="pre_create",
        ).status
        == "admitted"
    )
    assert (
        evaluate_execution_admission(
            candidate="lambda-microvm",
            requirements=requirements,
            evidence=evidence,
            stage="pre_exposure",
        ).status
        == "refused"
    )


class _FakeProxyServer:
    instances: list[_FakeProxyServer] = []

    def __init__(
        self,
        broker: Any,
        *,
        loop: Any,
        host: str,
        transport_auth_token: bytes | None = None,
    ) -> None:
        self.transport_auth_token = transport_auth_token
        self.host = host
        self.authority = _FakeAuthority()
        self.closed = False
        self.instances.append(self)

    async def start(self) -> int:
        return 9443

    async def close(self) -> None:
        self.closed = True


class _PrivateExposure:
    def __init__(self, proxy_url: str = "http://10.0.1.20:9443") -> None:
        self.proxy_url = proxy_url
        self.calls: list[tuple[str, int]] = []
        self.closed = False

    async def expose(self, *, local_host: str, local_port: int) -> ExposedProxy:
        self.calls.append((local_host, local_port))

        async def teardown() -> None:
            self.closed = True

        return ExposedProxy(proxy_url=self.proxy_url, teardown=teardown)


class _FakeLambdaRunner(Runner):
    isolation = "lambda-microvm"
    default_cwd = "/workspace"
    created: list[dict[str, Any]] = []
    attached: list[dict[str, Any]] = []
    fail_exec = False
    fail_suspend = False
    last_instance: _FakeLambdaRunner | None = None

    def __init__(self) -> None:
        self.microvm_id = "mvm-123"
        self.endpoint = "mvm.internal"
        self.image_identifier = "image-arn"
        self.image_version = "7"
        self.region_name = "us-east-1"
        self.calls: list[dict[str, Any]] = []
        self.closed = False
        self.suspended = False
        self.terminated = False
        self.close_action = "none"

    @classmethod
    async def create(cls, image: str, **kwargs: Any) -> _FakeLambdaRunner:
        cls.created.append({"image": image, **kwargs})
        cls.last_instance = cls()
        return cls.last_instance

    @classmethod
    async def from_existing(cls, microvm_id: str, **kwargs: Any) -> _FakeLambdaRunner:
        cls.attached.append({"microvm_id": microvm_id, **kwargs})
        cls.last_instance = cls()
        return cls.last_instance

    async def exec(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = None,
    ) -> ExecResult:
        self.calls.append(
            {
                "command": command,
                "cwd": cwd,
                "env": env,
                "timeout_s": timeout_s,
                "stdin": stdin,
            }
        )
        if self.fail_exec:
            return ExecResult(exit_code=1, stderr="setup failed")
        return ExecResult()

    async def exec_system(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = None,
    ) -> ExecResult:
        return await self.exec(
            command,
            cwd=cwd,
            env=env,
            timeout_s=timeout_s,
            stdin=stdin,
            output_limit_bytes=output_limit_bytes,
        )

    async def suspend(self) -> None:
        if self.fail_suspend:
            raise RuntimeError("suspend failed")
        self.suspended = True

    async def terminate(self) -> None:
        self.terminated = True

    async def wait_until_suspended(self) -> None:
        assert self.suspended

    async def wait_until_terminated(self) -> None:
        assert self.terminated

    async def close(self) -> None:
        try:
            if self.close_action == "suspend":
                await self.suspend()
            elif self.close_action == "terminate":
                await self.terminate()
        finally:
            self.closed = True


class _PreflightSocket:
    def __init__(self, *, response: bytes | None = None, reset: bool = False) -> None:
        self.response = response
        self.reset = reset

    def sendall(self, data: bytes) -> None:
        return None

    def recv(self, size: int) -> bytes:
        if self.reset:
            raise TimeoutError("simulated connected metadata timeout")
        response = self.response or b""
        self.response = b""
        return response

    def close(self) -> None:
        return None


class _PreflightTls:
    def close(self) -> None:
        return None


class _PreflightContext:
    def wrap_socket(self, sock: Any, *, server_hostname: str) -> _PreflightTls:
        return _PreflightTls()


class _ExecutingPreflightLambdaRunner(_FakeLambdaRunner):
    metadata_mode = "denied"

    async def exec(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = None,
    ) -> ExecResult:
        result = await super().exec(
            command,
            cwd=cwd,
            env=env,
            timeout_s=timeout_s,
            stdin=stdin,
            output_limit_bytes=output_limit_bytes,
        )
        if command.argv is None:
            return result
        script = command.argv[-1]
        if "preflight: proxy CONNECT accepted" not in script:
            return result

        def create_connection(address: tuple[str, int], timeout: int) -> _PreflightSocket:
            host, _ = address
            if host == "10.0.1.20":
                return _PreflightSocket(response=b"HTTP/1.1 200 Connection Established\r\n\r\n")
            if host == "169.254.169.254" and self.metadata_mode == "connected-reset":
                return _PreflightSocket(reset=True)
            raise OSError("simulated denied connection")

        stdout = io.StringIO()
        try:
            with (
                patch("socket.create_connection", side_effect=create_connection),
                patch("ssl.create_default_context", return_value=_PreflightContext()),
                contextlib.redirect_stdout(stdout),
            ):
                exec(script, {})
        except SystemExit as exc:
            return ExecResult(exit_code=int(exc.code or 0), stdout=stdout.getvalue())
        except Exception as exc:  # pragma: no cover - failure diagnostic
            return ExecResult(exit_code=1, stdout=stdout.getvalue(), stderr=str(exc))
        return ExecResult(stdout=stdout.getvalue())


class _SetupMutationLambdaRunner(_ExecutingPreflightLambdaRunner):
    setup_command = ExecCommand.bash("mutate-network-boundary")

    async def exec(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = None,
    ) -> ExecResult:
        if command == self.setup_command:
            self.metadata_mode = "connected-reset"
        return await super().exec(
            command,
            cwd=cwd,
            env=env,
            timeout_s=timeout_s,
            stdin=stdin,
            output_limit_bytes=output_limit_bytes,
        )


def _expected_lambda_capability_evidence(
    metadata_isolation_claim: dict[str, str],
) -> dict[str, Any]:
    return {
        "schema": "cayu.egress_capabilities.v1",
        "adapter": "lambda-microvm",
        "claims": [
            {
                "capability": "direct_public_egress",
                "state": "verified",
                "proof_source": "agent_preflight",
                "observation": "denied",
            },
            metadata_isolation_claim,
            {
                "capability": "proxy_reachability",
                "state": "verified",
                "proof_source": "agent_preflight",
                "observation": "reachable",
            },
        ],
    }


def _broker_and_grant(
    *,
    session_id: str = "session-1",
) -> tuple[TransparentEgressBroker, Any]:
    registry = VirtualCredentialRegistry()
    broker = TransparentEgressBroker(
        registry=registry,
        resolver=StaticVault({"token": "real-token"}),
        policies={
            "internal": HttpEgressPolicy(
                name="internal",
                allowed_hosts=["receiver.internal"],
                allowed_endpoints=[("POST", "/v1/actions")],
            )
        },
        require_test_mode_credentials=False,
    )
    grant = registry.mint(
        session_id=session_id,
        env_name="INTERNAL_TOKEN",
        secret=SecretRef(name="token"),
        destinations=("receiver.internal",),
        credential_kind="opaque_bearer",
        policy_name="internal",
    )
    return broker, grant


async def _create_adapter_runner(
    adapter: LambdaMicroVMEgressAdapter,
    broker: TransparentEgressBroker,
    grant: Any,
    tmp_path: Path,
    *,
    setup_commands: tuple[str, ...] = (),
) -> Runner:
    binding = await adapter.prepare(session_id="session-1", grants=[grant], broker=broker)
    ca_path = tmp_path / "ca.pem"
    ca_path.write_bytes(binding.ca_cert_pem or b"")
    try:
        return await adapter.create_runner(
            VirtualEgressRunnerRequest(
                name="sandbox-1",
                runner_kind="lambda-microvm",
                image="image-arn",
                binding=binding,
                env_overlay=binding.env,
                ca_cert_host_path=str(ca_path),
                guest_ca_path="/etc/cayu/ca.pem",
                setup_commands=setup_commands,
                egress_destinations=("receiver.internal",),
            )
        )
    finally:
        await binding.close()


def test_lambda_microvm_adapter_claims_durable_same_microvm_reconnect() -> None:
    assert LambdaMicroVMEgressAdapter.supports_reconnect is True
    assert LambdaMicroVMEgressAdapter.supports_allocation_fingerprint is True


def test_vpc_task_proxy_exposure_advertises_only_private_ipv4() -> None:
    exposure = VpcTaskProxyExposure("10.0.1.20")

    exposed = asyncio.run(exposure.expose(local_host="0.0.0.0", local_port=9443))

    assert exposed.proxy_url == "http://10.0.1.20:9443"
    with pytest.raises(ValueError, match="private IPv4"):
        VpcTaskProxyExposure("8.8.8.8")


def test_lambda_microvm_adapter_creates_private_vpc_enforced_runner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _ExecutingPreflightLambdaRunner.metadata_mode = "denied"
    monkeypatch.setattr(
        adapter_module,
        "LambdaMicroVMRunner",
        _ExecutingPreflightLambdaRunner,
    )
    _FakeLambdaRunner.created = []
    _FakeProxyServer.instances = []
    exposure = _PrivateExposure()
    broker, grant = _broker_and_grant()
    adapter = LambdaMicroVMEgressAdapter(
        region_name="us-east-1",
        egress_network_connector_arn="arn:aws:lambda:us-east-1:123:network-connector:nc-1",
        exposure=exposure,
        client=object(),
        ingress_network_connectors=["managed-ingress"],
        execution_role_arn="arn:aws:iam::123:role/microvm",
        proxy_server_factory=_FakeProxyServer,
        runner_options={"poll_interval_s": 0},
    )

    async def run() -> tuple[Any, _FakeLambdaRunner]:
        binding = await adapter.prepare(session_id="session-1", grants=[grant], broker=broker)
        ca_path = tmp_path / "ca.pem"
        ca_path.write_bytes(binding.ca_cert_pem or b"")
        runner = await adapter.create_runner(
            VirtualEgressRunnerRequest(
                name="sandbox-1",
                runner_kind="lambda-microvm",
                image="image-arn",
                binding=binding,
                env_overlay={
                    **binding.env,
                    "INTERNAL_TOKEN": grant.presented_value,
                },
                ca_cert_host_path=str(ca_path),
                guest_ca_path="/etc/cayu/ca.pem",
                setup_commands=("python3 -V",),
                egress_destinations=("receiver.internal",),
            )
        )
        return binding, runner  # type: ignore[return-value]

    binding, runner = asyncio.run(run())

    assert exposure.calls == [("0.0.0.0", 9443)]
    assert binding.proxy_url == "http://10.0.1.20:9443"
    assert len(_FakeLambdaRunner.created) == 1
    created = dict(_FakeLambdaRunner.created[0])
    assert created == {
        "image": "image-arn",
        "region_name": "us-east-1",
        "client": adapter.client,
        "ingress_network_connectors": ["managed-ingress"],
        "egress_network_connectors": ["arn:aws:lambda:us-east-1:123:network-connector:nc-1"],
        "execution_role_arn": "arn:aws:iam::123:role/microvm",
        "close_action": "none",
        "env_overlay": {
            **binding.env,
            "INTERNAL_TOKEN": grant.presented_value,
        },
        "poll_interval_s": 0,
    }
    ca_install = runner.calls[0]
    # A root command: an isolated interpreter, whatever the guest left in its working directory.
    assert list(ca_install["command"].argv[:3]) == ["python3", "-I", "-c"]
    assert ca_install["command"].argv[-1] == "/etc/cayu/ca.pem"
    assert ca_install["stdin"] == "session-ca"
    assert runner.calls[1]["command"] == ExecCommand.bash("python3 -V")
    preflight = runner.calls[2]["command"].argv[-1]
    assert "receiver.internal" in preflight
    assert "1.1.1.1" in preflight
    assert "8.8.8.8" in preflight
    assert "169.254.169.254" in preflight
    assert adapter.capability_evidence(runner).to_metadata() == (
        _expected_lambda_capability_evidence(
            {
                "capability": "metadata_isolation",
                "state": "verified",
                "proof_source": "agent_preflight",
                "observation": "denied",
            }
        )
    )
    first_evidence = adapter.execution_capability_evidence(runner)
    second_evidence = adapter.execution_capability_evidence(runner)
    assert first_evidence == second_evidence
    network_claim = first_evidence.claim_for("deny_by_default_network")
    assert network_claim is not None
    assert network_claim.state == "live_verified"
    assert network_claim.observed_at is not None

    asyncio.run(binding.close())
    assert exposure.closed is True
    assert _FakeProxyServer.instances[0].closed is True


def test_lambda_microvm_adapter_verifies_enforcement_after_setup_mutations(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        adapter_module,
        "LambdaMicroVMRunner",
        _SetupMutationLambdaRunner,
    )
    _FakeLambdaRunner.created = []
    _SetupMutationLambdaRunner.last_instance = None
    broker, grant = _broker_and_grant()
    adapter = LambdaMicroVMEgressAdapter(
        region_name="us-east-1",
        egress_network_connector_arn="connector-arn",
        exposure=_PrivateExposure(),
        client=object(),
        proxy_server_factory=_FakeProxyServer,
    )

    with pytest.raises(UnsupportedEgressCapabilityError, match="metadata"):
        asyncio.run(
            _create_adapter_runner(
                adapter,
                broker,
                grant,
                tmp_path,
                setup_commands=("mutate-network-boundary",),
            )
        )

    runner = _SetupMutationLambdaRunner.last_instance
    assert runner is not None
    assert runner.terminated is True
    assert runner.closed is True


def test_lambda_microvm_adapter_rejects_public_proxy_exposure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(adapter_module, "LambdaMicroVMRunner", _FakeLambdaRunner)
    broker, grant = _broker_and_grant()
    adapter = LambdaMicroVMEgressAdapter(
        region_name="us-east-1",
        egress_network_connector_arn="connector-arn",
        exposure=_PrivateExposure("http://203.0.113.10:9443"),
        client=object(),
        proxy_server_factory=_FakeProxyServer,
    )

    async def run() -> None:
        binding = await adapter.prepare(session_id="session-1", grants=[grant], broker=broker)
        ca_path = tmp_path / "ca.pem"
        ca_path.write_bytes(binding.ca_cert_pem or b"")
        with pytest.raises(UnsupportedEgressError, match="private IPv4"):
            await adapter.create_runner(
                VirtualEgressRunnerRequest(
                    name="sandbox-1",
                    runner_kind="lambda-microvm",
                    image="image-arn",
                    binding=binding,
                    env_overlay=binding.env,
                    ca_cert_host_path=str(ca_path),
                    guest_ca_path="/etc/cayu/ca.pem",
                    setup_commands=(),
                    egress_destinations=("receiver.internal",),
                )
            )
        await binding.close()

    asyncio.run(run())


def test_lambda_microvm_adapter_fails_typed_when_metadata_isolation_is_unsupported(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        adapter_module,
        "LambdaMicroVMRunner",
        _ExecutingPreflightLambdaRunner,
    )
    _ExecutingPreflightLambdaRunner.metadata_mode = "connected-reset"
    broker, grant = _broker_and_grant()
    adapter = LambdaMicroVMEgressAdapter(
        region_name="us-east-1",
        egress_network_connector_arn="connector-arn",
        exposure=_PrivateExposure(),
        client=object(),
        proxy_server_factory=_FakeProxyServer,
    )

    async def run() -> _ExecutingPreflightLambdaRunner:
        with pytest.raises(UnsupportedEgressCapabilityError) as raised:
            await _create_adapter_runner(
                adapter,
                broker,
                grant,
                tmp_path,
                setup_commands=("python3 -V",),
            )
        assert raised.value.runner_kind == "lambda-microvm"
        assert raised.value.capability == "metadata_isolation"
        assert "agent network-namespace boundary" in raised.value.reason
        assert "route-less agent network namespace" in raised.value.remediation
        assert "metadata_isolation='unverified'" in raised.value.remediation
        runner = _ExecutingPreflightLambdaRunner.last_instance
        assert runner is not None
        return runner

    runner = asyncio.run(run())

    assert runner.terminated is True
    assert runner.closed is True
    assert runner.calls[1]["command"] == ExecCommand.bash("python3 -V")
    assert "preflight: proxy CONNECT accepted" in runner.calls[2]["command"].argv[-1]


def test_shared_metadata_failure_does_not_offer_lambda_only_opt_out(tmp_path: Path) -> None:
    class _Exit42Runner(_FakeLambdaRunner):
        async def exec(
            self,
            command: ExecCommand,
            **kwargs: Any,
        ) -> ExecResult:
            self.calls.append({"command": command, **kwargs})
            return ExecResult(exit_code=42)

    runner = _Exit42Runner()
    request = VirtualEgressRunnerRequest(
        name="e2b-sandbox",
        runner_kind="e2b",
        image="image",
        binding=adapter_module.EgressBinding(proxy_url="http://10.0.1.20:9443"),
        env_overlay={"HTTPS_PROXY": "http://10.0.1.20:9443"},
        ca_cert_host_path=str(tmp_path / "ca.pem"),
        guest_ca_path="/etc/cayu/ca.pem",
        setup_commands=(),
        egress_destinations=("receiver.internal",),
    )

    with pytest.raises(UnsupportedEgressCapabilityError) as raised:
        asyncio.run(run_enforcement_preflight(runner, request, timeout_s=30))

    assert raised.value.runner_kind == "e2b"
    assert "restore 'e2b' network enforcement" in raised.value.remediation
    assert "metadata_isolation='unverified'" not in raised.value.remediation


def test_timed_out_preflight_cannot_be_misclassified_by_exit_code_42(tmp_path: Path) -> None:
    class _TimedOutExit42Runner(_FakeLambdaRunner):
        async def exec(
            self,
            command: ExecCommand,
            **kwargs: Any,
        ) -> ExecResult:
            self.calls.append({"command": command, **kwargs})
            return ExecResult(exit_code=42, timed_out=True)

    runner = _TimedOutExit42Runner()
    request = VirtualEgressRunnerRequest(
        name="lambda-sandbox",
        runner_kind="lambda-microvm",
        image="image",
        binding=adapter_module.EgressBinding(proxy_url="http://10.0.1.20:9443"),
        env_overlay={"HTTPS_PROXY": "http://10.0.1.20:9443"},
        ca_cert_host_path=str(tmp_path / "ca.pem"),
        guest_ca_path="/etc/cayu/ca.pem",
        setup_commands=(),
        egress_destinations=("receiver.internal",),
    )

    with pytest.raises(UnsupportedEgressError, match="timed_out=True") as raised:
        asyncio.run(run_enforcement_preflight(runner, request, timeout_s=30))

    assert not isinstance(raised.value, UnsupportedEgressCapabilityError)


def test_lambda_microvm_adapter_marks_explicit_metadata_opt_out_unverified(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        adapter_module,
        "LambdaMicroVMRunner",
        _ExecutingPreflightLambdaRunner,
    )
    # This path would return exit 42 if the metadata branch executed. Successful
    # creation therefore pins that explicit unverified mode skips the probe.
    _ExecutingPreflightLambdaRunner.metadata_mode = "connected-reset"
    broker, grant = _broker_and_grant()
    adapter = LambdaMicroVMEgressAdapter(
        region_name="us-east-1",
        egress_network_connector_arn="connector-arn",
        exposure=_PrivateExposure(),
        metadata_isolation="unverified",
        client=object(),
        proxy_server_factory=_FakeProxyServer,
    )

    async def run() -> _ExecutingPreflightLambdaRunner:
        return await _create_adapter_runner(adapter, broker, grant, tmp_path)

    runner = asyncio.run(run())

    assert adapter.capability_evidence(runner).to_metadata() == (
        _expected_lambda_capability_evidence(
            {
                "capability": "metadata_isolation",
                "state": "unverified",
                "proof_source": "operator_opt_out",
                "observation": "not_probed",
                "reason_code": "guest_process_boundary_unverified",
                "remediation_code": "supply_enforceable_guest_boundary",
            }
        )
    )
    credential_claim = adapter.execution_capability_evidence(runner).claim_for(
        "real_credential_non_possession"
    )
    assert credential_claim is not None
    assert credential_claim.state == "unverified"
    assert credential_claim.reason_code == "credential_boundary_unverified"
    decision = evaluate_execution_admission(
        candidate="lambda-microvm",
        requirements=ExecutionRequirements.trusted(real_secret_visibility="non_possession"),
        evidence=adapter.execution_capability_evidence(runner),
        stage="pre_exposure",
    )
    credential_refusal = next(
        item for item in decision.refusals if item.capability == "real_credential_non_possession"
    )
    assert credential_refusal.code == "unverified_capability"


@pytest.mark.parametrize("value", [False, None, "verified", "best-effort"])
def test_lambda_microvm_adapter_rejects_malformed_metadata_isolation(value: Any) -> None:
    with pytest.raises((TypeError, ValueError), match="metadata_isolation"):
        LambdaMicroVMEgressAdapter(
            region_name="us-east-1",
            egress_network_connector_arn="connector-arn",
            exposure=_PrivateExposure(),
            metadata_isolation=value,
            client=object(),
        )


def test_lambda_microvm_adapter_reattaches_and_maps_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(adapter_module, "LambdaMicroVMRunner", _FakeLambdaRunner)
    _FakeLambdaRunner.created = []
    _FakeLambdaRunner.attached = []
    _FakeLambdaRunner.fail_exec = False
    broker, grant = _broker_and_grant()
    adapter = LambdaMicroVMEgressAdapter(
        region_name="us-east-1",
        egress_network_connector_arn="connector-arn",
        exposure=_PrivateExposure(),
        client=object(),
        proxy_server_factory=_FakeProxyServer,
        runner_options={"poll_interval_s": 0},
    )

    async def run() -> tuple[_FakeLambdaRunner, dict[str, Any], str, bool]:
        binding = await adapter.prepare(session_id="session-1", grants=[grant], broker=broker)
        ca_path = tmp_path / "ca.pem"
        ca_path.write_bytes(binding.ca_cert_pem or b"")
        runner = await adapter.create_runner(
            VirtualEgressRunnerRequest(
                name="sandbox-1",
                runner_kind="lambda-microvm",
                image="image-arn",
                binding=binding,
                env_overlay=binding.env,
                ca_cert_host_path=str(ca_path),
                guest_ca_path="/etc/cayu/ca.pem",
                setup_commands=(),
                egress_destinations=("receiver.internal",),
                session_id="session-1",
                parent_session_id="parent-session",
                reconnect_metadata={
                    "microvm_id": "mvm-123",
                    "endpoint": "mvm.internal",
                    "region": "us-east-1",
                    "image_identifier": "image-arn",
                    "image_version": "7",
                    "session_id": "session-1",
                    "egress_configuration": {"metadata_isolation_mode": "unverified"},
                    "egress_capabilities": {
                        "schema": "cayu.egress_capabilities.v1",
                        "adapter": "lambda-microvm",
                        "claims": [],
                        "unclaimed_reason_code": "adapter_capabilities_unclaimed",
                    },
                },
            )
        )
        metadata = adapter.reconnect_metadata(runner)
        metadata_isolation = adapter.capability_evidence(runner).state_for("metadata_isolation")
        finalization = await adapter.finalize_runner(runner, outcome="interrupted")
        await binding.close()
        return (
            runner,
            metadata,
            metadata_isolation,
            finalization.workspace_mutations_quiescent,
        )  # type: ignore[return-value]

    runner, metadata, metadata_isolation, mutations_quiescent = asyncio.run(run())

    assert _FakeLambdaRunner.created == []
    assert len(_FakeLambdaRunner.attached) == 1
    attached = _FakeLambdaRunner.attached[0]
    assert attached["microvm_id"] == "mvm-123"
    assert attached["region_name"] == "us-east-1"
    assert attached["client"] is adapter.client
    assert attached["close_action"] == "none"
    assert mutations_quiescent is True
    assert attached["env_overlay"]["HTTPS_PROXY"] == "http://10.0.1.20:9443"
    assert attached["poll_interval_s"] == 0
    assert metadata == {
        "microvm_id": "mvm-123",
        "endpoint": "mvm.internal",
        "region": "us-east-1",
        "image_identifier": "image-arn",
        "image_version": "7",
        "session_id": "session-1",
    }
    assert metadata_isolation == "verified"
    assert runner.suspended is True
    assert runner.terminated is False
    assert runner.closed is True


def test_lambda_microvm_adapter_fork_ignores_parent_owned_reconnect_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(adapter_module, "LambdaMicroVMRunner", _FakeLambdaRunner)
    _FakeLambdaRunner.created = []
    _FakeLambdaRunner.attached = []
    broker, grant = _broker_and_grant(session_id="child-session")
    adapter = LambdaMicroVMEgressAdapter(
        region_name="us-east-1",
        egress_network_connector_arn="connector-arn",
        exposure=_PrivateExposure(),
        client=object(),
        proxy_server_factory=_FakeProxyServer,
    )

    async def run() -> tuple[_FakeLambdaRunner, str]:
        binding = await adapter.prepare(session_id="child-session", grants=[grant], broker=broker)
        ca_path = tmp_path / "ca.pem"
        ca_path.write_bytes(binding.ca_cert_pem or b"")
        runner = await adapter.create_runner(
            VirtualEgressRunnerRequest(
                name="child-sandbox",
                runner_kind="lambda-microvm",
                image="image-arn",
                binding=binding,
                env_overlay=binding.env,
                ca_cert_host_path=str(ca_path),
                guest_ca_path="/etc/cayu/ca.pem",
                setup_commands=(),
                egress_destinations=("receiver.internal",),
                session_id="child-session",
                parent_session_id="parent-session",
                reconnect_metadata={
                    "microvm_id": "parent-mvm",
                    "endpoint": "parent.internal",
                    "region": "us-east-1",
                    "image_identifier": "image-arn",
                    "image_version": "7",
                    "session_id": "parent-session",
                    "egress_configuration": {"metadata_isolation_mode": "unverified"},
                    "egress_capabilities": {
                        "schema": "cayu.egress_capabilities.v1",
                        "adapter": "lambda-microvm",
                        "claims": [],
                        "unclaimed_reason_code": "adapter_capabilities_unclaimed",
                    },
                },
            )
        )
        metadata_isolation = adapter.capability_evidence(runner).state_for("metadata_isolation")
        await binding.close()
        return runner, metadata_isolation  # type: ignore[return-value]

    runner, metadata_isolation = asyncio.run(run())

    assert len(_FakeLambdaRunner.created) == 1
    assert _FakeLambdaRunner.attached == []
    assert adapter.reconnect_metadata(runner)["session_id"] == "child-session"
    assert metadata_isolation == "verified"


def test_lambda_microvm_adapter_does_not_terminate_existing_vm_on_setup_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(adapter_module, "LambdaMicroVMRunner", _FakeLambdaRunner)
    _FakeLambdaRunner.fail_exec = True
    broker, grant = _broker_and_grant()
    adapter = LambdaMicroVMEgressAdapter(
        region_name="us-east-1",
        egress_network_connector_arn="connector-arn",
        exposure=_PrivateExposure(),
        client=object(),
        proxy_server_factory=_FakeProxyServer,
    )

    async def run() -> _FakeLambdaRunner:
        binding = await adapter.prepare(session_id="session-1", grants=[grant], broker=broker)
        ca_path = tmp_path / "ca.pem"
        ca_path.write_bytes(binding.ca_cert_pem or b"")
        with pytest.raises(UnsupportedEgressError, match="install"):
            await adapter.create_runner(
                VirtualEgressRunnerRequest(
                    name="sandbox-1",
                    runner_kind="lambda-microvm",
                    image="image-arn",
                    binding=binding,
                    env_overlay=binding.env,
                    ca_cert_host_path=str(ca_path),
                    guest_ca_path="/etc/cayu/ca.pem",
                    setup_commands=(),
                    egress_destinations=("receiver.internal",),
                    reconnect_metadata={
                        "microvm_id": "mvm-123",
                        "endpoint": "mvm.internal",
                        "region": "us-east-1",
                        "image_identifier": "image-arn",
                        "image_version": "7",
                    },
                )
            )
        runner = adapter_module.LambdaMicroVMRunner.last_instance
        assert runner is not None
        await binding.close()
        return runner

    runner = asyncio.run(run())
    _FakeLambdaRunner.fail_exec = False

    assert runner.closed is True
    assert runner.terminated is False


def test_lambda_microvm_adapter_closes_owned_transports_when_suspend_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = LambdaMicroVMEgressAdapter(
        region_name="us-east-1",
        egress_network_connector_arn="connector-arn",
        exposure=_PrivateExposure(),
        client=object(),
        proxy_server_factory=_FakeProxyServer,
    )
    closed = []

    class Client:
        def create_microvm_auth_token(self, **kwargs):
            return {"authToken": {"X-aws-proxy-auth": "token"}}

        def suspend_microvm(self, **kwargs):
            raise RuntimeError("suspend failed")

        def close(self):
            closed.append("provider")

    class Transport(OwnerFencedTransport):
        async def aclose(self):
            closed.append("http")

    runner = adapter_module.LambdaMicroVMRunner(
        Client(),
        microvm_id="mvm-123",
        endpoint="mvm.internal",
        owns_client=True,
        endpoint_transport=Transport(),
    )
    # The adapter closes transports the runner owns, as it does for the default.
    runner._owns_endpoint_transport = True

    with pytest.raises(RuntimeError, match="suspend failed"):
        asyncio.run(adapter.finalize_runner(runner, outcome="interrupted"))

    assert closed == ["http", "provider"]
    assert runner.lifecycle_state == "poisoned"
