from __future__ import annotations

import asyncio
import base64
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
import warnings
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr

from cayu._validation import DurableValueError, copy_bounded_durable_json_value
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.approvals.tools import (
    ToolApprovalDecision,
    ToolApprovalRecoveryOutcome,
    ToolApprovalRequest,
)
from cayu.configuration import CayuConfig, ToolExecutionConfig
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.environments.factory import (
    EnvironmentFactory,
    EnvironmentFactoryRequest,
    EnvironmentFactoryResult,
)
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import Event, EventType
from cayu.messages import Message, ToolResultPart
from cayu.observability.hooks import BeforeToolCallDecision, BeforeToolCallHookContext, RuntimeHook
from cayu.providers.base import ModelStreamEvent
from cayu.runners import _process_tree as process_tree
from cayu.runtime import _isolated_tool_process as isolated_process
from cayu.runtime import _isolated_tool_supervisor as isolated_supervisor
from cayu.runtime import _tool_execution as tool_execution
from cayu.runtime._isolated_tool_process import (
    IsolatedToolDeadlineExceeded,
    IsolatedToolFailure,
    IsolatedToolInvalidOutput,
    IsolatedToolPreDispatchFailure,
    execute_process_isolated_tool,
    isolated_tool_execution_contract,
    validate_process_isolated_tool_registration,
)
from cayu.runtime._isolated_tool_protocol import (
    IsolatedToolProtocolError,
    IsolatedToolTerminalEnvelope,
    build_isolated_tool_request,
    decode_isolated_tool_request,
    decode_isolated_tool_response,
    encode_isolated_tool_success,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.public_authority import PublicAuthorityAliasKeyring
from cayu.runtime.tool_effects import ToolEffectConflict
from cayu.server import ServerConfig, create_server
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus, SessionToolEffectPending
from cayu.sessions.requests import InterruptSessionRequest, ResumeRequest, RunRequest
from cayu.tasks.creation import TaskCreate
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import Task, TaskStatus
from cayu.tasks.worker import run_task_worker
from cayu.testing.isolated_tools import _list_open_file_descriptors
from cayu.tools.base import (
    Tool,
    ToolContext,
    ToolEffect,
    ToolResult,
    ToolSpec,
    _bind_runtime_tool_invocation_authority,
)
from cayu.tools.catalogue import ToolExecutionContract
from cayu.tools.inference import AuxiliaryInferencePolicy, InferenceLimits
from cayu.tools.isolated import (
    ProcessIsolatedTool,
    ProcessIsolatedToolContext,
    ProcessIsolatedToolContextProjection,
    ProcessIsolatedToolFactoryRef,
    ProcessIsolatedToolLimits,
)
from cayu.tools.policy import (
    AlwaysRequireApprovalToolPolicy,
    StaticToolPolicy,
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyRequest,
    ToolPolicyResult,
)
from cayu.tools.rounds import ToolRoundRecoveryRequest
from cayu.vaults.redaction import SecretRedactor

pytestmark = pytest.mark.skipif(
    sys.platform != "linux",
    reason="complete process-tree containment requires Linux subreaper support",
)

_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "additionalProperties": False,
}


def _supervisor_settlement_proof(
    *,
    supervisor_failed: bool = False,
) -> isolated_process._SupervisorSettlementProofOwner:
    owner = isolated_process._SupervisorSettlementProofOwner.create()
    os.pwrite(
        owner.descriptor,
        (
            isolated_process._SUPERVISOR_SETTLEMENT_ACK_FAILED
            if supervisor_failed
            else isolated_process._SUPERVISOR_SETTLEMENT_ACK_COMPLETED
        ),
        0,
    )
    return owner


def _factory_ref(
    *,
    implementation_version: str = "1",
) -> ProcessIsolatedToolFactoryRef:
    return ProcessIsolatedToolFactoryRef(
        module="cayu.testing.isolated_tools",
        qualname="build_deterministic_isolated_tool",
        identity=ExecutionProfileBehaviorIdentity(
            name="cayu:testing:deterministic-isolated-tool",
            behavior_version="1",
            implementation_version=implementation_version,
        ),
    )


def _tool(
    *,
    mode: str = "success",
    deadline_seconds: float = 10.0,
    factory_config: dict[str, Any] | None = None,
    max_request_bytes: int = 1 << 20,
    max_response_bytes: int = 1 << 20,
    max_terminal_payload_bytes: int | None = None,
    max_stdout_bytes: int = 64 << 10,
    max_stderr_bytes: int = 64 << 10,
    term_grace_seconds: float = 1.0,
    effect: ToolEffect = ToolEffect.NONE,
    factory: ProcessIsolatedToolFactoryRef | None = None,
) -> ProcessIsolatedTool:
    config = {"mode": mode, **({} if factory_config is None else factory_config)}
    return ProcessIsolatedTool(
        ToolSpec(
            name="isolated_fixture",
            description="Exercise the real isolated process boundary.",
            input_schema=_SCHEMA,
            effect=effect,
            max_terminal_payload_bytes=max_terminal_payload_bytes,
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name="cayu:testing:isolated-fixture",
                behavior_version="1",
                implementation_version="1",
            ),
        ),
        factory=_factory_ref() if factory is None else factory,
        limits=ProcessIsolatedToolLimits(
            deadline_seconds=deadline_seconds,
            term_grace_seconds=term_grace_seconds,
            # Reaping a real process needs scheduling margin on loaded CI hosts.
            kill_grace_seconds=5.0,
            max_request_bytes=max_request_bytes,
            max_response_bytes=max_response_bytes,
            max_stdout_bytes=max_stdout_bytes,
            max_stderr_bytes=max_stderr_bytes,
        ),
        factory_config=config,
        context_projection=ProcessIsolatedToolContextProjection(fields=("session_id",)),
        environment={"CAYU_TEST_MARKER": "declared"},
    )


def _context(
    arguments: dict[str, Any],
    *,
    operations: dict[str, dict[str, Any]] | None = None,
) -> ToolContext:
    if operations is None:
        operations = {}

    async def load_operation(storage_key: str) -> dict[str, Any] | None:
        record = operations.get(storage_key)
        return None if record is None else dict(record)

    async def compare_and_set_operation(
        storage_key: str,
        expected: dict[str, Any] | None,
        desired: dict[str, Any],
        secondary: Mapping[str, dict[str, Any]],
    ) -> dict[str, Any]:
        if operations.get(storage_key) != expected:
            return dict(operations[storage_key])
        operations[storage_key] = dict(desired)
        operations.update({key: dict(value) for key, value in secondary.items()})
        return dict(desired)

    context = ToolContext(
        session_id="isolated-session",
        idempotency_key="tool-execution-1",
        metadata={"unprojected": "must-not-cross"},
    )
    _bind_runtime_tool_invocation_authority(
        context,
        parent_task_id="task-1",
        parent_run_epoch=3,
        model_step_id="model-step-1",
        model_attempt_id="model-attempt-1",
        tool_round_id="tool-round-1",
        tool_call_id="tool-call-1",
        tool_name="isolated_fixture",
        idempotency_key="tool-execution-1",
        effective_arguments=arguments,
        execution_profile_fingerprint="e" * 64,
        environment_allocation_fingerprint="a" * 64,
        load_durable_operation=load_operation,
        compare_and_set_durable_operation=compare_and_set_operation,
        seal_durable_output=lambda value: dict(value),
        secret_publication_sealer=lambda: None,
    )
    return context


async def _execute(
    tool: ProcessIsolatedTool,
    arguments: dict[str, Any] | None = None,
) -> ToolResult:
    effective_arguments = {"text": "hello"} if arguments is None else arguments
    return await execute_process_isolated_tool(
        tool=tool,
        context=_context(effective_arguments),
        arguments=effective_arguments,
        registered_schema=_SCHEMA,
        redactor=SecretRedactor(),
    )


def test_isolated_tool_contract_is_explicit_callable_free_and_not_a_sandbox() -> None:
    caller_config = {"nested": {"value": "original"}}
    tool = _tool(factory_config=caller_config)
    caller_config["nested"]["value"] = "mutated"

    contract = isolated_tool_execution_contract(tool)

    assert contract == {
        "boundary": "posix_process",
        "timeout_strength": "hard_process_deadline",
        "sandboxed": False,
        "adapter_identity": {
            "name": "cayu:testing:deterministic-isolated-tool",
            "behavior_version": "1",
            "implementation_version": "1",
        },
        "adapter_configuration_sha256": contract["adapter_configuration_sha256"],
        "hard_deadline_seconds": 10.0,
        "protocol": "cayu.isolated-tool",
        "protocol_version": 1,
        "max_terminal_payload_bytes": None,
    }
    assert contract["adapter_configuration_sha256"].startswith("sha256:")
    assert "factory_config" not in contract
    assert "environment" not in contract
    assert tool.factory_config_copy()["nested"] == {"value": "original"}
    assert (
        isolated_tool_execution_contract(
            tool,
            runtime_timeout_seconds=1,
        )["hard_deadline_seconds"]
        == 1
    )

    with pytest.raises(RuntimeError, match="runtime-owned"):
        asyncio.run(tool.run(ToolContext(session_id="direct"), {}))

    with pytest.raises(ValueError, match="complete hard-deadline evidence"):
        ToolExecutionContract(
            boundary="posix_process",
            timeout_strength="hard_process_deadline",
            adapter_identity=_factory_ref().identity,
            adapter_configuration_sha256="sha256:" + "a" * 64,
            hard_deadline_seconds=1,
            protocol="foreign-protocol",
            protocol_version=1,
        )


def test_registration_rejects_in_process_inference_for_isolated_tool() -> None:
    tool = _tool()
    tool.spec = tool.spec.model_copy(
        update={
            "auxiliary_inference": AuxiliaryInferencePolicy(
                limits=InferenceLimits(
                    max_input_tokens=100, max_output_tokens=50, timeout_seconds=10
                ),
                purposes=("tool.summary",),
            )
        }
    )
    app = CayuApp(enable_logging=False)
    with pytest.raises(ValueError, match="in-process auxiliary inference"):
        app.register_agent(AgentSpec(name="assistant", model="fake-model"), tools=(tool,))
    assert app.list_agents() == ()


def test_isolated_tool_rejects_nonportable_or_interpreter_affecting_configuration() -> None:
    class MappingInput(dict[str, Any]):
        pass

    with pytest.raises(TypeError, match="factory_config"):
        ProcessIsolatedTool(
            ToolSpec(name="invalid", input_schema={"type": "object"}),
            factory=_factory_ref(),
            limits=ProcessIsolatedToolLimits(deadline_seconds=1),
            factory_config=MappingInput(),
        )
    for interpreter_name in (
        "PYTHONPATH",
        "PYTHONWARNINGS",
        "PYTHONUTF8",
        "PYTHON_PRESITE",
        "LD_PRELOAD",
    ):
        with pytest.raises(ValueError, match="child interpreter") as environment_error:
            ProcessIsolatedTool(
                ToolSpec(name="invalid", input_schema={"type": "object"}),
                factory=_factory_ref(),
                limits=ProcessIsolatedToolLimits(deadline_seconds=1),
                environment={interpreter_name: "/caller/path-canary"},
            )
        assert "/caller/path-canary" not in str(environment_error.value)
    # Benign interpreter tuning reaches processes the tool starts.
    tuned = ProcessIsolatedTool(
        ToolSpec(name="tuned", input_schema={"type": "object"}),
        factory=_factory_ref(),
        limits=ProcessIsolatedToolLimits(deadline_seconds=1),
        environment={
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
        },
    )
    assert tuned.environment_copy()["PYTHONUNBUFFERED"] == "1"
    with pytest.raises(DurableValueError, match="JSON-compatible"):
        ProcessIsolatedTool(
            ToolSpec(name="invalid", input_schema={"type": "object"}),
            factory=_factory_ref(),
            limits=ProcessIsolatedToolLimits(deadline_seconds=1),
            factory_config={"live_object": object()},
        )
    with pytest.raises(TypeError, match="list or tuple"):
        ProcessIsolatedToolContextProjection(fields=(item for item in ["session_id"]))
    with pytest.raises(ValueError, match="dotted Python identifier"):
        ProcessIsolatedToolFactoryRef(
            module="my_app.handlers",
            qualname="factory.<locals>.handler",
            identity=_factory_ref().identity,
        )


def test_registration_rejects_secrets_and_unsupported_platforms_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_tool = ProcessIsolatedTool(
        _tool().spec,
        factory=_factory_ref(),
        limits=ProcessIsolatedToolLimits(deadline_seconds=1),
        factory_config={"endpoint": "registered-secret"},
    )
    with pytest.raises(ValueError, match="cannot contain registered secrets"):
        validate_process_isolated_tool_registration(
            secret_tool,
            redactor=SecretRedactor("registered-secret"),
        )

    monkeypatch.setattr(
        isolated_process,
        "_complete_process_tree_supervision_available",
        lambda: False,
    )
    with pytest.raises(RuntimeError, match="Linux subreaper"):
        validate_process_isolated_tool_registration(
            _tool(),
            redactor=SecretRedactor(),
        )


def test_registration_requires_positive_subreaper_capability_proof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        isolated_process,
        "_child_subreaper_probe_succeeds",
        lambda: False,
    )

    app = CayuApp(enable_logging=False)
    with pytest.raises(RuntimeError, match="Linux subreaper"):
        app.register_agent(
            AgentSpec(name="assistant", model="test-model"),
            tools=[_tool()],
        )
    assert all(agent.name != "assistant" for agent in app.describe().agents)


def test_subreaper_capability_cache_is_process_generation_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process_ids = iter((101, 101, 202))
    probe_calls: list[list[str]] = []

    def successful_probe(arguments: list[str], **_kwargs: Any):
        probe_calls.append(arguments)
        return isolated_process.subprocess.CompletedProcess(arguments, 0)

    isolated_process._child_subreaper_probe_succeeds_for_process.cache_clear()
    try:
        monkeypatch.setattr(isolated_process.os, "getpid", lambda: next(process_ids))
        monkeypatch.setattr(isolated_process.subprocess, "run", successful_probe)

        assert isolated_process._child_subreaper_probe_succeeds() is True
        assert isolated_process._child_subreaper_probe_succeeds() is True
        assert isolated_process._child_subreaper_probe_succeeds() is True
        assert len(probe_calls) == 2
    finally:
        isolated_process._child_subreaper_probe_succeeds_for_process.cache_clear()


@pytest.mark.parametrize(
    "first_failure",
    [
        OSError("temporary process exhaustion"),
        isolated_process.subprocess.TimeoutExpired(["subreaper-probe"], 2.0),
    ],
)
def test_subreaper_capability_probe_retries_transient_failure(
    monkeypatch: pytest.MonkeyPatch,
    first_failure: BaseException,
) -> None:
    probe_calls: list[list[str]] = []

    def probe(arguments: list[str], **_kwargs: Any):
        probe_calls.append(arguments)
        if len(probe_calls) == 1:
            raise first_failure
        return isolated_process.subprocess.CompletedProcess(arguments, 0)

    isolated_process._child_subreaper_probe_succeeds_for_process.cache_clear()
    try:
        monkeypatch.setattr(isolated_process.os, "getpid", lambda: 303)
        monkeypatch.setattr(isolated_process.subprocess, "run", probe)

        assert isolated_process._child_subreaper_probe_succeeds() is False
        assert isolated_process._child_subreaper_probe_succeeds() is True
        assert isolated_process._child_subreaper_probe_succeeds() is True
        assert len(probe_calls) == 2
    finally:
        isolated_process._child_subreaper_probe_succeeds_for_process.cache_clear()


def test_registration_revalidates_isolated_tool_workspace_authority() -> None:
    tool = _tool()
    tool.spec = ToolSpec(
        name=tool.spec.name,
        description=tool.spec.description,
        input_schema=tool.spec.input_schema,
        parallel_safe=False,
        effect=ToolEffect.EXTERNAL,
        workspace_mutation=True,
        execution_profile_identity=tool.spec.execution_profile_identity,
    )
    app = CayuApp(enable_logging=False)

    with pytest.raises(ValueError, match="workspace mutation authority"):
        app.register_agent(
            AgentSpec(name="assistant", model="test-model"),
            tools=[tool],
        )


def test_supervisor_observation_failure_retains_cleanup_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RetryObserved(Exception):
        pass

    def unavailable_children() -> tuple[int, ...]:
        raise OSError("proc observation unavailable")

    def retry_sleep(_seconds: float) -> None:
        raise RetryObserved

    monkeypatch.setattr(process_tree, "direct_children", unavailable_children)
    monkeypatch.setattr(process_tree.time, "sleep", retry_sleep)

    with pytest.raises(RetryObserved):
        process_tree.settle_owned_children(
            worker_process_group_id=123,
            worker_status=None,
            term_grace_seconds=0.1,
            kill_grace_seconds=0.1,
        )


def test_supervisor_post_spawn_failure_settles_worker_tree_before_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SpawnedWorker:
        pid = 4312

    result_read_fd, result_write_fd = os.pipe()
    control_read_fd, control_write_fd = os.pipe()
    settlement_proof_owner = isolated_process._SupervisorSettlementProofOwner.create()
    supervisor_settlement_fd = os.dup(settlement_proof_owner.descriptor)
    settled: list[tuple[int, int | None]] = []
    settlement_ack = b""
    original_close = os.close
    result_close_failed = False

    def fail_first_result_close(descriptor: int) -> None:
        nonlocal result_close_failed
        if descriptor == result_write_fd and not result_close_failed:
            result_close_failed = True
            raise OSError("injected result-pipe close failure")
        original_close(descriptor)

    monkeypatch.setattr(isolated_supervisor, "_shutdown_requested", False)
    monkeypatch.setattr(isolated_supervisor, "_enable_child_subreaper", lambda: None)
    monkeypatch.setattr(isolated_supervisor.subprocess, "Popen", lambda *_a, **_k: SpawnedWorker())
    monkeypatch.setattr(isolated_supervisor.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(isolated_supervisor.os, "close", fail_first_result_close)
    monkeypatch.setattr(
        isolated_supervisor,
        "_settle_owned_children",
        lambda *, worker_process_group_id, worker_status, **_kwargs: (
            settled.append((worker_process_group_id, worker_status)) or worker_status
        ),
    )

    try:
        os.write(control_write_fd, isolated_supervisor._WORKER_ADMISSION)
        return_code = isolated_supervisor.main(
            [
                "--result-fd",
                str(result_write_fd),
                "--control-fd",
                str(control_read_fd),
                "--settlement-fd",
                str(supervisor_settlement_fd),
                "--worker-module",
                "cayu.testing_isolated_tool_worker",
                "--term-grace-seconds",
                "0",
                "--kill-grace-seconds",
                "0.1",
            ]
        )
        assert settlement_proof_owner.require_after_exit() is True
        settlement_ack = isolated_supervisor._SETTLEMENT_ACK_SUPERVISOR_FAILED
    finally:
        for descriptor in (
            result_read_fd,
            result_write_fd,
            control_read_fd,
            control_write_fd,
            supervisor_settlement_fd,
        ):
            with suppress(OSError):
                original_close(descriptor)
        settlement_proof_owner.close_best_effort()

    assert return_code == isolated_supervisor._EXIT_SOFTWARE
    assert result_close_failed is True
    assert settled == [(SpawnedWorker.pid, None)]
    assert settlement_ack == isolated_supervisor._SETTLEMENT_ACK_SUPERVISOR_FAILED


def test_supervisor_reaping_retains_only_worker_status_under_descendant_churn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker_pid = 50_000
    descendant_count = 10_000
    observations = iter(
        [
            *((pid, 0) for pid in range(1, descendant_count + 1)),
            (worker_pid, 7),
            (worker_pid, 9),
            (0, 0),
        ]
    )

    monkeypatch.setattr(
        process_tree.os,
        "waitpid",
        lambda _pid, _options: next(observations),
    )

    assert (
        process_tree.reap_exited(
            worker_pid=worker_pid,
            worker_status=None,
        )
        == 7
    )
    with pytest.raises(StopIteration):
        next(observations)


def test_supervisor_reaping_preserves_worker_status_across_transient_wait_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker_pid = 50_000
    observations: list[tuple[int, int] | BaseException] = [
        (worker_pid, 7),
        OSError("transient waitpid failure"),
        ChildProcessError(),
    ]

    def observe(_pid: int, _options: int) -> tuple[int, int]:
        observation = observations.pop(0)
        if isinstance(observation, BaseException):
            raise observation
        return observation

    monkeypatch.setattr(process_tree.os, "waitpid", observe)
    monkeypatch.setattr(process_tree, "direct_children", lambda: ())
    monkeypatch.setattr(process_tree.time, "sleep", lambda _seconds: None)

    assert (
        process_tree.settle_owned_children(
            worker_process_group_id=worker_pid,
            worker_status=None,
            term_grace_seconds=0.1,
            kill_grace_seconds=0.1,
        )
        == 7
    )
    assert observations == []


def test_supervisor_spawn_failure_proves_zero_child_settlement_before_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result_read_fd, result_write_fd = os.pipe()
    control_read_fd, control_write_fd = os.pipe()
    settlement_proof_owner = isolated_process._SupervisorSettlementProofOwner.create()
    supervisor_settlement_fd = os.dup(settlement_proof_owner.descriptor)
    settled: list[tuple[int | None, int | None]] = []

    def fail_spawn(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("injected process exhaustion")

    monkeypatch.setattr(isolated_supervisor, "_shutdown_requested", False)
    monkeypatch.setattr(isolated_supervisor, "_enable_child_subreaper", lambda: None)
    monkeypatch.setattr(isolated_supervisor.subprocess, "Popen", fail_spawn)
    monkeypatch.setattr(isolated_supervisor.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(
        isolated_supervisor,
        "_settle_owned_children",
        lambda *, worker_process_group_id, worker_status, **_kwargs: (
            settled.append((worker_process_group_id, worker_status)) or worker_status
        ),
    )

    try:
        os.write(control_write_fd, isolated_supervisor._WORKER_ADMISSION)
        return_code = isolated_supervisor.main(
            [
                "--result-fd",
                str(result_write_fd),
                "--control-fd",
                str(control_read_fd),
                "--settlement-fd",
                str(supervisor_settlement_fd),
                "--worker-module",
                "cayu.testing_isolated_tool_worker",
                "--term-grace-seconds",
                "0",
                "--kill-grace-seconds",
                "0.1",
            ]
        )
        # This is the same exact, private proof owner used by the parent after
        # observing supervisor exit.  A spawn failure is reusable only after
        # the supervisor has positively enumerated and settled its empty tree.
        assert settlement_proof_owner.require_after_exit() is True
    finally:
        for descriptor in (
            result_read_fd,
            result_write_fd,
            control_read_fd,
            control_write_fd,
            supervisor_settlement_fd,
        ):
            with suppress(OSError):
                os.close(descriptor)
        settlement_proof_owner.close_best_effort()

    assert return_code == isolated_supervisor._EXIT_SOFTWARE
    assert settled == [(None, None)]


@pytest.mark.parametrize(
    "admission",
    [None, b"\x02"],
    ids=["closed", "malformed"],
)
def test_supervisor_requires_exact_worker_admission_before_spawn(
    monkeypatch: pytest.MonkeyPatch,
    admission: bytes | None,
) -> None:
    result_read_fd, result_write_fd = os.pipe()
    control_read_fd, control_write_fd = os.pipe()
    if admission is not None:
        os.write(control_write_fd, admission)
    os.close(control_write_fd)
    settlement_proof_owner = isolated_process._SupervisorSettlementProofOwner.create()
    supervisor_settlement_fd = os.dup(settlement_proof_owner.descriptor)
    settled: list[int | None] = []

    monkeypatch.setattr(isolated_supervisor, "_shutdown_requested", False)
    monkeypatch.setattr(isolated_supervisor, "_enable_child_subreaper", lambda: None)
    monkeypatch.setattr(isolated_supervisor.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(
        isolated_supervisor.subprocess,
        "Popen",
        lambda *_args, **_kwargs: pytest.fail(
            "missing or malformed parent authority must prevent worker spawn"
        ),
    )
    monkeypatch.setattr(
        isolated_supervisor,
        "_settle_owned_children",
        lambda *, worker_process_group_id, **_kwargs: settled.append(worker_process_group_id) or 0,
    )

    try:
        return_code = isolated_supervisor.main(
            [
                "--result-fd",
                str(result_write_fd),
                "--control-fd",
                str(control_read_fd),
                "--settlement-fd",
                str(supervisor_settlement_fd),
                "--worker-module",
                "cayu.testing_isolated_tool_worker",
                "--term-grace-seconds",
                "0",
                "--kill-grace-seconds",
                "0.1",
            ]
        )
        assert settlement_proof_owner.require_after_exit() is False
    finally:
        for descriptor in (
            result_read_fd,
            result_write_fd,
            control_read_fd,
            supervisor_settlement_fd,
        ):
            with suppress(OSError):
                os.close(descriptor)
        settlement_proof_owner.close_best_effort()

    assert return_code == 0
    assert settled == [None]


def test_supervisor_observes_shutdown_on_descriptor_above_select_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fcntl

    class SpawnedWorker:
        pid = 4313

    result_read_fd, result_write_fd = os.pipe()
    control_read_fd, control_write_fd = os.pipe()
    settlement_proof_owner = isolated_process._SupervisorSettlementProofOwner.create()
    supervisor_settlement_fd = os.dup(settlement_proof_owner.descriptor)
    high_control_read_fd = fcntl.fcntl(control_read_fd, fcntl.F_DUPFD, 1024)
    os.close(control_read_fd)
    settled: list[int] = []
    settlement_ack = b""

    def spawn_then_request_shutdown(*_args: Any, **_kwargs: Any) -> SpawnedWorker:
        os.close(control_write_fd)
        return SpawnedWorker()

    monkeypatch.setattr(isolated_supervisor, "_shutdown_requested", False)
    monkeypatch.setattr(isolated_supervisor, "_enable_child_subreaper", lambda: None)
    monkeypatch.setattr(isolated_supervisor.subprocess, "Popen", spawn_then_request_shutdown)
    monkeypatch.setattr(isolated_supervisor.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(
        isolated_supervisor,
        "_settle_owned_children",
        lambda *, worker_process_group_id, **_kwargs: settled.append(worker_process_group_id) or 0,
    )

    try:
        os.write(control_write_fd, isolated_supervisor._WORKER_ADMISSION)
        return_code = isolated_supervisor.main(
            [
                "--result-fd",
                str(result_write_fd),
                "--control-fd",
                str(high_control_read_fd),
                "--settlement-fd",
                str(supervisor_settlement_fd),
                "--worker-module",
                "cayu.testing_isolated_tool_worker",
                "--term-grace-seconds",
                "0",
                "--kill-grace-seconds",
                "0.1",
            ]
        )
        assert settlement_proof_owner.require_after_exit() is False
        settlement_ack = isolated_supervisor._SETTLEMENT_ACK_COMPLETED
    finally:
        for descriptor in (
            result_read_fd,
            result_write_fd,
            high_control_read_fd,
            control_write_fd,
            supervisor_settlement_fd,
        ):
            with suppress(OSError):
                os.close(descriptor)
        settlement_proof_owner.close_best_effort()

    assert high_control_read_fd >= 1024
    assert return_code == 0
    assert settled == [SpawnedWorker.pid]
    assert settlement_ack == isolated_supervisor._SETTLEMENT_ACK_COMPLETED


def test_supervisor_stops_signalling_worker_group_after_leader_is_reaped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_children = iter(((456,), ()))
    group_signals: list[tuple[int, signal.Signals]] = []
    child_signals: list[tuple[int, signal.Signals]] = []

    monkeypatch.setattr(
        process_tree,
        "reap_exited",
        lambda **kwargs: kwargs["worker_status"],
    )
    monkeypatch.setattr(process_tree, "direct_children", lambda: next(observed_children))
    monkeypatch.setattr(
        process_tree,
        "signal_group",
        lambda process_group_id, selected_signal: group_signals.append(
            (process_group_id, selected_signal)
        ),
    )
    monkeypatch.setattr(
        process_tree,
        "signal_pid",
        lambda child_pid, selected_signal: child_signals.append((child_pid, selected_signal)),
    )
    monkeypatch.setattr(process_tree.time, "sleep", lambda _seconds: None)

    process_tree.settle_owned_children(
        worker_process_group_id=123,
        worker_status=0,
        term_grace_seconds=0.1,
        kill_grace_seconds=0.1,
    )

    assert group_signals == []
    assert child_signals == [(456, signal.SIGTERM)]


def test_parent_uses_exact_control_channel_after_supervisor_wait_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        control_read_fd, control_owner = isolated_process._SupervisorControlOwner.create()
        process = cast(
            "asyncio.subprocess.Process",
            type("ObservedProcess", (), {"pid": 123, "returncode": None})(),
        )
        wait_task = asyncio.create_task(asyncio.sleep(0, result=0))
        await wait_task
        monkeypatch.setattr(
            isolated_process.os,
            "killpg",
            lambda *_args: pytest.fail("the parent must not signal a numeric process group"),
        )
        try:
            await isolated_process._settle_owned_supervisor(
                process,
                wait_task,
                control_owner=control_owner,
                settlement_proof_owner=_supervisor_settlement_proof(),
                term_grace_seconds=0.1,
                kill_grace_seconds=0.1,
            )
            assert os.read(control_read_fd, 1) == b""
        finally:
            os.close(control_read_fd)

    asyncio.run(scenario())


def test_parent_rejects_valid_terminal_result_when_supervisor_reports_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        owner = isolated_process._IsolatedToolProcessOwner(
            tool=_tool(),
            request_bytes=b"{}",
            request_sha256="sha256:" + "a" * 64,
        )
        process = cast(
            "asyncio.subprocess.Process",
            type("FailedSupervisor", (), {"pid": 123, "returncode": 70})(),
        )
        wait_task = asyncio.create_task(asyncio.sleep(0, result=70))
        await wait_task

        async def prepared_spawn(*, deadline: float) -> None:
            del deadline
            owner._process = process
            owner._wait_task = wait_task
            owner._settlement_proof_owner = _supervisor_settlement_proof(supervisor_failed=True)

        async def valid_terminal(*, deadline: float) -> ToolResult:
            del deadline
            return ToolResult(content="apparently successful")

        monkeypatch.setattr(owner, "_spawn", prepared_spawn)
        monkeypatch.setattr(owner, "_exchange", valid_terminal)

        with pytest.raises(IsolatedToolFailure) as caught:
            await owner.run()
        assert caught.value.code == "supervisor_failed"

    asyncio.run(scenario())


def test_parent_preserves_primary_failure_when_supervisor_also_reports_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        owner = isolated_process._IsolatedToolProcessOwner(
            tool=_tool(),
            request_bytes=b"{}",
            request_sha256="sha256:" + "a" * 64,
        )
        process = cast(
            "asyncio.subprocess.Process",
            type("FailedSupervisor", (), {"pid": 123, "returncode": 70})(),
        )
        wait_task = asyncio.create_task(asyncio.sleep(0, result=70))
        await wait_task

        async def prepared_spawn(*, deadline: float) -> None:
            del deadline
            owner._process = process
            owner._wait_task = wait_task
            owner._settlement_proof_owner = _supervisor_settlement_proof(supervisor_failed=True)

        primary = IsolatedToolInvalidOutput("response_invalid")

        async def invalid_terminal(*, deadline: float) -> ToolResult:
            del deadline
            raise primary

        monkeypatch.setattr(owner, "_spawn", prepared_spawn)
        monkeypatch.setattr(owner, "_exchange", invalid_terminal)

        with pytest.raises(IsolatedToolFailure) as caught:
            await owner.run()
        assert caught.value.code == "supervisor_failed"
        assert caught.value.__cause__ is primary

    asyncio.run(scenario())


def test_parent_preserves_post_terminal_stream_failures_with_supervisor_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        owner = isolated_process._IsolatedToolProcessOwner(
            tool=_tool(),
            request_bytes=b"{}",
            request_sha256="sha256:" + "a" * 64,
        )
        process = cast(
            "asyncio.subprocess.Process",
            type("FailedSupervisor", (), {"pid": 123, "returncode": 70})(),
        )
        wait_task = asyncio.create_task(asyncio.sleep(0, result=70))
        await wait_task
        terminal_failure = IsolatedToolInvalidOutput("response_invalid")
        diagnostic_failure = IsolatedToolFailure("stdout_exceeded")

        async def prepared_spawn(*, deadline: float) -> None:
            del deadline
            owner._process = process
            owner._wait_task = wait_task
            owner._settlement_proof_owner = _supervisor_settlement_proof(supervisor_failed=True)

            async def fail_diagnostic() -> None:
                raise diagnostic_failure

            diagnostic_task = asyncio.create_task(
                fail_diagnostic(),
                name="cayu-test-failed-diagnostic",
            )
            await asyncio.gather(diagnostic_task, return_exceptions=True)
            owner._diagnostic_tasks.add(diagnostic_task)

        async def valid_terminal(*, deadline: float) -> ToolResult:
            del deadline
            return ToolResult(content="apparently successful")

        async def failed_trailing_frame() -> IsolatedToolFailure:
            return terminal_failure

        monkeypatch.setattr(owner, "_spawn", prepared_spawn)
        monkeypatch.setattr(owner, "_exchange", valid_terminal)
        monkeypatch.setattr(owner, "_settle_terminal_reader", failed_trailing_frame)

        with pytest.raises(IsolatedToolFailure) as caught:
            await owner.run()

        assert caught.value.code == "supervisor_failed"
        evidence = caught.value.__cause__
        assert isinstance(evidence, ExceptionGroup)
        assert evidence.exceptions == (terminal_failure, diagnostic_failure)

    asyncio.run(scenario())


def test_parent_accepts_valid_terminal_result_when_worker_status_is_nonzero_but_supervisor_is_healthy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        owner = isolated_process._IsolatedToolProcessOwner(
            tool=_tool(),
            request_bytes=b"{}",
            request_sha256="sha256:" + "a" * 64,
        )
        process = cast(
            "asyncio.subprocess.Process",
            type("FailedWorker", (), {"pid": 123, "returncode": 70})(),
        )
        wait_task = asyncio.create_task(asyncio.sleep(0, result=70))
        await wait_task

        async def prepared_spawn(*, deadline: float) -> None:
            del deadline
            owner._process = process
            owner._wait_task = wait_task
            owner._settlement_proof_owner = _supervisor_settlement_proof()

        expected = ToolResult(content="authenticated terminal result")

        async def valid_terminal(*, deadline: float) -> ToolResult:
            del deadline
            return expected

        monkeypatch.setattr(owner, "_spawn", prepared_spawn)
        monkeypatch.setattr(owner, "_exchange", valid_terminal)

        assert await owner.run() == expected

    asyncio.run(scenario())


def test_parent_control_channel_closes_before_delayed_wait_notification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        control_read_fd, control_owner = isolated_process._SupervisorControlOwner.create()
        process = cast(
            "asyncio.subprocess.Process",
            type("ReapedProcess", (), {"pid": 123, "returncode": None})(),
        )
        wait_task = asyncio.create_task(asyncio.sleep(10, result=0))

        monkeypatch.setattr(
            isolated_process.os,
            "killpg",
            lambda *_args: pytest.fail("the parent must not signal a reused process group"),
        )

        async def delayed_notification(
            *_args: Any,
            **_kwargs: Any,
        ) -> isolated_process._SupervisorSettlement:
            assert os.read(control_read_fd, 1) == b""
            return isolated_process._SupervisorSettlement(0, False)

        monkeypatch.setattr(isolated_process, "_wait_for_supervisor", delayed_notification)
        proof_checks = 0

        def prove_after_wait(
            *_args: Any,
            **_kwargs: Any,
        ) -> isolated_process._SupervisorSettlement | None:
            nonlocal proof_checks
            proof_checks += 1
            return isolated_process._SupervisorSettlement(0, False) if proof_checks > 1 else None

        monkeypatch.setattr(
            isolated_process,
            "_completed_process_wait_settlement",
            prove_after_wait,
        )
        try:
            await isolated_process._settle_owned_supervisor(
                process,
                wait_task,
                control_owner=control_owner,
                settlement_proof_owner=_supervisor_settlement_proof(),
                term_grace_seconds=0.1,
                kill_grace_seconds=0.1,
            )
        finally:
            wait_task.cancel()
            await asyncio.gather(wait_task, return_exceptions=True)
            os.close(control_read_fd)

    asyncio.run(scenario())


def test_late_spawn_stops_signalling_when_spawned_supervisor_is_already_reaped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ReapedProcess:
        pid = 123
        returncode = 0
        stdin = None
        stdout = None
        stderr = None

        async def wait(self) -> int:
            return 0

    async def scenario() -> None:
        process = cast("asyncio.subprocess.Process", ReapedProcess())
        spawn_task = asyncio.create_task(asyncio.sleep(0, result=process))
        await spawn_task
        result_read_fd, result_write_fd = os.pipe()
        control_read_fd, control_owner = isolated_process._SupervisorControlOwner.create()
        supervisor_control_read_fd = os.dup(control_read_fd)
        result_write_owner = isolated_process._FileDescriptorOwner.adopt(
            result_write_fd,
            mode="wb",
        )
        control_read_owner = isolated_process._FileDescriptorOwner.adopt(
            control_read_fd,
            mode="rb",
        )
        monkeypatch.setattr(
            isolated_process.os,
            "killpg",
            lambda *_args: pytest.fail("late cleanup must not signal a numeric process group"),
        )
        try:
            await isolated_process._settle_late_spawn(
                spawn_task,
                _tool().limits,
                parent_result_write_owner=result_write_owner,
                parent_control_read_owner=control_read_owner,
                parent_control_owner=control_owner,
                settlement_proof_owner=_supervisor_settlement_proof(),
            )
            assert os.read(supervisor_control_read_fd, 1) == b""
        finally:
            os.close(result_read_fd)
            os.close(supervisor_control_read_fd)

    asyncio.run(scenario())


def test_late_spawn_owner_preserves_failed_supervisor_health_after_tree_settlement() -> None:
    class ReapedProcess:
        pid = 123
        returncode = 70
        stdin = None
        stdout = None
        stderr = None

        async def wait(self) -> int:
            return 70

    async def scenario() -> None:
        process = cast("asyncio.subprocess.Process", ReapedProcess())
        spawn_task = asyncio.create_task(asyncio.sleep(0, result=process))
        await spawn_task
        owner = isolated_process._LateSpawnSettlementOwner(
            spawn_task=spawn_task,
            limits=_tool().limits,
            parent_result_write_owner=None,
            parent_control_read_owner=None,
            parent_control_owner=None,
            settlement_proof_owner=_supervisor_settlement_proof(supervisor_failed=True),
        )

        for _attempt in range(2):
            with pytest.raises(IsolatedToolFailure) as caught:
                await owner.settle()
            assert caught.value.code == "supervisor_failed"
            assert owner.settled is True

        process_owner = isolated_process._IsolatedToolProcessOwner(
            tool=_tool(),
            request_bytes=b"{}",
            request_sha256="sha256:" + "a" * 64,
        )
        process_owner._late_spawn_settlement_owner = owner
        adopted_failure = await process_owner._adopt_pending_spawn_for_cleanup()
        assert adopted_failure is not None
        assert adopted_failure.code == "supervisor_failed"
        assert process_owner._late_spawn_settlement_owner is None

    asyncio.run(scenario())


def test_parent_does_not_treat_cancelled_supervisor_wait_as_cleanup_proof() -> None:
    async def scenario() -> None:
        process = cast(
            "asyncio.subprocess.Process",
            type("ObservedProcess", (), {"pid": 123, "returncode": 0})(),
        )
        wait_task = asyncio.create_task(asyncio.sleep(10))
        wait_task.cancel()
        await asyncio.gather(wait_task, return_exceptions=True)

        with pytest.raises(
            isolated_process.IsolatedToolCleanupUnproven,
            match="process_wait_cancelled",
        ):
            await isolated_process._settle_owned_supervisor(
                process,
                wait_task,
                control_owner=None,
                settlement_proof_owner=_supervisor_settlement_proof(),
                term_grace_seconds=0.1,
                kill_grace_seconds=0.1,
            )

    asyncio.run(scenario())


def test_parent_does_not_treat_failed_supervisor_wait_as_cleanup_proof() -> None:
    async def fail_wait() -> int:
        raise RuntimeError("wait transport failed")

    async def scenario() -> None:
        process = cast(
            "asyncio.subprocess.Process",
            type("ObservedProcess", (), {"pid": 123, "returncode": 0})(),
        )
        wait_task = asyncio.create_task(fail_wait())
        await asyncio.gather(wait_task, return_exceptions=True)

        with pytest.raises(
            isolated_process.IsolatedToolCleanupUnproven,
            match="process_wait_failed",
        ):
            await isolated_process._settle_owned_supervisor(
                process,
                wait_task,
                control_owner=None,
                settlement_proof_owner=_supervisor_settlement_proof(),
                term_grace_seconds=0.1,
                kill_grace_seconds=0.1,
            )

    asyncio.run(scenario())


def test_parent_rejects_conflicting_supervisor_wait_evidence() -> None:
    async def scenario() -> None:
        process = cast(
            "asyncio.subprocess.Process",
            type("ObservedProcess", (), {"pid": 123, "returncode": 1})(),
        )
        wait_task = asyncio.create_task(asyncio.sleep(0, result=0))
        await wait_task

        with pytest.raises(
            isolated_process.IsolatedToolCleanupUnproven,
            match="process_wait_result_conflict",
        ):
            await isolated_process._settle_owned_supervisor(
                process,
                wait_task,
                control_owner=None,
                settlement_proof_owner=_supervisor_settlement_proof(),
                term_grace_seconds=0.1,
                kill_grace_seconds=0.1,
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("acknowledgement", [b"", b"\x02", b"\x01extra"])
def test_parent_requires_exact_post_reaping_acknowledgement_after_supervisor_exit(
    acknowledgement: bytes,
) -> None:
    async def scenario() -> None:
        process = cast(
            "asyncio.subprocess.Process",
            type("KilledSupervisor", (), {"pid": 123, "returncode": -signal.SIGKILL})(),
        )
        wait_task = asyncio.create_task(asyncio.sleep(0, result=-signal.SIGKILL))
        await wait_task
        settlement_proof_owner = isolated_process._SupervisorSettlementProofOwner.create()
        os.pwrite(settlement_proof_owner.descriptor, acknowledgement, 0)

        with pytest.raises(
            isolated_process.IsolatedToolCleanupUnproven,
            match="supervisor_settlement_ack_missing",
        ):
            await isolated_process._settle_owned_supervisor(
                process,
                wait_task,
                control_owner=None,
                settlement_proof_owner=settlement_proof_owner,
                term_grace_seconds=0.1,
                kill_grace_seconds=0.1,
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("signal_type", [KeyboardInterrupt, SystemExit, GeneratorExit])
def test_settlement_acknowledgement_remains_replayable_after_process_control(
    monkeypatch: pytest.MonkeyPatch,
    signal_type: type[BaseException],
) -> None:
    settlement_proof_owner = _supervisor_settlement_proof()
    original_pread = os.pread
    interrupted = False

    def interrupt_after_read(descriptor: int, length: int, offset: int) -> bytes:
        nonlocal interrupted
        acknowledgement = original_pread(descriptor, length, offset)
        if not interrupted:
            interrupted = True
            raise signal_type("settlement acknowledgement interrupted")
        return acknowledgement

    monkeypatch.setattr(isolated_process.os, "pread", interrupt_after_read)
    with pytest.raises(signal_type, match="settlement acknowledgement interrupted"):
        settlement_proof_owner.require_after_exit()

    settlement_proof_owner.require_after_exit()
    assert interrupted is True


@pytest.mark.parametrize("signal_type", [KeyboardInterrupt, SystemExit, GeneratorExit])
def test_cleanup_retry_retains_exact_control_owner_across_process_control(
    monkeypatch: pytest.MonkeyPatch,
    signal_type: type[BaseException],
) -> None:
    async def scenario() -> None:
        control_read_fd, control_owner = isolated_process._SupervisorControlOwner.create()
        process = cast(
            "asyncio.subprocess.Process",
            type("ReapedProcess", (), {"pid": 123, "returncode": 0})(),
        )
        wait_task = asyncio.create_task(asyncio.sleep(0, result=0))
        await wait_task
        owner = isolated_process._IsolatedToolProcessOwner(
            tool=_tool(),
            request_bytes=b"{}",
            request_sha256="sha256:" + "a" * 64,
        )
        owner._process = process
        owner._wait_task = wait_task
        owner._control_owner = control_owner
        owner._settlement_proof_owner = _supervisor_settlement_proof()
        original_request = isolated_process._SupervisorControlOwner.request_shutdown
        interrupted = False

        def interrupt_once(candidate: Any) -> None:
            nonlocal interrupted
            if candidate is control_owner and not interrupted:
                interrupted = True
                raise signal_type("shutdown-channel transfer interrupted")
            original_request(candidate)

        monkeypatch.setattr(
            isolated_process._SupervisorControlOwner,
            "request_shutdown",
            interrupt_once,
        )
        try:
            with pytest.raises(signal_type, match="shutdown-channel transfer interrupted"):
                await owner._cleanup_impl()
            assert owner._control_owner is control_owner
            assert control_owner._stream.closed is False

            await owner._cleanup_impl()
            assert owner._control_owner is None
            assert control_owner._stream.closed is True
            assert os.read(control_read_fd, 1) == b""
        finally:
            control_owner.close_best_effort()
            os.close(control_read_fd)

    asyncio.run(scenario())


@pytest.mark.parametrize("signal_type", [KeyboardInterrupt, SystemExit, GeneratorExit])
def test_cleanup_retry_retains_settlement_proof_until_process_state_is_retired(
    monkeypatch: pytest.MonkeyPatch,
    signal_type: type[BaseException],
) -> None:
    async def scenario() -> None:
        process = cast(
            "asyncio.subprocess.Process",
            type("ReapedProcess", (), {"pid": 123, "returncode": 0})(),
        )
        wait_task = asyncio.create_task(asyncio.sleep(0, result=0))
        await wait_task
        owner = isolated_process._IsolatedToolProcessOwner(
            tool=_tool(),
            request_bytes=b"{}",
            request_sha256="sha256:" + "a" * 64,
        )
        proof_owner = _supervisor_settlement_proof()
        owner._process = process
        owner._wait_task = wait_task
        owner._settlement_proof_owner = proof_owner
        original_require = proof_owner.require_after_exit
        interrupted = False

        def interrupt_after_proof() -> None:
            nonlocal interrupted
            original_require()
            if not interrupted:
                interrupted = True
                raise signal_type("post-settlement retirement interrupted")

        monkeypatch.setattr(proof_owner, "require_after_exit", interrupt_after_proof)

        with pytest.raises(signal_type, match="post-settlement retirement interrupted"):
            await owner._cleanup_impl()
        assert owner._process is process
        assert owner._wait_task is wait_task
        assert owner._settlement_proof_owner is proof_owner

        await owner._cleanup_impl()
        assert owner._process is None
        assert owner._wait_task is None
        assert owner._settlement_proof_owner is None

    asyncio.run(scenario())


@pytest.mark.parametrize("signal_type", [KeyboardInterrupt, SystemExit, GeneratorExit])
def test_late_spawn_retry_retains_exact_control_owner_across_process_control(
    monkeypatch: pytest.MonkeyPatch,
    signal_type: type[BaseException],
) -> None:
    class ReapedProcess:
        pid = 123
        returncode = 0
        stdin = None
        stdout = None
        stderr = None

        async def wait(self) -> int:
            return 0

    async def scenario() -> None:
        process = cast("asyncio.subprocess.Process", ReapedProcess())
        spawn_task = asyncio.create_task(asyncio.sleep(0, result=process))
        await spawn_task
        result_read_fd, result_write_fd = os.pipe()
        control_read_fd, control_owner = isolated_process._SupervisorControlOwner.create()
        supervisor_control_read_fd = os.dup(control_read_fd)
        result_write_owner = isolated_process._FileDescriptorOwner.adopt(
            result_write_fd,
            mode="wb",
        )
        control_read_owner = isolated_process._FileDescriptorOwner.adopt(
            control_read_fd,
            mode="rb",
        )
        settlement_proof_owner = _supervisor_settlement_proof()
        original_request = isolated_process._SupervisorControlOwner.request_shutdown
        interrupted = False

        def interrupt_once(candidate: Any) -> None:
            nonlocal interrupted
            if candidate is control_owner and not interrupted:
                interrupted = True
                raise signal_type("late shutdown-channel transfer interrupted")
            original_request(candidate)

        monkeypatch.setattr(
            isolated_process._SupervisorControlOwner,
            "request_shutdown",
            interrupt_once,
        )
        try:
            with pytest.raises(
                signal_type,
                match="late shutdown-channel transfer interrupted",
            ):
                await isolated_process._settle_late_spawn(
                    spawn_task,
                    _tool().limits,
                    parent_result_write_owner=result_write_owner,
                    parent_control_read_owner=control_read_owner,
                    parent_control_owner=control_owner,
                    settlement_proof_owner=settlement_proof_owner,
                )
            assert control_owner._stream.closed is False

            await isolated_process._settle_late_spawn(
                spawn_task,
                _tool().limits,
                parent_result_write_owner=result_write_owner,
                parent_control_read_owner=control_read_owner,
                parent_control_owner=control_owner,
                settlement_proof_owner=settlement_proof_owner,
            )
            assert control_owner._stream.closed is True
            assert os.read(supervisor_control_read_fd, 1) == b""
        finally:
            control_owner.close_best_effort()
            for descriptor in (
                result_read_fd,
                result_write_fd,
                control_read_fd,
                supervisor_control_read_fd,
            ):
                with suppress(OSError):
                    os.close(descriptor)

    asyncio.run(scenario())


@pytest.mark.parametrize("signal_type", [KeyboardInterrupt, SystemExit, GeneratorExit])
def test_late_spawn_retry_retains_descriptor_owners_across_process_control(
    monkeypatch: pytest.MonkeyPatch,
    signal_type: type[BaseException],
) -> None:
    async def scenario() -> None:
        spawn_task = asyncio.create_task(
            asyncio.sleep(
                0,
                result=cast("asyncio.subprocess.Process", None),
            )
        )
        result_read_fd, result_write_fd = os.pipe()
        control_read_fd, control_write_fd = os.pipe()
        result_write_owner = isolated_process._FileDescriptorOwner.adopt(
            result_write_fd,
            mode="wb",
        )
        control_read_owner = isolated_process._FileDescriptorOwner.adopt(
            control_read_fd,
            mode="rb",
        )
        proof_owner = isolated_process._SupervisorSettlementProofOwner.create()
        owner = isolated_process._LateSpawnSettlementOwner(
            spawn_task=spawn_task,
            limits=_tool().limits,
            parent_result_write_owner=result_write_owner,
            parent_control_read_owner=control_read_owner,
            parent_control_owner=None,
            settlement_proof_owner=proof_owner,
        )
        original_close = isolated_process._FileDescriptorOwner.close_best_effort
        interrupted = False

        def interrupt_after_first_close(candidate: Any) -> None:
            nonlocal interrupted
            original_close(candidate)
            if candidate is result_write_owner and not interrupted:
                interrupted = True
                raise signal_type("descriptor handoff interrupted")

        monkeypatch.setattr(
            isolated_process._FileDescriptorOwner,
            "close_best_effort",
            interrupt_after_first_close,
        )
        try:
            with pytest.raises(signal_type, match="descriptor handoff interrupted"):
                await owner.settle()
            assert owner.settled is False
            assert result_write_owner._stream.closed is True
            assert control_read_owner._stream.closed is False

            await owner.settle()
            assert owner.settled is True
            assert result_write_owner._stream.closed is True
            assert control_read_owner._stream.closed is True
        finally:
            original_close(result_write_owner)
            original_close(control_read_owner)
            proof_owner.close_best_effort()
            for descriptor in (result_read_fd, control_write_fd):
                with suppress(OSError):
                    os.close(descriptor)
            await asyncio.gather(spawn_task, return_exceptions=True)

    asyncio.run(scenario())


def test_manifest_distinguishes_unbounded_and_cooperative_ordinary_tools() -> None:
    class OrdinaryTool(Tool):
        def __init__(self) -> None:
            super().__init__(
                ToolSpec(
                    name="ordinary",
                    input_schema={"type": "object"},
                    effect=ToolEffect.NONE,
                    execution_profile_identity=ExecutionProfileBehaviorIdentity(
                        name="tests:ordinary-tool",
                        behavior_version="1",
                        implementation_version="1",
                    ),
                )
            )

        async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
            del ctx, args
            return ToolResult(content="ordinary")

    observed = []
    descriptor_versions: list[str] = []
    for timeout in (None, 1.0):
        app = CayuApp(
            enable_logging=False,
            config=CayuConfig(tool_execution=ToolExecutionConfig(tool_timeout_seconds=timeout)),
        )
        app.register_agent(
            AgentSpec(name="assistant", model="test-model"),
            tools=[OrdinaryTool()],
        )
        tool_manifest = app.describe().agents[0].tools[0]
        descriptor = app._agents["assistant"].tool_catalogue.descriptors[0]
        descriptor_versions.append(descriptor.version)
        capability = app._agents["assistant"].tool_capabilities[0]
        observed.append(
            (
                tool_manifest.timeout_strength,
                descriptor.execution_contract.timeout_strength,
                capability.execution_contract.timeout_strength,
            )
        )
        assert tool_manifest.execution_boundary == "in_process"
        assert tool_manifest.sandboxed is False

        inconsistent_manifest = tool_manifest.model_dump(mode="python")
        inconsistent_manifest.update(
            {
                "execution_boundary": "posix_process",
                "timeout_strength": "hard_process_deadline",
            }
        )
        with pytest.raises(ValueError, match="manifest evidence is incomplete"):
            type(tool_manifest).model_validate(inconsistent_manifest)

        malformed_identity_manifest = dict(inconsistent_manifest)
        malformed_identity_manifest.update(
            {
                "adapter_identity": {},
                "adapter_configuration_sha256": "sha256:" + "a" * 64,
                "hard_deadline_seconds": 1,
            }
        )
        with pytest.raises(ValueError, match="adapter identity is invalid"):
            type(tool_manifest).model_validate(malformed_identity_manifest)

    assert observed == [
        ("none", "none", "none"),
        (
            "cooperative_in_process",
            "cooperative_in_process",
            "cooperative_in_process",
        ),
    ]
    assert descriptor_versions[0] != descriptor_versions[1]


def test_bounded_json_preflight_rejects_depth_cycles_nodes_and_bytes_before_copy() -> None:
    deep: Any = "leaf"
    for _ in range(70):
        deep = [deep]
    with pytest.raises(DurableValueError) as depth_error:
        copy_bounded_durable_json_value(
            deep,
            "payload",
            max_bytes=10_000,
            max_nodes=1_000,
            max_nesting=64,
        )
    assert depth_error.value.code == "nesting_too_deep"

    cyclic: list[Any] = []
    cyclic.append(cyclic)
    with pytest.raises(DurableValueError) as cycle_error:
        copy_bounded_durable_json_value(
            cyclic,
            "payload",
            max_bytes=10_000,
            max_nodes=1_000,
        )
    assert cycle_error.value.code == "circular_reference"

    with pytest.raises(DurableValueError) as node_error:
        copy_bounded_durable_json_value(
            [None, None],
            "payload",
            max_bytes=10,
            max_nodes=2,
        )
    assert node_error.value.code == "too_many_json_nodes"

    assert copy_bounded_durable_json_value(
        {"a": "b"},
        "payload",
        max_bytes=9,
        max_nodes=3,
    ) == {"a": "b"}
    with pytest.raises(DurableValueError) as size_error:
        copy_bounded_durable_json_value(
            {"a": "b"},
            "payload",
            max_bytes=8,
            max_nodes=3,
        )
    assert size_error.value.code == "json_value_too_large"


def test_protocol_rejects_noncanonical_trailing_and_identity_mismatched_frames() -> None:
    tool = _tool()
    envelope, encoded = build_isolated_tool_request(
        session_id="session",
        authority={
            "parent_task_id": None,
            "parent_run_epoch": 0,
            "model_step_id": "step",
            "model_attempt_id": "attempt",
            "tool_round_id": "round",
            "tool_call_id": "call",
            "tool_name": "isolated_fixture",
            "idempotency_key": "key",
            "effective_arguments_sha256": "a" * 64,
            "execution_profile_fingerprint": "b" * 64,
            "environment_allocation_fingerprint": None,
        },
        factory=tool.factory,
        limits=tool.limits,
        factory_config=tool.factory_config_copy(),
        arguments={"text": "hello"},
        context=ProcessIsolatedToolContext(),
        environment=tool.environment_copy(),
    )
    assert decode_isolated_tool_request(encoded) == envelope
    with pytest.raises(IsolatedToolProtocolError):
        decode_isolated_tool_request(encoded + b"\n")
    tampered_request = encoded.replace(
        b'"tool_name":"isolated_fixture"', b'"tool_name":"foreign_fixture"'
    )
    with pytest.raises(IsolatedToolProtocolError):
        decode_isolated_tool_request(tampered_request)

    response = encode_isolated_tool_success(
        request_sha256=envelope.request_sha256,
        result=ToolResult(content="ok"),
        max_bytes=tool.limits.max_response_bytes,
    )
    assert decode_isolated_tool_response(
        response,
        expected_request_sha256=envelope.request_sha256,
        max_bytes=tool.limits.max_response_bytes,
    ) == ToolResult(content="ok")
    with pytest.raises(IsolatedToolProtocolError):
        decode_isolated_tool_response(
            response,
            expected_request_sha256="sha256:" + "0" * 64,
            max_bytes=tool.limits.max_response_bytes,
        )
    with pytest.raises(IsolatedToolProtocolError):
        decode_isolated_tool_response(
            response + response,
            expected_request_sha256=envelope.request_sha256,
            max_bytes=tool.limits.max_response_bytes * 2,
        )
    with pytest.raises(IsolatedToolProtocolError):
        decode_isolated_tool_response(
            b"\xff",
            expected_request_sha256=envelope.request_sha256,
            max_bytes=tool.limits.max_response_bytes,
        )


def test_deep_child_response_is_rejected_before_recursive_model_reconstruction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deep: Any = "leaf"
    for _ in range(130):
        deep = [deep]
    encoded = json.dumps(
        {
            "protocol": "cayu.isolated-tool",
            "version": 1,
            "request_sha256": "sha256:" + "a" * 64,
            "status": "ok",
            "result": {
                "content": "untrusted",
                "structured": deep,
                "artifacts": [],
                "is_error": False,
            },
            "error_code": None,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    reconstruction_called = False

    def forbidden_reconstruction(*_args, **_kwargs):
        nonlocal reconstruction_called
        reconstruction_called = True
        raise AssertionError("recursive reconstruction must follow bounded preflight")

    monkeypatch.setattr(
        IsolatedToolTerminalEnvelope,
        "model_validate",
        forbidden_reconstruction,
    )

    with pytest.raises(IsolatedToolProtocolError) as caught:
        decode_isolated_tool_response(
            encoded,
            expected_request_sha256="sha256:" + "a" * 64,
            max_bytes=1 << 20,
        )

    assert caught.value.code == "response_invalid"
    assert reconstruction_called is False


@pytest.mark.process
def test_real_process_success_uses_only_projected_context_and_declared_environment() -> None:
    result = asyncio.run(_execute(_tool()))

    assert result.content == "hello"
    assert result.structured == {
        "session_id": "isolated-session",
        "environment_marker": "declared",
    }

    environment_result = asyncio.run(_execute(_tool(mode="environment")))
    assert environment_result.structured == {
        "environment": {
            "CAYU_TEST_MARKER": "declared",
            "LC_ALL": "C",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
        }
    }

    descriptor_result = asyncio.run(_execute(_tool(mode="file_descriptors")))
    opened = descriptor_result.structured["file_descriptors"]
    assert opened[:3] == [0, 1, 2]
    assert len(opened) == 4


@pytest.mark.process
def test_real_process_file_descriptor_probe_reports_passed_descriptor_above_256(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fcntl
    import resource

    soft_limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft_limit != resource.RLIM_INFINITY and soft_limit <= 300:
        pytest.skip("RLIMIT_NOFILE soft limit is too low to allocate a descriptor above 256")

    passed_descriptors: list[int] = []

    @classmethod
    def create_high_writer_pipe(
        cls: type[isolated_process._FileDescriptorOwner],
    ) -> tuple[int, isolated_process._FileDescriptorOwner]:
        read_descriptor, write_descriptor = os.pipe()
        try:
            high_write_descriptor = fcntl.fcntl(write_descriptor, fcntl.F_DUPFD_CLOEXEC, 300)
        except BaseException:
            with suppress(OSError):
                os.close(read_descriptor)
            with suppress(OSError):
                os.close(write_descriptor)
            raise
        os.close(write_descriptor)
        passed_descriptors.append(high_write_descriptor)
        try:
            return read_descriptor, cls.adopt(high_write_descriptor, mode="wb")
        except BaseException:
            with suppress(OSError):
                os.close(read_descriptor)
            raise

    monkeypatch.setattr(
        isolated_process._FileDescriptorOwner,
        "create_pipe_with_owned_writer",
        create_high_writer_pipe,
    )

    descriptor_result = asyncio.run(_execute(_tool(mode="file_descriptors")))
    assert len(passed_descriptors) == 1
    assert passed_descriptors[0] > 256
    assert descriptor_result.structured["file_descriptors"] == [0, 1, 2, passed_descriptors[0]]


def test_file_descriptor_probe_fallback_scans_up_to_soft_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fcntl
    import resource

    soft_limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft_limit != resource.RLIM_INFINITY and soft_limit <= 300:
        pytest.skip("RLIMIT_NOFILE soft limit is too low to allocate a descriptor above 256")

    def missing_fd_dir(_path: str) -> list[str]:
        raise FileNotFoundError("no descriptor directory")

    monkeypatch.setattr(os, "listdir", missing_fd_dir)
    read_fd, write_fd = os.pipe()
    high_fd: int | None = None
    try:
        high_fd = fcntl.fcntl(write_fd, fcntl.F_DUPFD_CLOEXEC, 300)
        opened = _list_open_file_descriptors()
        assert high_fd > 256
        assert high_fd in opened
    finally:
        if high_fd is not None:
            with suppress(OSError):
                os.close(high_fd)
        with suppress(OSError):
            os.close(read_fd)
        with suppress(OSError):
            os.close(write_fd)


@pytest.mark.process
def test_real_process_accepts_zero_term_grace() -> None:
    app = _public_app(_tool(term_grace_seconds=0))
    events = asyncio.run(_run_public(app, session_id="zero-term-grace"))
    completed = next(event for event in events if event.type is EventType.TOOL_CALL_COMPLETED)

    assert completed.payload["result"]["content"] == "public hello"
    assert events[-1].type is EventType.SESSION_COMPLETED


@pytest.mark.process
@pytest.mark.parametrize(
    ("mode", "expected_exception", "expected_code"),
    [
        ("exception", IsolatedToolFailure, "child_child_exception"),
        ("invalid_result", IsolatedToolFailure, "child_invalid_result"),
        ("crash", IsolatedToolFailure, "child_exited_without_terminal_output"),
        ("signal", IsolatedToolFailure, "child_signaled"),
    ],
)
def test_real_process_child_failures_are_typed_and_bounded(
    mode: str,
    expected_exception: type[BaseException],
    expected_code: str,
) -> None:
    with pytest.raises(expected_exception) as caught:
        asyncio.run(_execute(_tool(mode=mode)))

    # EOF and the supervisor's exit notification are independent observations.
    # Under load EOF can win the bounded exit-status wait; both outcomes must
    # remain typed failures without exposing the child's exception text.
    expected_codes = {expected_code}
    if mode in {"crash", "signal"}:
        expected_codes.add("missing_terminal_output")
    assert getattr(caught.value, "code", None) in expected_codes
    assert "isolated failure" not in str(caught.value)
    message, _stderr_tail = isolated_process.isolated_failure_text(caught.value)
    # The child's own exception text travels beside the failure, never inside it.
    assert message == ("RuntimeError: isolated failure" if mode == "exception" else None)


@pytest.mark.process
def test_real_child_rejects_a_loaded_factory_with_conflicting_identity() -> None:
    with pytest.raises(IsolatedToolFailure) as caught:
        asyncio.run(
            _execute(
                _tool(
                    factory=_factory_ref(implementation_version="different"),
                )
            )
        )

    assert caught.value.code == "child_factory_identity_mismatch"


def test_request_stdin_can_finish_closing_after_the_cleanup_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        now = loop.time()
        monkeypatch.setattr(loop, "time", lambda: now)

        async def delayed_close() -> None:
            nonlocal now
            closed = asyncio.Event()
            loop.call_later(1, closed.set)
            now += 1
            await closed.wait()

        writer = Mock(spec=asyncio.StreamWriter)
        writer.wait_closed.side_effect = delayed_close
        async with asyncio.timeout(10):
            await isolated_process._write_request(writer, b"{}")
        writer.close.assert_called_once_with()
        writer.wait_closed.assert_awaited_once()

    asyncio.run(scenario())


@pytest.mark.process
@pytest.mark.parametrize(
    ("mode", "limit_name", "expected_code"),
    [
        ("stdout", "max_stdout_bytes", "stdout_too_large"),
        ("stderr", "max_stderr_bytes", "stderr_too_large"),
    ],
)
def test_real_process_diagnostic_overflow_is_bounded(
    mode: str,
    limit_name: str,
    expected_code: str,
) -> None:
    with pytest.raises(IsolatedToolFailure) as caught:
        asyncio.run(
            _execute(
                _tool(
                    mode=mode,
                    deadline_seconds=10,
                    factory_config={"bytes": 4096},
                    **{limit_name: 128},
                )
            )
        )

    assert caught.value.code == expected_code


@pytest.mark.process
def test_terminal_response_cannot_race_past_buffered_stdout_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        isolated_process,
        "_WORKER_MODULE",
        "cayu.testing.isolated_worker_faults",
    )

    with pytest.raises(IsolatedToolFailure) as caught:
        asyncio.run(
            _execute(
                _tool(
                    mode="buffered_stdout_overflow",
                    deadline_seconds=10,
                    max_stdout_bytes=128,
                )
            )
        )

    assert caught.value.code == "stdout_too_large"


@pytest.mark.process
@pytest.mark.parametrize(
    ("mode", "expected_code"),
    [
        ("malformed_wire", "response_invalid"),
        ("multiple_wire", "response_invalid"),
        ("oversized_wire", "response_too_large"),
    ],
)
def test_real_malformed_child_protocol_is_typed_and_bounded(
    mode: str,
    expected_code: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        isolated_process,
        "_WORKER_MODULE",
        "cayu.testing.isolated_worker_faults",
    )

    with pytest.raises(IsolatedToolInvalidOutput) as caught:
        asyncio.run(
            _execute(
                _tool(
                    mode=mode,
                    deadline_seconds=10,
                    max_response_bytes=1024,
                )
            )
        )

    assert caught.value.code == expected_code


@pytest.mark.process
def test_malformed_child_output_is_detached_from_every_diagnostic_channel(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    canary = "ISOLATED_WIRE_SECRET_CANARY"
    monkeypatch.setattr(
        isolated_process,
        "_WORKER_MODULE",
        "cayu.testing.isolated_worker_faults",
    )
    tool = _tool(mode="secret_invalid_wire", deadline_seconds=10)
    arguments = {"text": "hello"}

    with (
        warnings.catch_warnings(record=True) as captured_warnings,
        pytest.raises(IsolatedToolInvalidOutput) as caught,
    ):
        asyncio.run(
            execute_process_isolated_tool(
                tool=tool,
                context=_context(arguments),
                arguments=arguments,
                registered_schema=_SCHEMA,
                redactor=SecretRedactor(canary),
            )
        )

    captured_output = capsys.readouterr()
    diagnostic_values = [
        str(caught.value),
        repr(caught.value),
        caplog.text,
        captured_output.out,
        captured_output.err,
        *(str(item.message) for item in captured_warnings),
    ]
    current: BaseException | None = caught.value
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        diagnostic_values.extend((str(current), repr(current), repr(current.args)))
        traceback = current.__traceback__
        while traceback is not None:
            if "/src/cayu/" in traceback.tb_frame.f_code.co_filename:
                diagnostic_values.extend(
                    repr(value) for value in traceback.tb_frame.f_locals.values()
                )
            traceback = traceback.tb_next
        current = current.__cause__ or current.__context__

    assert canary not in "\n".join(diagnostic_values)


@pytest.mark.process
def test_real_gil_holding_child_is_killed_by_the_hard_wall_deadline(tmp_path: Path) -> None:
    async def scenario(started_path: Path) -> None:
        await _execute(
            _tool(
                mode="gil_block",
                deadline_seconds=8,
                factory_config={"seconds": 30, "started_path": str(started_path)},
            )
        )

    started_path = tmp_path / "started"
    started = time.monotonic()
    try:
        with pytest.raises(IsolatedToolDeadlineExceeded):
            asyncio.run(scenario(started_path))
        assert started_path.read_text(encoding="utf-8") == "started"
    finally:
        started_path.unlink(missing_ok=True)

    assert time.monotonic() - started < 10
    assert asyncio.run(_execute(_tool())).content == "hello"


@pytest.mark.process
def test_real_caller_cancellation_kills_the_child_and_remains_cancellation(
    tmp_path: Path,
) -> None:
    async def scenario(started_path: Path) -> tuple[int, bool]:
        task = asyncio.create_task(
            _execute(
                _tool(
                    mode="ignore_term",
                    deadline_seconds=10,
                    factory_config={"seconds": 30, "started_path": str(started_path)},
                )
            )
        )
        async with asyncio.timeout(8):
            while not started_path.exists():
                await asyncio.sleep(0.01)
        task.cancel("caller-stop")
        cancelling = task.cancelling()
        with pytest.raises(asyncio.CancelledError, match="caller-stop"):
            await task
        return cancelling, task.cancelled()

    cancelling, cancelled = asyncio.run(scenario(tmp_path / "started"))

    assert cancelling == 1
    assert cancelled is True


def test_ordinary_tool_cannot_attach_a_secret_cause_to_caller_cancellation(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    canary = "TOOL_CANCELLATION_CAUSE_SECRET_CANARY"

    class CauseReplacingTool(Tool):
        def __init__(self, started: asyncio.Event) -> None:
            super().__init__(ToolSpec(name="cause_replacing", input_schema={"type": "object"}))
            self.started = started

        async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
            del ctx, args
            self.started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                raise asyncio.CancelledError("extension replacement") from RuntimeError(canary)

    async def scenario() -> tuple[asyncio.CancelledError, int, bool]:
        started = asyncio.Event()
        task = asyncio.create_task(
            tool_execution.run_tool(
                tool=CauseReplacingTool(started),
                effect=ToolEffect.EXTERNAL,
                ctx=ToolContext(session_id="cancellation-cause"),
                arguments={},
                redactor=lambda: SecretRedactor(canary),
                timeout_seconds=30,
            )
        )
        await started.wait()
        task.cancel("caller cancellation")
        cancelling = task.cancelling()
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        return caught.value, cancelling, task.cancelled()

    with warnings.catch_warnings(record=True) as captured_warnings:
        cancellation, cancelling, cancelled = asyncio.run(scenario())

    captured_output = capsys.readouterr()
    diagnostics = [
        str(cancellation),
        repr(cancellation),
        caplog.text,
        captured_output.out,
        captured_output.err,
        *(str(item.message) for item in captured_warnings),
    ]
    current: BaseException | None = cancellation
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        diagnostics.extend((str(current), repr(current), repr(current.args)))
        traceback = current.__traceback__
        while traceback is not None:
            if "/src/cayu/" in traceback.tb_frame.f_code.co_filename:
                diagnostics.extend(repr(value) for value in traceback.tb_frame.f_locals.values())
            traceback = traceback.tb_next
        current = current.__cause__ or current.__context__

    assert cancelling == 1
    assert cancelled is True
    assert cancellation.__cause__ is None
    assert canary not in "\n".join(diagnostics)


@pytest.mark.process
def test_caller_cancellation_during_cleanup_retains_the_preceding_child_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_settle = isolated_process._settle_owned_supervisor

    async def scenario() -> tuple[asyncio.CancelledError, int, bool]:
        cleanup_entered = asyncio.Event()
        release_cleanup = asyncio.Event()

        async def blocked_settle(*args, **kwargs):
            cleanup_entered.set()
            await release_cleanup.wait()
            return await original_settle(*args, **kwargs)

        monkeypatch.setattr(isolated_process, "_settle_owned_supervisor", blocked_settle)
        # The preceding failure must be the real child crash. Allow SDK child
        # startup before the hard deadline, then use the cleanup barrier to
        # place caller cancellation; deadline behavior has separate coverage.
        task = asyncio.create_task(_execute(_tool(mode="crash", deadline_seconds=30)))
        await asyncio.wait_for(cleanup_entered.wait(), timeout=35)
        task.cancel("cancel during process cleanup")
        cancelling = task.cancelling()
        release_cleanup.set()
        with pytest.raises(
            asyncio.CancelledError,
            match="cancel during process cleanup",
        ) as raised:
            await task
        return raised.value, cancelling, task.cancelled()

    cancellation, cancelling, cancelled = asyncio.run(scenario())

    assert cancelling == 1
    assert cancelled is True
    assert isinstance(cancellation.__cause__, IsolatedToolFailure)
    # The crash shows up twice: EOF on the result pipe and the child's exit
    # status. They arrive independently, and when the exit status misses the
    # bounded wait after EOF on a busy runner the same crash is reported as
    # missing_terminal_output. Both codes come only from the crash itself;
    # test_real_process_child_failures_are_typed_and_bounded accepts both too.
    assert cancellation.__cause__.code in {
        "child_exited_without_terminal_output",
        "missing_terminal_output",
    }


def test_parent_process_control_remains_authoritative_when_cleanup_is_unproven(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = isolated_process._IsolatedToolProcessOwner(
        tool=_tool(),
        request_bytes=b"{}",
        request_sha256="sha256:" + "a" * 64,
    )

    async def spawn(*, deadline: float) -> None:
        del deadline

    async def exchange(*, deadline: float):
        del deadline
        raise SystemExit("operator shutdown")

    async def settle(*, cancellation=None):
        del cancellation
        raise isolated_process.IsolatedToolCleanupUnproven("process_cleanup_unproven")

    monkeypatch.setattr(owner, "_spawn", spawn)
    monkeypatch.setattr(owner, "_exchange", exchange)
    monkeypatch.setattr(owner, "_settle", settle)

    with pytest.raises(SystemExit, match="operator shutdown") as caught:
        asyncio.run(owner.run())

    assert isinstance(caught.value.__cause__, isolated_process.IsolatedToolCleanupUnproven)
    assert caught.value.__cause__.code == "process_cleanup_unproven"


@pytest.mark.parametrize("signal_type", [KeyboardInterrupt, SystemExit, GeneratorExit])
def test_cleanup_process_control_remains_scalar_after_execution_failure(
    monkeypatch: pytest.MonkeyPatch,
    signal_type: type[BaseException],
) -> None:
    async def scenario() -> None:
        owner = isolated_process._IsolatedToolProcessOwner(
            tool=_tool(),
            request_bytes=b"{}",
            request_sha256="sha256:" + "a" * 64,
        )
        primary = IsolatedToolInvalidOutput("response_invalid")
        cleanup_evidence = RuntimeError("cleanup interrupted")

        async def spawn(*, deadline: float) -> None:
            del deadline

        async def exchange(*, deadline: float):
            del deadline
            raise primary

        async def settle(*, cancellation=None):
            del cancellation
            raise signal_type("supervisor signal") from cleanup_evidence

        monkeypatch.setattr(owner, "_spawn", spawn)
        monkeypatch.setattr(owner, "_exchange", exchange)
        monkeypatch.setattr(owner, "_settle", settle)

        with pytest.raises(signal_type, match="supervisor signal") as caught:
            await owner.run()

        evidence = caught.value.__cause__
        assert isinstance(evidence, BaseExceptionGroup)
        assert evidence.exceptions == (primary, cleanup_evidence)

    asyncio.run(scenario())


def test_cleanup_process_control_preserves_existing_primary_evidence_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        owner = isolated_process._IsolatedToolProcessOwner(
            tool=_tool(),
            request_bytes=b"{}",
            request_sha256="sha256:" + "a" * 64,
        )
        primary = IsolatedToolInvalidOutput("response_invalid")
        secondary = RuntimeError("cleanup interrupted")
        prior_evidence = ExceptionGroup("existing cleanup evidence", [primary, secondary])

        async def spawn(*, deadline: float) -> None:
            del deadline

        async def exchange(*, deadline: float):
            del deadline
            raise primary

        async def settle(*, cancellation=None):
            del cancellation
            raise SystemExit("supervisor signal") from prior_evidence

        monkeypatch.setattr(owner, "_spawn", spawn)
        monkeypatch.setattr(owner, "_exchange", exchange)
        monkeypatch.setattr(owner, "_settle", settle)

        with pytest.raises(SystemExit, match="supervisor signal") as caught:
            await owner.run()

        assert caught.value.__cause__ is prior_evidence
        assert prior_evidence.exceptions == (primary, secondary)

    asyncio.run(scenario())


@pytest.mark.parametrize("signal_type", [KeyboardInterrupt, SystemExit, GeneratorExit])
def test_process_control_during_settlement_retains_the_live_cleanup_owner(
    monkeypatch: pytest.MonkeyPatch,
    signal_type: type[BaseException],
) -> None:
    async def scenario() -> None:
        owner = isolated_process._IsolatedToolProcessOwner(
            tool=_tool(),
            request_bytes=b"{}",
            request_sha256="sha256:" + "a" * 64,
        )
        cleanup_started = asyncio.Event()
        release_cleanup = asyncio.Event()

        async def blocked_cleanup():
            cleanup_started.set()
            await release_cleanup.wait()
            return None

        cleanup_task = asyncio.create_task(blocked_cleanup())
        owner._cleanup_task = cleanup_task

        async def deliver_process_control(task, **_kwargs):
            assert task is cleanup_task
            await cleanup_started.wait()
            raise signal_type("supervisor signal")

        monkeypatch.setattr(
            isolated_process,
            "await_shielded_task_outcome",
            deliver_process_control,
        )
        try:
            with pytest.raises(signal_type, match="supervisor signal"):
                await owner._settle()
            assert cleanup_task in isolated_process._RETAINED_ISOLATED_TOOL_OWNERS
            assert cleanup_task.done() is False
        finally:
            release_cleanup.set()
            await cleanup_task
            await asyncio.sleep(0)
        assert cleanup_task not in isolated_process._RETAINED_ISOLATED_TOOL_OWNERS

    asyncio.run(scenario())


def test_sigint_during_cleanup_owner_publication_keeps_handoff_retryable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        assert not isolated_process._RETAINED_ISOLATED_TOOL_OWNERS
        owner = isolated_process._IsolatedToolProcessOwner(
            tool=_tool(),
            request_bytes=b"{}",
            request_sha256="sha256:" + "a" * 64,
        )
        cleanup_started = asyncio.Event()
        release_cleanup = asyncio.Event()

        async def blocked_cleanup() -> None:
            cleanup_started.set()
            await release_cleanup.wait()

        cleanup_task = asyncio.create_task(blocked_cleanup())
        owner._cleanup_task = cleanup_task
        await cleanup_started.wait()

        original_retain = isolated_process._retain_task
        interrupted = False

        def interrupt_first_publication(task: asyncio.Task[Any], **kwargs: Any) -> None:
            nonlocal interrupted
            if not interrupted:
                interrupted = True
                signal.raise_signal(signal.SIGINT)
            original_retain(task, **kwargs)

        monkeypatch.setattr(
            isolated_process,
            "_retain_task",
            interrupt_first_publication,
        )
        monkeypatch.setattr(
            isolated_process,
            "_complete_process_tree_supervision_available",
            lambda: True,
        )
        previous_sigint_handler = signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            with pytest.raises(KeyboardInterrupt):
                owner._retain_pending_cleanup()
        finally:
            signal.signal(signal.SIGINT, previous_sigint_handler)

        assert interrupted is True
        assert cleanup_task not in owner._retained_cleanup_tasks
        assert cleanup_task not in isolated_process._RETAINED_ISOLATED_TOOL_OWNERS

        # The interrupted handoff did not poison local deduplication, so the
        # exact cleanup task and retry owner can still be published.
        owner._retain_pending_cleanup()
        assert cleanup_task in owner._retained_cleanup_tasks
        assert isolated_process._RETAINED_ISOLATED_TOOL_OWNERS[cleanup_task] == owner._cleanup_impl

        async def unexpected_spawn(*_args: Any, **_kwargs: Any) -> None:
            raise AssertionError("A child was spawned before retained cleanup settled.")

        monkeypatch.setattr(asyncio, "create_subprocess_exec", unexpected_spawn)
        arguments = {"text": "later"}
        tool = _tool()
        outcome = await tool_execution.run_tool(
            tool=tool,
            effect=ToolEffect.NONE,
            ctx=_context(arguments),
            arguments=arguments,
            registered_schema=_SCHEMA,
            registered_execution_contract=isolated_tool_execution_contract(tool),
            redactor=SecretRedactor,
        )
        assert outcome.result.structured["isolated_tool_failure_code"] == (
            "prior_process_cleanup_pending"
        )

        release_cleanup.set()
        await cleanup_task
        await asyncio.sleep(0)
        assert not isolated_process._RETAINED_ISOLATED_TOOL_OWNERS

    asyncio.run(scenario())


def test_late_spawn_owns_passed_descriptor_until_spawn_settles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        spawn_entered = asyncio.Event()
        release_spawn = asyncio.Event()
        passed_descriptor: int | None = None
        retained: list[asyncio.Task[Any]] = []
        retained_ready = asyncio.Event()

        async def delayed_spawn(*_args, **kwargs):
            nonlocal passed_descriptor
            passed_descriptor = kwargs["pass_fds"][0]
            spawn_entered.set()
            await release_spawn.wait()
            os.fstat(passed_descriptor)
            raise OSError("deterministic late spawn failure")

        def retain(task: asyncio.Task[Any], **_kwargs: Any) -> None:
            retained.append(task)
            retained_ready.set()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed_spawn)
        monkeypatch.setattr(isolated_process, "_retain_task", retain)
        owner = isolated_process._IsolatedToolProcessOwner(
            tool=_tool(deadline_seconds=0.01),
            request_bytes=b"{}",
            request_sha256="sha256:" + "a" * 64,
        )

        run_task = asyncio.create_task(owner.run())
        await asyncio.wait_for(spawn_entered.wait(), timeout=10)
        await asyncio.wait_for(retained_ready.wait(), timeout=10)
        assert passed_descriptor is not None
        os.fstat(passed_descriptor)
        assert len(retained) == 1

        release_spawn.set()
        with pytest.raises(IsolatedToolDeadlineExceeded):
            await run_task
        await retained[0]
        with pytest.raises(OSError):
            os.fstat(passed_descriptor)

    asyncio.run(scenario())


def test_completed_supervisor_is_not_admitted_after_the_hard_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ReapedProcess:
        pid = 123
        returncode = 0

        async def wait(self) -> int:
            return 0

    async def scenario() -> None:
        process = cast("asyncio.subprocess.Process", ReapedProcess())

        async def immediate_spawn(*_args: Any, **_kwargs: Any) -> Any:
            return process

        def forbidden_admission(_owner: Any) -> None:
            raise AssertionError("An expired supervisor must not admit its worker.")

        monkeypatch.setattr(asyncio, "create_subprocess_exec", immediate_spawn)
        monkeypatch.setattr(
            isolated_process._SupervisorControlOwner,
            "admit_worker",
            forbidden_admission,
        )
        owner = isolated_process._IsolatedToolProcessOwner(
            tool=_tool(),
            request_bytes=b"{}",
            request_sha256="sha256:" + "a" * 64,
        )

        try:
            with pytest.raises(IsolatedToolDeadlineExceeded):
                await owner._spawn(deadline=asyncio.get_running_loop().time() - 1)
            assert owner.worker_admission_may_have_crossed is False
        finally:
            owner._close_parent_pipe_fds()
            if owner._wait_task is not None:
                await owner._wait_task
            if owner._temporary_directory is not None:
                await isolated_process._remove_temporary_directory(owner._temporary_directory)
                owner._temporary_directory = None

    asyncio.run(scenario())


def test_pre_admission_supervisor_failure_preserves_zero_dispatch_settlement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def expired_spawn(
        _owner: isolated_process._IsolatedToolProcessOwner,
        *,
        deadline: float,
    ) -> None:
        del deadline
        raise IsolatedToolDeadlineExceeded()

    async def failed_supervisor_settlement(
        _owner: isolated_process._IsolatedToolProcessOwner,
        *,
        cancellation: asyncio.CancelledError | None = None,
    ) -> IsolatedToolFailure:
        assert cancellation is None
        return IsolatedToolFailure("supervisor_failed")

    monkeypatch.setattr(
        isolated_process._IsolatedToolProcessOwner,
        "_spawn",
        expired_spawn,
    )
    monkeypatch.setattr(
        isolated_process._IsolatedToolProcessOwner,
        "_settle",
        failed_supervisor_settlement,
    )
    arguments = {"text": "never admitted"}
    operations: dict[str, dict[str, Any]] = {}

    async def scenario() -> None:
        with pytest.raises(IsolatedToolFailure) as caught:
            await execute_process_isolated_tool(
                tool=_tool(),
                context=_context(arguments, operations=operations),
                arguments=arguments,
                registered_schema=_SCHEMA,
                redactor=SecretRedactor(),
            )
        assert caught.value.code == "supervisor_failed"

    asyncio.run(scenario())

    dispatch = next(
        record
        for record in operations.values()
        if record.get("record_type") == "cayu.isolated-tool-dispatch"
    )
    settlement = next(
        record
        for record in operations.values()
        if record.get("record_type") == "cayu.isolated-tool-dispatch-settlement"
    )
    assert settlement["outcome"] == "worker_not_admitted"
    assert settlement["reason"] == "hard_process_deadline_exceeded"
    assert isolated_process.isolated_tool_dispatch_settlement_matches(
        settlement,
        dispatch_record=dispatch,
    )


def test_late_spawn_requests_supervisor_shutdown_before_process_handle_arrives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        spawn_entered = asyncio.Event()
        release_spawn = asyncio.Event()
        retained_ready = asyncio.Event()
        retained: list[asyncio.Task[Any]] = []
        control_read_descriptor: int | None = None

        async def delayed_spawn(*_args: Any, **kwargs: Any) -> Any:
            nonlocal control_read_descriptor
            control_read_descriptor = kwargs["pass_fds"][1]
            spawn_entered.set()
            await release_spawn.wait()
            raise OSError("deterministic late spawn failure")

        def retain(task: asyncio.Task[Any], **_kwargs: Any) -> None:
            retained.append(task)
            retained_ready.set()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed_spawn)
        monkeypatch.setattr(isolated_process, "_retain_task", retain)
        owner = isolated_process._IsolatedToolProcessOwner(
            tool=_tool(deadline_seconds=0.01),
            request_bytes=b"{}",
            request_sha256="sha256:" + "a" * 64,
        )

        run_task = asyncio.create_task(owner.run())
        await asyncio.wait_for(spawn_entered.wait(), timeout=10)
        await asyncio.wait_for(retained_ready.wait(), timeout=10)
        await asyncio.sleep(0)
        assert control_read_descriptor is not None
        os.set_blocking(control_read_descriptor, False)
        assert os.read(control_read_descriptor, 1) == b""
        assert run_task.done() is False

        release_spawn.set()
        with pytest.raises(IsolatedToolDeadlineExceeded):
            await run_task
        await retained[0]

    asyncio.run(scenario())


@pytest.mark.process
def test_parent_spawn_transport_failure_never_admits_a_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> tuple[int, tuple[int, ...], bool]:
        original_spawn = asyncio.create_subprocess_exec
        supervisor_pid: int | None = None
        observed_children: tuple[int, ...] = ()
        observation_completed = False

        async def fail_after_supervisor_start(*args: Any, **kwargs: Any) -> Any:
            nonlocal observation_completed, observed_children, supervisor_pid
            process = await original_spawn(*args, **kwargs)
            supervisor_pid = process.pid
            try:
                # Give the real supervisor time to reach its admission gate. An
                # implementation that spawns eagerly exposes its worker here.
                await asyncio.sleep(0.1)
                contents = (
                    Path(f"/proc/{process.pid}/task/{process.pid}/children")
                    .read_text(encoding="ascii")
                    .strip()
                )
                observed_children = tuple(int(value) for value in contents.split())
                observation_completed = True
            finally:
                try:
                    if process.stdin is not None:
                        process.stdin.close()
                finally:
                    if process.returncode is None:
                        process.kill()
                    await process.wait()
            raise OSError("injected post-fork transport attachment failure")

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fail_after_supervisor_start)
        owner = isolated_process._IsolatedToolProcessOwner(
            tool=_tool(deadline_seconds=5),
            request_bytes=b"{}",
            request_sha256="sha256:" + "a" * 64,
        )

        with pytest.raises(IsolatedToolPreDispatchFailure, match="spawn_failed"):
            await owner.run()

        assert supervisor_pid is not None
        assert not isolated_process._RETAINED_ISOLATED_TOOL_OWNERS
        return supervisor_pid, observed_children, observation_completed

    supervisor_pid, observed_children, observation_completed = asyncio.run(scenario())
    assert observation_completed is True
    assert observed_children == ()
    _assert_process_gone(supervisor_pid)


@pytest.mark.process
@pytest.mark.parametrize("signal_type", [KeyboardInterrupt, SystemExit, GeneratorExit])
def test_process_control_during_late_spawn_handoff_keeps_one_settlement_owner(
    monkeypatch: pytest.MonkeyPatch,
    signal_type: type[BaseException],
) -> None:
    async def scenario() -> int:
        original_spawn = asyncio.create_subprocess_exec
        original_retain = isolated_process._retain_task
        release_spawn = asyncio.Event()
        process_id: int | None = None
        interrupted = False

        async def delayed_spawn(*args, **kwargs):
            nonlocal process_id
            process = await original_spawn(*args, **kwargs)
            process_id = process.pid
            await release_spawn.wait()
            return process

        def interrupt_late_handoff(task: asyncio.Task[Any], **kwargs: Any) -> None:
            nonlocal interrupted
            if task.get_name() == "cayu-isolated-tool-late-spawn-cleanup" and not interrupted:
                interrupted = True
                release_spawn.set()
                raise signal_type("late-spawn ownership handoff interrupted")
            original_retain(task, **kwargs)

        monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed_spawn)
        monkeypatch.setattr(isolated_process, "_retain_task", interrupt_late_handoff)
        owner = isolated_process._IsolatedToolProcessOwner(
            tool=_tool(deadline_seconds=0.01),
            request_bytes=b"{}",
            request_sha256="sha256:" + "a" * 64,
        )

        with pytest.raises(signal_type, match="late-spawn ownership handoff interrupted"):
            await owner.run()

        assert interrupted is True
        assert process_id is not None
        assert owner._late_spawn_settlement_owner is None
        assert owner._spawn_task is None
        assert owner._process is None
        assert owner._wait_task is None
        await asyncio.sleep(0)
        assert not isolated_process._RETAINED_ISOLATED_TOOL_OWNERS
        return process_id

    process_id = asyncio.run(scenario())
    _assert_process_gone(process_id)


def test_failed_late_spawn_settlement_keeps_global_dispatch_fence() -> None:
    class UnsettledLateSpawnOwner:
        async def settle(self) -> None:
            raise isolated_process.IsolatedToolCleanupUnproven("supervisor_settlement_ack_missing")

    async def scenario() -> None:
        assert not isolated_process._RETAINED_ISOLATED_TOOL_OWNERS
        owner = isolated_process._IsolatedToolProcessOwner(
            tool=_tool(),
            request_bytes=b"{}",
            request_sha256="sha256:" + "a" * 64,
        )
        owner._late_spawn_settlement_owner = cast("Any", UnsettledLateSpawnOwner())

        try:
            with pytest.raises(
                isolated_process.IsolatedToolCleanupUnproven,
                match="supervisor_settlement_ack_missing",
            ):
                await owner._settle()
            await asyncio.sleep(0)

            assert owner._late_spawn_settlement_owner is not None
            assert isolated_process._retained_isolated_tool_cleanup_pending() is True
        finally:
            retained = tuple(isolated_process._RETAINED_ISOLATED_TOOL_OWNERS)
            for task in retained:
                if not task.done():
                    task.cancel()
            if retained:
                await asyncio.gather(*retained, return_exceptions=True)
            isolated_process._RETAINED_ISOLATED_TOOL_OWNERS.clear()

    asyncio.run(scenario())


def test_successful_late_spawn_joiner_retires_failed_retained_mirror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        first_entered = asyncio.Event()
        release_first = asyncio.Event()
        settlement_calls = 0

        async def transient_settlement(*_args: Any, **_kwargs: Any) -> None:
            nonlocal settlement_calls
            settlement_calls += 1
            if settlement_calls == 1:
                first_entered.set()
                await release_first.wait()
                raise isolated_process.IsolatedToolCleanupUnproven("transient_settlement_failure")

        monkeypatch.setattr(isolated_process, "_settle_late_spawn", transient_settlement)
        spawn_task = asyncio.create_task(
            asyncio.sleep(
                0,
                result=cast("asyncio.subprocess.Process", None),
            )
        )
        proof_owner = isolated_process._SupervisorSettlementProofOwner.create()
        owner = isolated_process._LateSpawnSettlementOwner(
            spawn_task=spawn_task,
            limits=_tool().limits,
            parent_result_write_owner=None,
            parent_control_read_owner=None,
            parent_control_owner=None,
            settlement_proof_owner=proof_owner,
        )
        retained_task = asyncio.create_task(owner.settle())
        isolated_process._retain_task(retained_task, retry_factory=owner.settle)

        try:
            await first_entered.wait()
            foreground_joiner = asyncio.create_task(owner.settle())
            release_first.set()
            with pytest.raises(
                isolated_process.IsolatedToolCleanupUnproven,
                match="transient_settlement_failure",
            ):
                await retained_task
            await foreground_joiner

            assert owner.settled is True
            assert settlement_calls == 2
            assert isolated_process._retained_isolated_tool_cleanup_pending() is False
            assert retained_task not in isolated_process._RETAINED_ISOLATED_TOOL_OWNERS
            assert not isolated_process._RETAINED_ISOLATED_TOOL_OWNERS
        finally:
            release_first.set()
            await asyncio.gather(spawn_task, return_exceptions=True)
            proof_owner.close_best_effort()
            isolated_process._RETAINED_ISOLATED_TOOL_OWNERS.clear()

    asyncio.run(scenario())


@pytest.mark.process
@pytest.mark.parametrize("signal_type", [KeyboardInterrupt, SystemExit, GeneratorExit])
@pytest.mark.parametrize("spawn_phase", ["pending", "completed"])
def test_process_control_during_spawn_retains_and_settles_the_late_child(
    monkeypatch: pytest.MonkeyPatch,
    signal_type: type[BaseException],
    spawn_phase: str,
) -> None:
    async def scenario() -> int:
        original_spawn = asyncio.create_subprocess_exec
        original_wait = isolated_process.await_shielded_task_outcome
        process_ready = asyncio.Event()
        release_spawn = asyncio.Event()
        process_id: int | None = None
        signal_delivered = False

        async def delayed_spawn(*args, **kwargs):
            nonlocal process_id
            process = await original_spawn(*args, **kwargs)
            process_id = process.pid
            process_ready.set()
            if spawn_phase == "pending":
                await release_spawn.wait()
            return process

        async def deliver_process_control(task, **kwargs):
            nonlocal signal_delivered
            if task.get_name() == "cayu-isolated-tool-spawn" and not signal_delivered:
                await process_ready.wait()
                signal_delivered = True
                if spawn_phase == "completed":
                    await original_wait(task, **kwargs)
                else:
                    release_spawn.set()
                raise signal_type("supervisor signal during spawn")
            return await original_wait(task, **kwargs)

        monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed_spawn)
        monkeypatch.setattr(
            isolated_process,
            "await_shielded_task_outcome",
            deliver_process_control,
        )
        owner = isolated_process._IsolatedToolProcessOwner(
            tool=_tool(deadline_seconds=5),
            request_bytes=b"{}",
            request_sha256="sha256:" + "a" * 64,
        )

        with pytest.raises(signal_type, match="supervisor signal during spawn"):
            await owner.run()

        assert process_id is not None
        assert owner._spawn_task is None
        assert owner._process is None
        assert owner._wait_task is None
        await asyncio.sleep(0)
        assert not isolated_process._RETAINED_ISOLATED_TOOL_OWNERS
        return process_id

    process_id = asyncio.run(scenario())
    _assert_process_gone(process_id)


@pytest.mark.process
def test_unproven_cleanup_retains_ownership_and_publishes_bounded_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleanup_attempts = 0

    async def never_proven(*_args, **_kwargs) -> None:
        nonlocal cleanup_attempts
        cleanup_attempts += 1
        return None

    monkeypatch.setattr(isolated_process, "_wait_for_supervisor", never_proven)
    monkeypatch.setattr(
        isolated_process,
        "_completed_process_wait_settlement",
        lambda *_args, **_kwargs: None,
    )

    async def scenario():
        arguments = {"text": "hello"}
        # This case tests cleanup ownership after a child error, not startup speed.
        tool = _tool(mode="exception", deadline_seconds=30)
        return await tool_execution.run_tool(
            tool=tool,
            effect=ToolEffect.EXTERNAL,
            ctx=_context(arguments),
            arguments=arguments,
            registered_schema=_SCHEMA,
            registered_execution_contract=isolated_tool_execution_contract(tool),
            redactor=SecretRedactor,
        )

    try:
        outcome = asyncio.run(scenario())

        assert cleanup_attempts >= 2
        assert outcome.result.is_error is True
        assert outcome.result.structured["terminal_outcome"] == "tool_execution_error"
        assert outcome.result.structured["outcome_unknown"] is True
        assert outcome.result.structured["isolated_tool_failure_code"] == (
            "process_cleanup_unproven"
        )
        assert outcome.result.structured["isolated_tool_cleanup_failure_code"] == (
            "process_cleanup_deadline_exceeded"
        )
        assert isolated_process._retained_isolated_tool_cleanup_pending() is True
    finally:
        isolated_process._RETAINED_ISOLATED_TOOL_OWNERS.clear()


@pytest.mark.parametrize("termination", ["cancelled", "failed"])
def test_abnormal_retained_cleanup_keeps_later_isolated_dispatch_fenced(
    monkeypatch: pytest.MonkeyPatch,
    termination: str,
) -> None:
    retry_loops: list[int] = []

    async def retry_cleanup() -> None:
        retry_loops.append(id(asyncio.get_running_loop()))
        await asyncio.sleep(0)

    async def establish_failed_owner() -> None:
        started = asyncio.Event()

        async def retained_cleanup() -> None:
            started.set()
            if termination == "failed":
                raise isolated_process.IsolatedToolCleanupUnproven("retained_cleanup_failed")
            await asyncio.Future()

        cleanup_task = asyncio.create_task(retained_cleanup())
        isolated_process._retain_task(cleanup_task, retry_factory=retry_cleanup)
        await started.wait()
        if termination == "cancelled":
            cleanup_task.cancel("retained owner cancelled")
        with pytest.raises(
            asyncio.CancelledError
            if termination == "cancelled"
            else isolated_process.IsolatedToolCleanupUnproven
        ):
            await cleanup_task
        await asyncio.sleep(0)

    async def unexpected_spawn(*_args, **_kwargs):
        raise AssertionError("A child was spawned while retained cleanup was unresolved.")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", unexpected_spawn)

    async def reject_and_reconcile() -> None:
        arguments = {"text": "later"}
        tool = _tool()
        outcome = await tool_execution.run_tool(
            tool=tool,
            effect=ToolEffect.NONE,
            ctx=_context(arguments),
            arguments=arguments,
            registered_schema=_SCHEMA,
            registered_execution_contract=isolated_tool_execution_contract(tool),
            redactor=SecretRedactor,
        )

        assert isolated_process._retained_isolated_tool_cleanup_pending() is True
        assert outcome.result.structured["isolated_tool_failure_code"] == (
            "prior_process_cleanup_pending"
        )
        async with asyncio.timeout(1):
            while isolated_process._retained_isolated_tool_cleanup_pending():
                await asyncio.sleep(0)

    try:
        asyncio.run(establish_failed_owner())
        assert isolated_process._retained_isolated_tool_cleanup_pending() is True
        recovery_loop = asyncio.new_event_loop()
        try:
            recovery_loop.run_until_complete(reject_and_reconcile())
            assert retry_loops == [id(recovery_loop)]
        finally:
            recovery_loop.close()
    finally:
        isolated_process._RETAINED_ISOLATED_TOOL_OWNERS.clear()


@pytest.mark.process
def test_unproven_cleanup_fences_later_isolated_dispatch_until_owner_settles(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        release_cleanup = asyncio.Event()
        cleanup_finished = asyncio.Event()
        original_settle_group = isolated_process._settle_owned_supervisor
        original_spawn = isolated_process._IsolatedToolProcessOwner._spawn
        spawn_count = 0

        async def blocked_settle_group(*args, **kwargs):
            try:
                await release_cleanup.wait()
                return await original_settle_group(*args, **kwargs)
            finally:
                cleanup_finished.set()

        async def counted_spawn(owner, *, deadline: float):
            nonlocal spawn_count
            spawn_count += 1
            await original_spawn(owner, deadline=deadline)

        monkeypatch.setattr(
            isolated_process,
            "_settle_owned_supervisor",
            blocked_settle_group,
        )
        monkeypatch.setattr(
            isolated_process._IsolatedToolProcessOwner,
            "_spawn",
            counted_spawn,
        )
        monkeypatch.setattr(
            isolated_process,
            "_CLEANUP_SETTLEMENT_HEADROOM_SECONDS",
            0.01,
        )
        started_path = tmp_path / "unsettled-child-started"
        tool = _tool(
            mode="conditional_gil_block",
            deadline_seconds=8,
            factory_config={"seconds": 30, "started_path": str(started_path)},
            effect=ToolEffect.EXTERNAL,
        )

        async def invoke(text: str):
            arguments = {"text": text}
            return await tool_execution.run_tool(
                tool=tool,
                effect=ToolEffect.EXTERNAL,
                ctx=_context(arguments),
                arguments=arguments,
                registered_schema=_SCHEMA,
                registered_execution_contract=isolated_tool_execution_contract(tool),
                redactor=SecretRedactor,
            )

        try:
            first = await invoke("block")
            assert started_path.read_text(encoding="utf-8") == "started"
            assert first.result.structured["isolated_tool_failure_code"] == (
                "process_cleanup_unproven"
            )
            assert isolated_process._retained_isolated_tool_cleanup_pending() is True

            fenced = await invoke("later")
            assert fenced.result.structured["isolated_tool_failure_code"] == (
                "prior_process_cleanup_pending"
            )
            assert spawn_count == 1

            release_cleanup.set()
            await asyncio.wait_for(cleanup_finished.wait(), timeout=3)
            async with asyncio.timeout(3):
                while isolated_process._retained_isolated_tool_cleanup_pending():
                    await asyncio.sleep(0.01)

            successful = await invoke("later")
            assert successful.result.is_error is False
            assert successful.result.content == "later"
            assert spawn_count == 2
        finally:
            release_cleanup.set()
            pending = [
                task
                for task in tuple(isolated_process._RETAINED_ISOLATED_TOOL_OWNERS)
                if not task.done()
            ]
            if pending:
                await asyncio.wait(pending, timeout=3)

    asyncio.run(scenario())


@pytest.mark.process
def test_application_shutdown_waits_for_its_unproven_isolated_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class OwnedResource:
        def __init__(self) -> None:
            self.closed = False

        async def close(self) -> None:
            self.closed = True

    async def scenario() -> None:
        release_cleanup = asyncio.Event()
        original_settle_group = isolated_process._settle_owned_supervisor

        async def blocked_settle_group(*args, **kwargs):
            await release_cleanup.wait()
            return await original_settle_group(*args, **kwargs)

        monkeypatch.setattr(isolated_process, "_settle_owned_supervisor", blocked_settle_group)
        monkeypatch.setattr(isolated_process, "_CLEANUP_SETTLEMENT_HEADROOM_SECONDS", 0.01)
        started_path = tmp_path / "unsettled-child-started"
        tool = _tool(
            mode="conditional_gil_block",
            deadline_seconds=8,
            factory_config={"seconds": 30, "started_path": str(started_path)},
            effect=ToolEffect.EXTERNAL,
        )
        owned = OwnedResource()
        app = CayuApp(enable_logging=False, owned_resources=(owned,))

        async def invoke():
            arguments = {"text": "block"}
            return await tool_execution.run_tool(
                tool=tool,
                effect=ToolEffect.EXTERNAL,
                ctx=_context(arguments),
                arguments=arguments,
                registered_schema=_SCHEMA,
                registered_execution_contract=isolated_tool_execution_contract(tool),
                redactor=SecretRedactor,
            )

        try:
            # The tool runs within one of the application's operations.
            outcome = await app._run_worker_step(invoke)
            assert outcome.result.structured["isolated_tool_failure_code"] == (
                "process_cleanup_unproven"
            )
            retained = tuple(isolated_process._RETAINED_ISOLATED_TOOL_OWNERS)
            assert retained
            assert all(
                isolated_process._RETAINED_ISOLATED_TOOL_APPLICATIONS[task] is app._admission
                for task in retained
            )
            first = await app.aclose(timeout_s=0.5)
            assert not first.settled and not owned.closed
            release_cleanup.set()
            assert (await app.aclose(timeout_s=10)).settled and owned.closed
        finally:
            release_cleanup.set()
            pending = [
                task
                for task in tuple(isolated_process._RETAINED_ISOLATED_TOOL_OWNERS)
                if not task.done()
            ]
            if pending:
                await asyncio.wait(pending, timeout=3)

    asyncio.run(scenario())


def test_cleanup_fence_appearing_during_dispatch_publication_blocks_spawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        publication_started = asyncio.Event()
        release_publication = asyncio.Event()
        release_cleanup = asyncio.Event()
        published_records: list[dict[str, Any]] = []
        operations: dict[str, dict[str, Any]] = {}

        async def load_operation(storage_key: str) -> dict[str, Any] | None:
            record = operations.get(storage_key)
            return None if record is None else dict(record)

        async def delayed_compare_and_set(
            _storage_key: str,
            _expected: dict[str, Any] | None,
            desired: dict[str, Any],
            secondary: Mapping[str, dict[str, Any]],
        ) -> dict[str, Any]:
            publication_started.set()
            await release_publication.wait()
            published_records.append(desired)
            operations[_storage_key] = dict(desired)
            operations.update({key: dict(value) for key, value in secondary.items()})
            return desired

        arguments = {"text": "later"}
        context = ToolContext(
            session_id="isolated-session",
            idempotency_key="tool-execution-1",
        )
        _bind_runtime_tool_invocation_authority(
            context,
            parent_task_id="task-1",
            parent_run_epoch=3,
            model_step_id="model-step-1",
            model_attempt_id="model-attempt-1",
            tool_round_id="tool-round-1",
            tool_call_id="tool-call-1",
            tool_name="isolated_fixture",
            idempotency_key="tool-execution-1",
            effective_arguments=arguments,
            execution_profile_fingerprint="e" * 64,
            environment_allocation_fingerprint="a" * 64,
            load_durable_operation=load_operation,
            compare_and_set_durable_operation=delayed_compare_and_set,
            seal_durable_output=lambda value: dict(value),
            secret_publication_sealer=lambda: None,
        )

        async def retained_cleanup() -> None:
            await release_cleanup.wait()

        async def forbidden_spawn(*_args, **_kwargs):
            raise AssertionError("A child crossed a newly established cleanup fence.")

        monkeypatch.setattr(asyncio, "create_subprocess_exec", forbidden_spawn)
        invocation = asyncio.create_task(
            execute_process_isolated_tool(
                tool=_tool(),
                context=context,
                arguments=arguments,
                registered_schema=_SCHEMA,
                redactor=SecretRedactor(),
            )
        )
        await publication_started.wait()
        cleanup_task = asyncio.create_task(retained_cleanup())
        isolated_process._retain_task(cleanup_task)
        release_publication.set()
        try:
            with pytest.raises(IsolatedToolPreDispatchFailure) as caught:
                await invocation
            assert caught.value.code == "prior_process_cleanup_pending"
            assert len(published_records) == 2
            assert published_records[0]["record_type"] == "cayu.isolated-tool-dispatch"
            assert (
                published_records[1]
                == operations[next(key for key in operations if key.endswith(":settlement"))]
            )
            assert published_records[1]["outcome"] == "worker_not_admitted"
            assert published_records[1]["reason"] == "prior_process_cleanup_pending"
        finally:
            release_cleanup.set()
            await cleanup_task
            await asyncio.sleep(0)
        assert not isolated_process._RETAINED_ISOLATED_TOOL_OWNERS

    asyncio.run(scenario())


def test_caller_cancellation_after_preparation_records_exact_zero_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> tuple[int, bool, dict[str, dict[str, Any]]]:
        preparation_committed = asyncio.Event()
        release_preparation = asyncio.Event()
        operations: dict[str, dict[str, Any]] = {}

        async def load_operation(storage_key: str) -> dict[str, Any] | None:
            record = operations.get(storage_key)
            return None if record is None else dict(record)

        async def delayed_compare_and_set(
            storage_key: str,
            expected: dict[str, Any] | None,
            desired: dict[str, Any],
            secondary: Mapping[str, dict[str, Any]],
        ) -> dict[str, Any]:
            current = operations.get(storage_key)
            if current != expected:
                if current is None:  # pragma: no cover - test operation invariant
                    raise AssertionError("Durable operation disappeared unexpectedly.")
                return dict(current)
            operations[storage_key] = dict(desired)
            operations.update({key: dict(value) for key, value in secondary.items()})
            if desired.get("record_type") == "cayu.isolated-tool-dispatch":
                preparation_committed.set()
                try:
                    await release_preparation.wait()
                except asyncio.CancelledError:
                    await release_preparation.wait()
                    raise
            return dict(desired)

        arguments = {"text": "cancel before worker admission"}
        context = ToolContext(
            session_id="isolated-cancelled-before-admission",
            idempotency_key="tool-execution-1",
        )
        _bind_runtime_tool_invocation_authority(
            context,
            parent_task_id="task-1",
            parent_run_epoch=3,
            model_step_id="model-step-1",
            model_attempt_id="model-attempt-1",
            tool_round_id="tool-round-1",
            tool_call_id="tool-call-1",
            tool_name="isolated_fixture",
            idempotency_key="tool-execution-1",
            effective_arguments=arguments,
            execution_profile_fingerprint="e" * 64,
            environment_allocation_fingerprint="a" * 64,
            load_durable_operation=load_operation,
            compare_and_set_durable_operation=delayed_compare_and_set,
            seal_durable_output=lambda value: dict(value),
            secret_publication_sealer=lambda: None,
        )

        async def forbidden_spawn(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("Caller cancellation must win before supervisor spawn.")

        monkeypatch.setattr(asyncio, "create_subprocess_exec", forbidden_spawn)
        invocation = asyncio.create_task(
            execute_process_isolated_tool(
                tool=_tool(effect=ToolEffect.EXTERNAL),
                context=context,
                arguments=arguments,
                registered_schema=_SCHEMA,
                redactor=SecretRedactor(),
            )
        )
        await preparation_committed.wait()
        invocation.cancel("cancel before isolated worker admission")
        cancelling = invocation.cancelling()
        release_preparation.set()
        with pytest.raises(
            asyncio.CancelledError,
            match="cancel before isolated worker admission",
        ):
            await invocation
        return cancelling, invocation.cancelled(), operations

    cancelling, cancelled, operations = asyncio.run(scenario())

    dispatch = next(
        record
        for record in operations.values()
        if record.get("record_type") == "cayu.isolated-tool-dispatch"
    )
    settlement = next(
        record
        for record in operations.values()
        if record.get("record_type") == "cayu.isolated-tool-dispatch-settlement"
    )
    assert cancelling == 1
    assert cancelled is True
    assert settlement["outcome"] == "worker_not_admitted"
    assert settlement["reason"] == "caller_cancelled_before_admission"
    assert isolated_process.isolated_tool_dispatch_settlement_matches(
        settlement,
        dispatch_record=dispatch,
    )


def test_dispatch_publication_without_secondary_authority_never_spawns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        operations: dict[str, dict[str, Any]] = {}

        async def load_operation(storage_key: str) -> dict[str, Any] | None:
            record = operations.get(storage_key)
            return None if record is None else dict(record)

        async def incomplete_compare_and_set(
            storage_key: str,
            _expected: dict[str, Any] | None,
            desired: dict[str, Any],
            _secondary: Mapping[str, dict[str, Any]],
        ) -> dict[str, Any]:
            operations[storage_key] = dict(desired)
            return dict(desired)

        arguments = {"text": "must not spawn"}
        context = ToolContext(
            session_id="isolated-secondary-authority",
            idempotency_key="isolated-secondary-authority-call",
        )
        _bind_runtime_tool_invocation_authority(
            context,
            parent_task_id="task-1",
            parent_run_epoch=3,
            model_step_id="model-step-1",
            model_attempt_id="model-attempt-1",
            tool_round_id="tool-round-1",
            tool_call_id="tool-call-1",
            tool_name="isolated_fixture",
            idempotency_key="isolated-secondary-authority-call",
            effective_arguments=arguments,
            execution_profile_fingerprint="e" * 64,
            environment_allocation_fingerprint="a" * 64,
            load_durable_operation=load_operation,
            compare_and_set_durable_operation=incomplete_compare_and_set,
            seal_durable_output=lambda value: dict(value),
            secret_publication_sealer=lambda: None,
        )

        async def forbidden_spawn(*_args, **_kwargs):
            raise AssertionError("Incomplete durable authority admitted a child.")

        monkeypatch.setattr(asyncio, "create_subprocess_exec", forbidden_spawn)
        with pytest.raises(IsolatedToolFailure) as conflict:
            await execute_process_isolated_tool(
                tool=_tool(),
                context=context,
                arguments=arguments,
                registered_schema=_SCHEMA,
                redactor=SecretRedactor(),
            )
        assert conflict.value.code == "dispatch_evidence_conflict"

    asyncio.run(scenario())


@pytest.mark.process
def test_success_is_not_published_while_temporary_directory_cleanup_is_unproven(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retained: list[asyncio.Task[Any]] = []

    async def scenario():
        cleanup_started = asyncio.Event()
        release_cleanup = asyncio.Event()

        async def blocked_removal(_directory: str) -> None:
            cleanup_started.set()
            await release_cleanup.wait()

        def retain(task: asyncio.Task[Any], **_kwargs: Any) -> None:
            retained.append(task)

        monkeypatch.setattr(isolated_process, "_remove_temporary_directory", blocked_removal)
        monkeypatch.setattr(
            isolated_process,
            "_TEMPORARY_DIRECTORY_SETTLEMENT_SECONDS",
            0.01,
        )
        monkeypatch.setattr(isolated_process, "_retain_task", retain)
        arguments = {"text": "hello"}
        tool = _tool(effect=ToolEffect.EXTERNAL)
        outcome = await tool_execution.run_tool(
            tool=tool,
            effect=ToolEffect.EXTERNAL,
            ctx=_context(arguments),
            arguments=arguments,
            registered_schema=_SCHEMA,
            registered_execution_contract=isolated_tool_execution_contract(tool),
            redactor=SecretRedactor,
        )
        assert cleanup_started.is_set()
        release_cleanup.set()
        await retained[0]
        return outcome

    outcome = asyncio.run(scenario())

    assert len(retained) == 1
    assert outcome.result.is_error is True
    assert outcome.result.structured["outcome_unknown"] is True
    assert outcome.result.structured["manual_reconciliation_required"] is True
    assert outcome.result.structured["isolated_tool_failure_code"] == ("process_cleanup_unproven")
    assert outcome.result.structured["isolated_tool_cleanup_failure_code"] == (
        "temporary_directory_cleanup_deadline_exceeded"
    )


@pytest.mark.process
def test_global_timeout_does_not_discard_unproven_process_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cleanup_attempts = 0

    async def never_proven(*_args, **_kwargs) -> None:
        nonlocal cleanup_attempts
        cleanup_attempts += 1
        return None

    monkeypatch.setattr(isolated_process, "_wait_for_supervisor", never_proven)
    monkeypatch.setattr(
        isolated_process,
        "_completed_process_wait_settlement",
        lambda *_args, **_kwargs: None,
    )

    async def scenario():
        arguments = {"text": "hello"}
        tool = _tool(
            mode="gil_block",
            deadline_seconds=30,
            factory_config={
                "seconds": 30,
                "started_path": str(tmp_path / "started"),
            },
            effect=ToolEffect.EXTERNAL,
        )
        return await tool_execution.run_tool(
            tool=tool,
            effect=ToolEffect.EXTERNAL,
            ctx=_context(arguments),
            arguments=arguments,
            registered_schema=_SCHEMA,
            registered_execution_contract=isolated_tool_execution_contract(
                tool,
                runtime_timeout_seconds=2.5,
            ),
            redactor=SecretRedactor,
            timeout_seconds=2.5,
        )

    try:
        outcome = asyncio.run(scenario())

        assert cleanup_attempts >= 2
        assert outcome.result.is_error is True
        assert outcome.result.structured["terminal_outcome"] == "tool_execution_timeout"
        assert outcome.result.structured["outcome_unknown"] is True
        assert outcome.result.structured["manual_reconciliation_required"] is True
        assert outcome.result.structured["isolated_tool_failure_code"] == (
            "process_cleanup_unproven"
        )
        assert outcome.result.structured["isolated_tool_cleanup_failure_code"] == (
            "process_cleanup_deadline_exceeded"
        )
        assert isolated_process._retained_isolated_tool_cleanup_pending() is True
    finally:
        isolated_process._RETAINED_ISOLATED_TOOL_OWNERS.clear()


@pytest.mark.process
def test_real_timeout_kills_the_complete_child_process_group(tmp_path: Path) -> None:
    pid_path = tmp_path / "grandchild.pid"
    with pytest.raises(IsolatedToolDeadlineExceeded):
        asyncio.run(
            _execute(
                _tool(
                    mode="grandchild",
                    deadline_seconds=8,
                    factory_config={
                        "pid_path": str(pid_path),
                        "seconds": 30,
                        "started_path": str(tmp_path / "started"),
                    },
                )
            )
        )
    grandchild_pid = int(pid_path.read_text(encoding="utf-8"))

    _assert_process_gone(grandchild_pid)


@pytest.mark.process
def test_successful_frame_does_not_wait_for_descendant_held_result_descriptor(
    tmp_path: Path,
) -> None:
    pid_path = tmp_path / "forked-child.pid"

    result = asyncio.run(
        _execute(
            _tool(
                mode="fork_then_success",
                deadline_seconds=10,
                factory_config={"pid_path": str(pid_path)},
            )
        )
    )

    assert result == ToolResult(content="forked handler completed")
    _assert_process_gone(int(pid_path.read_text(encoding="utf-8")))


@pytest.mark.process
def test_real_cancellation_kills_the_complete_child_process_group(tmp_path: Path) -> None:
    pid_path = tmp_path / "grandchild.pid"
    started_path = tmp_path / "started"

    async def scenario() -> tuple[int, bool]:
        task = asyncio.create_task(
            _execute(
                _tool(
                    mode="grandchild",
                    deadline_seconds=10,
                    factory_config={
                        "pid_path": str(pid_path),
                        "seconds": 30,
                        "started_path": str(started_path),
                    },
                )
            )
        )
        async with asyncio.timeout(8):
            while not started_path.exists():
                await asyncio.sleep(0.01)
        task.cancel("cancel descendant owner")
        cancelling = task.cancelling()
        with pytest.raises(asyncio.CancelledError, match="cancel descendant owner"):
            await task
        return cancelling, task.cancelled()

    cancelling, cancelled = asyncio.run(scenario())
    assert cancelling == 1
    assert cancelled is True
    _assert_process_gone(int(pid_path.read_text(encoding="utf-8")))


@pytest.mark.process
@pytest.mark.parametrize("termination", ["timeout", "success"])
def test_supervisor_reaps_descendant_that_escapes_the_worker_process_group(
    tmp_path: Path,
    termination: str,
) -> None:
    pid_path = tmp_path / f"detached-{termination}.pid"
    tool = _tool(
        mode="detached_descendant",
        deadline_seconds=8,
        factory_config={
            "pid_path": str(pid_path),
            "seconds": 30,
            "started_path": str(tmp_path / f"detached-{termination}.started"),
            "return_success": termination == "success",
        },
    )

    if termination == "timeout":
        with pytest.raises(IsolatedToolDeadlineExceeded):
            asyncio.run(_execute(tool))
    else:
        assert asyncio.run(_execute(tool)) == ToolResult(content="detached descendant started")

    _assert_process_gone(int(pid_path.read_text(encoding="utf-8")))


@pytest.mark.process
def test_cancellation_reaps_descendant_that_escapes_the_worker_process_group(
    tmp_path: Path,
) -> None:
    pid_path = tmp_path / "detached-cancelled.pid"
    started_path = tmp_path / "detached-cancelled.started"

    async def scenario() -> tuple[int, bool]:
        task = asyncio.create_task(
            _execute(
                _tool(
                    mode="detached_descendant",
                    deadline_seconds=10,
                    factory_config={
                        "pid_path": str(pid_path),
                        "seconds": 30,
                        "started_path": str(started_path),
                    },
                )
            )
        )
        async with asyncio.timeout(8):
            while not started_path.exists():
                await asyncio.sleep(0.01)
        task.cancel("cancel detached descendant owner")
        cancelling = task.cancelling()
        with pytest.raises(asyncio.CancelledError, match="cancel detached descendant owner"):
            await task
        return cancelling, task.cancelled()

    cancelling, cancelled = asyncio.run(scenario())
    assert cancelling == 1
    assert cancelled is True
    _assert_process_gone(int(pid_path.read_text(encoding="utf-8")))


@pytest.mark.process
def test_abnormal_supervisor_exit_never_acknowledges_process_tree_settlement(
    tmp_path: Path,
) -> None:
    worker_pid_path = tmp_path / "unowned-worker.pid"
    descendant_pid_path = tmp_path / "unowned-descendant.pid"
    tool = _tool(
        mode="kill_supervisor",
        deadline_seconds=10,
        factory_config={
            "worker_pid_path": str(worker_pid_path),
            "pid_path": str(descendant_pid_path),
            "seconds": 30,
        },
    )

    try:
        with pytest.raises(isolated_process.IsolatedToolSettlementFailure) as caught:
            asyncio.run(_execute(tool))

        assert caught.value.cleanup_code == "supervisor_settlement_ack_missing"
        assert isolated_process._retained_isolated_tool_cleanup_pending() is True
        with pytest.raises(IsolatedToolPreDispatchFailure) as fenced:
            asyncio.run(_execute(_tool()))
        assert fenced.value.code == "prior_process_cleanup_pending"
    finally:
        for path in (worker_pid_path, descendant_pid_path):
            if not path.exists():
                continue
            with suppress(ProcessLookupError):
                os.kill(int(path.read_text(encoding="utf-8")), signal.SIGKILL)
        isolated_process._RETAINED_ISOLATED_TOOL_OWNERS.clear()


def _assert_process_gone(process_id: int) -> None:
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        try:
            os.kill(process_id, 0)
        except ProcessLookupError:
            break
        time.sleep(0.01)
    else:
        pytest.fail("isolated tool grandchild survived process-group cleanup")


def test_predispatch_validation_fails_without_starting_a_child() -> None:
    with pytest.raises(IsolatedToolPreDispatchFailure) as caught:
        asyncio.run(_execute(_tool(), {"unexpected": "value"}))

    assert caught.value.code == "arguments_invalid"

    mismatched_arguments = {"text": "dispatched"}
    with pytest.raises(IsolatedToolPreDispatchFailure) as mismatch:
        asyncio.run(
            execute_process_isolated_tool(
                tool=_tool(),
                context=_context({"text": "authorized"}),
                arguments=mismatched_arguments,
                registered_schema=_SCHEMA,
                redactor=SecretRedactor(),
            )
        )
    assert mismatch.value.code == "runtime_authority_mismatch"

    split_boundary_arguments = {"text": "x" * 900}
    with pytest.raises(IsolatedToolPreDispatchFailure) as aggregate_limit:
        asyncio.run(
            execute_process_isolated_tool(
                tool=_tool(max_request_bytes=1024),
                context=_context(split_boundary_arguments),
                arguments=split_boundary_arguments,
                registered_schema=_SCHEMA,
                redactor=SecretRedactor(),
            )
        )
    assert aggregate_limit.value.code == "request_invalid_or_too_large"


@pytest.mark.parametrize("drift", ["factory_config", "terminal_payload_limit"])
def test_runtime_rejects_post_registration_adapter_configuration_drift(drift: str) -> None:
    arguments = {"text": "hello"}
    tool = _tool()
    registered_contract = isolated_tool_execution_contract(tool)
    if drift == "factory_config":
        object.__setattr__(
            tool,
            "_factory_config",
            {"mode": "success", "post_registration_drift": True},
        )
    else:
        tool.spec = tool.spec.model_copy(update={"max_terminal_payload_bytes": 64 * 1024})

    outcome = asyncio.run(
        tool_execution.run_tool(
            tool=tool,
            effect=ToolEffect.NONE,
            ctx=_context(arguments),
            arguments=arguments,
            registered_schema=_SCHEMA,
            registered_execution_contract=registered_contract,
            redactor=SecretRedactor,
        )
    )

    assert outcome.result.is_error is True
    assert outcome.result.structured["isolated_tool_failure_code"] == (
        "registered_execution_contract_mismatch"
    )
    assert outcome.result.structured["tool_execution_boundary"] == "posix_process"
    assert outcome.result.structured["tool_timeout_strength"] == "hard_process_deadline"
    assert outcome.terminal_payload_fields() == {
        "isolated_tool_failure_code": "registered_execution_contract_mismatch",
        "tool_execution_boundary": "posix_process",
        "tool_timeout_strength": "hard_process_deadline",
    }


@pytest.mark.parametrize("failure_stage", ["temporary_directory", "result_pipe"])
def test_process_boundary_setup_failures_are_typed_before_child_creation(
    failure_stage: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_mkdtemp = isolated_process.tempfile.mkdtemp
    temporary_directories: list[Path] = []

    def tracked_mkdtemp(*args, **kwargs) -> str:
        if failure_stage == "temporary_directory":
            raise OSError("host temporary directory unavailable")
        directory = original_mkdtemp(*args, **kwargs)
        temporary_directories.append(Path(directory))
        return directory

    def failing_pipe() -> tuple[int, int]:
        raise OSError("host descriptor allocation unavailable")

    async def forbidden_spawn(*_args, **_kwargs):
        raise AssertionError("process setup failure must precede child creation")

    monkeypatch.setattr(isolated_process.tempfile, "mkdtemp", tracked_mkdtemp)
    monkeypatch.setattr(
        isolated_process,
        "_complete_process_tree_supervision_available",
        lambda: True,
    )
    if failure_stage == "result_pipe":
        monkeypatch.setattr(isolated_process.os, "pipe", failing_pipe)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", forbidden_spawn)

    async def scenario():
        arguments = {"text": "hello"}
        tool = _tool()
        return await tool_execution.run_tool(
            tool=tool,
            effect=ToolEffect.NONE,
            ctx=_context(arguments),
            arguments=arguments,
            registered_schema=_SCHEMA,
            registered_execution_contract=isolated_tool_execution_contract(tool),
            redactor=SecretRedactor,
        )

    outcome = asyncio.run(scenario())

    assert outcome.result.is_error is True
    assert outcome.result.structured == {
        "error": "tool_unavailable",
        "isolated_tool_failure_code": "process_boundary_setup_failed",
        "tool_execution_boundary": "posix_process",
        "tool_timeout_strength": "hard_process_deadline",
    }
    assert outcome.terminal_payload_fields() == {
        "isolated_tool_failure_code": "process_boundary_setup_failed",
        "tool_execution_boundary": "posix_process",
        "tool_timeout_strength": "hard_process_deadline",
    }
    assert all(not directory.exists() for directory in temporary_directories)


def _public_app(
    tool: ProcessIsolatedTool,
    *,
    session_store: InMemorySessionStore | None = None,
    tool_policy=None,
    tool_timeout_seconds: float | None = None,
    secret_redactor: SecretRedactor | None = None,
    public_authority_alias_keyring: PublicAuthorityAliasKeyring | None = None,
) -> CayuApp:
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    id="isolated-call-1",
                    name="isolated_fixture",
                    arguments={"text": "public hello"},
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [
                ModelStreamEvent.text_delta("done"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
        ]
    )
    app = CayuApp(
        session_store=session_store,
        enable_logging=False,
        config=CayuConfig(
            tool_execution=ToolExecutionConfig(tool_timeout_seconds=tool_timeout_seconds)
        ),
        secret_redactor=secret_redactor,
        public_authority_alias_keyring=public_authority_alias_keyring,
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="test-model"),
        tools=[tool],
        tool_policy=tool_policy,
    )
    return app


async def _run_public(app: CayuApp, *, session_id: str) -> list[Any]:
    return [
        event
        async for event in app.run(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "run the isolated tool")],
            )
        )
    ]


async def _resume_public(app: CayuApp, *, session_id: str) -> list[Any]:
    return [
        event
        async for event in app.resume(
            ResumeRequest(
                session_id=session_id,
                messages=[Message.text("user", "continue after recovery")],
            )
        )
    ]


class _FailingFirstCompletedToolEventStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.failed_terminal_once = False

    async def append_events(self, session_id: str, events: list[Event]) -> None:
        if not self.failed_terminal_once and any(
            event.type == EventType.TOOL_CALL_COMPLETED for event in events
        ):
            self.failed_terminal_once = True
            raise RuntimeError("terminal tool event unavailable")
        await super().append_events(session_id, events)


class _FingerprintedEnvironmentFactory(EnvironmentFactory):
    def __init__(self) -> None:
        self.requests: list[EnvironmentFactoryRequest] = []

    async def create(self, request: EnvironmentFactoryRequest) -> EnvironmentFactoryResult:
        self.requests.append(request)
        return EnvironmentFactoryResult(
            environment=Environment(EnvironmentSpec(name=request.environment_name)),
            reconnect_metadata={"allocation_fingerprint": "a" * 64},
        )


class _ConflictingDispatchEvidenceStore(_FailingFirstCompletedToolEventStore):
    invocation_lifecycle_command_version = 1

    def __init__(self, field_name: str) -> None:
        super().__init__()
        self.field_name = field_name
        self.corrupt_dispatch_evidence = False
        self.corrupted_loads = 0

    async def load_session_operation(
        self,
        session_id: str,
        storage_key: str,
        **kwargs: Any,
    ) -> dict[str, Any] | None:
        record = await super().load_session_operation(session_id, storage_key, **kwargs)
        if (
            self.corrupt_dispatch_evidence
            and record is not None
            and record.get("record_type") == "cayu.isolated-tool-dispatch"
        ):
            self.corrupted_loads += 1
            record[self.field_name] = (
                "sha256:" + "b" * 64 if self.field_name == "request_sha256" else "b" * 64
            )
        return record


class _FenceAfterDispatchAndFailFirstFailureStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1
    supports_atomic_model_completion_stage_release = True

    def __init__(self) -> None:
        super().__init__()
        self.dispatch_published = False
        self.failed_terminal_once = False
        self.corrupt_settlement = False
        self.release_cleanup = asyncio.Event()
        self.cleanup_started = asyncio.Event()

    async def publish_session_operation(
        self,
        session_id: str,
        **kwargs: Any,
    ):
        published = await super().publish_session_operation(session_id, **kwargs)
        idempotency_key = kwargs["idempotency_key"]
        if (
            not self.dispatch_published
            and idempotency_key.startswith("cayu:isolated-tool-dispatch:sha256:")
            and not idempotency_key.endswith((":authority", ":settlement"))
        ):
            self.dispatch_published = True

            async def retained_cleanup() -> None:
                self.cleanup_started.set()
                await self.release_cleanup.wait()

            isolated_process._retain_task(asyncio.create_task(retained_cleanup()))
            await self.cleanup_started.wait()
        return published

    async def append_events(self, session_id: str, events: list[Event]) -> None:
        if not self.failed_terminal_once and any(
            event.type == EventType.TOOL_CALL_FAILED for event in events
        ):
            self.failed_terminal_once = True
            raise RuntimeError("terminal tool failure event unavailable")
        await super().append_events(session_id, events)

    async def load_session_operation(
        self,
        session_id: str,
        storage_key: str,
        **kwargs: Any,
    ) -> dict[str, Any] | None:
        record = await super().load_session_operation(session_id, storage_key, **kwargs)
        if (
            self.corrupt_settlement
            and record is not None
            and record.get("record_type") == "cayu.isolated-tool-dispatch-settlement"
        ):
            record["dispatch_record_sha256"] = "sha256:" + "0" * 64
        return record


class _BlockAfterIsolatedDispatchPublicationStore(InMemorySessionStore):
    invocation_lifecycle_command_version = 1
    supports_atomic_model_completion_stage_release = True

    def __init__(self) -> None:
        super().__init__()
        self.dispatch_committed = asyncio.Event()
        self.release_dispatch_acknowledgement = asyncio.Event()

    async def publish_session_operation(
        self,
        session_id: str,
        **kwargs: Any,
    ):
        published = await super().publish_session_operation(session_id, **kwargs)
        idempotency_key = kwargs["idempotency_key"]
        if idempotency_key.startswith(
            "cayu:isolated-tool-dispatch:sha256:"
        ) and not idempotency_key.endswith((":authority", ":settlement")):
            self.dispatch_committed.set()
            await self.release_dispatch_acknowledgement.wait()
            raise RuntimeError("isolated dispatch publication acknowledgement lost")
        return published


@pytest.mark.process
def test_public_cancellation_during_dispatch_publication_restores_task_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _BlockAfterIsolatedDispatchPublicationStore()
    app = _public_app(
        _tool(effect=ToolEffect.EXTERNAL),
        session_store=store,
    )

    async def forbidden_spawn(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Cancellation before publication acknowledgement must not spawn.")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", forbidden_spawn)

    async def scenario() -> tuple[int, int, bool]:
        invocation = asyncio.create_task(
            _run_public(app, session_id="isolated-publication-cancellation")
        )
        await store.dispatch_committed.wait()
        invocation.cancel("cancel isolated dispatch publication")
        cancelling_before_release = invocation.cancelling()
        store.release_dispatch_acknowledgement.set()
        with pytest.raises(
            asyncio.CancelledError,
            match="cancel isolated dispatch publication",
        ):
            await invocation
        return cancelling_before_release, invocation.cancelling(), invocation.cancelled()

    cancelling_before_release, cancelling_after, cancelled = asyncio.run(scenario())

    assert cancelling_before_release == 1
    assert cancelling_after == 1
    assert cancelled is True


@pytest.mark.process
@pytest.mark.parametrize("max_terminal_payload_bytes", [None, 64 * 1024])
def test_public_runtime_executes_registered_isolated_tool_and_exposes_truthful_evidence(
    max_terminal_payload_bytes: int | None,
) -> None:
    app = _public_app(
        _tool(deadline_seconds=10, max_terminal_payload_bytes=max_terminal_payload_bytes)
    )

    manifest_tool = app.describe().agents[0].tools[0]
    assert manifest_tool.execution_boundary == "posix_process"
    assert manifest_tool.timeout_strength == "hard_process_deadline"
    assert manifest_tool.sandboxed is False
    assert manifest_tool.adapter_identity == {
        "name": "cayu:testing:deterministic-isolated-tool",
        "behavior_version": "1",
        "implementation_version": "1",
    }
    assert manifest_tool.adapter_configuration_sha256 is not None
    assert manifest_tool.hard_deadline_seconds == 10

    events = asyncio.run(_run_public(app, session_id="public-isolated-success"))

    completed = next(event for event in events if event.type == EventType.TOOL_CALL_COMPLETED)
    assert completed.payload["result"]["content"] == "public hello"
    assert events[-1].type == EventType.SESSION_COMPLETED


@pytest.mark.process
def test_public_runtime_applies_the_ordinary_secret_safe_result_boundary() -> None:
    canary = "ISOLATED_RESULT_SECRET_CANARY"
    keyring = PublicAuthorityAliasKeyring(
        active_key_id="isolated",
        keys={
            "isolated": SecretStr(
                base64.urlsafe_b64encode(bytes(range(32))).decode("ascii").rstrip("=")
            )
        },
    )
    app = _public_app(
        _tool(mode="secret_output", deadline_seconds=10),
        secret_redactor=SecretRedactor(canary),
        public_authority_alias_keyring=keyring,
    )

    events = asyncio.run(_run_public(app, session_id="public-isolated-secret-result"))
    transcript = asyncio.run(app.session_store.load_transcript("public-isolated-secret-result"))

    assert events[-1].type == EventType.SESSION_COMPLETED
    assert canary not in repr([event.model_dump(mode="json") for event in events])
    assert canary not in repr([message.model_dump(mode="json") for message in transcript])


def test_predispatch_boundary_controls_survive_runtime_message_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = "isolated-predispatch-control-collision"
    app = _public_app(
        _tool(),
        secret_redactor=SecretRedactor("posix_process"),
    )
    provider = app.get_provider()
    monkeypatch.setattr(
        isolated_process,
        "_retained_isolated_tool_cleanup_pending",
        lambda: True,
    )

    events = asyncio.run(_run_public(app, session_id=session_id))
    transcript = asyncio.run(app.session_store.load_transcript(session_id))
    failed = next(event for event in events if event.type is EventType.TOOL_CALL_FAILED)
    transcript_result = next(
        part
        for message in transcript
        for part in message.content
        if isinstance(part, ToolResultPart)
    )
    provider_result = next(
        part
        for message in provider.requests[1].messages
        for part in message.content
        if isinstance(part, ToolResultPart)
    )

    for structured in (
        failed.payload["result"]["structured"],
        transcript_result.structured,
        provider_result.structured,
    ):
        assert structured["isolated_tool_failure_code"] == "prior_process_cleanup_pending"
        assert structured["tool_execution_boundary"] == "posix_process"
        assert structured["tool_timeout_strength"] == "hard_process_deadline"


@pytest.mark.process
def test_public_hard_timeout_preserves_external_effect_uncertainty_and_no_replay(
    tmp_path: Path,
) -> None:
    started_path = tmp_path / "started"
    session_id = "public-isolated-timeout"
    app = _public_app(
        _tool(
            mode="gil_block",
            deadline_seconds=8,
            factory_config={"seconds": 30, "started_path": str(started_path)},
            effect=ToolEffect.EXTERNAL,
        ),
        secret_redactor=SecretRedactor("UNRELATED_REGISTERED_SECRET"),
    )
    provider = app.get_provider()

    events = asyncio.run(_run_public(app, session_id=session_id))

    assert started_path.read_text(encoding="utf-8") == "started"
    assert events[-1].type is EventType.SESSION_INTERRUPTED
    unknown = next(event for event in events if event.type is EventType.TOOL_EFFECT_OUTCOME_UNKNOWN)
    assert unknown.payload["failure_evidence"]["classification"] == "timeout"
    assert "result" not in unknown.payload
    with pytest.raises(SessionToolEffectPending):
        asyncio.run(_resume_public(app, session_id=session_id))
    durable = asyncio.run(app.session_store.load_events(session_id))
    checkpoint = asyncio.run(app.session_store.load_checkpoint(session_id))
    assert checkpoint is not None and "pending_tool_round" in checkpoint
    transcript = asyncio.run(app.session_store.load_transcript(session_id))
    assert not any(
        isinstance(part, ToolResultPart) for message in transcript for part in message.content
    )
    assert len(provider.requests) == 1
    for kind in (EventType.TOOL_CALL_STARTED, EventType.TOOL_EFFECT_OUTCOME_UNKNOWN):
        assert sum(event.type is kind for event in durable) == 1
    assert not any(
        event.type in {EventType.TOOL_CALL_FAILED, EventType.TOOL_CALL_COMPLETED}
        for event in durable
    )


@pytest.mark.process
def test_recovery_of_started_isolated_call_never_launches_a_duplicate_child(
    tmp_path: Path,
) -> None:
    class ModifyArgumentsHook(RuntimeHook):
        async def before_tool_call(
            self,
            context: BeforeToolCallHookContext,
        ) -> BeforeToolCallDecision:
            modified = context.arguments
            modified["text"] = "hook-modified execution"
            return BeforeToolCallDecision(
                action="proceed_modified",
                modified_arguments=modified,
            )

    count_path = tmp_path / "recovery-child-count"
    store = _FailingFirstCompletedToolEventStore()
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    id="isolated-recovery-call",
                    name="isolated_fixture",
                    arguments={"text": "execute once"},
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [
                ModelStreamEvent.text_delta("recovered without replay"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
        ]
    )
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="test-model"),
        tools=[
            _tool(
                mode="counted_success",
                deadline_seconds=10,
                factory_config={"count_path": str(count_path)},
                effect=ToolEffect.EXTERNAL,
            )
        ],
        runtime_hooks=[ModifyArgumentsHook()],
    )

    initial = asyncio.run(_run_public(app, session_id="isolated-recovery-no-replay"))
    recovered = asyncio.run(_resume_public(app, session_id="isolated-recovery-no-replay"))
    durable_events = asyncio.run(store.load_events("isolated-recovery-no-replay"))

    assert initial[-1].type == EventType.SESSION_FAILED
    assert recovered[-1].type == EventType.SESSION_COMPLETED
    assert count_path.read_text(encoding="utf-8").splitlines() == ["started"]
    recovered_success = next(
        event for event in recovered if event.type is EventType.TOOL_CALL_COMPLETED
    )
    assert recovered_success.payload["result"]["is_error"] is False
    assert recovered_success.payload["result"]["content"] == "hook-modified execution"
    terminal_events = [
        event
        for event in durable_events
        if event.type in {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED}
    ]
    assert len(terminal_events) == 1
    assert terminal_events[0].payload["result"] == recovered_success.payload["result"]
    assert not any(event.type is EventType.TOOL_EFFECT_OUTCOME_UNKNOWN for event in durable_events)
    assert len(provider.requests) == 2


@pytest.mark.process
@pytest.mark.parametrize("recovery_mode", ["automatic", "manual"])
def test_factory_backed_recovery_authenticates_original_isolated_dispatch(
    tmp_path: Path,
    recovery_mode: str,
) -> None:
    session_id = f"isolated-factory-recovery-{recovery_mode}"
    count_path = tmp_path / f"factory-recovery-{recovery_mode}-count"
    store = _FailingFirstCompletedToolEventStore()
    factory = _FingerprintedEnvironmentFactory()
    app = _public_app(
        _tool(
            mode="counted_success",
            deadline_seconds=10,
            factory_config={"count_path": str(count_path)},
            effect=ToolEffect.EXTERNAL,
        ),
        session_store=store,
    )
    app.register_environment_factory(
        EnvironmentSpec(name="factory-environment"),
        factory,
        default=True,
    )

    async def scenario() -> tuple[list[Any], list[Event]]:
        initial = await _run_public(app, session_id=session_id)
        assert initial[-1].type is EventType.SESSION_FAILED
        if recovery_mode == "automatic":
            recovered = await _resume_public(app, session_id=session_id)
        else:
            checkpoint = await store.load_checkpoint(session_id)
            assert checkpoint is not None
            pending_round = checkpoint["pending_tool_round"]
            # The isolated tool already selected a durable result before its
            # event publication failed. An operator cannot replace that result.
            with pytest.raises(ToolEffectConflict, match="durable external-effect evidence"):
                _ = [
                    event
                    async for event in app.recover_tool_round(
                        ToolRoundRecoveryRequest(
                            session_id=session_id,
                            round_id=pending_round["tool_round_id"],
                            tool_call_id="isolated-call-1",
                            outcome=ToolApprovalRecoveryOutcome.COMPLETED,
                            message="operator reconciled the isolated effect",
                        )
                    )
                ]
            assert not any(
                event.type in {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED}
                for event in await store.load_events(session_id)
            )
            recovered = await _resume_public(app, session_id=session_id)
        return recovered, await store.load_events(session_id)

    recovered, durable_events = asyncio.run(scenario())

    assert recovered[-1].type is EventType.SESSION_COMPLETED
    assert count_path.read_text(encoding="utf-8").splitlines() == ["started"]
    assert [request.operation.value for request in factory.requests] == ["create", "reconnect"]
    terminal_events = [
        event
        for event in durable_events
        if event.type in {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED}
    ]
    assert len(terminal_events) == 1


@pytest.mark.process
def test_recovery_prefers_exact_zero_dispatch_settlement_after_final_fence_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = "isolated-zero-dispatch-recovery"
    store = _FenceAfterDispatchAndFailFirstFailureStore()
    app = _public_app(
        _tool(effect=ToolEffect.EXTERNAL),
        session_store=store,
    )

    async def forbidden_spawn(*_args: Any, **_kwargs: Any):
        raise AssertionError("A positively rejected isolated worker must never be spawned.")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", forbidden_spawn)

    async def scenario() -> tuple[list[Any], list[Any], list[Event]]:
        initial = await _run_public(app, session_id=session_id)
        store.release_cleanup.set()
        async with asyncio.timeout(3):
            while isolated_process._retained_isolated_tool_cleanup_pending():
                await asyncio.sleep(0)
        recovered = await _resume_public(app, session_id=session_id)
        durable = await store.load_events(session_id)
        return initial, recovered, durable

    initial, recovered, durable = asyncio.run(scenario())

    assert store.dispatch_published is True
    assert store.failed_terminal_once is True, initial[-1].payload
    assert initial[-1].type is EventType.SESSION_FAILED
    assert recovered[-1].type is EventType.SESSION_COMPLETED
    recovered_failure = next(
        event for event in recovered if event.type is EventType.TOOL_CALL_FAILED
    )
    structured = recovered_failure.payload["result"]["structured"]
    # Atomic effect staging already selected the original pre-dispatch
    # rejection. Resume must publish it, not synthesize a different result.
    assert structured["isolated_tool_failure_code"] == "prior_process_cleanup_pending"
    assert structured["tool_execution_boundary"] == "posix_process"
    assert structured.get("outcome_unknown", False) is False
    assert "rejected before child dispatch" in recovered_failure.payload["result"]["content"]
    assert "manual_reconciliation_required" not in structured
    terminal_events = [
        event
        for event in durable
        if event.type in {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED}
    ]
    assert len(terminal_events) == 1
    durable_structured = terminal_events[0].payload["result"]["structured"]
    assert durable_structured == structured
    assert not any(event.type is EventType.TOOL_EFFECT_OUTCOME_UNKNOWN for event in durable)


@pytest.mark.process
def test_manual_recovery_rejects_exact_zero_dispatch_despite_conflicting_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = "isolated-zero-dispatch-manual-recovery"
    store = _FenceAfterDispatchAndFailFirstFailureStore()
    app = _public_app(
        _tool(effect=ToolEffect.EXTERNAL),
        session_store=store,
    )

    async def forbidden_spawn(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("A positively rejected isolated worker must never be spawned.")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", forbidden_spawn)

    async def scenario() -> tuple[SessionStatus, dict[str, Any]]:
        initial = await _run_public(app, session_id=session_id)
        assert initial[-1].type is EventType.SESSION_FAILED
        checkpoint = await store.load_checkpoint(session_id)
        assert checkpoint is not None
        pending_round = checkpoint["pending_tool_round"]
        store.release_cleanup.set()
        async with asyncio.timeout(3):
            while isolated_process._retained_isolated_tool_cleanup_pending():
                await asyncio.sleep(0)

        durable_events = await store.load_events(session_id)
        started_event = next(
            event for event in durable_events if event.type is EventType.TOOL_CALL_STARTED
        )
        malformed_terminal = started_event.model_copy(
            update={
                "id": str(uuid4()),
                "type": EventType.TOOL_CALL_COMPLETED,
                "payload": {
                    **started_event.payload,
                    "result": {"content": 7},
                },
            },
            deep=True,
        )
        await store.append_events(session_id, [malformed_terminal])

        request = ToolRoundRecoveryRequest(
            session_id=session_id,
            round_id=pending_round["tool_round_id"],
            tool_call_id="isolated-call-1",
            outcome=ToolApprovalRecoveryOutcome.COMPLETED,
            message="operator must not override positive zero-dispatch evidence",
        )
        with pytest.raises(ToolEffectConflict, match="durable external-effect evidence"):
            _ = [event async for event in app.recover_tool_round(request)]
        session = await store.load(session_id)
        assert session is not None
        checkpoint_after = await store.load_checkpoint(session_id)
        assert checkpoint_after is not None
        assert checkpoint_after["pending_tool_round"]["tool_round_id"] == request.round_id
        terminals = [
            event
            for event in await store.load_events(session_id)
            if event.type in {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED}
        ]
        assert [event.id for event in terminals] == [malformed_terminal.id]
        return session.status, checkpoint_after

    status, checkpoint_after = asyncio.run(scenario())

    assert status is SessionStatus.INTERRUPTED
    assert "pending_tool_round" in checkpoint_after


@pytest.mark.process
def test_recovery_rejects_zero_dispatch_settlement_with_conflicting_preparation_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = "isolated-conflicting-zero-dispatch-recovery"
    store = _FenceAfterDispatchAndFailFirstFailureStore()
    app = _public_app(
        _tool(effect=ToolEffect.EXTERNAL),
        session_store=store,
    )

    async def forbidden_spawn(*_args: Any, **_kwargs: Any):
        raise AssertionError("A positively rejected isolated worker must never be spawned.")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", forbidden_spawn)

    async def scenario() -> None:
        initial = await _run_public(app, session_id=session_id)
        assert initial[-1].type is EventType.SESSION_FAILED
        store.corrupt_settlement = True
        store.release_cleanup.set()
        async with asyncio.timeout(3):
            while isolated_process._retained_isolated_tool_cleanup_pending():
                await asyncio.sleep(0)
        recovered = await _resume_public(app, session_id=session_id)
        assert recovered[-1].type is EventType.SESSION_FAILED
        assert (
            "dispatch settlement conflicts with its preparation" in recovered[-1].payload["error"]
        )
        assert not any(event.type is EventType.TOOL_CALL_FAILED for event in recovered)

    asyncio.run(scenario())


@pytest.mark.process
@pytest.mark.parametrize(
    "conflicting_field",
    [
        "request_sha256",
        "effective_arguments_sha256",
        "environment_allocation_fingerprint",
    ],
)
def test_recovery_rejects_conflicting_isolated_dispatch_authority(
    tmp_path: Path,
    conflicting_field: str,
) -> None:
    count_path = tmp_path / f"conflicting-{conflicting_field}-count"
    store = _ConflictingDispatchEvidenceStore(conflicting_field)
    app = _public_app(
        _tool(
            mode="counted_success",
            deadline_seconds=10,
            factory_config={"count_path": str(count_path)},
            effect=ToolEffect.EXTERNAL,
        ),
        session_store=store,
    )
    provider = app.get_provider()

    async def scenario() -> None:
        initial = await _run_public(app, session_id="isolated-conflicting-recovery")
        assert initial[-1].type is EventType.SESSION_FAILED
        store.corrupt_dispatch_evidence = True
        recovered = await _resume_public(app, session_id="isolated-conflicting-recovery")
        assert recovered[-1].type is EventType.SESSION_FAILED
        assert (
            "dispatch evidence conflicts with its pending round" in recovered[-1].payload["error"]
        )
        assert not any(
            event.type in {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED}
            for event in recovered
        )

    asyncio.run(scenario())

    assert store.corrupted_loads > 0
    assert count_path.read_text(encoding="utf-8").splitlines() == ["started"]
    assert len(provider.requests) == 1


@pytest.mark.process
def test_public_policy_denial_occurs_before_isolated_child_creation(tmp_path: Path) -> None:
    started_path = tmp_path / "must-not-exist"
    app = _public_app(
        _tool(
            mode="gil_block",
            deadline_seconds=10,
            factory_config={"seconds": 30, "started_path": str(started_path)},
        ),
        tool_policy=StaticToolPolicy(deny={"isolated_fixture"}),
    )

    events = asyncio.run(_run_public(app, session_id="public-isolated-policy-denial"))

    assert not started_path.exists()
    assert any(event.type == EventType.TOOL_CALL_BLOCKED for event in events)


@pytest.mark.process
def test_public_approval_precedes_child_creation_and_exact_retry_does_not_reexecute(
    tmp_path: Path,
) -> None:
    count_path = tmp_path / "child-start-count"
    app = _public_app(
        _tool(
            mode="counted_success",
            deadline_seconds=10,
            factory_config={"count_path": str(count_path)},
        ),
        tool_policy=AlwaysRequireApprovalToolPolicy(),
    )

    initial = asyncio.run(_run_public(app, session_id="public-isolated-approval"))
    approval_event = next(
        event for event in initial if event.type == EventType.TOOL_CALL_APPROVAL_REQUESTED
    )
    assert not count_path.exists()
    approval = approval_event.payload["approval"]
    request = ToolApprovalRequest(
        session_id="public-isolated-approval",
        approval_id=approval["approval_id"],
        tool_round_id=approval_event.payload["tool_round_id"],
        tool_call_id=approval_event.payload["tool_call_id"],
        decision=ToolApprovalDecision.APPROVE,
        reason="approved by isolated-boundary test",
    )

    approved = asyncio.run(_collect_approval_events(app, request))
    replayed = asyncio.run(_collect_approval_events(app, request))

    assert count_path.read_text(encoding="utf-8").splitlines() == ["started"]
    assert sum(event.type == EventType.TOOL_CALL_STARTED for event in approved) == 1
    assert not any(event.type == EventType.TOOL_CALL_STARTED for event in replayed)


@pytest.mark.process
@pytest.mark.parametrize(
    "registered_secret",
    ["UNRELATED_REGISTERED_SECRET", "external", "process_interrupted"],
)
def test_public_runtime_interruption_fences_one_child_without_provider_continuation(
    tmp_path: Path,
    registered_secret: str,
) -> None:
    session_id = "public-isolated-interruption"
    started_path = tmp_path / "interrupted-child-started"
    count_path = tmp_path / "interrupted-child-count"
    store = InMemorySessionStore()
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    id="interrupted-isolated-call",
                    name="isolated_fixture",
                    arguments={"text": "block"},
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [
                ModelStreamEvent.text_delta("continued after interruption"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
        ]
    )
    app = CayuApp(
        session_store=store,
        enable_logging=False,
        secret_redactor=SecretRedactor(registered_secret),
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="test-model"),
        tools=[
            _tool(
                mode="counted_gil_block",
                deadline_seconds=30,
                factory_config={
                    "count_path": str(count_path),
                    "seconds": 30,
                    "started_path": str(started_path),
                },
                effect=ToolEffect.EXTERNAL,
            )
        ],
    )

    async def scenario():
        run_task = asyncio.create_task(_run_public(app, session_id=session_id))
        async with asyncio.timeout(8):
            while not started_path.exists():
                await asyncio.sleep(0.01)
        interrupt_events = [
            event
            async for event in app.interrupt_session(
                InterruptSessionRequest(
                    session_id=session_id,
                    reason="operator drain",
                )
            )
        ]
        run_events = await asyncio.wait_for(run_task, timeout=5)
        interrupted_session = await store.load(session_id)
        with pytest.raises(SessionToolEffectPending):
            await _resume_public(app, session_id=session_id)
        durable_events = await store.load_events(session_id)
        return run_events, interrupt_events, interrupted_session, durable_events

    run_events, interrupt_events, interrupted_session, durable_events = asyncio.run(scenario())

    assert count_path.read_text(encoding="utf-8").splitlines() == ["started"]
    assert interrupted_session is not None
    assert interrupted_session.status is SessionStatus.INTERRUPTED
    assert run_events[-1].type is EventType.SESSION_INTERRUPTED
    assert [event.type for event in interrupt_events] == [EventType.SESSION_INTERRUPTED]
    terminal_events = [
        event
        for event in durable_events
        if event.type in {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED}
    ]
    assert terminal_events == []
    unknown_events = [
        event for event in durable_events if event.type is EventType.TOOL_EFFECT_OUTCOME_UNKNOWN
    ]
    assert len(unknown_events) == 1
    assert unknown_events[0].payload["state"] == "outcome_unknown"
    assert "result" not in unknown_events[0].payload
    assert len(provider.requests) == 1
    assert sum(event.type is EventType.TOOL_CALL_STARTED for event in durable_events) == 1
    checkpoint = asyncio.run(store.load_checkpoint(session_id))
    assert checkpoint is not None and "pending_tool_round" in checkpoint
    transcript = asyncio.run(store.load_transcript(session_id))
    assert not any(
        isinstance(part, ToolResultPart) for message in transcript for part in message.content
    )


@pytest.mark.process
def test_policy_interruption_does_not_claim_isolated_child_dispatch(tmp_path: Path) -> None:
    class BlockingPolicy(ToolPolicy):
        def __init__(self) -> None:
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
            self.entered.set()
            await self.release.wait()
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)

    session_id = "public-isolated-policy-interruption"
    count_path = tmp_path / "child-count"
    policy = BlockingPolicy()
    store = InMemorySessionStore()
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    id="policy-interrupted-isolated-call",
                    name="isolated_fixture",
                    arguments={"text": "must-not-run"},
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [
                ModelStreamEvent.text_delta("continued after pre-dispatch interruption"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
        ]
    )
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="test-model"),
        tools=[
            _tool(
                mode="counted_success",
                deadline_seconds=10,
                factory_config={"count_path": str(count_path)},
                effect=ToolEffect.EXTERNAL,
            )
        ],
        tool_policy=policy,
    )

    async def scenario():
        run_task = asyncio.create_task(_run_public(app, session_id=session_id))
        await asyncio.wait_for(policy.entered.wait(), timeout=10)
        interrupt_events = [
            event
            async for event in app.interrupt_session(
                InterruptSessionRequest(
                    session_id=session_id,
                    reason="interrupt while policy owns pre-dispatch work",
                )
            )
        ]
        run_events = await asyncio.wait_for(run_task, timeout=5)
        resumed_events = await _resume_public(app, session_id=session_id)
        durable_events = await store.load_events(session_id)
        return run_events, interrupt_events, resumed_events, durable_events

    run_events, interrupt_events, resumed_events, durable_events = asyncio.run(scenario())

    assert not count_path.exists()
    assert run_events[-1].type is EventType.SESSION_INTERRUPTED
    assert [event.type for event in interrupt_events] == [EventType.SESSION_INTERRUPTED]
    assert resumed_events[-1].type is EventType.SESSION_COMPLETED
    terminal = next(
        event
        for event in durable_events
        if event.type in {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED}
    )
    assert terminal.type is EventType.TOOL_CALL_FAILED
    assert terminal.payload["interrupted"] is True
    assert terminal.payload["result"]["structured"]["interrupted"] is True
    for field_name in (
        "isolated_tool_failure_code",
        "manual_reconciliation_required",
        "outcome_unknown",
        "terminal_outcome",
        "tool_execution_boundary",
        "tool_timeout_strength",
    ):
        assert field_name not in terminal.payload
        assert field_name not in terminal.payload["result"]["structured"]


@pytest.mark.process
def test_task_worker_remains_live_and_renews_lease_while_isolated_child_blocks_gil() -> None:
    class HeartbeatObservingTaskStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        def __init__(self) -> None:
            super().__init__()
            self.heartbeat_count = 0
            self.heartbeat_seen = asyncio.Event()

        async def heartbeat(
            self,
            task_id: str,
            worker_id: str,
            *,
            lease_expires_at=None,
            claim_generation: int | None = None,
            handoff_id: str | None = None,
            extend_seconds: int = 300,
        ) -> Task:
            task = await super().heartbeat(
                task_id,
                worker_id,
                lease_expires_at=lease_expires_at,
                claim_generation=claim_generation,
                handoff_id=handoff_id,
                extend_seconds=extend_seconds,
            )
            self.heartbeat_count += 1
            self.heartbeat_seen.set()
            return task

    task_store = HeartbeatObservingTaskStore()
    session_store = InMemorySessionStore()
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    id="worker-blocking-call",
                    name="isolated_fixture",
                    arguments={"text": "block"},
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [
                ModelStreamEvent.text_delta("continued after hard timeout"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
            [
                ModelStreamEvent.tool_call(
                    id="worker-healthy-call",
                    name="isolated_fixture",
                    arguments={"text": "healthy"},
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [
                ModelStreamEvent.text_delta("continued after healthy tool"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
        ]
    )
    app = CayuApp(
        session_store=session_store,
        task_store=task_store,
        enable_logging=False,
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="worker-agent", model="test-model"),
        tools=[
            _tool(
                mode="conditional_gil_block",
                deadline_seconds=8,
                factory_config={"seconds": 30},
            )
        ],
    )
    server = create_server(app, config=ServerConfig.local_development())

    async def handler(app: CayuApp, task: Task, worker_id: str) -> None:
        async for _event in app.run(
            RunRequest(
                agent_name="worker-agent",
                session_id=f"worker-session-{task.id}",
                task_id=task.id,
                task_worker_id=worker_id,
                task_lease_expires_at=task.lease_expires_at,
                messages=[Message.text("user", "run the isolated tool")],
            )
        ):
            pass

    async def scenario():
        blocking_task = await task_store.create_task(
            TaskCreate(task_id="isolated-worker-blocking", type="isolated-worker-job")
        )
        healthy_task = await task_store.create_task(
            TaskCreate(task_id="isolated-worker-healthy", type="isolated-worker-job")
        )
        worker_task = asyncio.create_task(
            run_task_worker(
                app,
                task_store,
                handler,
                worker_id="isolated-worker",
                query=TaskQuery(type="isolated-worker-job"),
                lease_seconds=3,
                poll_interval_s=0.01,
                reclaim=False,
                max_tasks=2,
            )
        )
        await asyncio.wait_for(task_store.heartbeat_seen.wait(), timeout=10)
        assert not worker_task.done()
        async with asyncio.timeout(8):
            while True:
                # A worker can renew its task lease before creating the session.
                if await session_store.load(f"worker-session-{blocking_task.id}") is None:
                    await asyncio.sleep(0.01)
                    continue
                active_events = await session_store.load_events(
                    f"worker-session-{blocking_task.id}"
                )
                if any(event.type is EventType.TOOL_CALL_STARTED for event in active_events):
                    break
                await asyncio.sleep(0.01)
        assert any(event.type is EventType.TOOL_CALL_STARTED for event in active_events)
        assert not any(
            event.type in {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED}
            for event in active_events
        )

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server),
            base_url="http://cayu.test",
        ) as client:
            health_response = await asyncio.wait_for(
                client.get("/api/health"),
                timeout=1,
            )
        handled = await asyncio.wait_for(worker_task, timeout=20)
        return (
            handled,
            health_response,
            await task_store.load_task(blocking_task.id),
            await task_store.load_task(healthy_task.id),
            await session_store.load_events(f"worker-session-{blocking_task.id}"),
            await session_store.load_events(f"worker-session-{healthy_task.id}"),
        )

    (
        handled,
        health_response,
        blocking_task,
        healthy_task,
        blocking_events,
        healthy_events,
    ) = asyncio.run(scenario())

    assert handled == 2
    assert health_response.status_code == 200
    assert health_response.json() == {"ok": True}
    assert task_store.heartbeat_count >= 1
    assert blocking_task is not None
    assert blocking_task.status is TaskStatus.COMPLETED
    assert healthy_task is not None
    assert healthy_task.status is TaskStatus.COMPLETED
    blocking_failure = next(
        event for event in blocking_events if event.type is EventType.TOOL_CALL_FAILED
    )
    assert blocking_failure.payload["isolated_tool_failure_code"] == (
        "hard_process_deadline_exceeded"
    )
    healthy_completion = next(
        event for event in healthy_events if event.type is EventType.TOOL_CALL_COMPLETED
    )
    assert healthy_completion.payload["result"]["content"] == "healthy"


async def _collect_approval_events(
    app: CayuApp,
    request: ToolApprovalRequest,
) -> list[Any]:
    return [event async for event in app.resolve_tool_approval(request)]


@pytest.mark.process
def test_application_tool_timeout_remains_a_hard_deadline_for_isolated_adapter(
    tmp_path: Path,
) -> None:
    started_path = tmp_path / "global-timeout-started"
    app = _public_app(
        _tool(
            mode="gil_block",
            deadline_seconds=60,
            factory_config={"seconds": 60, "started_path": str(started_path)},
            effect=ToolEffect.IDEMPOTENT,
        ),
        # Allow cold interpreter imports on contended CI workers while keeping
        # the application deadline well below the child's blocking interval.
        tool_timeout_seconds=15,
    )

    assert app.describe().agents[0].tools[0].hard_deadline_seconds == 15
    started_at = time.monotonic()
    events = asyncio.run(_run_public(app, session_id="public-global-hard-deadline"))
    elapsed = time.monotonic() - started_at

    failed = next(event for event in events if event.type == EventType.TOOL_CALL_FAILED)
    assert started_path.read_text(encoding="utf-8") == "started"
    assert elapsed < 25
    assert failed.payload["terminal_outcome"] == "tool_execution_timeout"
    assert failed.payload["outcome_unknown"] is True
    assert failed.payload["tool_execution_boundary"] == "posix_process"
    assert failed.payload["tool_timeout_strength"] == "hard_process_deadline"


@pytest.mark.process
def test_same_runtime_completes_a_later_session_after_killing_wedged_child(
    tmp_path: Path,
) -> None:
    started_path = tmp_path / "started"
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    id="wedged-call",
                    name="isolated_fixture",
                    arguments={"text": "block"},
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [ModelStreamEvent.completed({"finish_reason": "stop"})],
            [
                ModelStreamEvent.tool_call(
                    id="healthy-call",
                    name="isolated_fixture",
                    arguments={"text": "healthy"},
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [ModelStreamEvent.completed({"finish_reason": "stop"})],
        ]
    )
    app = CayuApp(enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="test-model"),
        tools=[
            _tool(
                mode="conditional_gil_block",
                deadline_seconds=8,
                factory_config={"seconds": 30, "started_path": str(started_path)},
            )
        ],
    )

    first = asyncio.run(_run_public(app, session_id="wedged-session"))
    second = asyncio.run(_run_public(app, session_id="healthy-session"))

    assert any(event.type == EventType.TOOL_CALL_FAILED for event in first)
    completed = next(event for event in second if event.type == EventType.TOOL_CALL_COMPLETED)
    assert completed.payload["result"]["content"] == "healthy"
    assert second[-1].type == EventType.SESSION_COMPLETED


@pytest.mark.process
def test_parallel_isolated_process_groups_settle_independently(tmp_path: Path) -> None:
    started_path = tmp_path / "parallel-blocked-started"
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    id="parallel-blocked-call",
                    name="isolated_fixture",
                    arguments={"text": "block"},
                ),
                ModelStreamEvent.tool_call(
                    id="parallel-healthy-call",
                    name="isolated_fixture",
                    arguments={"text": "healthy"},
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [ModelStreamEvent.completed({"finish_reason": "stop"})],
        ]
    )
    app = CayuApp(
        enable_logging=False,
        config=CayuConfig(tool_execution=ToolExecutionConfig(max_parallel_tool_calls=2)),
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="test-model"),
        tools=[
            _tool(
                mode="conditional_gil_block",
                deadline_seconds=10,
                factory_config={"seconds": 30, "started_path": str(started_path)},
                effect=ToolEffect.IDEMPOTENT,
            )
        ],
    )

    events = asyncio.run(_run_public(app, session_id="parallel-isolated-groups"))

    completed = [event for event in events if event.type == EventType.TOOL_CALL_COMPLETED]
    failed = [event for event in events if event.type == EventType.TOOL_CALL_FAILED]
    assert started_path.read_text(encoding="utf-8") == "started"
    assert len(completed) == 1
    assert completed[0].payload["result"]["content"] == "healthy"
    assert len(failed) == 1
    assert failed[0].payload["terminal_outcome"] == "tool_execution_timeout"
    assert events[-1].type == EventType.SESSION_COMPLETED


@pytest.mark.process
def test_isolated_worker_receives_runtime_execution_deadline() -> None:
    from cayu.deadlines import ExecutionDeadline, execution_deadline_scope

    async def run():
        boundary = ExecutionDeadline.after(30, source="test", scope="workflow")
        async with execution_deadline_scope(boundary):
            result = await _execute(_tool(mode="execution_deadline"))
        expected = boundary.model_dump(mode="json")
        assert result.structured["context"] == expected
        assert result.structured["active"] == expected
        assert result.structured["child_request"] == expected
        assert 0 < result.structured["remaining_seconds"] <= 30

    asyncio.run(run())


@pytest.mark.process
def test_public_runtime_propagates_execution_deadline_to_isolated_worker() -> None:
    from cayu.deadlines import ExecutionDeadline, execution_deadline_scope

    async def run():
        boundary = ExecutionDeadline.after(30, source="test", scope="workflow")
        app = _public_app(_tool(mode="execution_deadline"))
        async with execution_deadline_scope(boundary):
            events = await _run_public(app, session_id="public-isolated-deadline")
        completed = next(event for event in events if event.type is EventType.TOOL_CALL_COMPLETED)
        structured = completed.payload["result"]["structured"]
        expected = boundary.model_dump(mode="json")
        assert structured["context"] == expected
        assert structured["active"] == expected
        assert structured["child_request"] == expected
        assert 0 < structured["remaining_seconds"] <= 30
        assert events[-1].type is EventType.SESSION_COMPLETED

    asyncio.run(run())


@pytest.mark.process
def test_a_process_forked_from_a_lost_parent_does_not_keep_its_tool_running(tmp_path: Path) -> None:
    """The fork holds a copy of the control pipe, whose end says nothing then."""

    started, pids = tmp_path / "started", tmp_path / "pids"
    code = f"""
        import asyncio, os, time
        from pathlib import Path
        from tests.core.test_process_isolated_tools import _execute, _tool

        async def main():
            tool = _tool(
                mode="gil_block",
                deadline_seconds=600,
                factory_config={{"seconds": 600, "started_path": {str(started)!r}}},
            )
            call = asyncio.create_task(_execute(tool))
            while not Path({str(started)!r}).exists():
                await asyncio.sleep(0.01)
            [supervisor] = Path(f"/proc/self/task/{{os.getpid()}}/children").read_text().split()
            if (fork := os.fork()) == 0:
                time.sleep(600)
            Path({str(pids)!r}).write_text(f"{{fork}} {{supervisor}}\\n")
            await call

        asyncio.run(main())
    """
    parent = subprocess.Popen([sys.executable, "-c", textwrap.dedent(code)])
    left: list[int] = []
    try:
        _wait_until(lambda: pids.exists() and pids.read_text().endswith("\n"))
        left = [int(pid) for pid in pids.read_text().split()]
        parent.kill()
        parent.wait()
        _wait_until(lambda: not Path(f"/proc/{left[1]}").exists())
    finally:
        parent.kill()
        parent.wait()
        for pid in left:
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGTERM if pid == left[-1] else signal.SIGKILL)


def test_asyncio_does_not_kill_a_supervisor_with_its_transport() -> None:
    async def run() -> asyncio.subprocess.Process:
        process = await isolated_process._spawn_supervisor("sleep", "600")
        cast("Any", process)._transport.close()
        return process

    process = asyncio.run(run())
    try:
        assert os.waitpid(process.pid, os.WNOHANG) == (0, 0)
    finally:
        os.kill(process.pid, signal.SIGKILL)
        os.waitpid(process.pid, 0)


def _wait_until(condition: Any) -> None:
    end = time.monotonic() + 60
    while not condition():
        assert time.monotonic() < end
        time.sleep(0.02)
