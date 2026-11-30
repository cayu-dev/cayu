"""The execution environment's profile identity pins the artifact store's id, not its directory."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

import cayu.runtime._execution_profile_admission as admission
import cayu.runtime._execution_profile_continuation as execution_profile_continuation
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.approvals.tools import (
    ToolApprovalDecision,
    ToolApprovalRequest,
)
from cayu.artifacts.local import LocalArtifactStore
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import Event, EventType
from cayu.execution_profiles import (
    ExecutionProfileComponentClass,
)
from cayu.messages import Message
from cayu.providers.base import ModelRequest, ModelStreamEvent
from cayu.runtime import _session_execution_profile
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.execution_profiles import (
    ExecutionProfileMismatchError,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.requests import RunRequest
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.policy import ToolPolicy, ToolPolicyDecision, ToolPolicyRequest, ToolPolicyResult

ENVIRONMENT = ExecutionProfileComponentClass.EXECUTION_ENVIRONMENT


def _identity(name: str, version: str = "1") -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=name, behavior_version=version, implementation_version="1"
    )


def _environment(store: LocalArtifactStore, *, version: str = "1") -> Environment:
    return Environment(
        EnvironmentSpec(name="local", execution_profile_identity=_identity("tests:local", version)),
        artifact_store=store,
    )


def _registered(environment: Environment, provider=None) -> CayuApp:
    app = CayuApp(enable_logging=False)
    app.register_provider(provider or ScriptedModelProvider((), name="fake"), default=True)
    app.register_environment(environment, default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))
    return app


def _profile(app: CayuApp, **overrides: Any):
    return _session_execution_profile._execution_profile_identity(
        max_steps=64,
        registered_agent=app._agents["assistant"],
        provider_name="fake",
        registered_provider=app._provider_registry.registrations["fake"],
        model="fake-model",
        durable_system_prompt=None,
        redactor=app._secret_redactor,
        registered_environment=app._environment_registry.registrations["local"],
        process_identity=app._execution_profile_process_identity,
        **overrides,
    )


def _environment_component(environment: Environment):
    return _profile(_registered(environment)).component(ENVIRONMENT)


def test_environment_identity_pins_the_store_id_not_its_directory(tmp_path: Path) -> None:
    baseline = _environment_component(
        _environment(LocalArtifactStore(tmp_path / "web", store_id="artifacts"))
    )
    # Another container: another path and inode, the same declared store.
    assert (
        _environment_component(
            _environment(LocalArtifactStore(tmp_path / "worker", store_id="artifacts"))
        )
        == baseline
    )
    assert (
        _environment_component(
            _environment(LocalArtifactStore(tmp_path / "web", store_id="other-artifacts"))
        )
        != baseline
    )
    assert (
        _environment_component(
            _environment(LocalArtifactStore(tmp_path / "web", store_id="artifacts"), version="2")
        )
        != baseline
    )
    # An id derived from the path is not pinned either.
    assert _environment_component(
        _environment(LocalArtifactStore(tmp_path / "a"))
    ) == _environment_component(_environment(LocalArtifactStore(tmp_path / "b")))


class _FileBug(Tool):
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.spec = ToolSpec(
            name="file_bug",
            description="File a bug in the tracker.",
            input_schema={"type": "object", "properties": {"title": {"type": "string"}}},
            effect=ToolEffect.EXTERNAL,
            max_terminal_payload_bytes=1024,
            execution_profile_identity=_identity("tests:file-bug"),
        )
        super().__init__()

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        self.calls.append(args)
        return ToolResult(content="filed")


class _AskFirst(ToolPolicy):
    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return _identity("tests:ask-first")

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        return ToolPolicyResult(decision=ToolPolicyDecision.REQUIRE_APPROVAL)


class _Reporter(ScriptedModelProvider):
    def __init__(self) -> None:
        super().__init__(response_factory=self._respond, name="fake")

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return _identity("tests:reporter")

    @staticmethod
    def _respond(request: ModelRequest) -> list[ModelStreamEvent]:
        if any(message.role == "tool" for message in request.messages):
            return [ModelStreamEvent.text_delta("Filed."), ModelStreamEvent.completed()]
        return [
            ModelStreamEvent.tool_call(
                id="call-1", name="file_bug", arguments={"title": "Crash on save"}
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]


def _app(store, root: Path, tool: _FileBug, *, store_id: str = "artifacts"):
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(_Reporter(), default=True)
    app.register_environment(
        _environment(LocalArtifactStore(root, store_id=store_id)), default=True
    )
    app.register_agent(
        AgentSpec(name="reporter", model="fake-model", system_prompt="File bugs."),
        tools=[tool],
        tool_policy=_AskFirst(),
    )
    return app


async def _collect(stream) -> list[Event]:
    return [event async for event in stream]


async def _pause(app: CayuApp, session_id: str) -> dict[str, Any]:
    events = await _collect(
        app.run(
            RunRequest(
                agent_name="reporter",
                session_id=session_id,
                messages=[Message.text("user", "Save crashes the editor.")],
            )
        )
    )
    return next(e for e in events if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED).payload


def _approve(session_id: str, requested: dict[str, Any]) -> ToolApprovalRequest:
    return ToolApprovalRequest(
        session_id=session_id,
        approval_id=requested["approval_id"],
        tool_round_id=requested["tool_round_id"],
        tool_call_id=requested["tool_call_id"],
        decision=ToolApprovalDecision.APPROVE,
    )


def test_approvals_settle_in_another_container_with_the_same_store_id(tmp_path) -> None:
    async def exercise() -> None:
        store = InMemorySessionStore()
        web, worker = tmp_path / "web", tmp_path / "worker"
        moved = await _pause(_app(store, web, _FileBug()), "moved")
        renamed = await _pause(_app(store, web, _FileBug()), "renamed")

        # Another directory (another container) with the same declared store.
        tool = _FileBug()
        events = await _collect(
            _app(store, worker, tool).resolve_tool_approval(_approve("moved", moved))
        )
        assert tool.calls == [{"title": "Crash on save"}]
        assert EventType.SESSION_EXECUTION_PROFILE_DECIDED not in [e.type for e in events]
        assert events[-1].type == EventType.SESSION_COMPLETED

        # Another declared store is an environment change.
        refused = _FileBug()
        with pytest.raises(ExecutionProfileMismatchError) as mismatch:
            await _collect(
                _app(store, worker, refused, store_id="other-artifacts").resolve_tool_approval(
                    _approve("renamed", renamed)
                )
            )
        assert ENVIRONMENT in mismatch.value.changed_component_classes
        assert refused.calls == []

    asyncio.run(exercise())


def _require_historical(app: CayuApp, profile) -> None:
    admission.require_historical_artifact_environment(
        profile=profile,
        registered_environment=app._environment_registry.registrations["local"],
        registered_agent=app._agents["assistant"],
        runtime_version=execution_profile_continuation._runtime_version(),
        process_identity=app._execution_profile_process_identity,
        redactor=app._secret_redactor,
    )


def test_historical_resources_authenticate_by_store_id_and_behavior(tmp_path) -> None:
    recorded = _profile(_registered(_environment(LocalArtifactStore(tmp_path / "a", store_id="s"))))
    _require_historical(
        _registered(_environment(LocalArtifactStore(tmp_path / "b", store_id="s"))), recorded
    )
    for environment in (
        _environment(LocalArtifactStore(tmp_path / "a", store_id="other")),
        _environment(LocalArtifactStore(tmp_path / "a", store_id="s"), version="2"),
    ):
        with pytest.raises(ValueError, match="Historical artifact environment"):
            _require_historical(_registered(environment), recorded)
