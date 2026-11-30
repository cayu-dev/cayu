"""Automatic recall's execution-profile identity covers what shapes recalled content."""

from __future__ import annotations

import asyncio
from typing import Any

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.context import ContextPolicy
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import Event, EventType
from cayu.execution_profiles import (
    ExecutionProfileComponentClass,
)
from cayu.memory import (
    KNOWLEDGE_LEXICAL_CHANNEL,
    KNOWLEDGE_SEMANTIC_CHANNEL,
    WEIGHTED_RECIPROCAL_RANK_FUSION_VERSION,
    AutomaticRecallContextPolicy,
    AutomaticRecallMode,
    AutomaticRecallPolicy,
    AutomaticRecallSourceConfig,
    WeightedReciprocalRankFusionConfig,
)
from cayu.memory.context import (
    _ENGINE_IDENTITY_FIELDS,
    _ENGINE_OPERATIONAL_FIELDS,
    _SOURCE_IDENTITY_FIELDS,
    _SOURCE_OPERATIONAL_FIELDS,
)
from cayu.memory.processing import AgentRecallProcessorConfig
from cayu.memory.recall import RecallEngineConfig
from cayu.messages import Message
from cayu.providers.base import ModelRequest, ModelStreamEvent
from cayu.runtime import _session_execution_profile
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.requests import RunRequest
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.policy import ToolPolicy, ToolPolicyDecision, ToolPolicyRequest, ToolPolicyResult


def _policy(
    *,
    sources: dict[str, Any] | None = None,
    engine: dict[str, Any] | None = None,
    mode: AutomaticRecallMode | None = None,
    base_policy: ContextPolicy | None = None,
) -> AutomaticRecallContextPolicy:
    return AutomaticRecallContextPolicy(
        base_policy,
        admission_policy=AutomaticRecallPolicy(
            calibration_version="c1",
            fusion_strategy_version=WEIGHTED_RECIPROCAL_RANK_FUSION_VERSION,
            fusion_configuration_version="f1",
            minimum_inject_score=0.01,
            minimum_offer_score=0.005,
            **({} if mode is None else {"mode": mode}),
        ),
        fusion_config=WeightedReciprocalRankFusionConfig(
            configuration_version="f1",
            channel_weights={KNOWLEDGE_LEXICAL_CHANNEL: 1.0, KNOWLEDGE_SEMANTIC_CHANNEL: 1.0},
            max_candidates_per_channel=20,
            fused_head_limit=20,
        ),
        sources=AutomaticRecallSourceConfig(include_transcript=False, **(sources or {})),
        engine_config=None if engine is None else RecallEngineConfig(**engine),
    )


def test_recall_settings_default_to_no_deadline() -> None:
    assert AutomaticRecallSourceConfig().semantic_timeout_seconds is None
    assert AgentRecallProcessorConfig().semantic_timeout_seconds is None
    engine = RecallEngineConfig()
    assert (engine.source_timeout_seconds, engine.overall_timeout_seconds) == (None, None)


def test_every_recall_setting_is_either_identity_or_operational() -> None:
    assert not _SOURCE_IDENTITY_FIELDS & _SOURCE_OPERATIONAL_FIELDS
    assert (
        set(AutomaticRecallSourceConfig.model_fields)
        == _SOURCE_IDENTITY_FIELDS | _SOURCE_OPERATIONAL_FIELDS
    )
    assert not _ENGINE_IDENTITY_FIELDS & _ENGINE_OPERATIONAL_FIELDS
    assert (
        set(RecallEngineConfig.model_fields) == _ENGINE_IDENTITY_FIELDS | _ENGINE_OPERATIONAL_FIELDS
    )


def test_operational_settings_leave_the_identity_unchanged() -> None:
    baseline = _policy().configuration_material()
    tuned = _policy(
        sources={"semantic_timeout_seconds": 0.5},
        engine={
            "source_timeout_seconds": 3,
            "overall_timeout_seconds": 7,
            "max_parallel_sources": 2,
        },
    )
    assert tuned.configuration_material() == baseline
    assert _policy(sources={"knowledge_candidate_limit": 5}).configuration_material() != baseline
    assert _policy(engine={"max_result_bytes": 64_000}).configuration_material() != baseline


def _registered_recall_component(app: CayuApp, agent_name: str):
    return _session_execution_profile._execution_profile_identity(
        max_steps=64,
        registered_agent=app._agents[agent_name],
        provider_name="fake",
        registered_provider=app._provider_registry.registrations["fake"],
        model="fake-model",
        durable_system_prompt=None,
        redactor=app._secret_redactor,
        process_identity=app._execution_profile_process_identity,
    ).component(ExecutionProfileComponentClass.AUTOMATIC_RECALL)


def _recall_component(policy: AutomaticRecallContextPolicy):
    app = CayuApp(enable_logging=False)
    app.register_provider(ScriptedModelProvider((), name="fake"), default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"), context_policy=policy)
    return _registered_recall_component(app, "assistant")


def test_execution_profile_ignores_recall_deadlines_and_scheduling() -> None:
    baseline = _recall_component(_policy())
    assert (
        _recall_component(_policy(engine={"overall_timeout_seconds": 1, "max_parallel_sources": 1}))
        == baseline
    )
    assert _recall_component(_policy(sources={"knowledge_max_bytes": 32_000})) != baseline


class _FileBug(Tool):
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.spec = ToolSpec(
            name="file_bug",
            description="File a bug in the tracker.",
            input_schema={"type": "object", "properties": {"title": {"type": "string"}}},
            effect=ToolEffect.EXTERNAL,
            max_terminal_payload_bytes=1024,
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name="tests:file-bug", behavior_version="1", implementation_version="1"
            ),
        )
        super().__init__()

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        self.calls.append(args)
        return ToolResult(content="filed")


class _AskFirst(ToolPolicy):
    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:ask-first", behavior_version="1", implementation_version="1"
        )

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        return ToolPolicyResult(decision=ToolPolicyDecision.REQUIRE_APPROVAL)


class _Reporter(ScriptedModelProvider):
    def __init__(self) -> None:
        super().__init__(response_factory=self._respond, name="fake")

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:reporter", behavior_version="1", implementation_version="1"
        )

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


def _app(store, tool: _FileBug, **sources: Any) -> CayuApp:
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(_Reporter(), default=True)
    app.register_agent(
        AgentSpec(name="reporter", model="fake-model", system_prompt="File bugs."),
        tools=[tool],
        tool_policy=_AskFirst(),
        context_policy=_policy(
            sources=sources,
            mode=AutomaticRecallMode.OFF,
        ),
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


def _decided(events: list[Event]) -> list[Event]:
    return [e for e in events if e.type == EventType.SESSION_EXECUTION_PROFILE_DECIDED]


def test_paused_approvals_survive_operational_recall_changes_only() -> None:
    async def exercise() -> None:
        store = InMemorySessionStore()
        tuned = {"semantic_timeout_seconds": 0.5}
        same = await _pause(_app(store, _FileBug()), "same")
        changed = await _pause(_app(store, _FileBug()), "changed")

        # A new deadline is not part of the identity: the approval settles as it was.
        tool = _FileBug()
        events = await _collect(
            _app(store, tool, **tuned).resolve_tool_approval(_approve("same", same))
        )
        assert tool.calls == [{"title": "Crash on save"}]
        assert _decided(events) == []
        assert events[-1].type == EventType.SESSION_COMPLETED

        # A setting that shapes recalled content is. The approved call never reads it,
        # so it runs, and the model continuation after it refuses the change.
        refused = _FileBug()
        events = await _collect(
            _app(store, refused, knowledge_candidate_limit=5).resolve_tool_approval(
                _approve("changed", changed)
            )
        )
        assert events[-1].type == EventType.SESSION_FAILED
        assert EventType.MODEL_STARTED not in [e.type for e in events]
        [rejected] = [
            e
            for e in await store.load_events("changed")
            if e.type == EventType.SESSION_EXECUTION_PROFILE_REJECTED
        ]
        assert rejected.payload["changed_component_classes"] == ["automatic_recall"]

    asyncio.run(exercise())
