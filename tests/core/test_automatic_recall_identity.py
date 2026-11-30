"""Automatic recall's execution-profile identity covers what shapes recalled content."""

from __future__ import annotations

import asyncio
from hashlib import sha256
from typing import Any

import pytest

import cayu.runtime._execution_profile_continuation as execution_profile_continuation
from cayu._validation import canonical_durable_json_bytes
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.context import ContextPolicy, MessageWindowContextPolicy
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import Event, EventType
from cayu.execution_profiles import (
    ExecutionProfileComponentClass,
    ExecutionProfileIdentityStrength,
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
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.requests import ResumeRequest, RunRequest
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


def _digest(material: dict[str, Any]) -> str:
    return sha256(canonical_durable_json_bytes(material, "material")).hexdigest()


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


def test_legacy_material_reproduces_the_earlier_identity() -> None:
    # Fingerprints of configuration_material() as the previous release computed it.
    assert (
        _digest(_policy().legacy_configuration_material())
        == "04d2d5900129cfcf50e1cf76cf54fb44697b5e9809b42697d0b726d2e9f00a09"
    )
    tuned = _policy(
        sources={"semantic_timeout_seconds": 0.5},
        engine={
            "source_timeout_seconds": 3,
            "overall_timeout_seconds": 7,
            "max_parallel_sources": 2,
        },
    )
    assert (
        _digest(tuned.legacy_configuration_material())
        == "5a36b41df4c6312cb804a13d2a4b4bf989bb0206ea9acf4de67b1f7365d3fa89"
    )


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


class _DeclaredWindow(MessageWindowContextPolicy):
    def __init__(self) -> None:
        super().__init__(max_messages=20)

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:declared-window", behavior_version="1", implementation_version="1"
        )


def _app(store, tool: _FileBug, declared: str, **sources: Any) -> CayuApp:
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(_Reporter(), default=True)
    app.register_agent(
        AgentSpec(name="reporter", model="fake-model", system_prompt="File bugs."),
        tools=[tool],
        tool_policy=_AskFirst(),
        context_policy=_policy(
            sources=sources,
            mode=AutomaticRecallMode.OFF,
            base_policy=_DeclaredWindow() if declared == "base" else None,
        ),
        context_overflow_policy=_DeclaredWindow() if declared == "overflow" else None,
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


@pytest.mark.parametrize("declared", ["none", "base", "overflow"])
@pytest.mark.parametrize("cayu_upgraded", [True, False])
def test_sessions_under_the_earlier_recall_identity_carry_on(
    monkeypatch, cayu_upgraded, declared
) -> None:
    async def exercise() -> None:
        store = InMemorySessionStore()
        monkeypatch.setattr(execution_profile_continuation, "_runtime_version", lambda: "0.15.0")
        # The previous release: the identity kept every recall setting.
        with monkeypatch.context() as earlier:
            earlier.setattr(
                AutomaticRecallContextPolicy,
                "configuration_material",
                AutomaticRecallContextPolicy.legacy_configuration_material,
            )
            first = await _pause(_app(store, _FileBug(), declared), "approval")
            second = await _pause(_app(store, _FileBug(), declared), "resumed")
            await _collect(
                _app(store, _FileBug(), declared).resolve_tool_approval(
                    _approve("resumed", second).model_copy(
                        update={"decision": ToolApprovalDecision.DENY}
                    )
                )
            )
            changed = await _pause(_app(store, _FileBug(), declared), "changed")
        assert _registered_recall_component(
            _app(store, _FileBug(), declared), "reporter"
        ).strength is (
            ExecutionProfileIdentityStrength.STRUCTURAL
            if declared == "none"
            else ExecutionProfileIdentityStrength.APPLICATION_VERSIONED
        )
        if cayu_upgraded:
            monkeypatch.setattr(
                execution_profile_continuation, "_runtime_version", lambda: "0.16.0"
            )
        expected_classes = (
            ["automatic_recall", "runtime"] if cayu_upgraded else ["automatic_recall"]
        )

        # A pending approval settles without an adoption request.
        tool = _FileBug()
        events = await _collect(
            _app(store, tool, declared).resolve_tool_approval(_approve("approval", first))
        )
        assert tool.calls == [{"title": "Crash on save"}]
        [decided] = _decided(events)
        assert decided.payload["decision"] == "adopted"
        assert decided.payload["policy_identity"] == "cayu:runtime-upgrade-adoption:v1"
        assert decided.payload["changed_component_classes"] == expected_classes
        assert events[-1].type == EventType.SESSION_COMPLETED

        # A resume at a clean boundary adopts it too.
        resumed = await _collect(
            _app(store, _FileBug(), declared).resume(
                ResumeRequest(session_id="resumed", messages=[Message.text("user", "Again.")])
            )
        )
        [decided] = _decided(resumed)
        assert decided.payload["decision"] == "adopted"
        assert decided.payload["changed_component_classes"] == expected_classes
        assert resumed[-1].type == EventType.SESSION_COMPLETED

        # A real recall change still needs an explicit adoption.
        refused = _FileBug()
        if cayu_upgraded:
            # The runtime changed as well, and approving compares it before the call runs.
            with pytest.raises(ExecutionProfileMismatchError) as mismatch:
                await _collect(
                    _app(
                        store, refused, declared, knowledge_candidate_limit=5
                    ).resolve_tool_approval(_approve("changed", changed))
                )
            assert ExecutionProfileComponentClass.AUTOMATIC_RECALL in (
                mismatch.value.changed_component_classes
            )
            assert refused.calls == []
            return
        # Only recall changed. The approved call never reads it, so it runs under the recorded
        # profile, and the model continuation after it refuses the change.
        events = await _collect(
            _app(store, refused, declared, knowledge_candidate_limit=5).resolve_tool_approval(
                _approve("changed", changed)
            )
        )
        assert refused.calls == [{"title": "Crash on save"}]
        assert events[-1].type == EventType.SESSION_FAILED
        assert EventType.MODEL_STARTED not in [e.type for e in events]
        [rejected] = [
            e
            for e in await store.load_events("changed")
            if e.type == EventType.SESSION_EXECUTION_PROFILE_REJECTED
        ]
        assert rejected.payload["changed_component_classes"] == ["automatic_recall"]

    asyncio.run(exercise())
