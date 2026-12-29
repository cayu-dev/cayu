from __future__ import annotations

import asyncio

from tests.core.test_automatic_recall_context import (
    _CountingKnowledgeStore,
    _DispatchEvidenceFailingSessionStore,
    _policy,
    _RecordingCountScriptedProvider,
)

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.context import RecentTurnsContextPolicy, UsageTriggeredContextPolicy
from cayu.context.counting import ContextCountingConfig, ContextCountingMode
from cayu.context.footprints import RequestFootprintConfig
from cayu.environments import Environment, EnvironmentSpec
from cayu.providers import ModelStreamEvent
from cayu.storage.memory import KnowledgeAccessScope, KnowledgeEntry


def test_provider_counter_does_not_receive_recalled_memory_before_exposure_fence():
    async def run() -> None:
        sessions = _DispatchEvidenceFailingSessionStore()
        scope = KnowledgeAccessScope.for_namespace("project:cayu")
        knowledge = _CountingKnowledgeStore(access_scope=scope)
        await knowledge.create_entry(
            KnowledgeEntry(
                id="atlas-count-fence",
                namespace="project:cayu",
                text="Atlas release evidence says Friday.",
            )
        )
        provider = _RecordingCountScriptedProvider(
            [
                ModelStreamEvent.text_delta("Friday"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ]
        )
        app = CayuApp(
            session_store=sessions,
            context_counting=ContextCountingConfig(mode=ContextCountingMode.OBSERVE),
            request_footprint=RequestFootprintConfig(
                fingerprint_key_id="test-memory-key",
                fingerprint_key="test-only-example-000000000000000000",
            ),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_environment(
            Environment(EnvironmentSpec(name="local"), knowledge_store=knowledge), default=True
        )
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            context_policy=_policy(
                UsageTriggeredContextPolicy(
                    triggered_policy=RecentTurnsContextPolicy(max_user_turns=1),
                    trigger_estimated_context_tokens=1_000,
                    verify_estimate_with_provider_count=True,
                    provider_count_min_delta_tokens=1,
                )
            ),
        )
        try:
            events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id="memory-policy-count-fence",
                        messages=[Message.text("user", "When is Atlas released?")],
                    )
                )
            ]
            assert events[-1].type is EventType.SESSION_FAILED
            assert events[-1].payload["error"] == "context exposure dispatch persistence failed"
            memory_counts = [
                request
                for request in provider.count_requests
                if "Atlas release evidence says Friday." in repr(request.messages)
            ]
            assert memory_counts == [], (
                "Required exposure persistence failed, so no provider counter may receive memory",
                len(memory_counts),
            )
        finally:
            await app.aclose()

    asyncio.run(run())
