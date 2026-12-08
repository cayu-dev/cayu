"""A newly adopted fallback must accept the invocation's thinking controls."""

from __future__ import annotations

import asyncio

import pytest
from tests.core.test_execution_profiles import RecordingExecutionProfilePolicy

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.approvals.tools import ResolutionActor, ResolutionActorSource
from cayu.context import ThinkingConfig
from cayu.evals import ScriptedModelProvider
from cayu.providers import OpenAIProvider
from cayu.providers.base import ModelProviderError, ModelStreamEvent
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime.execution_profiles import (
    ExecutionProfileAdoptionIntent,
    ExecutionProfileAuthorityDecision,
    ExecutionProfilePolicyAction,
    ExecutionProfilePolicyResult,
)
from cayu.sessions import InMemorySessionStore, ModelFailoverPolicy, ModelTarget
from cayu.storage import SQLiteSessionStore


class _NoTransport:
    def __getattr__(self, name):
        raise AssertionError("Thinking preflight must not contact the provider transport")


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_resume_rejects_incompatible_fallback_thinking_before_admission(tmp_path, backend):
    async def scenario():
        store = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(tmp_path / "thinking-admission.sqlite")
        )

        def primary_response(_request):
            if len(primary.requests) == 1:
                return [ModelStreamEvent.text_delta("first answer"), ModelStreamEvent.completed()]
            raise ModelProviderError(
                "temporarily unavailable", provider="primary", status_code=503, retryable=True
            )

        primary = ScriptedModelProvider(name="primary", response_factory=primary_response)
        fallback = OpenAIProvider(api_key="unit-test", transport=_NoTransport())
        thinking = ThinkingConfig(effort="high")
        # gpt-4o has a known local incompatibility, not a possible backend refusal.
        with pytest.raises(ValueError, match="Local thinking incompatibility"):
            fallback.preflight_thinking(model="gpt-4o", thinking=thinking)
        app = CayuApp(
            session_store=store,
            execution_profile_policy=RecordingExecutionProfilePolicy(
                ExecutionProfilePolicyResult(
                    action=ExecutionProfilePolicyAction.ADOPT,
                    reason="Authorize the requested fallback plan.",
                    authority_decision=ExecutionProfileAuthorityDecision.AUTHORIZED,
                )
            ),
            enable_logging=False,
        )
        app.register_provider(primary, default=True)
        app.register_provider(fallback)
        app.register_agent(AgentSpec(name="agent", model="small", thinking=thinking))
        retry = RetryPolicy(max_attempts=1, initial_delay_s=0)
        try:
            initial = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="agent",
                        session_id="thinking-admission",
                        messages=[Message.text("user", "first")],
                        retry_policy=retry,
                    )
                )
            ]
            assert initial[-1].type is EventType.SESSION_COMPLETED
            before = await store.load("thinking-admission")
            transcript_before = await store.load_transcript(before.id)
            events = []
            rejection = None
            try:
                async for event in app.resume(
                    ResumeRequest(
                        session_id=before.id,
                        messages=[Message.text("user", "second")],
                        retry_policy=retry,
                        failover=ModelFailoverPolicy(
                            fallbacks=(ModelTarget(provider_name=fallback.name, model="gpt-4o"),),
                            max_total_attempts=2,
                        ),
                        profile_adoption=ExecutionProfileAdoptionIntent(
                            idempotency_key="add-fallback",
                            reason="Add an outage fallback.",
                            requested_by=ResolutionActor(
                                subject="maintainer", source=ResolutionActorSource.REQUEST
                            ),
                        ),
                    )
                ):
                    events.append(event)
            except ValueError as exc:
                rejection = exc
            assert rejection is not None, [
                (event.type, event.payload)
                for event in events
                if event.type is EventType.SESSION_FAILED
            ]
            assert "Local thinking incompatibility" in str(rejection)
            assert await store.load(before.id) == before
            assert await store.load_transcript(before.id) == transcript_before
            assert len(primary.requests) == 1
        finally:
            await app.aclose()
            if isinstance(store, SQLiteSessionStore):
                await store.close()

    asyncio.run(scenario())
