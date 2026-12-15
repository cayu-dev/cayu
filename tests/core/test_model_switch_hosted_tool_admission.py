"""A model switch cannot commit provider-hosted authority its target rejects."""

from __future__ import annotations

import asyncio

import pytest
from tests.core.test_execution_profiles import RecordingExecutionProfilePolicy
from tests.core.test_openai_provider import RecordingTransport

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.approvals.tools import ResolutionActor, ResolutionActorSource
from cayu.execution_profiles import (
    ExecutionProfileAdoptionIntent,
    ExecutionProfileAuthorityDecision,
    ExecutionProfilePolicyAction,
    ExecutionProfilePolicyResult,
)
from cayu.providers import AnthropicProvider, OpenAIProvider
from cayu.providers.hosted import HostedToolCapabilityError, OpenAIWebSearch
from cayu.sessions import InMemorySessionStore, ModelTarget
from cayu.storage import SQLiteSessionStore


class _UnusedTransport:
    def __getattr__(self, name):
        raise AssertionError("An unsupported target must not contact its transport.")


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_model_switch_rejects_unsupported_hosted_search_before_admission(tmp_path, backend):
    async def scenario():
        store = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(tmp_path / "hosted-search-switch.sqlite")
        )
        transport = RecordingTransport(
            stream_events=[
                [
                    {
                        "type": "response.completed",
                        "response": {
                            "id": "resp-search",
                            "model": "gpt-5.6",
                            "status": "completed",
                            "output": [
                                {
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [{"type": "output_text", "text": "done"}],
                                }
                            ],
                            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                        },
                    }
                ]
            ]
        )
        app = CayuApp(
            session_store=store,
            execution_profile_policy=RecordingExecutionProfilePolicy(
                ExecutionProfilePolicyResult(
                    action=ExecutionProfilePolicyAction.ADOPT,
                    reason="Authorize the requested provider switch.",
                    authority_decision=ExecutionProfileAuthorityDecision.AUTHORIZED,
                )
            ),
            enable_logging=False,
        )
        app.register_provider(OpenAIProvider(api_key="test-key", transport=transport), default=True)
        app.register_provider(AnthropicProvider(api_key="test-key", transport=_UnusedTransport()))
        app.register_agent(
            AgentSpec(name="assistant", model="gpt-5.6"), hosted_tools=[OpenAIWebSearch()]
        )
        try:
            initial = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id="hosted-search-switch",
                        messages=[Message.text("user", "Search for the first answer")],
                    )
                )
            ]
            assert initial[-1].type is EventType.SESSION_COMPLETED
            before = await store.load("hosted-search-switch")
            before_transcript = await store.load_transcript(before.id)
            before_events = await store.load_events(before.id)
            rejection = None
            resumed = []
            try:
                resumed = [
                    event
                    async for event in app.resume(
                        ResumeRequest(
                            session_id=before.id,
                            target=ModelTarget(
                                provider_name="anthropic", model="claude-sonnet-4-6"
                            ),
                            messages=[Message.text("user", "Search for the next answer")],
                            profile_adoption=ExecutionProfileAdoptionIntent(
                                idempotency_key="switch-provider",
                                reason="Use the requested provider for this turn.",
                                requested_by=ResolutionActor(
                                    subject="operator", source=ResolutionActorSource.REQUEST
                                ),
                            ),
                        )
                    )
                ]
            except HostedToolCapabilityError as error:
                rejection = error
            current = await store.load(before.id)
            assert rejection is not None, {
                "provider": current.provider_name,
                "status": current.status.value,
                "run_epoch": current.run_epoch,
                "errors": [
                    event.payload.get("error")
                    for event in resumed
                    if event.type is EventType.SESSION_FAILED
                ],
            }
            assert current == before
            assert await store.load_transcript(before.id) == before_transcript
            assert await store.load_events(before.id) == before_events
            assert len(transport.calls) == 1
        finally:
            await app.aclose()
            if isinstance(store, SQLiteSessionStore):
                await store.close()

    asyncio.run(scenario())
