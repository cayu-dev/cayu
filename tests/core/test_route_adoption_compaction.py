"""A new fallback chain can change the effective model without a ResumeRequest.target."""

import asyncio

import pytest
from tests.core.test_session_model_switch import _NamedProvider
from tests.core.test_tool_approval_profile_adoption import _AdoptExplicitRequests, _intent

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.context.base import CheckpointCompactionContextPolicy
from cayu.evals.testing import model_facing_text
from cayu.providers.base import ModelProviderError, ModelStreamEvent
from cayu.providers.retry_policy import RetryPolicy
from cayu.sessions import InMemorySessionStore, ModelFailoverPolicy, ModelTarget
from cayu.storage.sqlite import SQLiteSessionStore


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("opaque_only", [False, True])
def test_route_adoption_compacts_each_user_message_once(tmp_path, backend, opaque_only):
    class Primary(_NamedProvider):
        async def stream(self, request):
            if not self.requests:
                self.requests.append(request)
                raise ModelProviderError(
                    "busy", provider=self.name, status_code=503, retryable=True
                )
            async for event in super().stream(request):
                yield event

    def route(name):
        return ModelFailoverPolicy(fallbacks=(ModelTarget(provider_name=name, model="large"),))

    async def run():
        sid = "chain-compaction"
        store = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(tmp_path / "chain.db")
        )
        done = [ModelStreamEvent.text_delta("Done"), ModelStreamEvent.completed()]
        first = [] if opaque_only else [ModelStreamEvent.text_delta("Ready")]
        first.append(
            ModelStreamEvent.completed(
                {"provider_state": [{"provider": "backup", "state": {"id": "r1"}}]}
            )
        )
        backup = _NamedProvider("backup", [first, done])
        primary = Primary("primary", [[], done])
        retry = RetryPolicy(max_attempts=1)
        try:
            async with CayuApp(
                session_store=store,
                enable_logging=False,
                execution_profile_policy=_AdoptExplicitRequests(),
            ) as app:
                app.register_provider(primary, default=True)
                app.register_provider(backup)
                app.register_provider(_NamedProvider("alternate", []))
                app.register_agent(
                    AgentSpec(name="agent", model="small"),
                    context_policy=CheckpointCompactionContextPolicy(
                        compact_after_messages=1, max_user_turns=1
                    ),
                )
                initial = RunRequest(
                    agent_name="agent",
                    session_id=sid,
                    retry_policy=retry,
                    messages=[Message.text("user", "Begin")],
                    failover=route("backup"),
                )
                assert [e async for e in app.run(initial)][-1].type is EventType.SESSION_COMPLETED
                constraint = "The shipment must go to Milan"
                second = ResumeRequest(
                    session_id=sid, retry_policy=retry, messages=[Message.text("user", constraint)]
                )
                assert [e async for e in app.resume(second)][-1].type is EventType.SESSION_COMPLETED
                assert len(backup.requests) == 2
                prior = (await store.load_checkpoint(sid))["context_compaction"]
                assert prior["compacted_transcript_cursor"] == 2
                assert constraint not in prior["summary"]
                third = ResumeRequest(
                    session_id=sid,
                    retry_policy=retry,
                    messages=[Message.text("user", "Where is the shipment going?")],
                    failover=route("alternate"),
                    profile_adoption=_intent("replace-backup"),
                )
                events = [e async for e in app.resume(third)]
                assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload
                assert len(primary.requests) == 2
                assert (await store.load_transcript(sid))[2] == Message.text("user", constraint)
                context = model_facing_text(primary.requests[-1])
                assert context.count(constraint) == 1, context
        finally:
            if backend == "sqlite":
                await store.close()

    asyncio.run(run())
