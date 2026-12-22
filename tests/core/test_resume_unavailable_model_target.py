"""A routed resume needs usable model targets, not just compatible adapters."""

import pytest
from tests.core.test_execution_profiles import RecordingExecutionProfilePolicy

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.approvals.tools import ResolutionActor, ResolutionActorSource
from cayu.evals import ScriptedModelProvider
from cayu.providers.base import ModelProviderError, ModelStreamEvent, ProviderNotConfigured
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime.execution_profiles import (
    ExecutionProfileAdoptionIntent,
    ExecutionProfileAuthorityDecision,
    ExecutionProfilePolicyAction,
    ExecutionProfilePolicyResult,
)
from cayu.sessions import InMemorySessionStore, ModelFailoverPolicy, ModelTarget
from cayu.storage import SQLiteSessionStore


class RoutedProvider(ScriptedModelProvider):
    def preflight_model_target(self, *, model):
        if model == "backup":
            raise ProviderNotConfigured("Backup model is not configured")


@pytest.mark.anyio
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("entrance", ["run", "resume"])
async def test_reject_unconfigured_model_before_route_admission(
    backend, entrance, sqlite_resources
):
    async with sqlite_resources as resources:
        store = (
            InMemorySessionStore()
            if backend == "memory"
            else resources.own(SQLiteSessionStore(resources.path()))
        )

        def respond(request):
            if len(provider.requests) == 1:
                return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
            raise ModelProviderError("busy", provider="route", status_code=503, retryable=True)

        provider = RoutedProvider(name="route", response_factory=respond)
        policy = RecordingExecutionProfilePolicy(
            ExecutionProfilePolicyResult(
                action=ExecutionProfilePolicyAction.ADOPT,
                reason="Allow the new route",
                authority_decision=ExecutionProfileAuthorityDecision.AUTHORIZED,
            )
        )
        async with CayuApp(
            session_store=store, execution_profile_policy=policy, enable_logging=False
        ) as app:
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="assistant", model="primary"))
            sid = "route-admission"
            retry = RetryPolicy(max_attempts=1)
            first = RunRequest(
                agent_name="assistant",
                session_id=sid,
                retry_policy=retry,
                messages=[Message.text("user", "first")],
            )
            route = ModelFailoverPolicy(
                fallbacks=(ModelTarget(provider_name="route", model="backup"),)
            )
            if entrance == "run":
                stream = app.run(first.model_copy(update={"failover": route}))
            else:
                initial = [event async for event in app.run(first)]
                assert initial[-1].type is EventType.SESSION_COMPLETED
                stream = app.resume(
                    ResumeRequest(
                        session_id=sid,
                        retry_policy=retry,
                        failover=route,
                        messages=[Message.text("user", "next")],
                        profile_adoption=ExecutionProfileAdoptionIntent(
                            idempotency_key="new-route",
                            reason="Use the backup when busy",
                            requested_by=ResolutionActor(
                                subject="owner", source=ResolutionActorSource.REQUEST
                            ),
                        ),
                    )
                )
            before = await store.load(sid)
            calls = len(provider.requests)
            try:
                events = [event async for event in stream]
            except ProviderNotConfigured as error:
                assert "Backup model" in str(error)
            else:
                pytest.fail(
                    f"Admitted unavailable route: {len(provider.requests) - calls} new calls, "
                    f"{events[-1].type.value}: {events[-1].payload.get('error')}"
                )
            assert await store.load(sid) == before
            assert len(provider.requests) == calls
