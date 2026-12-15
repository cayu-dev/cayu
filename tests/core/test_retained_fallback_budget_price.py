"""Budget admission follows a retained fallback rather than its unused primary."""

from __future__ import annotations

from decimal import Decimal

import pytest
from tests.core.test_execution_profiles import RecordingExecutionProfilePolicy
from tests.core.test_model_failover_recovery import _RecoveryProvider

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.approvals.tools import ResolutionActor, ResolutionActorSource
from cayu.budgets import BudgetLimit, ModelPrice, PriceBook
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime.execution_profiles import (
    ExecutionProfileAdoptionIntent,
    ExecutionProfileAuthorityDecision,
    ExecutionProfilePolicyAction,
    ExecutionProfilePolicyResult,
)
from cayu.sessions import InMemorySessionStore, ModelFailoverPolicy, ModelTarget
from cayu.storage.sqlite import SQLiteSessionStore


@pytest.mark.anyio
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("price_unused_primary", [True, False])
async def test_retained_fallback_uses_its_own_run_budget_price(
    tmp_path, backend, price_unused_primary
):
    store = (
        InMemorySessionStore()
        if backend == "memory"
        else SQLiteSessionStore(tmp_path / "fallback-budget.sqlite")
    )
    policy = RecordingExecutionProfilePolicy(
        ExecutionProfilePolicyResult(
            action=ExecutionProfilePolicyAction.ADOPT,
            reason="Authorize the new turn's run budget.",
            authority_decision=ExecutionProfileAuthorityDecision.AUTHORIZED,
        )
    )
    app = CayuApp(session_store=store, execution_profile_policy=policy, enable_logging=False)
    primary, backup = _RecoveryProvider("primary"), _RecoveryProvider("backup")
    app.register_provider(primary, default=True)
    app.register_provider(backup)
    app.register_agent(AgentSpec(name="agent", model="small"))
    retry = RetryPolicy(max_attempts=1, initial_delay_s=0)
    try:
        initial = [
            event
            async for event in app.run(
                RunRequest(
                    session_id="retained-fallback-budget",
                    agent_name="agent",
                    messages=[Message.text("user", "First answer")],
                    retry_policy=retry,
                    failover=ModelFailoverPolicy(
                        fallbacks=(ModelTarget(provider_name="backup", model="large"),)
                    ),
                )
            )
        ]
        assert initial[-1].type is EventType.SESSION_COMPLETED
        assert len(primary.requests) == len(backup.requests) == 1
        checkpoint = await store.load_checkpoint("retained-fallback-budget")
        assert checkpoint["model_failover"]["candidate_index"] == 1

        targets = [("backup", "large")]
        if price_unused_primary:
            targets.append(("primary", "small"))
        budget = BudgetLimit(
            scope="run",
            max_estimated_cost=Decimal("1"),
            pricing=PriceBook(
                prices=tuple(
                    ModelPrice.fixed(
                        provider_name=provider,
                        model=model,
                        input_per_million=Decimal("1"),
                        output_per_million=Decimal("0"),
                    )
                    for provider, model in targets
                )
            ),
        )
        resumed = [
            event
            async for event in app.resume(
                ResumeRequest(
                    session_id="retained-fallback-budget",
                    messages=[Message.text("user", "Second answer")],
                    retry_policy=retry,
                    budget_limits=(budget,),
                    profile_adoption=ExecutionProfileAdoptionIntent(
                        idempotency_key="adopt-run-budget",
                        reason="Add a strict budget for the selected fallback.",
                        requested_by=ResolutionActor(
                            subject="maintainer", source=ResolutionActorSource.REQUEST
                        ),
                    ),
                )
            )
        ]
        checkpoint = await store.load_checkpoint("retained-fallback-budget")
        assert checkpoint["model_failover"]["candidate_index"] == 1
        assert len(primary.requests) == 1
        assert resumed[-1].type is EventType.SESSION_COMPLETED, (
            resumed[-1].payload.get("message"),
            len(backup.requests),
        )
        assert len(backup.requests) == 2
    finally:
        await app.aclose()
        if backend == "sqlite":
            await store.close()
