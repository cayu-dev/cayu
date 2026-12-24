"""Compaction reservations allow the provider to add billing evidence at completion."""

import asyncio
from decimal import Decimal

import pytest
from tests.core.test_prompt_cache_compactor import (
    OverflowThenSuccessProvider,
    RestartStablePromptCacheCompactor,
    SuccessfulOverflowCompactionProvider,
    _restart_compaction_budget_policy,
)
from tests.runtime.runtime_compaction_support import compaction_price_book
from tests.runtime.runtime_provider_support import FakeProvider

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.budgets.base import BudgetLimit, BudgetPolicy, BudgetReservation, InMemoryBudgetLedger
from cayu.budgets.billing import BillingIdentity
from cayu.context.base import CheckpointCompactionContextPolicy, ModelCompactor
from cayu.providers import ModelStreamEvent
from cayu.runtime._model_completion_contracts import ModelCompletionManualRecoveryRequired
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest


def test_overflow_compaction_accepts_completed_billing_evidence():
    class SummaryProvider(SuccessfulOverflowCompactionProvider):
        async def billing_identity_for_request(self, request):
            return BillingIdentity(
                provider_name=self.billing_provider_name, resource_id=request.model
            )

        def billing_identity_for_completion(self, identity, payload):
            return identity.model_copy(
                update={"completion_evidence": {"effective_tier": "standard"}}
            )

    async def scenario():
        main = OverflowThenSuccessProvider()
        summary = SummaryProvider()
        app = CayuApp(
            budget_policy=_restart_compaction_budget_policy(
                assistant_model="assistant-model", compactor_model="compactor-model"
            ),
            enable_logging=False,
        )
        app.register_provider(main, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="assistant-model"),
            context_overflow_policy=CheckpointCompactionContextPolicy(
                compactor=RestartStablePromptCacheCompactor(
                    provider=summary, model="compactor-model"
                ),
                max_user_turns=1,
                compact_after_messages=1,
            ),
        )
        request = RunRequest(
            agent_name="assistant",
            session_id="overflow-compaction-billing",
            messages=[Message.text("user", "old request"), Message.text("user", "current request")],
        )
        events = [event async for event in app.run(request)]
        assert events[-1].type is EventType.SESSION_COMPLETED
        assert len(main.requests) == 2 and len(summary.requests) == 1
        assert (
            await app.session_store.load_active_model_completion_stage(request.session_id) is None
        )

    asyncio.run(scenario())


def test_partial_compaction_recovery_accepts_completed_billing_evidence():
    class Ledger(InMemoryBudgetLedger):
        calls = 0

        async def reconcile(self, **kwargs):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("second reconciliation failed")
            return await super().reconcile(**kwargs)

    class CompactorProvider(FakeProvider):
        async def billing_identity_for_request(self, request):
            return BillingIdentity(provider_name=self.name, resource_id=request.model)

        def billing_identity_for_completion(self, identity, payload):
            return identity.model_copy(
                update={"completion_evidence": {"effective_tier": "standard"}}
            )

    async def scenario():
        ledger = Ledger()
        summary = CompactorProvider(
            [
                ModelStreamEvent.text_delta("summary"),
                ModelStreamEvent.completed({"usage": {"input_tokens": 1, "output_tokens": 0}}),
            ]
        )
        main = FakeProvider([ModelStreamEvent.completed({})])
        limits = tuple(
            BudgetLimit(
                scope=scope,
                key=key,
                max_estimated_cost=Decimal("1"),
                pricing=compaction_price_book(),
                reservation=BudgetReservation(max_input_tokens=10, max_output_tokens=0),
            )
            for scope, key in (("app", None), ("agent", "assistant"))
        )
        app = CayuApp(budget_policy=BudgetPolicy(limits=limits), budget_ledger=ledger)
        app.register_provider(main, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            context_policy=CheckpointCompactionContextPolicy(
                compactor=ModelCompactor(provider=summary, model="summary-model"),
                max_user_turns=1,
                compact_after_messages=2,
            ),
        )
        session_id = "partial-compaction-billing"
        request = RunRequest(
            session_id=session_id,
            agent_name="assistant",
            messages=[
                Message.text("user", "old"),
                Message.text("assistant", "old answer"),
                Message.text("user", "current"),
            ],
        )
        with pytest.raises(RuntimeError):
            async for _ in app.run(request):
                pass
        assert ledger.calls == 2
        active = await app.session_store.load_active_model_completion_stage(session_id)
        assert active.stage.state == "completed"
        first, second = ledger._records.values()
        assert first.status == "reconciled" and second.status == "active"
        assert first.billing_identity.completion_evidence == {"effective_tier": "standard"}
        assert first.actual_amount == Decimal("0.000001")

        # As in the ordinary partial settlement case, promote the completed stage
        # before reporting that the compaction checkpoint is not available.
        with pytest.raises(ModelCompletionManualRecoveryRequired, match="promoted without"):
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=session_id, inactive_for_seconds=0)
            )
        assert await ledger.load_reservation(first.reservation_id) == first
        assert (await ledger.load_reservation(second.reservation_id)).status == "reconciled"
        assert await app.session_store.load_active_model_completion_stage(session_id) is None
        assert len(summary.requests) == 1 and not main.requests

    asyncio.run(scenario())
