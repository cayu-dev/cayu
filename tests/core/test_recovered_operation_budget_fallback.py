from __future__ import annotations

import asyncio
from decimal import Decimal

import pytest
from tests.core.test_provider_operation_offline_recovery import (
    _BudgetedOfflineOperationProvider,
    _SimulatedProcessLoss,
)

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.budgets import BudgetLimit, BudgetPolicy, BudgetReservation, ModelPrice, PriceBook
from cayu.budgets.base import PUBLICATION_FALLBACK_BUDGET_REASON
from cayu.providers import ModelStreamEvent
from cayu.providers.operations import ProviderOperationStatus
from cayu.sessions import IncompleteSessionRecoveryRequest
from cayu.sessions.memory import InMemorySessionStore
from cayu.vaults.redaction import SecretRedactor


def test_recovered_operation_uses_prevalidated_fallback_for_unpublishable_amount():
    async def scenario():
        store = InMemorySessionStore()
        provider = _BudgetedOfflineOperationProvider()
        price = ModelPrice.fixed(
            provider_name=provider.name,
            model="fake-model",
            input_per_million=Decimal("6172839"),
            output_per_million=Decimal("0"),
        )
        limit = BudgetLimit(
            scope="app",
            max_estimated_cost=Decimal("24691356"),
            pricing=PriceBook(prices=(price,)),
            reservation=BudgetReservation(max_input_tokens=4_000_000, max_output_tokens=0),
        )
        app = CayuApp(
            session_store=store,
            budget_policy=BudgetPolicy(limits=(limit,)),
            secret_redactor=SecretRedactor("12345678"),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        session_id = "offline-publication-fallback"
        try:
            with pytest.raises(_SimulatedProcessLoss):
                async for event in app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id=session_id,
                        messages=[Message.text("user", "Finish in the background")],
                    )
                ):
                    assert event.type is not EventType.SESSION_FAILED, event.payload
            active = await store.load_active_model_completion_stage(session_id)
            assert active is not None
            (reservation_id,) = active.stage.reservation_ids
            provider.adapter.status = ProviderOperationStatus.COMPLETED
            provider.adapter.events = (
                ModelStreamEvent.text_delta("finished while offline"),
                ModelStreamEvent.completed(
                    {
                        "finish_reason": "stop",
                        "usage": {"input_tokens": 2_000_000, "output_tokens": 0},
                    }
                ),
            )
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=session_id, inactive_for_seconds=0)
            )
            events = await store.load_events(session_id)
            (settled,) = [e for e in events if e.type is EventType.BUDGET_RECONCILED]
            assert settled.payload["reservation_id"] == reservation_id
            assert settled.payload["reason"] == PUBLICATION_FALLBACK_BUDGET_REASON
            assert settled.payload["actual_amount"] == "24691356"
            assert provider.adapter.start_calls == 1
        finally:
            await app.aclose()

    asyncio.run(scenario())
