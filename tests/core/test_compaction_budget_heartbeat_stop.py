"""Completed compaction usage remains authoritative while its heartbeat stops."""

import asyncio
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from tests.core._explicit_compaction_fixtures import (
    UsageCompactionProvider,
    _create_profiled_session,
)

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.budgets.base import BudgetLimit, BudgetPolicy, BudgetReservation, InMemoryBudgetLedger
from cayu.budgets.pricing import ModelPrice, PriceBook
from cayu.context.base import CheckpointCompactionContextPolicy, ContextBuildError, ModelCompactor
from cayu.sessions.records import SessionIdentity, SessionStatus
from cayu.sessions.requests import CompactSessionRequest


def test_compactor_heartbeat_failure_during_stop_keeps_completed_usage():
    class Ledger(InMemoryBudgetLedger):
        def __init__(self):
            now = datetime.now(UTC)
            super().__init__(clock=lambda: now, reservation_ttl_seconds=1)
            self.calls = 0
            self.renewing = asyncio.Event()
            self.renewal_failed = asyncio.Event()

        async def heartbeat(self, *, reservation_id):
            self.calls += 1
            if self.calls == 2:
                self.renewing.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    self.renewal_failed.set()
                    raise OSError("renewal failed during shutdown") from None
            return await super().heartbeat(reservation_id=reservation_id)

    class Provider(UsageCompactionProvider):
        async def stream(self, request):
            await ledger.renewing.wait()
            async for event in super().stream(request):
                yield event

    async def scenario():
        provider = Provider()
        price = ModelPrice.fixed(
            provider_name=provider.name,
            model="summary-model",
            input_per_million=Decimal("1"),
            output_per_million=Decimal("2"),
        )
        limit = BudgetLimit(
            scope="app",
            max_estimated_cost=Decimal("1"),
            pricing=PriceBook(prices=(price,)),
            reservation=BudgetReservation(max_input_tokens=100, max_output_tokens=100),
        )
        app = CayuApp(
            budget_policy=BudgetPolicy(limits=(limit,)), budget_ledger=ledger, enable_logging=False
        )
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            context_policy=CheckpointCompactionContextPolicy(
                compactor=ModelCompactor(provider=provider, model="summary-model"),
                max_user_turns=1,
            ),
        )
        store = app.session_store
        created = await _create_profiled_session(
            app,
            store,
            RunRequest(agent_name="assistant", session_id="compaction-heartbeat-stop", messages=[]),
            identity=SessionIdentity(provider_name="fake", model="fake-model"),
        )
        transcript = [
            Message.text("user", "old"),
            Message.text("assistant", "old answer"),
            Message.text("user", "current"),
        ]
        await store.append_transcript_messages(created.id, transcript)
        completed = await store.update_status(created.id, SessionStatus.COMPLETED)
        request = CompactSessionRequest(
            session_id=created.id,
            idempotency_key="compact-once",
            expected_run_epoch=completed.run_epoch,
            expected_transcript_cursor=len(transcript),
        )
        with pytest.raises(ContextBuildError, match="lease was lost|Could not renew"):
            async for _ in app.compact_session(request):
                pass
        assert ledger.renewal_failed.is_set()
        assert provider.calls == 1
        (record,) = ledger._records.values()
        # The provider reported 8 input and 2 output tokens before renewal shutdown.
        assert record.actual_amount == Decimal("0.000012"), record.reason

    ledger = Ledger()
    asyncio.run(asyncio.wait_for(scenario(), timeout=30))
