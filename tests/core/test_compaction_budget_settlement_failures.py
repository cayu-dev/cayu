"""Compaction settlement failures retain concurrent reservation lease loss."""

import asyncio
from decimal import Decimal

import pytest
from tests.core._explicit_compaction_fixtures import (
    FinalRenewalFailureBudgetLedger,
    _create_profiled_session,
)
from tests.runtime.runtime_compaction_support import compaction_price_book
from tests.runtime.runtime_provider_support import FakeProvider

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.budgets.base import BudgetLimit, BudgetPolicy, BudgetReservation
from cayu.context.base import CheckpointCompactionContextPolicy, ContextBuildError, ModelCompactor
from cayu.providers.base import ModelStreamEvent
from cayu.sessions.records import SessionIdentity, SessionStatus
from cayu.sessions.requests import CompactSessionRequest


@pytest.mark.parametrize("mode", ["explicit", "automatic"])
def test_compaction_settlement_failure_preserves_lease_loss(mode: str) -> None:
    class Ledger(FinalRenewalFailureBudgetLedger):
        async def reconcile(self, *, actual_amount, **kwargs):
            assert actual_amount == Decimal("0.000008")
            raise OSError("ledger unavailable")

    async def run() -> None:
        ledger = Ledger()
        provider = FakeProvider([ModelStreamEvent.completed({"usage": {"input_tokens": 8}})])
        limit = BudgetLimit(
            scope="app",
            max_estimated_cost=Decimal("1"),
            pricing=compaction_price_book(),
            reservation=BudgetReservation(max_input_tokens=100, max_output_tokens=0),
        )
        app = CayuApp(
            budget_policy=BudgetPolicy(limits=(limit,)), budget_ledger=ledger, enable_logging=False
        )
        app.register_provider(FakeProvider([]), default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            context_policy=CheckpointCompactionContextPolicy(
                compactor=ModelCompactor(provider=provider, model="summary-model"),
                max_user_turns=1,
                compact_after_messages=2,
            ),
        )
        transcript = [
            Message.text("user", "old"),
            Message.text("assistant", "old answer"),
            Message.text("user", "current"),
        ]
        request = RunRequest(agent_name="assistant", session_id="lease-loss", messages=transcript)
        if mode == "explicit":
            store = app.session_store
            session = await _create_profiled_session(
                app,
                store,
                request,
                identity=SessionIdentity(provider_name="fake", model="fake-model"),
            )
            await store.append_transcript_messages(session.id, transcript)
            completed = await store.update_status(session.id, SessionStatus.COMPLETED)
            command = CompactSessionRequest(
                session_id=session.id,
                idempotency_key="compact",
                expected_run_epoch=completed.run_epoch,
                expected_transcript_cursor=len(transcript),
            )
            with pytest.raises(ContextBuildError, match="ledger unavailable") as caught:
                async for _ in app.compact_session(command):
                    pass
            failure = caught.value.cause
        else:
            with pytest.raises(OSError, match="ledger unavailable") as caught:
                async for _ in app.run(request):
                    pass
            failure = caught.value

        assert len(provider.requests) == 1
        assert ledger.heartbeat_calls == 2
        assert any("lease was lost" in note for note in failure.__notes__)

    asyncio.run(run())
