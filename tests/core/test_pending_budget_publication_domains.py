"""An orphaned TTL release must not block unrelated model admissions."""

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from tests.core._budget_ledger_contract import _LoseFirstReservationAcknowledgement
from tests.core.test_model_budget_settlement_recovery import (
    _app,
    _budget_events,
    _budget_policy,
    _CompletedProvider,
    _MutableClock,
)

from cayu import EventType, Message, RunRequest
from cayu.budgets.base import BudgetPolicy, InMemoryBudgetLedger
from cayu.sessions.memory import InMemorySessionStore


@pytest.mark.parametrize("conflicting_amount", [False, True])
def test_global_recovery_checks_the_deleted_incarnation_reservation(
    conflicting_amount, monkeypatch
) -> None:
    async def scenario():
        clock = _MutableClock(datetime.now(UTC))
        store = InMemorySessionStore()
        ledger = InMemoryBudgetLedger(clock=clock, reservation_ttl_seconds=60)
        wrapped = _LoseFirstReservationAcknowledgement(ledger)
        provider = _CompletedProvider()
        # Leave room for both the replacement and the independent caller.
        limit = _budget_policy().limits[0].model_copy(update={"max_estimated_cost": Decimal("2")})
        app = _app(
            store, wrapped, provider, clock=clock, budget_policy=BudgetPolicy(limits=(limit,))
        )

        async def run(session_id):
            request = RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "hello")],
            )
            return [event async for event in app.run(request)]

        # Losing the reservation acknowledgement precedes the session store's claim.
        assert (await run("job"))[-1].type is EventType.SESSION_FAILED
        assert not provider.requests
        old = await store.load("job")
        assert wrapped.lost_reservation_id is not None
        await store.delete_session("job")
        clock.value += timedelta(seconds=61)
        # Reserving for the replacement reaps the old lease in the same ledger.
        await run("job")
        assert (await store.load("job")).instance_id != old.instance_id
        [orphan] = await ledger.list_pending_settlements(session_id="job")
        assert orphan.reservation_id == wrapped.lost_reservation_id
        assert orphan.event.payload["session_instance_id"] == old.instance_id
        assert orphan.event not in await _budget_events(store, "job")

        if conflicting_amount:
            load = wrapped.load_reservation

            async def mismatched(reservation_id):
                record = await load(reservation_id)
                if reservation_id == orphan.reservation_id:
                    return record.model_copy(update={"reserved_amount": record.reserved_amount + 1})
                return record

            monkeypatch.setattr(wrapped, "load_reservation", mismatched)
        events = await run("unrelated")
        if conflicting_amount:
            assert events[-1].type is EventType.SESSION_FAILED
            assert "incarnation" in events[-1].payload["error"]
        else:
            assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload.get("error")
        assert orphan in await ledger.list_pending_settlements()
        assert orphan.event not in await _budget_events(store, "job")
        await app.aclose()

    asyncio.run(scenario())
