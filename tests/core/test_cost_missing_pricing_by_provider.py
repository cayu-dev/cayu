"""Cost totals count the steps and attempts with no price by the provider that served them."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import pytest

from cayu.budgets.pricing import (
    ModelPrice,
    PriceBook,
    SessionCostSummary,
    estimate_session_cost,
    session_cost_totals,
)
from cayu.events import Event, EventType
from cayu.runtime._cost_accounting import CostAccountingReducer, cost_group_key
from cayu.runtime._cost_accounting_refresh import CostAccountingAuthority, CostAccountingRead
from cayu.sessions.event_queries import EventQuery

START = datetime(2026, 1, 1, tzinfo=UTC)


def _price(provider_name: str, model: str) -> ModelPrice:
    return ModelPrice.fixed(
        provider_name=provider_name,
        model=model,
        input_per_million=Decimal("1"),
        output_per_million=Decimal("2"),
    )


PRICES = PriceBook(prices=(_price("openai", "gpt-test"),))
# The same, and the Gateway's model too, as a catalog read adds it.
WITH_GATEWAY = PriceBook(prices=(_price("openai", "gpt-test"), _price("gateway", "example/a")))


def _event(
    session_id: str,
    provider_name: str,
    model: str,
    second: int,
    *,
    auxiliary: bool = False,
    usage: bool = True,
) -> Event:
    payload: dict = {"provider_name": provider_name, "model": model}
    if usage:
        payload["usage_metrics"] = {
            "provider_name": provider_name,
            "model": model,
            "input_tokens": 10,
            "output_tokens": 2,
            "total_tokens": 12,
        }
    return Event(
        type=EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED if auxiliary else EventType.MODEL_COMPLETED,
        session_id=session_id,
        timestamp=START + timedelta(seconds=second),
        payload=payload,
    )


def _events(session_id: str) -> list[Event]:
    return [
        _event(session_id, "openai", "gpt-test", 0),
        _event(session_id, "gateway", "example/a", 1),
        _event(session_id, "gateway", "example/a", 2, auxiliary=True),
        _event(session_id, "other", "mystery", 3),
        # No usage: nobody's prices can count it, so it counts under no provider.
        _event(session_id, "gateway", "example/a", 4, usage=False),
        _event(session_id, "openai", "unlisted", 5, auxiliary=True, usage=False),
    ]


def _reduced(events: list[Event], pricing: PriceBook = PRICES):
    reducer = CostAccountingReducer(
        EventQuery(session_id="session"), pricing, currency="USD", details=True
    )
    rows = sorted(enumerate(events, 1), key=lambda row: (cost_group_key(row[1]), row[0]))
    for sequence, event in rows:
        reducer.add(sequence, event)
    return reducer.snapshot()


def test_totals_and_details_count_missing_pricing_by_provider() -> None:
    events = _events("session")
    snapshot = _reduced(events)
    assert snapshot.totals.missing_pricing_by_provider == {"gateway": 2, "other": 1}
    assert snapshot.totals.missing_pricing_model_steps == 2
    assert snapshot.details is not None
    assert snapshot.details.missing_pricing_by_provider == {"gateway": 2, "other": 1}
    estimate = estimate_session_cost(session_id="session", events=events, pricing=PRICES)
    assert estimate.missing_pricing_by_provider == {"gateway": 2, "other": 1}
    assert session_cost_totals(estimate) == snapshot.totals
    # The Gateway's prices leave only the other provider's gap.
    assert _reduced(events, WITH_GATEWAY).totals.missing_pricing_by_provider == {"other": 1}


def test_it_stays_out_of_dumps_and_a_summary_counts_it_again() -> None:
    estimate = estimate_session_cost(
        session_id="session", events=_events("session"), pricing=PRICES
    )
    dumped = estimate.model_dump(mode="json")
    assert "missing_pricing_by_provider" not in dumped
    assert SessionCostSummary.model_validate(dumped) == estimate
    with pytest.raises(ValueError, match="must match the line items"):
        SessionCostSummary.model_validate({**dumped, "missing_pricing_by_provider": {"other": 2}})
    totals = session_cost_totals(estimate)
    with pytest.raises(ValueError, match="cannot exceed the unpriced counts"):
        totals.model_validate(
            {**totals.model_dump(), "missing_pricing_by_provider": {"gateway": 9}}
        )
    with pytest.raises(ValueError, match="must be positive"):
        totals.model_validate({**totals.model_dump(), "missing_pricing_by_provider": {"x": 0}})


def test_a_cursor_signature_binds_the_counts() -> None:
    read = CostAccountingRead(EventQuery(session_id="session"), PRICES, currency="USD")
    rows = sorted(
        enumerate(_events("session"), 1), key=lambda row: (cost_group_key(row[1]), row[0])
    )
    for sequence, event in rows:
        read.add(sequence, event)
    authority = CostAccountingAuthority()
    snapshot = authority.authorize(read.snapshot())
    assert authority.verify(snapshot)
    assert snapshot.durable_totals is not None
    changed = snapshot.durable_totals.model_copy(
        update={"missing_pricing_by_provider": {"other": 1}}
    )
    assert not authority.verify(snapshot.model_copy(update={"durable_totals": changed}))


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_each_store_keeps_the_counts_through_incremental_refreshes(
    backend: str, tmp_path, request, monkeypatch
) -> None:
    from cayu.messages import Message
    from cayu.sessions.memory import InMemorySessionStore
    from cayu.sessions.records import SessionIdentity
    from cayu.sessions.requests import RunRequest
    from cayu.storage import PostgresSessionStore, SQLiteSessionStore
    from cayu.storage.migrations import SchemaMode

    incremental: list[bool] = []
    original = CostAccountingRead.snapshot

    def observed(self):
        incremental.append(self.incremental)
        return original(self)

    monkeypatch.setattr(CostAccountingRead, "snapshot", observed)

    async def run() -> None:
        if backend == "memory":
            store = InMemorySessionStore()
        elif backend == "sqlite":
            store = SQLiteSessionStore(tmp_path / "costs.sqlite")
        else:
            store = PostgresSessionStore(
                request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
            )
        session_id = f"gaps-{uuid4()}"
        try:
            await store.create(
                RunRequest(
                    session_id=session_id,
                    agent_name="assistant",
                    messages=[Message.text("user", "hi")],
                ),
                identity=SessionIdentity(provider_name="openai", model="gpt-test"),
            )
            await store.append_events(session_id, _events(session_id))
            whole = EventQuery(
                session_id=session_id, since=START, until=START + timedelta(seconds=60)
            )
            cold = await store.read_cost_accounting(whole, PRICES)
            assert cold.totals.missing_pricing_by_provider == {"gateway": 2, "other": 1}

            # New spend: the refresh adds its group's counts to the kept ones.
            await store.append_events(
                session_id, [_event(session_id, "other", "mystery", 6, auxiliary=True)]
            )
            incremental.clear()
            added = await store.read_cost_accounting(whole, PRICES, previous=cold)
            assert incremental == [True]
            assert added.totals.missing_pricing_by_provider == {"gateway": 2, "other": 2}
            assert added.totals == (await store.read_cost_accounting(whole, PRICES)).totals

            # A window that no longer holds the Gateway's steps drops them from the
            # counts, and a provider left with none leaves the counts.
            later = EventQuery(
                session_id=session_id,
                since=START + timedelta(seconds=3),
                until=START + timedelta(seconds=60),
            )
            incremental.clear()
            moved = await store.read_cost_accounting(later, PRICES, previous=added)
            assert incremental == [True]
            assert moved.totals.missing_pricing_by_provider == {"other": 2}
            assert moved.totals == (await store.read_cost_accounting(later, PRICES)).totals
        finally:
            close = getattr(store, "close", None)
            if close is not None:
                await close()

    asyncio.run(run())


def test_a_gap_counts_under_the_provider_that_bills_it() -> None:
    from cayu.budgets.billing import BillingIdentity
    from cayu.budgets.pricing import _unpriced_line_item, missing_pricing_counted

    def item(provider_name, billing=None):
        return _unpriced_line_item(
            model_step=1,
            provider_name=provider_name,
            requested_model="example/a",
            model="example/a",
            currency="USD",
            reason="no matching model pricing",
            billing_identity=billing,
        )

    # A route served by one adapter and billed by the Gateway counts under the Gateway,
    # case-insensitively, as price books match provider names.
    billed = BillingIdentity(provider_name="Cayu_Gateway", resource_id="example/a")
    assert item("scripted", billed).unpriced_reason == "missing_pricing"
    assert missing_pricing_counted(item("scripted", billed)) == "cayu_gateway"
    assert missing_pricing_counted(item("OpenAI")) == "openai"
    assert missing_pricing_counted(item(None)) is None


def test_a_summary_without_its_counts_takes_them_from_its_line_items() -> None:
    estimate = estimate_session_cost(
        session_id="session", events=_events("session"), pricing=PRICES
    )
    dumped = estimate.model_dump(mode="json")
    # An explicit empty count that disagrees with the items is refused, not taken.
    with pytest.raises(ValueError, match="must match the line items"):
        SessionCostSummary.model_validate({**dumped, "missing_pricing_by_provider": {}})
    # Counts the line items can't support under the totals are refused after deriving.
    with pytest.raises(ValueError, match="cannot exceed the unpriced counts"):
        SessionCostSummary.model_validate({**dumped, "missing_pricing_model_steps": 0})
