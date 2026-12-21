"""A reserving budget policy limit on an application that reaches models through a Gateway."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest
from tests.core.test_ceiling_gateway_prices import (
    MODEL,
    OPENAI,
    STEP,
    Gateway,
    _checks,
    _completed,
    _run,
    clock,  # noqa: F401 - the autouse fixture, applied here too
)
from tests.core.test_gateway_prices import listed
from tests.core.test_policy_gateway_prices import _app

from cayu import EventType
from cayu.budgets import BudgetLimit, BudgetReservation
from cayu.budgets.base import BudgetReservationRecoveryContext, budget_actual_cost_for_event
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage import SQLiteSessionStore
from cayu.storage.migrations import SchemaMode

RESERVATION = BudgetReservation(max_input_tokens=64, max_output_tokens=32)
# 64 input tokens at the catalog's 1000 nano-USD and 32 output tokens at 2000.
RESERVED = Decimal("0.000128")
RESERVING = BudgetLimit.usd(5, scope="app", reservation=RESERVATION)


def _payloads(events: list[Any], kind: EventType) -> list[dict[str, Any]]:
    return [event.payload for event in events if event.type is kind]


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def store(request, tmp_path) -> Any:
    """The session store, and with it the budget ledger: in memory, SQLite or PostgreSQL."""

    if request.param == "memory":
        yield InMemorySessionStore()
        return
    if request.param == "sqlite":
        opened: Any = SQLiteSessionStore(tmp_path / "cayu.sqlite", schema_mode=SchemaMode.CREATE)
    else:
        from cayu.storage.postgres import PostgresSessionStore

        dsn = request.getfixturevalue("postgres_test_dsn")
        opened = PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)
        await opened.ensure_schema()
    yield opened
    await opened.close()


@pytest.mark.anyio
async def test_a_reserving_limit_reserves_and_settles_a_gateway_step_at_its_prices(store) -> None:
    upstream = Gateway()
    app = _app(upstream, RESERVING, session_store=store)
    events = await _run(app, "s")
    assert _completed(events) and upstream.posts == 1 and upstream.reads == 1
    [reserved] = _payloads(events, EventType.BUDGET_RESERVED)
    [settled] = _payloads(events, EventType.BUDGET_RECONCILED)
    assert Decimal(reserved["requested"]) == RESERVED
    assert settled["settlement_kind"] == "completed"
    assert Decimal(settled["actual_amount"]) == STEP
    # The limit is the same one without a Gateway.
    without = await _run(_app(None, RESERVING), "s", OPENAI)
    assert {check["budget_limit_id"] for check in _checks(events)} == {
        check["budget_limit_id"] for check in _checks(without)
    }


@pytest.mark.anyio
async def test_a_price_that_changes_after_the_reservation_settles_at_the_reserved_book(
    clock,  # noqa: F811
) -> None:
    upstream = Gateway()
    app = _app(upstream, RESERVING)
    original = upstream.provider.stream

    def stream(request):
        # The catalog changes while the step is in flight, and another check reads it.
        upstream.rows = [listed(MODEL, input_nano_usd=5000)]
        clock.now += 301
        return original(request)

    upstream.provider.stream = stream
    events = await _run(app, "s")
    assert _completed(events)
    [reserved] = _payloads(events, EventType.BUDGET_RESERVED)
    [settled] = _payloads(events, EventType.BUDGET_RECONCILED)
    assert Decimal(reserved["requested"]) == RESERVED
    assert Decimal(settled["actual_amount"]) == STEP
    # The next step reserves at the new price.
    upstream.provider.stream = original
    later = await _run(app, "t")
    [reserved_later] = _payloads(later, EventType.BUDGET_RESERVED)
    assert Decimal(reserved_later["requested"]) == Decimal("0.000384")


@pytest.mark.anyio
async def test_a_catalog_read_between_check_and_reservation_keeps_the_admitted_price(
    clock,  # noqa: F811
) -> None:
    """Every limit of the step reserves at the price its check admitted it at."""

    upstream = Gateway()
    per_agent = BudgetLimit.usd(5, scope="agent", key="assistant", reservation=RESERVATION)
    app = _app(upstream, RESERVING, per_agent)
    controller = app._run_limit_controller
    reserve = controller.reserve_for_model_step

    async def after_another_run_reads(**arguments: Any) -> Any:
        # Another run reads a changed catalog after this step's check.
        upstream.rows = [listed(MODEL, input_nano_usd=5000)]
        clock.now += 301
        await app._policy_prices._read_each(app._policy_prices._registered(), retry=True)
        return await reserve(**arguments)

    controller.reserve_for_model_step = after_another_run_reads
    events = await _run(app, "s")
    assert _completed(events) and upstream.reads == 2
    reserved = _payloads(events, EventType.BUDGET_RESERVED)
    assert [Decimal(payload["requested"]) for payload in reserved] == [RESERVED, RESERVED]
    assert {
        Decimal(p["actual_amount"]) for p in _payloads(events, EventType.BUDGET_RECONCILED)
    } == {STEP}


@pytest.mark.anyio
async def test_a_catalog_that_cant_be_read_refuses_before_anything_is_reserved() -> None:
    upstream = Gateway()
    upstream.status = 503
    events = await _run(_app(upstream, RESERVING), "s")
    assert events[-1].type is EventType.SESSION_INTERRUPTED and upstream.posts == 0
    assert _payloads(events, EventType.BUDGET_RESERVED) == []
    assert "prices could not be read" in _checks(events)[0]["message"]


@pytest.mark.anyio
async def test_a_run_on_another_provider_reserves_at_the_limits_own_book() -> None:
    upstream = Gateway()
    upstream.status = 503
    events = await _run(_app(upstream, RESERVING), "s", OPENAI)
    assert _completed(events) and upstream.reads == 0
    [settled] = _payloads(events, EventType.BUDGET_RECONCILED)
    assert settled["settlement_kind"] == "completed"


@pytest.mark.anyio
async def test_a_recovery_record_keeps_the_book_the_reservation_was_priced_with() -> None:
    """A lost worker's recovery settles at the reserved book, not the limit's own."""

    from cayu.budgets.base import budget_limits_for_session
    from cayu.runtime._run_limits import BudgetStepReservation

    upstream = Gateway()
    app = _app(upstream, RESERVING)
    events = await _run(app, "s")
    [completed] = [event for event in events if event.type is EventType.MODEL_COMPLETED]
    session = await app.session_store.load(completed.session_id)
    assert session is not None
    # The ledger's own record of the reservation (the in-memory ledger keeps them here).
    [record] = app.budget_ledger._records.values()
    [limit] = budget_limits_for_session(
        policy=app.budget_policy, agent_name="assistant", causal_budget_id=session.causal_budget_id
    )
    book = app._policy_prices.supplied(limit, app._policy_prices.seen)
    assert book is not None
    reservation = BudgetStepReservation(limit=limit, record=record, pricing=book)
    # The record a background operation keeps for recovery, through its stored form.
    context = BudgetReservationRecoveryContext.model_validate_json(
        BudgetReservationRecoveryContext(
            reservation_id=record.reservation_id,
            budget_limit_id=record.budget_limit_id,
            limit=reservation.priced_limit,
            reservation_authority_sha256="0" * 64,
        ).model_dump_json()
    )
    assert context.limit is not None
    assert budget_actual_cost_for_event(limit=context.limit, event=completed).amount == STEP
    with pytest.raises(ValueError, match="unpriced"):
        budget_actual_cost_for_event(limit=limit, event=completed)


@pytest.mark.anyio
async def test_a_budget_charge_is_held_and_settled_at_the_gateways_prices(store) -> None:
    """A call made outside a provider, to a model the Gateway prices, under the same limit."""

    from cayu.budgets import BudgetCharges, UsageMetrics

    upstream = Gateway()
    app = _app(upstream, RESERVING, session_store=store)
    assert _completed(await _run(app, "s"))
    charges = BudgetCharges(app)
    charge = await charges.reserve(
        "s",
        "outside",
        provider_name=upstream.provider.name,
        model=MODEL,
        allowance=RESERVATION,
    )
    [reservation_id] = charge.reservation_ids
    held = await app.budget_ledger.load_reservation(reservation_id)
    assert held is not None and held.reserved_amount == RESERVED
    usage = UsageMetrics(input_tokens=10, output_tokens=2, total_tokens=12)
    await charges.settle("s", "outside", usage)
    settled = await app.budget_ledger.load_reservation(reservation_id)
    assert settled is not None and settled.status == "reconciled"
    assert settled.actual_amount == STEP
