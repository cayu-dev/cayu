"""The code's own budget limits on an application that reaches models through a Gateway."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from typing import Any

import pytest
from tests.core.test_ceiling_gateway_prices import (
    OPENAI,
    STEP,
    Gateway,
    _checks,
    _completed,
    _resume,
    _run,
    _spent,
    clock,  # noqa: F401 - the autouse fixture, applied here too
    register,
)

from cayu import CayuApp, EventType, Message, RunRequest
from cayu.budgets import BudgetLimit, BudgetPolicy, BudgetReservation, BudgetWindow, ModelPrice
from cayu.budgets.pricing import default_price_book
from cayu.budgets.run_limits import RunLimits

MONTH = BudgetWindow.calendar(period="month")


def _app(upstream: Gateway | None, *limits: BudgetLimit, **options: Any) -> CayuApp:
    """An app whose code sets ``limits``, with no managed settings, the Gateway and a
    provider beside it."""

    app = CayuApp(
        enable_logging=False,
        budget_policy=BudgetPolicy(limits=limits or (BudgetLimit.usd(5, scope="app"),)),
        **options,
    )
    return register(app, upstream)


@pytest.mark.parametrize(
    "limit",
    [
        BudgetLimit.usd(5, scope="app", window=MONTH),
        BudgetLimit.usd(5, scope="agent", key="assistant"),
        # The application's own prices on top of the bundled book.
        BudgetLimit.usd(
            5,
            scope="app",
            pricing=default_price_book().with_prices(
                ModelPrice.fixed(
                    provider_name="openai",
                    model="example-own",
                    input_per_million=Decimal(1),
                    output_per_million=Decimal(1),
                )
            ),
        ),
    ],
    ids=["app", "agent", "own-prices-on-the-bundled-book"],
)
def test_a_code_limit_without_a_book_of_its_own_prices_gateway_runs(limit: BudgetLimit) -> None:
    async def scenario() -> None:
        upstream = Gateway()
        app = _app(upstream, limit)
        before = app.budget_policy
        assert _completed(await _run(app, "s"))
        again = await _resume(app, "s")
        assert _completed(again) and _spent(again) == STEP
        assert upstream.posts == 2 and upstream.reads == 1
        # The policy and the limit's identity are the same with or without a Gateway.
        assert app.budget_policy == before
        without = await _run(_app(None, limit), "s", OPENAI)
        assert _checks(again)[0]["budget_limit_id"] == _checks(without)[0]["budget_limit_id"]

    asyncio.run(scenario())


def test_a_reserving_code_limit_keeps_its_own_book() -> None:
    """The ledger reserves at the limit's own prices, so the catalog isn't asked."""

    async def scenario() -> None:
        upstream = Gateway()
        reserving = BudgetLimit.usd(
            5,
            scope="app",
            reservation=BudgetReservation(max_input_tokens=64, max_output_tokens=32),
        )
        events = await _run(_app(upstream, reserving), "s")
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        assert upstream.reads == 0 and upstream.posts == 0
        assert _checks(events)[-1]["message"].endswith("no matching model pricing.")

    asyncio.run(scenario())


def test_a_bundled_book_edited_by_the_code_is_its_own() -> None:
    """A book narrowed from the bundled one, as to approved models, gets no Gateway price."""

    async def scenario() -> None:
        upstream = Gateway()
        bundled = default_price_book()
        narrowed = bundled.model_copy(update={"prices": bundled.prices[:1]})
        events = await _run(_app(upstream, BudgetLimit.usd(5, scope="app", pricing=narrowed)), "s")
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        assert upstream.reads == 0 and upstream.posts == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("status", [200, 503])
def test_a_new_process_on_another_provider_reads_the_catalog_once(status: int) -> None:
    async def scenario() -> None:
        upstream = Gateway()
        first = _app(upstream)
        assert _completed(await _run(first, "spent"))
        upstream.status, upstream.reads = status, 0
        restarted = _app(
            upstream, session_store=first.session_store, budget_store=first.budget_store
        )
        events = await _run(restarted, "beside", OPENAI)
        assert upstream.reads == 1
        if status == 200:
            assert _completed(events) and _spent(events) == STEP
            return
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        assert "prices could not be read: GatewayPricesUnavailable" in _checks(events)[0]["message"]

    asyncio.run(scenario())


def test_a_run_on_another_provider_without_gateway_spend_reads_nothing() -> None:
    async def scenario() -> None:
        upstream = Gateway()
        upstream.status = 503
        assert _completed(await _run(_app(upstream), "beside", OPENAI))
        assert upstream.reads == 0

    asyncio.run(scenario())


def test_a_final_catalog_failure_refuses_after_one_read() -> None:
    async def scenario() -> None:
        upstream = Gateway()
        upstream.statuses = [403]
        refused = await _run(_app(upstream), "s")
        assert refused[-1].type is EventType.SESSION_INTERRUPTED
        assert upstream.reads == 1 and upstream.posts == 0
        assert "prices could not be read" in _checks(refused)[0]["message"]

    asyncio.run(scenario())


def test_a_rate_limited_catalog_is_read_again_after_its_retry_after() -> None:
    async def scenario() -> None:
        upstream = Gateway()
        upstream.statuses = [429]
        upstream.failure_headers = {"Retry-After": "1"}
        assert _completed(await _run(_app(upstream), "s"))
        assert upstream.reads == 2 and upstream.posts == 1
        first, second = upstream.read_at
        assert second - first >= 1

    asyncio.run(scenario())


def test_a_stalled_catalog_ends_at_the_runs_elapsed_limit() -> None:
    async def scenario() -> None:
        upstream = Gateway()
        upstream.stalled = asyncio.Event()
        request = RunRequest(
            session_id="s",
            agent_name="assistant",
            messages=[Message.text("user", "Hi")],
            limits=RunLimits(max_elapsed_seconds=1),
        )
        events = [event async for event in _app(upstream).run(request)]
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        assert "elapsed_seconds" in json.dumps(events[-1].payload)
        assert upstream.reads == 1 and upstream.posts == 0
        upstream.stalled.set()

    asyncio.run(asyncio.wait_for(scenario(), 30))


def test_a_policy_set_later_is_served_too() -> None:
    async def scenario() -> None:
        upstream = Gateway()
        app = _app(upstream)
        app.budget_policy = BudgetPolicy(limits=(BudgetLimit.usd(7, scope="app", window=MONTH),))
        events = await _run(app, "s")
        assert _completed(events) and Decimal(_checks(events)[0]["maximum"]) == 7

    asyncio.run(scenario())
