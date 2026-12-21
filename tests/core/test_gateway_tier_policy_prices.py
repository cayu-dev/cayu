"""An application's own budget limit on Gateway models priced by service tier."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any

import pytest
from tests.core.test_ceiling_gateway_prices import (
    MODEL,
    Gateway,
    _checks,
    _completed,
    clock,  # noqa: F401 - the autouse fixture, applied here too
)
from tests.core.test_gateway_prices import Clock, listed

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.budgets import BudgetLimit, BudgetPolicy, BudgetReservation

STRICT = BudgetLimit.usd(5, scope="app")
RESERVING = BudgetLimit.usd(
    5, scope="app", reservation=BudgetReservation(max_input_tokens=64, max_output_tokens=32)
)
LIMITS = pytest.mark.parametrize("limit", [STRICT, RESERVING], ids=["strict", "reserving"])


def _tiered(*, default: bool = True, priority: bool = True) -> dict[str, Any]:
    row = listed(MODEL)
    parts = row["cayu"]["components"] if default else []
    if priority:
        parts += [
            {"schema_version": 1, "dimension": name, "nano_usd": nano, "per_units": 1}
            for name, nano in (("priority_input_tokens", 4000), ("priority_output_tokens", 8000))
        ]
    row["cayu"]["components"] = parts
    return row


def _app(upstream: Gateway, limit: BudgetLimit) -> CayuApp:
    app = CayuApp(enable_logging=False, budget_policy=BudgetPolicy(limits=(limit,)))
    app.register_provider(upstream.provider, default=True)
    for name, options in (("standard", {}), ("fast", {"service_tier": "priority"})):
        app.register_agent(
            AgentSpec(
                name=name,
                model=MODEL,
                provider_options={"cayu_gateway": {"max_completion_tokens": 32, **options}},
            )
        )
    return app


async def _run(app: CayuApp, agent: str, session_id: str) -> list[Any]:
    request = RunRequest(
        session_id=session_id, agent_name=agent, messages=[Message.text("user", "Hi")]
    )
    return [event async for event in app.run(request)]


@LIMITS
def test_spend_at_a_tier_stays_priced_after_the_catalog_drops_that_tier(
    limit: BudgetLimit,
    clock: Clock,  # noqa: F811 - the fixture imported above
) -> None:
    async def scenario() -> None:
        upstream = Gateway()
        upstream.rows = [_tiered()]
        app = _app(upstream, limit)
        assert _completed(await _run(app, "fast", "priority-step"))
        # The next catalog prices the model at the default tier only.
        upstream.rows = [_tiered(priority=False)]
        clock.now += 301
        events = await _run(app, "standard", "default-step")
        assert _completed(events), [e.type for e in events]
        assert upstream.reads == 2 and upstream.posts == 2
        # The earlier step, 10 input and 2 output tokens at the priority rates, still counts.
        assert Decimal(_checks(events)[0]["actual"]) == Decimal("0.000056")
        assert _checks(events)[0]["unpriced_model_steps"] == 0

    asyncio.run(scenario())


@LIMITS
def test_a_default_request_for_a_model_priced_only_by_tier_is_refused_before_dispatch(
    limit: BudgetLimit,
) -> None:
    async def scenario() -> None:
        upstream = Gateway()
        upstream.rows = [_tiered(default=False)]
        app = _app(upstream, limit)
        events = await _run(app, "standard", "default-step")
        assert upstream.posts == 0
        assert not any(e.type is EventType.MODEL_COMPLETED for e in events)
        assert not _completed(events)
        # The same model at the tier it is priced for runs.
        assert _completed(await _run(app, "fast", "priority-step"))
        assert upstream.posts == 1

    asyncio.run(scenario())


@LIMITS
def test_a_default_price_the_catalog_withdrew_admits_no_default_request(
    limit: BudgetLimit,
    clock: Clock,  # noqa: F811 - the fixture imported above
) -> None:
    async def scenario() -> None:
        upstream = Gateway()
        upstream.rows = [_tiered()]
        app = _app(upstream, limit)
        assert _completed(await _run(app, "fast", "priority-step"))
        # The next catalog prices the model at priority only: the default price it had is
        # kept for spend already made, but admits nothing new.
        upstream.rows = [_tiered(default=False)]
        clock.now += 301
        events = await _run(app, "standard", "default-step")
        assert upstream.reads == 2 and upstream.posts == 1
        assert not _completed(events)
        # The priority step already made is still priced, at the priority rates.
        assert Decimal(_checks(events)[0]["actual"]) == Decimal("0.000056")
        assert _checks(events)[0]["unpriced_model_steps"] == 0
        assert _completed(await _run(app, "fast", "another-priority-step"))
        assert upstream.posts == 2

    asyncio.run(scenario())


def test_a_reserving_limit_reserves_and_settles_a_priority_step_at_priority_rates() -> None:
    async def scenario() -> None:
        upstream = Gateway()
        upstream.rows = [_tiered()]
        app = _app(upstream, RESERVING)
        events = await _run(app, "fast", "priority-step")
        assert _completed(events) and upstream.posts == 1
        [reserved] = [e.payload for e in events if e.type is EventType.BUDGET_RESERVED]
        [settled] = [e.payload for e in events if e.type is EventType.BUDGET_RECONCILED]
        assert reserved["billing_identity"]["pricing_contexts"] == [
            {"dimensions": {"service_tier": "priority"}}
        ]
        # 64 input and 32 output tokens at the priority 4000 and 8000 nano-USD, not the
        # default 1000 and 2000; then the step's 10 and 2 tokens at the same rates.
        assert Decimal(reserved["requested"]) == Decimal("0.000512")
        assert Decimal(settled["actual_amount"]) == Decimal("0.000056")

    asyncio.run(scenario())
