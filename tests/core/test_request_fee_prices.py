"""A price can carry a fee per request, beside its token rates."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, localcontext

import pytest
from tests.core.test_gateway_price_book import component, model

from cayu import Message, RunRequest
from cayu.budgets import (
    BudgetLimit,
    BudgetReservation,
    ModelPrice,
    PriceBook,
    TieredPricing,
    UsageMetrics,
    estimate_model_step_cost,
    estimate_session_cost,
)
from cayu.budgets.aggregates import estimate_usage_rollup_cost
from cayu.budgets.base import _budget_reservation_amount
from cayu.events import Event, EventType
from cayu.providers import BedrockProvider, OpenAIProvider
from cayu.providers._gateway_pricing import catalog_price_book
from cayu.sessions import InMemorySessionStore, SessionIdentity
from cayu.sessions.usage import UsageRollupQuery

URL = "https://gateway.example/v1/models"


def fee_price(**fields) -> ModelPrice:
    return ModelPrice.fixed(
        provider_name="example",
        model="example-model",
        input_per_million=Decimal("1"),
        output_per_million=Decimal("1"),
        **fields,
    )


def usage(input_tokens: int, output_tokens: int = 0) -> UsageMetrics:
    return UsageMetrics(
        provider_name="example",
        model="example-model",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )


# A request the provider refused before any work.
NO_REQUEST = usage(0).model_copy(update={"counts_as_request": False})


def reserved(price: ModelPrice, **options) -> Decimal:
    return _budget_reservation_amount(
        limit=BudgetLimit(
            scope="app",
            max_estimated_cost=Decimal("1"),
            pricing=PriceBook(prices=(price,)),
            reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=1000),
        ),
        provider_name="example",
        model="example-model",
        effective_at=datetime.now(UTC),
        **options,
    )


def gateway_pricing(*extra) -> list[TieredPricing]:
    book = catalog_price_book([model("other"), model(extra=extra)], url=URL)
    return [p.schedules[0].pricing for p in book.prices if p.model == "example/model"]


def test_a_catalog_fee_is_priced_per_request_at_every_tier() -> None:
    with localcontext() as context:
        context.prec = 3
        prices = gateway_pricing(
            component("priority_input_tokens", 2000),
            component("priority_output_tokens", 4000),
            component("requests", 1_234_567),
        )
    # 1,234,567 nano-dollars, exact whatever the caller's decimal precision.
    assert [price.per_request for price in prices] == [Decimal("0.001234567")] * 2


def test_a_zero_catalog_fee_leaves_the_price_as_it_was() -> None:
    assert gateway_pricing(component("requests", 0)) == gateway_pricing()


def test_a_fee_does_not_make_a_tool_call_charge_priceable() -> None:
    assert not gateway_pricing(component("requests", 1), component("provider_tool_calls", 1))


def test_a_grouped_model_reserves_the_dearest_routes_fee() -> None:
    def route(fee: int) -> dict:
        extra = [component("requests", fee)] if fee else []
        return {**model(extra=extra)["cayu"], "wire_apis": ["chat_completions"]}

    row = {
        **model(),
        "cayu": None,
        "providers": ["a", "b", "c"],
        "provider_capabilities": {"a": route(0), "b": route(3000), "c": route(2000)},
    }
    [price] = [p for p in catalog_price_book([row], url=URL).prices if p.model == row["id"]]
    assert price.schedules[0].pricing.per_request == Decimal("0.000003")


def test_a_price_without_a_fee_keeps_its_stored_form() -> None:
    stored = fee_price().model_dump(mode="json")["schedules"][0]["pricing"]
    assert "per_request" not in stored
    assert "counts_as_request" not in usage(0).model_dump(mode="json")
    priced = fee_price(per_request=Decimal("0.01"))
    assert ModelPrice.model_validate_json(priced.model_dump_json()) == priced


@pytest.mark.parametrize("fee", [Decimal("-1"), Decimal("NaN"), Decimal("Infinity")])
def test_a_fee_is_a_finite_amount(fee: Decimal) -> None:
    with pytest.raises(ValueError):
        TieredPricing(standard=fee_price().schedules[0].pricing.standard, per_request=fee)


def test_a_reservation_holds_the_fee_once() -> None:
    assert reserved(fee_price()) == Decimal("0.002")
    assert reserved(fee_price(per_request=Decimal("0.01"))) == Decimal("0.012")


def test_a_client_that_may_repeat_a_request_has_no_bound_on_the_fee() -> None:
    assert reserved(fee_price(), may_repeat_requests=True) == Decimal("0.002")
    with pytest.raises(ValueError, match="fee per request.*may_repeat_requests = False"):
        reserved(fee_price(per_request=Decimal("0.01")), may_repeat_requests=True)


def test_adapters_say_whether_their_client_repeats_requests() -> None:
    pytest.importorskip("websockets")
    from cayu.providers import WebSocketOpenAITransport

    assert BedrockProvider(client=object()).may_repeat_requests
    assert not OpenAIProvider(api_key="test-key").may_repeat_requests
    assert OpenAIProvider(
        api_key="test-key", transport=WebSocketOpenAITransport()
    ).may_repeat_requests


@pytest.mark.parametrize(
    "metrics,cost",
    [
        (usage(1000), "0.011"),
        # A request that used no tokens was still made.
        (usage(0), "0.01"),
        (NO_REQUEST, "0"),
    ],
)
def test_a_step_costs_the_fee_once(metrics: UsageMetrics, cost: str) -> None:
    book = PriceBook(prices=(fee_price(per_request=Decimal("0.01")),))
    estimate = estimate_model_step_cost(
        metrics=metrics, pricing=book, effective_on=date(2026, 1, 1)
    )
    assert estimate.total_cost == Decimal(cost)


@pytest.mark.anyio
async def test_a_grouped_report_charges_what_the_steps_add_up_to() -> None:
    book = PriceBook(prices=(fee_price(per_request=Decimal("0.01")),))
    start = datetime(2026, 1, 1, tzinfo=UTC)
    store = InMemorySessionStore()
    await store.create(
        RunRequest(agent_name="a", session_id="fees", messages=[Message.text("user", "go")]),
        identity=SessionIdentity(provider_name="example", model="example-model"),
    )
    await store.append_events(
        "fees",
        [
            Event(
                type=EventType.MODEL_COMPLETED,
                session_id="fees",
                timestamp=start + timedelta(minutes=index),
                payload={"usage_metrics": metrics.model_dump(mode="json")},
            )
            for index, metrics in enumerate(
                (usage(1000), usage(2000), usage(1000, 5), usage(0), NO_REQUEST)
            )
        ],
    )
    itemized = estimate_session_cost(
        session_id="fees", events=await store.load_events("fees"), pricing=book
    )
    rollup = estimate_usage_rollup_cost(
        await store.aggregate_usage(
            UsageRollupQuery(
                start_at=start, end_at=start + timedelta(days=1), include_pricing_inputs=True
            )
        ),
        book,
    )
    expected = Decimal("0.004005") + 4 * Decimal("0.01")
    assert sum(item.total_cost for item in itemized.line_items) == expected
    assert rollup.currencies[0].total_cost == expected
    assert sum(item.request_cost for item in itemized.line_items) == 4 * Decimal("0.01")
