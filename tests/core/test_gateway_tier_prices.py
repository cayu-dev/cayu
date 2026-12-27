"""Gateway catalog rows priced by service tier, as the price book holds them."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from uuid import uuid4

import httpx
import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.budgets import BudgetLimit, BudgetPolicy, BudgetReservation
from cayu.budgets.billing import BillingIdentity, PricingContext
from cayu.budgets.pricing import ModelPrice, Provenance, estimate_model_step_cost
from cayu.budgets.usage import UsageMetrics
from cayu.providers import GatewayProvider
from cayu.providers._gateway_pricing import catalog_price_book
from cayu.providers.base import ModelRequest
from cayu.providers.gateway import HttpxGatewayTransport

URL = "https://gateway.example/v1/models"


def component(dimension, nano_usd, per_units=1):
    return dict(schema_version=1, dimension=dimension, nano_usd=nano_usd, per_units=per_units)


def model(identity="example/model", *, components=None, extra=()):
    return {
        "schema_version": 1,
        "id": identity,
        "object": "model",
        "owned_by": "example",
        "cayu": {
            "schema_version": 1,
            "protocol": "chat_completions",
            "price_id": "price-v1",
            "currency": "USD",
            "components": [
                *(
                    [component("input_tokens", 1000), component("output_tokens", 2000)]
                    if components is None
                    else components
                ),
                *extra,
            ],
        },
    }


def tiered(identity="example/model"):
    return model(
        identity,
        extra=[
            component("cached_input_tokens", 100),
            component("cache_write_tokens", 1250),
            component("cache_write_1h_tokens", 2000),
            component("reasoning_tokens", 2000),
            component("flex_input_tokens", 500),
            component("flex_cached_input_tokens", 50),
            component("flex_output_tokens", 1000),
            component("priority_input_tokens", 2000),
            component("priority_cached_input_tokens", 200),
            component("priority_cache_write_tokens", 2500),
            component("priority_output_tokens", 4000),
        ],
    )


def tier_of(price):
    context = price.pricing_context
    return None if context is None else context.dimensions["service_tier"]


def priced_at(book, tier, *, model_id="example/model", input_tokens=1000, output_tokens=1000):
    identity = (
        None
        if tier is None
        else BillingIdentity(
            provider_name="cayu_gateway",
            resource_id=model_id,
            pricing_contexts=(PricingContext(dimensions={"service_tier": tier}),),
        )
    )
    return estimate_model_step_cost(
        metrics=UsageMetrics(
            provider_name="cayu_gateway",
            model=model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            billing_identity=identity,
        ),
        pricing=book,
        effective_on=date.today(),
    )


def test_tiered_row_prices_each_tier_in_its_own_context():
    book = catalog_price_book([tiered()], url=URL)
    assert [(p.model, tier_of(p)) for p in book.prices] == [
        ("example/model", None),
        ("example/model", ("flex",)),
        ("example/model", ("priority",)),
    ]
    default, flex, priority = (p.schedules[0].pricing for p in book.prices)
    assert default.base().input_per_million == Decimal("1")
    assert default.base().cache_read_input_per_million == Decimal("0.1")
    assert default.base().cache_write_input_per_million == Decimal("1.25")
    assert default.cache_write_1h_per_million == Decimal("2")
    assert flex.base().input_per_million == Decimal("0.5")
    assert flex.base().cache_read_input_per_million == Decimal("0.05")
    # A tier without a cache-write rate of its own has none, as the default tier would.
    assert flex.base().cache_write_input_per_million is None
    # Reasoning counts as output at every tier: flex output is the dearer reasoning rate.
    assert flex.base().output_per_million == Decimal("2")
    assert priority.base().output_per_million == Decimal("4")
    assert priority.cache_write_1h_per_million is None
    for price in book.prices:
        assert price.schedules[0].provenance.source == "Gateway catalog price_id=price-v1"

    assert priced_at(book, None).total_cost == Decimal("0.003")
    assert priced_at(book, "flex").total_cost == Decimal("0.0025")
    assert priced_at(book, "priority").total_cost == Decimal("0.006")


def test_untiered_row_keeps_its_price_and_book_identity():
    row = model(
        extra=[component("cached_input_tokens", 100), component("cache_write_tokens", 1250)]
    )
    book = catalog_price_book([row], url=URL)
    assert book.prices == (
        ModelPrice.fixed(
            provider_name="cayu_gateway",
            model="example/model",
            match="exact",
            input_per_million=Decimal("1"),
            output_per_million=Decimal("2"),
            cache_read_input_per_million=Decimal("0.1"),
            cache_write_input_per_million=Decimal("1.25"),
            provenance=Provenance(
                source="Gateway catalog price_id=price-v1", url=URL, as_of="unspecified"
            ),
        ),
    )
    assert priced_at(book, "priority").priced is False


@pytest.mark.parametrize(
    "extra,tiers",
    [
        # A dimension the book can't hold leaves the whole row out, as before.
        ([component("batch_input_tokens", 500)], None),
        ([component("priority_reasoning_tokens", 500)], None),
        ([component("priority_input_tokens", 2000), component("provider_tool_calls", 1)], None),
        # A tier without both its input and output rates is left out; the rest stay.
        ([component("priority_input_tokens", 2000)], [None]),
        (
            [
                component("flex_output_tokens", 1000),
                component("priority_input_tokens", 2000),
                component("priority_output_tokens", 4000),
            ],
            [None, ("priority",)],
        ),
    ],
)
def test_tiers_the_book_cannot_price_stay_out(extra, tiers):
    book = catalog_price_book([model("other"), model(extra=extra)], url=URL)
    listed = [tier_of(p) for p in book.prices if p.model == "example/model"]
    assert listed == ([] if tiers is None else tiers)


def test_row_priced_only_by_tier_prices_only_that_tier():
    row = model(
        components=[
            component("priority_input_tokens", 2000),
            component("priority_output_tokens", 4000),
        ]
    )
    book = catalog_price_book([row], url=URL)
    assert [tier_of(p) for p in book.prices] == [("priority",)]
    assert priced_at(book, "priority").total_cost == Decimal("0.006")
    assert priced_at(book, None).priced is False


def test_one_hour_cache_writes_no_longer_leave_the_row_out():
    book = catalog_price_book([model(extra=[component("cache_write_1h_tokens", 2000)])], url=URL)
    [price] = book.prices
    assert price.schedules[0].pricing.cache_write_1h_per_million == Decimal("2")


@pytest.mark.anyio
async def test_retired_tiered_row_is_priced_the_same_way():
    # A `/v1/retired-models` entry states its price in the shape a served row's `cayu` does.
    retired = {"id": "example/old-model", "replaced_by": None, "cayu": tiered()["cayu"]}
    paths = []

    def handle(request):
        paths.append(request.url.path)
        rows = [model("example/served")] if request.url.path == "/v1/models" else [retired]
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            stream=httpx.ByteStream(json.dumps({"object": "list", "data": rows}).encode()),
        )

    transport = HttpxGatewayTransport()
    transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    provider = GatewayProvider(
        base_url="https://gateway.example/v1", api_key="test-key", transport=transport
    )
    try:
        book = await provider.usage_price_book()
    finally:
        await provider.aclose()
    assert sorted(paths) == ["/v1/models", "/v1/retired-models"]
    old = [p for p in book.prices if p.model == "example/old-model"]
    assert [tier_of(p) for p in old] == [None, ("flex",), ("priority",)]
    served = catalog_price_book([tiered("example/old-model")], url=URL)
    assert [p.schedules[0].pricing for p in old] == [p.schedules[0].pricing for p in served.prices]
    for price in old:
        assert price.schedules[0].provenance.source == (
            "Gateway catalog retired id price_id=price-v1"
        )
    model_id = "example/old-model"
    assert priced_at(book, None, model_id=model_id).total_cost == Decimal("0.003")
    assert priced_at(book, "priority", model_id=model_id).total_cost == Decimal("0.006")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "asked,tier",
    [
        ("flex", "flex"),
        ("priority", "priority"),
        ("fast", "priority"),
        ("default", None),
        ("auto", None),
        (None, None),
    ],
)
async def test_provider_names_the_tier_a_request_asks_for(asked, tier):
    provider = GatewayProvider(base_url="https://gateway.example/v1", api_key="test-key")
    options = {} if asked is None else {"cayu_gateway": {"service_tier": asked}}
    try:
        identity = await provider.billing_identity_for_request(
            ModelRequest(model="example/model", messages=[], options=options)
        )
    finally:
        await provider.aclose()
    if tier is None:
        assert identity is None
    else:
        assert identity is not None
        assert identity.provider_name == "cayu_gateway"
        assert identity.resource_id == "example/model"
        assert [c.dimensions for c in identity.pricing_contexts] == [{"service_tier": tier}]


def _provider(rows, posts):
    def handle(request):
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                stream=httpx.ByteStream(json.dumps({"data": rows}).encode()),
            )
        posts.append(json.loads(request.content))
        chunks = [
            {
                "id": "generation",
                "model": "example/model",
                "choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": None}],
            },
            {
                "id": "generation",
                "model": "example/model",
                "service_tier": "priority",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
        ]
        body = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=httpx.ByteStream(body.encode()),
        )

    transport = HttpxGatewayTransport()
    transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return GatewayProvider(
        base_url="https://gateway.example/v1", api_key="test-key", transport=transport
    )


@pytest.mark.anyio
@pytest.mark.parametrize("row", ["tiered", "untiered"])
async def test_budget_reserves_and_settles_a_priority_request_at_priority_rates(row):
    identity = "tiered-" + uuid4().hex
    posts = []
    provider = _provider([tiered() if row == "tiered" else model()], posts)
    try:
        book = await provider.price_book()
        app = CayuApp(
            budget_policy=BudgetPolicy(
                limits=(
                    BudgetLimit(
                        scope="agent",
                        key=identity,
                        max_estimated_cost=Decimal("1"),
                        pricing=book,
                        reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=32),
                    ),
                )
            ),
        )
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(
                name=identity,
                model="example/model",
                provider_options={
                    "cayu_gateway": {"max_completion_tokens": 32, "service_tier": "priority"}
                },
            )
        )
        events = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name=identity, session_id=identity, messages=[Message.text("user", "Hi")]
                )
            )
        ]
        if row == "untiered":
            # No priority price: refused before dispatch, not counted at the default rate.
            assert posts == []
            assert not any(e.type is EventType.MODEL_COMPLETED for e in events)
            return
        assert posts[0]["service_tier"] == "priority"
        assert events[-1].type is EventType.SESSION_COMPLETED
        reserved = next(e for e in events if e.type is EventType.BUDGET_RESERVED)
        assert reserved.payload["billing_identity"]["pricing_contexts"] == [
            {"dimensions": {"service_tier": "priority"}}
        ]
        settled = next(e for e in events if e.type is EventType.BUDGET_RECONCILED)
        # Priority input 2 and output 4 USD per million tokens, not the default 1 and 2.
        assert settled.payload["reserved_amount"] == "0.002128"
        assert settled.payload["actual_amount"] == "0.000028"
    finally:
        await provider.aclose()


def test_a_fallback_adds_tier_prices_the_book_lacks_and_keeps_its_own():
    own = catalog_price_book(
        [model(components=[component("input_tokens", 3000), component("output_tokens", 3000)])],
        url=URL,
    )
    merged = own.with_fallback(catalog_price_book([tiered()], url=URL))
    assert [
        (tier_of(p), p.schedules[0].pricing.base().input_per_million) for p in merged.prices
    ] == [
        (None, Decimal("3")),
        (("flex",), Decimal("0.5")),
        (("priority",), Decimal("2")),
    ]
    # A price in a context the book already prices is not added beside it.
    assert merged.with_fallback(catalog_price_book([tiered()], url=URL)).prices == merged.prices


def test_paired_providers_only_price_shared_tiers_with_their_own_cache_rates():
    first = dict(tiered()["cayu"], wire_apis=["chat_completions"])
    second = dict(
        model(
            extra=[
                component("priority_input_tokens", 7000),
                component("priority_output_tokens", 3000),
                component("flex_input_tokens", 9000),
            ]
        )["cayu"],
        price_id="second",
        wire_apis=["chat_completions"],
    )
    row = {
        "id": "example/model",
        "providers": ["bedrock-role", "cayu"],
        "provider_capabilities": {"bedrock-role": first, "cayu": second},
    }
    book = catalog_price_book([row], url=URL)
    assert [tier_of(price) for price in book.prices] == [None, ("priority",)]
    priority = book.prices[1].schedules[0].pricing.base()
    assert priority.input_per_million == Decimal(7)
    assert priority.output_per_million == Decimal(4)
    assert priority.cache_read_input_per_million == Decimal(7)
    assert priority.cache_write_input_per_million == Decimal(7)
    assert book.prices[0].schedules[0].pricing.cache_write_1h_per_million == Decimal(2)
    # A provider with tier prices only must not acquire default prices from a peer.
    second["components"] = [
        component("priority_input_tokens", 1000),
        component("priority_output_tokens", 2000),
    ]
    assert [tier_of(p) for p in catalog_price_book([row], url=URL).prices] == [("priority",)]
