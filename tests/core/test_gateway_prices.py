from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from uuid import uuid4

import httpx
import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.budgets import BudgetLimit, ModelPrice, PriceBook, default_price_book
from cayu.budgets.billing import BillingIdentity
from cayu.budgets.pricing import PricingResourceMapping, estimate_model_step_cost
from cayu.budgets.usage import UsageMetrics
from cayu.providers import GatewayPrices, GatewayPricesUnavailable, GatewayProvider
from cayu.providers.gateway import HttpxGatewayTransport


def listed(identity: str, *, input_nano_usd: int = 1000) -> dict:
    components = [
        {"schema_version": 1, "dimension": "input_tokens", "nano_usd": input_nano_usd},
        {"schema_version": 1, "dimension": "output_tokens", "nano_usd": 2000},
    ]
    return {
        "id": identity,
        "object": "model",
        "cayu": {
            "schema_version": 1,
            "protocol": "chat_completions",
            "price_id": "price-v1",
            "currency": "USD",
            "components": [{**part, "per_units": 1} for part in components],
        },
    }


def catalog(rows: list[dict]) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "application/json"},
        stream=httpx.ByteStream(json.dumps({"data": rows}).encode()),
    )


def completion(model: str) -> httpx.Response:
    chunks = [
        {
            "id": "generation",
            "model": model,
            "choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": None}],
        },
        {
            "id": "generation",
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        },
    ]
    body = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=httpx.ByteStream(body.encode())
    )


def gateway(handler) -> GatewayProvider:
    transport = HttpxGatewayTransport()
    transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return GatewayProvider(
        base_url="https://gateway.example/v1", api_key="test-key", transport=transport
    )


def input_rate(book: PriceBook, model: str) -> Decimal | None:
    estimate = estimate_model_step_cost(
        metrics=UsageMetrics(provider_name="cayu_gateway", model=model, input_tokens=1_000_000),
        pricing=book,
        effective_on=date.today(),
    )
    return estimate.total_cost if estimate.priced else None


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


async def run_once(provider: GatewayProvider, *, model: str, pricing: PriceBook):
    identity = "gateway-priced-" + uuid4().hex
    app = CayuApp()
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(
            name=identity,
            model=model,
            provider_options={"cayu_gateway": {"max_completion_tokens": 32}},
        )
    )
    return [
        event
        async for event in app.run(
            RunRequest(
                agent_name=identity,
                session_id=identity,
                messages=[Message.text("user", "Hi")],
                budget_limits=(BudgetLimit.usd("1", pricing=pricing),),
            )
        )
    ]


@pytest.mark.anyio
async def test_a_gateway_agent_is_priced_from_the_gateway_list_and_unlisted_models_are_not():
    posts = []

    def handle(request):
        if request.method == "GET":
            return catalog([listed("example/model")])
        posts.append(json.loads(request.content))
        return completion(posts[-1]["model"])

    provider = gateway(handle)
    try:
        pricing = await GatewayPrices(provider).priced()
        # The bundled prices stay, and the Gateway's are added under its provider name.
        bundled = default_price_book().prices
        assert pricing.prices[: len(bundled)] == bundled
        assert input_rate(pricing, "example/model") == Decimal("1")
        assert input_rate(pricing, "example/unlisted") is None

        events = await run_once(provider, model="example/model", pricing=pricing)
        assert events[-1].type is EventType.SESSION_COMPLETED
        assert len(posts) == 1

        refused = await run_once(provider, model="example/unlisted", pricing=pricing)
        assert len(posts) == 1
        assert not any(event.type is EventType.MODEL_COMPLETED for event in refused)
        assert refused[-1].payload["limit"] == "estimated_cost"
        assert (
            "cayu_gateway/example/unlisted has no matching pricing"
            in (refused[-1].payload["message"])
        )
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_an_explicit_price_book_wins_over_the_gateway_list():
    provider = gateway(
        lambda _: catalog(
            [listed("example/model"), listed("vendor/large"), listed("example/other")]
        )
    )
    own = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="cayu_gateway",
                model="example/model",
                match="exact",
                input_per_million=Decimal("7"),
                output_per_million=Decimal("7"),
            ),
            ModelPrice.fixed(
                provider_name="cayu_gateway",
                model="vendor/",
                input_per_million=Decimal("9"),
                output_per_million=Decimal("9"),
            ),
        )
    )
    try:
        pricing = await GatewayPrices(provider).priced(own)
    finally:
        await provider.aclose()
    assert input_rate(pricing, "example/model") == Decimal("7")
    # The book's prefix still prices a model the Gateway lists exactly.
    assert input_rate(pricing, "vendor/large") == Decimal("9")
    assert input_rate(pricing, "example/other") == Decimal("1")
    assert own.with_fallback(pricing) is not own
    assert pricing.prices[: len(own.prices)] == own.prices


@pytest.mark.anyio
async def test_prices_are_read_once_and_refreshed_after_their_bound():
    calls = []
    rate = [1000]

    def handle(request):
        calls.append(request)
        return catalog([listed("example/model", input_nano_usd=rate[0])])

    clock = Clock()
    provider = gateway(handle)
    prices = GatewayPrices(provider, refresh_after_s=60, clock=clock)
    try:
        first = await prices.price_book()
        rate[0] = 5000
        clock.now = 59.0
        assert await prices.price_book() is first
        assert len(calls) == 1
        clock.now = 60.0
        refreshed = await prices.price_book()
        assert len(calls) == 2
        assert input_rate(refreshed, "example/model") == Decimal("5")
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_an_unreadable_gateway_fails_closed_with_the_reason():
    responses = [catalog([listed("example/model")])]

    def handle(_request):
        if responses:
            return responses.pop()
        return httpx.Response(403, json={"error": {"message": "denied"}})

    clock = Clock()
    provider = gateway(handle)
    prices = GatewayPrices(provider, refresh_after_s=60, clock=clock)
    try:
        await prices.priced()
        clock.now = 61.0
        # An expired book is not served when the refresh fails.
        with pytest.raises(GatewayPricesUnavailable) as failure:
            await prices.priced()
    finally:
        await provider.aclose()
    message = str(failure.value)
    assert "https://gateway.example/v1/models could not be read" in message
    assert "HTTP 403" in message
    assert "budgets refuse them" in message
    assert "test-key" not in message and "denied" not in message


@pytest.mark.anyio
async def test_a_catalog_without_usable_prices_fails_closed_with_the_reason():
    provider = gateway(lambda _: catalog([]))
    try:
        with pytest.raises(GatewayPricesUnavailable, match="returned no usable prices"):
            await GatewayPrices(provider).price_book()
    finally:
        await provider.aclose()


def test_settings_are_validated():
    provider = GatewayProvider(base_url="https://gateway.example/v1", api_key="test-key")
    with pytest.raises(TypeError):
        GatewayPrices(object())  # ty: ignore[invalid-argument-type]
    for bad in (0, -1, float("inf"), True):
        with pytest.raises(ValueError):
            GatewayPrices(provider, refresh_after_s=bad)


def test_with_fallback_adds_only_unpriced_models_and_rejects_other_types():
    own = default_price_book()
    extra = PriceBook(
        price_book_version="extra",
        prices=(
            ModelPrice.fixed(
                provider_name="example",
                model="example/model",
                match="exact",
                input_per_million=Decimal("3"),
                output_per_million=Decimal("3"),
            ),
        ),
    )
    merged = own.with_fallback(extra)
    assert merged.price_book_version == f"{own.price_book_version}+extra"
    assert merged.prices == (*own.prices, *extra.prices)
    assert own.with_fallback(own).prices == own.prices
    with pytest.raises(TypeError):
        own.with_fallback(object())  # ty: ignore[invalid-argument-type]


def test_with_fallback_keeps_a_resource_this_book_prices_off_fallback_mappings():
    def price(model: str, rate: str) -> ModelPrice:
        return ModelPrice.fixed(
            provider_name="example",
            model=model,
            match="exact",
            input_per_million=Decimal(rate),
            output_per_million=Decimal(rate),
        )

    own = PriceBook(prices=(price("deployment", "7"),))
    fallback = PriceBook(
        prices=(price("catalog-model", "1"),),
        resource_mappings=(
            PricingResourceMapping(
                provider_name="example",
                resource_id="deployment",
                pricing_model="catalog-model",
            ),
            PricingResourceMapping(
                provider_name="example",
                resource_id="other-deployment",
                pricing_model="catalog-model",
            ),
        ),
    )
    merged = own.with_fallback(fallback)
    assert [mapping.resource_id for mapping in merged.resource_mappings] == ["other-deployment"]
    identity = BillingIdentity(provider_name="example", resource_id="deployment")
    match = merged._resolve_match(
        provider_name="example", model="deployment", billing_identity=identity
    )
    assert match is not None
    assert match.price.model == "deployment"
