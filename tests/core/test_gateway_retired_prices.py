"""The Gateway's retired ids price the calls recorded under them, and nothing else.

``/v1/retired-models`` lists the ids the Gateway no longer serves: a renamed id at the
price of the id it is served under now, or a removed model at its last price. Only the
recorded-usage book reads it; a Gateway without the route (404) is read as before.
"""

from __future__ import annotations

import asyncio
import json
from datetime import date
from decimal import Decimal

import httpx
import pytest

from cayu.budgets import default_price_book
from cayu.budgets.pricing import PriceBook, estimate_model_step_cost
from cayu.budgets.usage import UsageMetrics
from cayu.providers import GatewayPrices, GatewayPricesUnavailable, GatewayProvider
from cayu.providers._gateway_pricing import catalog_model_limits, catalog_price_book
from cayu.providers.gateway import HttpxGatewayTransport

SERVED = "example/model"
RENAMED = "legacy/model"
REMOVED = "example/removed"
URL = "https://gateway.example/v1/models"
RETIRED_URL = "https://gateway.example/v1/retired-models"


def _cayu(input_nano: int, output_nano: int, price_id: str) -> dict[str, object]:
    return {
        "schema_version": 1,
        "protocol": "chat_completions",
        "price_id": price_id,
        "currency": "USD",
        "max_input_tokens": 1000,
        "max_output_tokens": 100,
        "components": [
            {
                "schema_version": 1,
                "dimension": "input_tokens",
                "nano_usd": input_nano,
                "per_units": 1,
            },
            {
                "schema_version": 1,
                "dimension": "output_tokens",
                "nano_usd": output_nano,
                "per_units": 1,
            },
        ],
    }


def _served(identity: str = SERVED) -> dict[str, object]:
    return {"id": identity, "object": "model", "cayu": _cayu(2000, 10000, "price-v1")}


def _retired(identity: str, replaced_by: str | None, *, price_id: str = "price-v1"):
    nano = (2000, 10000) if replaced_by else (3000, 15000)
    return {"id": identity, "replaced_by": replaced_by, "cayu": _cayu(*nano, price_id)}


RETIRED = [_retired(RENAMED, SERVED), _retired(REMOVED, None, price_id="retired/removed:v1")]


class _Gateway:
    """A fake Gateway: ``retired`` is the route's list, or the status code it answers."""

    def __init__(self, retired: list[object] | int = RETIRED) -> None:
        self.retired = retired
        self.paths: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(request.url.path)
        if request.url.path == "/v1/models":
            body: object = {"object": "list", "data": [_served()]}
        elif isinstance(self.retired, int):
            return httpx.Response(self.retired, json={"error": {"message": "refused"}})
        else:
            body = {"object": "list", "data": self.retired}
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            stream=httpx.ByteStream(json.dumps(body).encode()),
        )

    def provider(self) -> GatewayProvider:
        transport = HttpxGatewayTransport()
        transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(self))
        return GatewayProvider(
            base_url="https://gateway.example/v1", api_key="test-key", transport=transport
        )


def _cost(book: PriceBook, model: str) -> Decimal | None:
    estimate = estimate_model_step_cost(
        metrics=UsageMetrics(
            provider_name="cayu_gateway", model=model, input_tokens=10**6, output_tokens=10**5
        ),
        pricing=book,
        effective_on=date.today(),
    )
    return estimate.total_cost if estimate.priced else None


@pytest.mark.anyio
async def test_past_calls_under_retired_ids_are_priced_only_by_the_usage_book():
    gateway = _Gateway()
    provider = gateway.provider()
    try:
        prices = GatewayPrices(provider)
        usage = await prices.usage_price_book()
        # A million input and 100,000 output tokens at the served $2 and $10 per million.
        assert _cost(usage, SERVED) == _cost(usage, RENAMED) == Decimal(3)
        # The removed model keeps its last price, $3 and $15 per million.
        assert _cost(usage, REMOVED) == Decimal("4.5")
        assert _cost(usage, "example/unlisted") is None
        renamed = next(price for price in usage.prices if price.model == RENAMED)
        provenance = renamed.schedules[0].provenance
        assert provenance.source == "Gateway catalog retired id price_id=price-v1"
        assert provenance.url == RETIRED_URL
        assert _cost(await prices.usage_priced(default_price_book()), REMOVED) == Decimal("4.5")
        assert usage == catalog_price_book(
            [_served()], url=URL, retired=RETIRED, retired_url=RETIRED_URL
        )
        # Nothing a request is admitted, chosen or bounded by prices or lists a retired id.
        read = len(gateway.paths)
        for book in (
            await prices.price_book(),
            await prices.priced(default_price_book()),
            await provider.price_book(),
        ):
            assert _cost(book, SERVED) == Decimal(3)
            assert _cost(book, RENAMED) is None and _cost(book, REMOVED) is None
        assert [row["id"] for row in await provider.get_models()] == [SERVED]
        limits = await provider.served_model_catalog()
        assert limits is not None
        assert [info.model for info in limits.models] == [SERVED]
        assert "/v1/retired-models" not in gateway.paths[read:]
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_the_usage_book_is_read_once_per_refresh():
    gateway = _Gateway()
    provider = gateway.provider()
    now = [0.0]
    prices = GatewayPrices(provider, refresh_after_s=10, clock=lambda: now[0])
    try:
        await prices.usage_price_book()
        await prices.usage_price_book()
        assert gateway.paths == ["/v1/models", "/v1/retired-models"]
        now[0] = 10
        await prices.usage_price_book()
        assert len(gateway.paths) == 4
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_concurrent_usage_reports_share_one_read_and_survive_a_cancelled_one():
    gateway = _Gateway()
    provider = gateway.provider()
    prices = GatewayPrices(provider)
    try:
        cancelled = asyncio.ensure_future(prices.usage_price_book())
        others = [asyncio.ensure_future(prices.usage_price_book()) for _ in range(3)]
        await asyncio.sleep(0)
        cancelled.cancel()
        books = await asyncio.gather(*others)
        assert all(_cost(book, REMOVED) == Decimal("4.5") for book in books)
        assert gateway.paths.count("/v1/retired-models") == 1
        assert gateway.paths.count("/v1/models") == 1
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_a_gateway_without_the_route_prices_as_before():
    provider = _Gateway(404).provider()
    try:
        served = await provider.price_book()
        assert await provider.usage_price_book() == served
    finally:
        await provider.aclose()
    assert served == catalog_price_book([_served()], url=URL)
    assert _cost(served, RENAMED) is None


@pytest.mark.anyio
async def test_a_failed_retired_read_is_reported_not_priced_without_it():
    provider = _Gateway(403).provider()
    try:
        with pytest.raises(GatewayPricesUnavailable):
            await GatewayPrices(provider).usage_price_book()
        # The served prices don't depend on that route.
        assert _cost(await GatewayPrices(provider).price_book(), SERVED) == Decimal(3)
    finally:
        await provider.aclose()


@pytest.mark.parametrize(
    "retired",
    [
        "not a list",
        {"id": RENAMED},
        [None, "row", {"id": "not an id!", "cayu": _cayu(1, 1, "p")}],
        # An id listed twice has no single price.
        [_retired(RENAMED, SERVED), _retired(RENAMED, None)],
        # A served id is priced as served.
        [_retired(SERVED, None)],
        # A row without a supported price stays unpriced, never free.
        [{"id": RENAMED, "replaced_by": SERVED, "cayu": {"protocol": "chat_completions"}}],
    ],
)
def test_a_malformed_retired_list_only_leaves_its_ids_unpriced(retired: object) -> None:
    book = catalog_price_book([_served()], url=URL, retired=retired)
    assert book == catalog_price_book([_served()], url=URL)


def test_retired_ids_alone_are_no_usable_catalog() -> None:
    with pytest.raises(ValueError, match="no supported token prices"):
        catalog_price_book([], url=URL, retired=RETIRED)


def test_retired_prices_change_the_book_identity_only_when_they_change() -> None:
    plain = catalog_price_book([_served()], url=URL)
    with_retired = catalog_price_book([_served()], url=URL, retired=RETIRED)
    assert with_retired.price_book_version != plain.price_book_version
    again = catalog_price_book([_served()], url=URL, retired=list(reversed(RETIRED)))
    assert again.price_book_version == with_retired.price_book_version


def test_grouped_routes_plan_for_the_tightest_limits_and_dearest_chat_prices() -> None:
    own = dict(_cayu(3000, 5000, "own"), wire_apis=["chat_completions"], max_output_tokens=80)
    backup = dict(_cayu(1000, 8000, "backup"), wire_apis=["chat_completions"], max_input_tokens=800)
    routes = {"bedrock-role": own, "cayu": backup}

    def row(names: list[str]) -> dict[str, object]:
        return {
            "id": SERVED,
            "providers": names,
            "provider_capabilities": {n: routes[n] for n in names},
        }

    models = [row(list(routes))]
    reverse = [row(list(reversed(routes)))]
    assert catalog_price_book(models, url=URL) == catalog_price_book(reverse, url=URL)
    assert catalog_model_limits(models) == catalog_model_limits(reverse)
    expected = _cayu(3000, 8000, "expected")
    assert (
        catalog_price_book(models, url=URL).prices[0].schedules[0].pricing
        == catalog_price_book([{"id": SERVED, "cayu": expected}], url=URL)
        .prices[0]
        .schedules[0]
        .pricing
    )
    limits = catalog_model_limits(models)
    assert limits is not None
    assert (limits.models[0].context_window, limits.models[0].max_output_tokens) == (800, 80)
    backup["components"] = []
    with pytest.raises(ValueError, match="no supported"):
        catalog_price_book(models, url=URL)
    backup["wire_apis"] = ["openai_responses"]
    selected = catalog_model_limits(models)
    assert selected is not None and selected.models[0].context_window == 1000
    own["wire_apis"] = ["anthropic_messages"]
    assert catalog_model_limits(models) is None
