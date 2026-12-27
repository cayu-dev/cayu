"""Projection of the Gateway catalog into local price estimates and model limits."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from decimal import ROUND_CEILING, Decimal, localcontext
from fractions import Fraction
from typing import Any, TypeGuard, cast

from cayu.budgets.pricing import (
    ModelCatalog,
    ModelInfo,
    ModelPrice,
    PriceBook,
    PriceSchedule,
    PriceTier,
    PricingContextSelector,
    Provenance,
    TieredPricing,
)

_TOKEN_FIELDS = {
    "input_tokens": "input_per_million",
    "output_tokens": "output_per_million",
    "cached_input_tokens": "cache_read_input_per_million",
    "cache_write_tokens": "cache_write_input_per_million",
}
# The service tiers the Gateway prices apart, each on its own token dimensions: the
# default tier's names with the tier's as a prefix (``priority_input_tokens``). A price
# for one is the book's ``service_tier`` pricing context, which the Gateway provider
# gives a request that asks for that tier.
SERVICE_TIERS = ("flex", "priority")
_DIMENSIONS = {
    *_TOKEN_FIELDS,
    "cache_write_1h_tokens",
    "reasoning_tokens",
    "requests",
    "provider_tool_calls",
    *(f"{tier}_{dimension}" for tier in SERVICE_TIERS for dimension in _TOKEN_FIELDS),
}
_MAX_QUANTITY = (1 << 53) - 1


def _identity(value: Any) -> TypeGuard[str]:
    return type(value) is str and re.fullmatch(r"[A-Za-z0-9_.:/-]{1,128}", value) is not None


def _version(value: dict[str, Any]) -> bool:
    version = value.get("schema_version", 1)
    return type(version) is int and version == 1


def _prices(
    row: dict[str, Any], *, url: str, source: str = "Gateway catalog"
) -> tuple[ModelPrice, ...]:
    """The row's prices: its default tier's and each service tier's it prices in full.

    A tier needs input and output rates of its own; one without them is left out. A row
    with a dimension the book can't hold, or a charge per tool call, gives none. A charge
    per request applies at every tier.
    """
    metadata = row.get("cayu")
    if (
        not _version(row)
        or type(metadata) is not dict
        or not _version(metadata)
        or metadata.get("protocol") != "chat_completions"
        or metadata.get("currency") != "USD"
        or not _identity(metadata.get("price_id"))
    ):
        return ()
    components = metadata.get("components")
    if type(components) is not list or not 1 <= len(components) <= 16:
        return ()
    rates: dict[str, Decimal] = {}
    for part in components:
        if (
            type(part) is not dict
            or not _version(part)
            or set(part) - {"schema_version", "dimension", "nano_usd", "per_units"}
        ):
            return ()
        dimension = part.get("dimension")
        amount, units = part.get("nano_usd"), part.get("per_units")
        if (
            type(dimension) is not str
            or dimension not in _DIMENSIONS
            or dimension in rates
            or type(amount) is not int
            or not 0 <= amount <= _MAX_QUANTITY
            or type(units) is not int
            or not 1 <= units <= _MAX_QUANTITY
        ):
            return ()
        # Round repeating rational prices upward, independently of caller context.
        with localcontext() as context:
            context.prec = 50
            context.rounding = ROUND_CEILING
            rates[dimension] = Decimal(amount) / Decimal(units * 1000)
    # Nothing bounds a call's hosted tool calls before it runs, and no reply counts them.
    if rates.get("provider_tool_calls", 0):
        return ()
    # The rates above are per million units; a fee is per request. Zero is no fee, so a
    # row that names one at zero keeps the price it has without it.
    fee = rates.get("requests")
    with localcontext() as context:
        context.prec = 50
        per_request = fee.scaleb(-6) if fee else None
    provenance = Provenance(
        source=f"{source} price_id={metadata['price_id']}", url=url, as_of="unspecified"
    )
    prices = []
    for tier in (None, *SERVICE_TIERS):
        rate = {
            dimension: rates.get(dimension if tier is None else f"{tier}_{dimension}")
            for dimension in _TOKEN_FIELDS
        }
        input_rate, output_rate = rate["input_tokens"], rate["output_tokens"]
        if input_rate is None or output_rate is None:
            continue
        # Reasoning counts as output at every tier; the Gateway has no tier reasoning rate.
        output = max(output_rate, rates.get("reasoning_tokens", Decimal(0)))
        pricing = TieredPricing(
            standard=(
                PriceTier(
                    input_per_million=input_rate,
                    output_per_million=output,
                    cache_read_input_per_million=rate["cached_input_tokens"],
                    cache_write_input_per_million=rate["cache_write_tokens"],
                ),
            ),
            # The Gateway prices one-hour cache writes at the default tier only.
            cache_write_1h_per_million=(
                rates.get("cache_write_1h_tokens") if tier is None else None
            ),
            per_request=per_request,
        )
        prices.append(
            ModelPrice(
                provider_name="cayu_gateway",
                model=row["id"],
                match="exact",
                pricing_context=(
                    None
                    if tier is None
                    else PricingContextSelector(dimensions={"service_tier": (tier,)})
                ),
                schedules=(PriceSchedule(pricing=pricing, provenance=provenance),),
            )
        )
    return tuple(prices)


def _planning_row(row: dict[str, Any], wire_api: str = "chat_completions") -> dict[str, Any]:
    """A grouped model has no single route price. Plan for any route that serves the API.

    Validate each provider before combining it. Preserve the original row for
    discovery and use the receipt for actual spend. Missing cache rates cost
    ordinary input on that provider.
    """
    if "provider_capabilities" not in row:
        if wire_api == "chat_completions":
            return row
        metadata = row.get("cayu")
        served = metadata.get("wire_apis") if type(metadata) is dict else None
        # A row that doesn't say it serves this API gives no price or limit for it.
        return row if type(served) is list and wire_api in served else {"id": row["id"]}
    providers = row.get("providers")
    grouped = row["provider_capabilities"]
    invalid = {"id": row["id"]}
    if (
        row.get("cayu") is not None
        or type(grouped) is not dict
        or type(providers) is not list
        or not 2 <= len(providers) <= 256
        or not all(_identity(name) for name in providers)
        or len(set(providers)) != len(providers)
        or set(providers) != grouped.keys()
    ):
        return invalid
    chat: list[dict[str, Any]] = []
    for name in sorted(providers):
        item = grouped[name]
        if type(item) is not dict or not _version(item):
            return invalid
        apis = item.get("wire_apis")
        if type(apis) is not list or not apis or not all(type(a) is str for a in apis):
            return invalid
        if wire_api in apis:
            chat.append(item)
    if not chat:
        return invalid
    metadata: dict[str, Any] = {"protocol": "chat_completions", "currency": "USD"}
    for field in ("max_input_tokens", "max_output_tokens"):
        limits = [_limit(item.get(field)) for item in chat]
        if None not in limits:
            metadata[field] = min(value for value in limits if value is not None)
    for field in ("capability_id", "price_id"):
        ids = [item.get(field) for item in chat]
        if all(_identity(value) for value in ids):
            metadata[field] = (
                "providers-"
                + hashlib.sha256("\n".join(str(value) for value in ids).encode()).hexdigest()
            )
    if all(_prices({**row, "cayu": item}, url=_LIMITS_SOURCE_URL) for item in chat):
        metadata["components"] = _planning_components(chat)
    return {**row, "cayu": metadata}


def _planning_components(chat: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Only price tiers complete on every eligible route. Never splice two partial tiers."""
    rates = [{part["dimension"]: part for part in item["components"]} for item in chat]
    components = []

    def add(dimension: str, *, missing: str | None = None) -> None:
        if not any(dimension in rate for rate in rates):
            return
        options = [
            rate[dimension] if dimension in rate else rate[missing]
            for rate in rates
            if dimension in rate or missing is not None
        ]
        highest = max(options, key=lambda part: Fraction(part["nano_usd"], part["per_units"]))
        components.append({**highest, "dimension": dimension})

    for prefix in ("", *(tier + "_" for tier in SERVICE_TIERS)):
        input_key, output_key = prefix + "input_tokens", prefix + "output_tokens"
        if not all(input_key in rate and output_key in rate for rate in rates):
            continue
        add(input_key)
        add(output_key)
        for cache in ("cached_input_tokens", "cache_write_tokens"):
            add(prefix + cache, missing=input_key)
        if not prefix:
            add("cache_write_1h_tokens", missing=input_key)
    add("reasoning_tokens")
    # One request ends on one route, so the dearest route's fee covers it.
    add("requests")
    return components


def _checked_rows(models: list[dict[str, Any]], wire_api: str) -> list[dict[str, Any]]:
    if len(models) > 256:
        raise ValueError("Gateway catalog exceeds its model bound.")
    seen: set[str] = set()
    for row in models:
        model = row.get("id")
        if not _identity(model) or model in seen:
            raise ValueError("Gateway catalog has invalid or duplicate model identities.")
        seen.add(model)
    return [_planning_row(row, wire_api) for row in models]


def catalog_price_book(
    models: list[dict[str, Any]],
    *,
    url: str,
    retired: object = None,
    retired_url: str | None = None,
    wire_api: str = "chat_completions",
) -> PriceBook:
    """Build one detached snapshot; unsupported rows never become zero prices.

    ``retired`` is ``/v1/retired-models``'s ``data``, read from ``retired_url``: ids the
    Gateway no longer serves, each priced as the Gateway says (a renamed id at the price
    of the id it is served under now, a removed one at its last price), so usage
    recorded under them can still be priced. They only add prices: a malformed list or row, an id listed twice or one
    the Gateway also serves is left out, and a catalog needs a served price of its own.
    A book with them is for recorded usage, never for a budget's admission of new work.
    """
    # The catalog supplies no authoritative timestamp. Local fetch time would
    # change ordinary budget/profile identities even when prices are unchanged.
    prices = []
    for row in _checked_rows(models, wire_api):
        prices.extend(_prices(row, url=url))
    if not prices:
        raise ValueError("Gateway catalog has no supported token prices.")
    prices.extend(
        _retired_prices(retired, served={row["id"] for row in models}, url=retired_url or url)
    )
    prices.sort(key=lambda price: price.model)
    digest = hashlib.sha256("\n".join(p.model_dump_json() for p in prices).encode()).hexdigest()
    return PriceBook(price_book_version=f"gateway-catalog:{digest}", prices=tuple(prices))


def _retired_prices(retired: object, *, served: set[str], url: str) -> list[ModelPrice]:
    if type(retired) is not list:
        return []
    rows = [
        row for row in cast("list[Any]", retired) if type(row) is dict and _identity(row.get("id"))
    ]
    listed = Counter(row["id"] for row in rows)
    prices = []
    for row in rows:
        if row["id"] in served or listed[row["id"]] > 1:
            continue
        prices.extend(_prices(row, url=url, source="Gateway catalog retired id"))
    return prices


def _limit(value: Any) -> int | None:
    return value if type(value) is int and 0 < value <= _MAX_QUANTITY else None


# Where served limits come from, named by the Gateway's logical target rather than its URL:
# the URL is operational, and it would otherwise change the policy identity across restarts.
_LIMITS_SOURCE_URL = "cayu-gateway:/v1/models"


def _model_info(row: dict[str, Any]) -> ModelInfo | None:
    metadata = row.get("cayu")
    if not _version(row) or type(metadata) is not dict or not _version(metadata):
        return None
    # The Gateway refuses a request whose input exceeds max_input_tokens, so that is the
    # window a budget can rely on; the budget reserves the reply inside it.
    window = _limit(metadata.get("max_input_tokens"))
    output = _limit(metadata.get("max_output_tokens"))
    if window is None or output is None:
        return None
    capability = metadata.get("capability_id")
    source = "Gateway catalog" + (f" capability_id={capability}" if _identity(capability) else "")
    return ModelInfo(
        provider_name="cayu_gateway",
        model=row["id"],
        match="exact",
        context_window=window,
        max_output_tokens=output,
        provenance=Provenance(source=source, url=_LIMITS_SOURCE_URL, as_of="unspecified"),
    )


def catalog_model_limits(
    models: list[dict[str, Any]], *, wire_api: str = "chat_completions"
) -> ModelCatalog | None:
    """The input and output limits the Gateway serves each model with, as a catalog.

    A row without both limits is left out; a catalog with none gives None.
    """
    infos = [info for row in _checked_rows(models, wire_api) if (info := _model_info(row))]
    if not infos:
        return None
    infos.sort(key=lambda info: info.model)
    digest = hashlib.sha256("\n".join(i.model_dump_json() for i in infos).encode()).hexdigest()
    # No fetch time and no URL: unchanged limits keep the same identity.
    return ModelCatalog(
        catalog_version=f"gateway-models:{digest}", generated_at="unspecified", models=tuple(infos)
    )
