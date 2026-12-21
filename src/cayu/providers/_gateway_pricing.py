"""Projection of the Gateway catalog into local price estimates and model limits."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from decimal import ROUND_CEILING, Decimal, localcontext
from typing import Any, TypeGuard, cast

from cayu.budgets.pricing import ModelCatalog, ModelInfo, ModelPrice, PriceBook, Provenance

_TOKEN_FIELDS = {
    "input_tokens": "input_per_million",
    "output_tokens": "output_per_million",
    "cached_input_tokens": "cache_read_input_per_million",
    "cache_write_tokens": "cache_write_input_per_million",
}
_DIMENSIONS = {*_TOKEN_FIELDS, "reasoning_tokens", "requests", "provider_tool_calls"}
_MAX_QUANTITY = (1 << 53) - 1


def _identity(value: Any) -> TypeGuard[str]:
    return type(value) is str and re.fullmatch(r"[A-Za-z0-9_.:/-]{1,128}", value) is not None


def _version(value: dict[str, Any]) -> bool:
    version = value.get("schema_version", 1)
    return type(version) is int and version == 1


def _price(row: dict[str, Any], *, url: str, source: str = "Gateway catalog") -> ModelPrice | None:
    metadata = row.get("cayu")
    if (
        not _version(row)
        or type(metadata) is not dict
        or not _version(metadata)
        or metadata.get("protocol") != "chat_completions"
        or metadata.get("currency") != "USD"
        or not _identity(metadata.get("price_id"))
    ):
        return None
    components = metadata.get("components")
    if type(components) is not list or not 1 <= len(components) <= 16:
        return None
    rates: dict[str, Decimal] = {}
    for part in components:
        if (
            type(part) is not dict
            or not _version(part)
            or set(part) - {"schema_version", "dimension", "nano_usd", "per_units"}
        ):
            return None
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
            return None
        # Round repeating rational prices upward, independently of caller context.
        with localcontext() as context:
            context.prec = 50
            context.rounding = ROUND_CEILING
            rates[dimension] = Decimal(amount) / Decimal(units * 1000)
    if not {"input_tokens", "output_tokens"} <= rates.keys():
        return None
    if rates.get("requests", 0) or rates.get("provider_tool_calls", 0):
        return None
    rates["output_tokens"] = max(rates["output_tokens"], rates.get("reasoning_tokens", Decimal(0)))
    return ModelPrice.fixed(
        provider_name="cayu_gateway",
        model=row["id"],
        match="exact",
        input_per_million=rates["input_tokens"],
        output_per_million=rates["output_tokens"],
        cache_read_input_per_million=rates.get("cached_input_tokens"),
        cache_write_input_per_million=rates.get("cache_write_tokens"),
        provenance=Provenance(
            source=f"{source} price_id={metadata['price_id']}", url=url, as_of="unspecified"
        ),
    )


def _checked_rows(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(models) > 256:
        raise ValueError("Gateway catalog exceeds its model bound.")
    seen: set[str] = set()
    for row in models:
        model = row.get("id")
        if not _identity(model) or model in seen:
            raise ValueError("Gateway catalog has invalid or duplicate model identities.")
        seen.add(model)
    return models


def catalog_price_book(
    models: list[dict[str, Any]],
    *,
    url: str,
    retired: object = None,
    retired_url: str | None = None,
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
    for row in _checked_rows(models):
        price = _price(row, url=url)
        if price is not None:
            prices.append(price)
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
        price = _price(row, url=url, source="Gateway catalog retired id")
        if price is not None:
            prices.append(price)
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


def catalog_model_limits(models: list[dict[str, Any]]) -> ModelCatalog | None:
    """The input and output limits the Gateway serves each model with, as a catalog.

    A row without both limits is left out; a catalog with none gives None.
    """
    infos = [info for row in _checked_rows(models) if (info := _model_info(row))]
    if not infos:
        return None
    infos.sort(key=lambda info: info.model)
    digest = hashlib.sha256("\n".join(i.model_dump_json() for i in infos).encode()).hexdigest()
    # No fetch time and no URL: unchanged limits keep the same identity.
    return ModelCatalog(
        catalog_version=f"gateway-models:{digest}", generated_at="unspecified", models=tuple(infos)
    )
