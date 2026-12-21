"""Prices for an application's budget limits on models a Cayu Gateway serves.

A limit priced with Cayu's bundled book, as a managed ceiling and any ``BudgetLimit``
built without ``pricing=`` are, prices no Gateway model. The Gateway's catalog does, so
the runtime asks it when such a limit's own check meets a Gateway model, or spend
already made, that the limit has no price for. The prices stay here, beside the limit
and never in it: the limit, its identity and the application's policy are the same with
or without a Gateway.

A limit with a book of the application's own keeps that book. A limit with a
``reservation`` reserves a step its book can't price at its book with the Gateway's
prices beside it (``supplied``), and settles it at the same book: the runtime passes the
reserved amount to the ledger, so the ledger never prices it from the limit.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from cayu.budgets._price_book_identity import price_book_for_identity
from cayu.budgets.base import (
    BudgetCheck,
    BudgetLimit,
    _budget_preflight_error,
    _effective_budget_limit_id,
    budget_check_from_totals,
    has_deferred_contextual_price,
)
from cayu.budgets.billing import BillingIdentityState
from cayu.budgets.pricing import PriceBook, SessionCostTotals, _normalize_provider

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.providers.gateway import GatewayPrices

logger = logging.getLogger("cayu.budgets")


@dataclass(frozen=True, slots=True)
class PricedCost:
    """What a limit's window cost, and the prices its next step is checked with."""

    summary: SessionCostTotals
    #: None means the limit's own.
    pricing: PriceBook | None = None
    #: The type of the error that kept a Gateway's prices from being read.
    unread: str | None = None

    def check(
        self,
        limit: BudgetLimit,
        *,
        provider_name: str | None,
        model: str | None,
        billing_identity_state: BillingIdentityState,
        effective_at: datetime,
    ) -> BudgetCheck:
        check = budget_check_from_totals(
            limit=limit,
            summary=self.summary,
            provider_name=provider_name,
            model=model,
            billing_identity_state=billing_identity_state,
            effective_at=effective_at,
            pricing=self.pricing,
        )
        if self.unread is None or not check.limit_reached:
            return check
        message = (
            f"{check.message.removesuffix('.')} "
            f"(the Gateway's prices could not be read: {self.unread})."
        )
        return check.model_copy(update={"message": message})


class PolicyPrices:
    """The prices of every Gateway an application registers, for the policy limits that
    take them."""

    def __init__(self, app: CayuApp) -> None:
        self._app = app
        self._served: set[str] = set()
        self._gateways: dict[str, GatewayPrices] = {}
        # Every catalog price this process has read, newest first. It counts spend
        # already made, also for a model that has left the catalog since.
        self._seen: PriceBook | None = None
        # The newest catalog each Gateway served, by provider name: what a step on it is
        # admitted by, unlike ``_seen``, which also keeps prices withdrawn since.
        self._current: dict[str, PriceBook] = {}
        # Each served limit's book with ``_seen`` added, by limit id, and the ``_seen``
        # it was built from: a check reuses it until the process reads newer prices.
        self._books: dict[str, tuple[PriceBook, PriceBook]] = {}

    def cover(self, limits: Iterable[BudgetLimit]) -> None:
        """Serve those of these effective limits that take the Gateways' prices. A run
        keeps the policy it started with, so earlier ones stay."""

        self._served.update(
            _effective_budget_limit_id(limit) for limit in limits if _takes_gateway_prices(limit)
        )

    async def cost(
        self,
        limit: BudgetLimit,
        read_cost: Callable[[PriceBook], Awaitable[SessionCostTotals]],
        *,
        provider_name: str | None,
        model: str | None,
        billing_identity_state: BillingIdentityState,
        effective_at: datetime,
    ) -> PricedCost:
        """Total a limit's window, asking the Gateways only for a price it needs.

        A step on a Gateway's model needs its price from the current catalog, and waits
        for it as the model call itself would. A run on another provider needs the
        catalog only to count Gateway spend this process has no price for, which the
        totals count by provider (``missing_pricing_by_provider``). It asks only the
        Gateways with such spend, once each, and never waits for one that is down.
        """

        own = limit.pricing
        limit_id = _effective_budget_limit_id(limit)
        if limit_id not in self._served:
            return PricedCost(await read_cost(own))

        def unpriced(pricing: PriceBook) -> bool:
            return (
                _budget_preflight_error(
                    limit,
                    provider_name,
                    model,
                    billing_identity_state=billing_identity_state,
                    effective_at=effective_at,
                    pricing=pricing,
                )
                is not None
            )

        error: Exception | None = None
        admission = own
        registered = self._registered()
        gateway = None if provider_name is None else registered.get(provider_name)
        if provider_name is not None and gateway is not None and unpriced(own):
            # The step's own Gateway, under the retry policy its model call has.
            book, error = await self._read_each({provider_name: gateway}, retry=True)
            admission = _extended(own, book)
        # The book the totals are priced with, taken before the read awaits: another
        # run may learn newer prices meanwhile, and these totals must be priced again.
        seen = self._seen
        summary = await read_cost(self._with_seen(limit_id, own, seen))
        # Spend through a Gateway this process has no price for: only that Gateway's
        # catalog can price it, so a gap on another provider asks none. One attempt
        # each, never retried, so a run that doesn't use a Gateway never waits for one
        # that is down; a Gateway that just failed this check isn't asked again.
        others = {
            name: prices
            for name, prices in registered.items()
            if summary.missing_pricing_by_provider.get(_normalize_provider(name))
            and (name != provider_name or error is None)
        }
        if others:
            _, failed = await self._read_each(others, retry=False)
            error = error or failed
            if self._seen is not seen:
                summary = await read_cost(self._with_seen(limit_id, own, self._seen))
        return PricedCost(summary, admission, None if error is None else type(error).__name__)

    def defers(self, limit_ids: Iterable[str], *, provider_name: str, model: str) -> bool:
        """Whether the newest catalog of the Gateway ``provider_name`` prices ``model`` only
        in a pricing context, for a step under any of these limits that take the Gateways'
        prices.

        Such a step's price waits for the provider's billing identity, so the step is checked
        again once that is resolved, and refused before dispatch when it resolves none. The
        catalog is the one the step is admitted by: a price it withdrew, still kept for
        spend already made, admits nothing.
        """

        catalog = self._current.get(provider_name)
        return (
            catalog is not None
            and not self._served.isdisjoint(limit_ids)
            and has_deferred_contextual_price(catalog, provider_name=provider_name, model=model)
        )

    @property
    def seen(self) -> PriceBook | None:
        """Every catalog price this process has read, newest first; None before any."""

        return self._seen

    def supplied(self, limit: BudgetLimit, seen: PriceBook | None) -> PriceBook | None:
        """A served limit's book with ``seen`` (``self.seen`` when the caller took it) added,
        for a reservation its own book can't price; None for a limit that isn't served or
        before any catalog was read. It reads nothing.
        """

        limit_id = _effective_budget_limit_id(limit)
        if limit_id not in self._served or seen is None:
            return None
        return self._with_seen(limit_id, limit.pricing, seen)

    def _with_seen(self, limit_id: str, own: PriceBook, seen: PriceBook | None) -> PriceBook:
        """``own`` with the prices this process has read added, built once per ``seen``.

        A limit's id stands for its book: the same id has the same book in one process.
        """

        if seen is None:
            return own
        kept = self._books.get(limit_id)
        if kept is None or kept[0] is not seen:
            kept = self._books[limit_id] = (seen, _extended(own, seen))
        return kept[1]

    async def _read_each(
        self, gateways: dict[str, GatewayPrices], *, retry: bool
    ) -> tuple[PriceBook | None, Exception | None]:
        """Read these Gateways' catalogs together, keep what they price, and return it
        with the first failure."""

        from cayu.providers.gateway import GatewayPricesUnavailable

        async def read(prices: GatewayPrices) -> PriceBook | Exception:
            try:
                return await prices._price_book(retry=retry)
            except GatewayPricesUnavailable as exc:
                return exc

        catalog: PriceBook | None = None
        error: Exception | None = None
        results = await asyncio.gather(*map(read, gateways.values()))
        for name, result in zip(gateways, results, strict=True):
            if isinstance(result, Exception):
                error = error or result
            else:
                self._current[name] = result
                catalog = result if catalog is None else _extended(catalog, result)
        if catalog is not None:
            seen = catalog
            if self._seen is not None:
                seen = catalog.with_fallback(
                    self._seen, price_book_version=catalog.price_book_version
                )
            # An unchanged book keeps the totals a run has cached under it.
            if seen != self._seen:
                self._seen = seen
        if error is not None:
            logger.warning(
                "A Gateway's prices could not be read for a budget limit.", exc_info=error
            )
        return catalog, error

    def _registered(self) -> dict[str, GatewayPrices]:
        """Each registered Gateway's prices, by provider name.

        Every registered one counts, not only those the agents use now: a session keeps
        the provider it started with.
        """

        from cayu.providers.gateway import GatewayPrices, GatewayProvider

        registered: dict[str, GatewayPrices] = {}
        for name in self._app.list_providers():
            provider = self._app.get_provider(name)
            if not isinstance(provider, GatewayProvider):
                continue
            kept = self._gateways.get(name)
            if kept is None or kept.provider is not provider:
                kept = self._gateways[name] = GatewayPrices(provider)
            registered[name] = kept
        return registered


def _takes_gateway_prices(limit: BudgetLimit) -> bool:
    """Whether a limit is priced with Cayu's bundled book, the application's own prices
    on top of it or not.

    A book counts as the bundled one exactly when the limit's identity counts it so
    (``price_book_for_identity``): one built from ``default_price_book()`` and edited
    since, such as one narrowed to approved models, is the application's own.
    """

    if limit.pricing._own_prices is None:
        return False
    return price_book_for_identity(limit.pricing) is not limit.pricing


def _extended(book: PriceBook, added: PriceBook | None) -> PriceBook:
    if added is None:
        return book
    return book.with_fallback(added)


__all__ = ["PolicyPrices", "PricedCost"]
