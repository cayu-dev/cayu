"""Prices for managed spending ceilings on models a Cayu Gateway serves.

A ceiling has Cayu's default price book, which prices no Gateway model. The Gateway's
catalog does, so the runtime asks it when a ceiling's own check meets a Gateway model,
or spend already made, that the ceiling has no price for. The prices stay here, beside
the limit and never in it: the limit, its identity and the application's policy are the
same with or without a Gateway.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from cayu.budgets.base import (
    BudgetCheck,
    BudgetLimit,
    _budget_preflight_error,
    _effective_budget_limit_id,
    budget_check_from_totals,
)
from cayu.budgets.billing import BillingIdentityState
from cayu.budgets.pricing import PriceBook, SessionCostTotals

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


class CeilingPrices:
    """The prices of every Gateway an application registers, for its ceilings alone."""

    def __init__(self, app: CayuApp) -> None:
        self._app = app
        self._ceilings: set[str] = set()
        self._gateways: dict[str, GatewayPrices] = {}
        # Every catalog price this process has read, newest first. It counts spend
        # already made, also for a model that has left the catalog since.
        self._seen: PriceBook | None = None

    def cover(self, ceilings: Iterable[BudgetLimit]) -> None:
        """Serve these limits too. A run keeps the policy it started with, so earlier
        ones stay."""

        self._ceilings.update(_effective_budget_limit_id(limit) for limit in ceilings)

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
        catalog only to count Gateway spend this process has no price for. It asks once
        and never waits for a Gateway that is down.
        """

        own = limit.pricing
        if _effective_budget_limit_id(limit) not in self._ceilings:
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
        summary = await read_cost(_extended(own, seen))
        if _lacks_prices(summary):
            # Spend this process has no price for. One attempt each, never retried, so a
            # run that doesn't use a Gateway never waits for one that is down; a Gateway
            # that just failed this check isn't asked again.
            others = {
                name: prices
                for name, prices in registered.items()
                if name != provider_name or error is None
            }
            _, failed = await self._read_each(others, retry=False)
            error = error or failed
            if self._seen is not seen:
                summary = await read_cost(_extended(own, self._seen))
        return PricedCost(summary, admission, None if error is None else type(error).__name__)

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
        for result in await asyncio.gather(*map(read, gateways.values())):
            if isinstance(result, Exception):
                error = error or result
            else:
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
            logger.warning("A Gateway's prices could not be read for a ceiling.", exc_info=error)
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


def _lacks_prices(summary: SessionCostTotals) -> bool:
    return summary.missing_pricing_model_steps + summary.unpriced_auxiliary_attempts > 0


def _extended(book: PriceBook, added: PriceBook | None) -> PriceBook:
    if added is None:
        return book
    return book.with_fallback(added)


__all__ = ["CeilingPrices", "PricedCost"]
