"""Asks a provider what it charged for calls that settled before it knew.

Nothing asks on a timer. A charge is read when a new call would be refused for lack of
room, the oldest first, one at a time, until there is room, or when somebody asks about
one call.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import replace
from decimal import Decimal
from typing import TYPE_CHECKING

from cayu.budgets._batch import BudgetBatchMember, BudgetBatchResult
from cayu.budgets._pending_charges import ChargeOutcome, PendingCharge
from cayu.budgets.base import (
    BudgetLedger,
    BudgetLimit,
    BudgetReservationRecord,
    BudgetReservationResult,
    _EffectiveBudgetLimit,
    _exact_sum,
    settles_at_reported_charge,
)
from cayu.budgets.pricing import PriceBook, estimate_session_cost
from cayu.budgets.request_charges import (
    PendingRequestCharge,
    RequestCharge,
    pending_request_charge,
)
from cayu.events import Event
from cayu.providers.base import ModelProvider
from cayu.runtime.stop_policy import approaching_cost_limit

if TYPE_CHECKING:
    from cayu.budgets.request_charge_reads import RequestChargeSettlement

logger = logging.getLogger("cayu.budgets")


async def nothing() -> None:
    """What a caller renews during a read when it holds nothing yet."""


class PendingRequestCharges:
    def __init__(
        self, ledger: BudgetLedger, provider: Callable[[str], ModelProvider | None] | None
    ) -> None:
        self._ledger = ledger
        # A registered provider by its name, None when there is none.
        self._provider = provider

    def _reads(self, limit: _EffectiveBudgetLimit) -> bool:
        return settles_at_reported_charge(limit) and self._ledger._keeps_pending_charges

    async def keep(
        self,
        *,
        limit: _EffectiveBudgetLimit,
        record: BudgetReservationRecord,
        pricing: PriceBook | None,
        provider_name: str | None,
        completions: Iterable[Event],
    ) -> None:
        """Remember the calls of a reservation whose charge can be read later.

        It runs before they settle, each at its whole reservation. A failure loses only
        the later correction, so it doesn't fail a call that already ran.
        """

        # Without the name of a registered provider, none can be asked about the call.
        if provider_name is None or not self._reads(limit):
            return
        for completion in completions:
            pending = pending_request_charge(completion.payload)
            if pending is None:
                continue
            try:
                await self._ledger._keep_pending_charge(
                    reservation_id=record.reservation_id,
                    request_id=pending.request_id,
                    provider_name=provider_name,
                    counted_amount=record.reserved_amount,
                    estimated_amount=self._estimate(limit, pricing, completion),
                )
            except Exception as exc:
                logger.warning(
                    "A call's pending charge could not be kept (%s); it stays counted in full.",
                    type(exc).__name__,
                )

    @staticmethod
    def _estimate(
        limit: _EffectiveBudgetLimit, pricing: PriceBook | None, completion: Event
    ) -> Decimal | None:
        """What a total read from completions counts for this one."""

        cost = estimate_session_cost(
            session_id=completion.session_id,
            events=[completion],
            pricing=limit.pricing if pricing is None else pricing,
            currency=limit.currency,
        )
        unpriced = cost.unpriced_model_steps + cost.unpriced_auxiliary_attempts
        return None if unpriced else cost.total_cost

    async def corrected(self, limit: BudgetLimit, total: Decimal) -> Decimal:
        """``total``, read from completions, with what the ledger learned after them.

        A completion whose charge was pending counts in ``total`` at its estimate. While it
        is pending it stays so, and the ledger, which holds it in full, asks when there is no
        room. The ledger is only read here near the limit, where a check would stop the work
        or finish it early.
        """

        if (
            approaching_cost_limit(maximum=limit.max_estimated_cost, actual=total) is None
            or not isinstance(limit, _EffectiveBudgetLimit)
            or not self._reads(limit)
        ):
            return total
        return max(
            _exact_sum((total, await self._ledger._estimate_correction(limit))), Decimal("0")
        )

    async def reserve(
        self,
        limit: _EffectiveBudgetLimit,
        reserve: Callable[[], Awaitable[BudgetReservationResult]],
        *,
        renew: Callable[[], Awaitable[None]],
    ) -> BudgetReservationResult:
        """``reserve``, and again for as long as reading a pending charge made room.

        The last refusal comes after the last read, since another worker may have made
        room meanwhile. ``renew`` keeps what the caller already holds during a read.
        """

        result = await reserve()
        if not self._reads(limit):
            return result
        more = True
        while more and not result.accepted:
            more = await self.make_room(limit, result.actual - result.maximum, renew=renew)
            result = await reserve()
        return result if result.accepted else await self.explain(limit, result)

    async def reserve_batch(
        self,
        members: tuple[BudgetBatchMember, ...],
        reserve: Callable[[], Awaitable[BudgetBatchResult]],
    ) -> BudgetBatchResult:
        """``reserve`` for several limits at once, which holds nothing until all have room."""

        limits = {member.limit.budget_limit_id: member.limit for member in members}
        batch, more = await reserve(), True
        while more and batch.failure is not None:
            limit = limits[batch.failure.budget_limit_id]
            if not self._reads(limit):
                return batch
            refusal = batch.failure
            more = await self.make_room(limit, refusal.actual - refusal.maximum, renew=nothing)
            batch = await reserve()
        if batch.failure is None:
            return batch
        limit = limits[batch.failure.budget_limit_id]
        return replace(batch, failure=await self.explain(limit, batch.failure))

    async def held(
        self, limit: _EffectiveBudgetLimit, amount: Decimal, total: Callable[[], Awaitable[Decimal]]
    ) -> Decimal:
        """``total``, after reading pending charges if ``amount`` doesn't fit beside it."""

        held, more = await total(), self._reads(limit)
        while more and (missing := held + amount - limit.max_estimated_cost) > 0:
            more = await self.make_room(limit, missing, renew=nothing)
            held = await total()
        return held

    async def make_room(
        self,
        limit: _EffectiveBudgetLimit,
        missing: Decimal,
        *,
        renew: Callable[[], Awaitable[None]],
    ) -> bool:
        """Read pending charges until they free ``missing``; whether any lowered the total."""

        freed: list[Decimal] = []
        silent: set[str] = set()
        for call in await self._ledger._pending_charges(limit):
            provider = None if self._provider is None else self._provider(call.provider_name)
            if provider is None or call.provider_name in silent:
                # A worker that has the provider can still ask.
                continue
            try:
                charge = await provider.read_request_charge(call.request_id)
            except Exception as exc:
                # Not asked again in this round: it could cost a timeout for each call.
                logger.warning(
                    "%s didn't say what a request was charged (%s); the call stays counted "
                    "in full.",
                    call.provider_name,
                    type(exc).__name__,
                )
                silent.add(call.provider_name)
                await renew()
                continue
            await renew()
            settled = await self._settle(call, charge, limit.currency)
            if settled is None:
                continue
            if settled.amount != call.counted_amount:
                freed.append(call.counted_amount - settled.amount)
                if _exact_sum(freed) >= missing:
                    break
        return _exact_sum(freed) > 0

    async def ask(self, call: PendingCharge, currency: str) -> None:
        """Ask now what one call was charged, and settle it by the provider's answer.

        A provider that isn't registered here, or that gives no answer, raises
        ``LookupError``. Nothing changes then.
        """

        provider = None if self._provider is None else self._provider(call.provider_name)
        if provider is None:
            raise LookupError(f"No provider {call.provider_name!r} is registered here to ask.")
        try:
            charge = await provider.read_request_charge(call.request_id)
        except Exception as exc:
            raise LookupError(
                f"{call.provider_name} didn't say what the request was charged "
                f"({type(exc).__name__}). The call stays counted in full."
            ) from exc
        await self._settle(call, charge, currency)

    async def _settle(
        self,
        call: PendingCharge,
        charge: RequestCharge | PendingRequestCharge | None,
        currency: str,
    ) -> RequestChargeSettlement | None:
        """Settle ``call`` by the provider's answer; ``None`` while that is still pending."""

        if isinstance(charge, PendingRequestCharge):
            return None
        outcome: ChargeOutcome = "unavailable"
        amount = None
        if charge is not None:
            amount = charge.amount_in(currency)
            outcome = "other_currency" if amount is None else "reported"
        settled = await self._ledger._settle_pending_charge(
            reservation_id=call.reservation_id,
            request_id=call.request_id,
            amount=call.counted_amount if amount is None else amount,
            outcome=outcome,
        )
        if amount is not None and settled.outcome == "by_hand" and settled.amount != amount:
            logger.warning(
                "%s charged %s %s for request %s, and a person had settled it at %s "
                "meanwhile. The amount set by hand stays.",
                call.provider_name,
                amount,
                currency,
                call.request_id,
                settled.amount,
            )
        return settled

    async def explain(
        self, limit: _EffectiveBudgetLimit, refusal: BudgetReservationResult
    ) -> BudgetReservationResult:
        """Say in ``refusal`` how much of the total is held by pending charges."""

        if not self._reads(limit):
            return refusal
        held = _exact_sum(
            call.counted_amount for call in await self._ledger._pending_charges(limit)
        )
        if not held:
            return refusal
        message = (
            f"{refusal.message} Calls whose charge is still pending hold {held} "
            f"{limit.currency} of it."
        )
        return refusal.model_copy(update={"message": message})
