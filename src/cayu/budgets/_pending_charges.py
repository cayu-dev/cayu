"""Calls that settled in full because the provider hadn't settled their charge yet.

A budget ledger keeps such a call's request beside its settlement. The settlement itself
never changes: once the charge is read, the ledger counts the difference with it. Reading
a charge and reserving again are two steps. A reservation counts afresh in its own
transaction, so a crash or another worker between the two leaves a correct total.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import MAX_PREC, Decimal, localcontext
from typing import Literal

#: The provider's answer, or that a person gave the amount. The first amount stays: one
#: the provider reported or a person gave. After an answer without one, a person still can.
ChargeOutcome = Literal["reported", "unavailable", "other_currency", "by_hand"]
#: The outcomes that leave a call counted in full, since they brought no amount.
WITHOUT_AMOUNT: tuple[ChargeOutcome, ...] = ("unavailable", "other_currency")


@dataclass(frozen=True, slots=True)
class PendingCharge:
    """A settled call to ask the provider about, and what it counts for until then."""

    reservation_id: str
    request_id: str
    #: The registered provider that made the call; a reservation has its billing name.
    provider_name: str
    counted_amount: Decimal


@dataclass(slots=True)
class KeptCharge:
    """A pending charge as the in-memory ledger keeps it."""

    provider_name: str
    counted_amount: Decimal
    #: What the limit's prices make of the call's usage, None without a price.
    estimated_amount: Decimal | None = None
    charged_amount: Decimal | None = None
    outcome: ChargeOutcome | None = None
    settled_by: str | None = None
    reason: str | None = None


def correction(charges: Iterable[tuple[Decimal, Decimal | None]]) -> Decimal:
    """What charges read later change in a total, the one rule for every total.

    Each is what the call counts for in the total and what it was charged, None while that
    is pending.
    """

    with localcontext(prec=MAX_PREC):
        return sum(
            (charged - counted for counted, charged in charges if charged is not None),
            Decimal("0"),
        )


def kept_correction(kept: Mapping[str, KeptCharge] | None) -> Decimal:
    return correction((c.counted_amount, c.charged_amount) for c in (kept or {}).values())
