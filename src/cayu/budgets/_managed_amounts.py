"""The amount Cayu Cloud gives an application limit that reserves, and which answer holds.

Every process reads Cloud's settings on its own, so two of them can hold different
answers for a while. Before a worker checks a budget, its ledger learns what the worker
was told. It reads that in the transaction that admits a reservation: an amount one
worker knows holds for every worker on that ledger.

The revision only rises, so among answers that are still good the highest one holds, even
if they came from servers whose clocks differ a little. Once an answer has expired, the
time decides: Cloud's own database can be restored to an earlier revision, and a revision
from before that must not hold for good. So a lower revision that is good for longer has
its turn later, and the ledger keeps it until then: a worker tells each answer once.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictInt


class ManagedAmountAnswer(BaseModel):
    """One answer of Cloud's: the amount, or ``None`` when none is set there."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    amount: Decimal | None = Field(gt=0)
    # Cloud's count of changes to the application's settings.
    revision: StrictInt = Field(ge=0)
    # Cloud's clock when it answered, plus how long an answer is good for.
    valid_until: AwareDatetime


class ManagedAmount(BaseModel):
    """What a process knows of one limit's managed amount when it reserves."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    # Two applications on one ledger each have their own amount.
    application_id: str
    code_amount: Decimal = Field(gt=0)
    # None while the process has no usable answer.
    answer: ManagedAmountAnswer | None = None
    # Set for self-hosted budget amounts keyed by (application_id, limit_name) in
    # cayu_budget_set_amounts rather than Cloud's cayu_budget_managed_amounts.
    limit_name: str | None = None

    def amount(self, answer: ManagedAmountAnswer | None) -> Decimal:
        return self.code_amount if answer is None or answer.amount is None else answer.amount


def kept_answers(
    stored: tuple[ManagedAmountAnswer, ...], answer: ManagedAmountAnswer, *, now: datetime
) -> tuple[ManagedAmountAnswer, ...]:
    """``stored`` with ``answer``, without those that can't hold any more; mostly just one."""

    for other in stored:
        if other.revision == answer.revision and other.valid_until == answer.valid_until:
            return stored
        if other.revision > answer.revision and answer.valid_until <= now:
            # From a process cut off from Cloud: old by both measures.
            return stored
    every = (*stored, answer)
    return tuple(one for one in every if not any(_outlasts(other, one, now=now) for other in every))


def _outlasts(other: ManagedAmountAnswer, one: ManagedAmountAnswer, *, now: datetime) -> bool:
    """Whether ``other`` holds instead of ``one`` from now on, whatever the time."""

    if other.valid_until == one.valid_until:
        return other.revision > one.revision
    return other.valid_until > one.valid_until and (
        other.revision >= one.revision or one.valid_until <= now
    )


def holding_answer(
    stored: tuple[ManagedAmountAnswer, ...], *, now: datetime
) -> ManagedAmountAnswer | None:
    """The answer that holds now: the highest good revision, or else the last to expire."""

    good = [answer for answer in stored if answer.valid_until > now]
    if good:
        return max(good, key=lambda answer: (answer.revision, answer.valid_until))
    return max(stored, key=lambda answer: (answer.valid_until, answer.revision), default=None)
