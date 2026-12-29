"""Self-hosted budget amount state and revision conflicts.

A self-hosted application that passes ``budget_application`` to ``CayuApp`` can change the
amount of any unique reserving ``BudgetPolicy`` limit while work runs, without Cayu Cloud.
Amounts are stored per ``(application_name, limit_name)`` in the shared budget ledger and
guarded by optimistic concurrency on ``revision``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictInt

BudgetAmountSource = Literal["code", "set"]


class BudgetAmountState(BaseModel):
    """The current amount of one settable ``BudgetPolicy`` limit and its write metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    #: The limit's name (``scope``, optional ``key``, and ``window``, such as ``app-month``).
    name: str
    #: The effective amount that holds now: the stored override when set, else ``code_amount``.
    amount: Decimal = Field(gt=0)
    #: The amount configured in ``BudgetPolicy`` in code.
    code_amount: Decimal = Field(gt=0)
    #: The limit's currency code (for example ``USD``).
    currency: str
    #: ``"set"`` while an explicit amount is stored; ``"code"`` when unset or cleared.
    source: BudgetAmountSource
    #: Monotonic write counter: ``0`` before any write, incremented on each set or clear.
    revision: StrictInt = Field(ge=0)
    #: Who last set or cleared this amount, or ``None`` when never written.
    set_by: str | None = None
    #: When this amount was last set or cleared (UTC), or ``None`` when never written.
    set_at: AwareDatetime | None = None


class BudgetAmountConflict(RuntimeError):
    """Raised when ``expected_revision`` does not match the limit's stored revision."""

    def __init__(
        self,
        message: str,
        *,
        expected_revision: int,
        current: BudgetAmountState,
    ) -> None:
        super().__init__(message)
        self.expected_revision = expected_revision
        self.current = current


@dataclass(frozen=True, slots=True)
class StoredSetAmount:
    """One persisted row from ``cayu_budget_set_amounts`` (internal)."""

    amount: Decimal | None
    revision: int
    set_by: str
    set_at: datetime


def budget_amount_state(
    name: str,
    *,
    code_amount: Decimal,
    currency: str,
    stored: StoredSetAmount | None,
) -> BudgetAmountState:
    """Combine a limit's code definition with its stored row, if any."""

    if stored is None:
        return BudgetAmountState(
            name=name,
            amount=code_amount,
            code_amount=code_amount,
            currency=currency,
            source="code",
            revision=0,
            set_by=None,
            set_at=None,
        )
    if stored.amount is None:
        return BudgetAmountState(
            name=name,
            amount=code_amount,
            code_amount=code_amount,
            currency=currency,
            source="code",
            revision=stored.revision,
            set_by=stored.set_by,
            set_at=stored.set_at,
        )
    return BudgetAmountState(
        name=name,
        amount=stored.amount,
        code_amount=code_amount,
        currency=currency,
        source="set",
        revision=stored.revision,
        set_by=stored.set_by,
        set_at=stored.set_at,
    )


def conflict_error(
    *,
    expected_revision: int,
    current: BudgetAmountState,
) -> BudgetAmountConflict:
    """Build a descriptive conflict error carrying the current state."""

    by = "" if current.set_by is None else f" by {current.set_by}"
    detail = (
        f"Budget {current.name!r} is at revision {current.revision} "
        f"(currently {current.amount} {current.currency} from {current.source}{by}), "
        f"not expected revision {expected_revision}."
    )
    return BudgetAmountConflict(
        detail,
        expected_revision=expected_revision,
        current=current,
    )


__all__ = [
    "BudgetAmountConflict",
    "BudgetAmountSource",
    "BudgetAmountState",
]
