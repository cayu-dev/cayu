"""The calls whose charge came, or comes, after their answer, and settling one by hand."""

from __future__ import annotations

from base64 import urlsafe_b64decode, urlsafe_b64encode
from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from typing import Any, NamedTuple

from pydantic import BaseModel, ConfigDict, StrictBool, field_validator

from cayu._validation import require_durable_clean_nonblank as require_clean_nonblank
from cayu._validation import require_durable_nonblank
from cayu.budgets._pending_charges import WITHOUT_AMOUNT, ChargeOutcome
from cayu.budgets.base import (
    BudgetReservationRecord,
    BudgetScope,
    _reservation_share,
    _validate_settlement_page_limit,
)
from cayu.budgets.reservation_reads import BudgetReservationCursor, reservation_read_key


class LateRequestCharge(BaseModel):
    """One call under one limit whose charge its provider settles after the answer.

    A call that several limits cover has one of these under each.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    record: BudgetReservationRecord
    request_id: str
    #: The registered provider that made the call. The record can have the name its prices
    #: go by.
    provider_name: str
    #: What the call settled at, and counts for while nobody has given an amount.
    held: Decimal
    #: What was charged for it, as the provider or a person said. ``None`` until one did.
    charged: Decimal | None
    #: ``None`` while the charge is pending. ``unavailable`` and ``other_currency`` are
    #: answers without an amount, so the call keeps counting at ``held``.
    outcome: ChargeOutcome | None
    settled_by: str | None
    reason: str | None
    #: Its part of ``BudgetLimitTotal.counted``: zero outside the limit's window.
    counted: Decimal

    @property
    def open(self) -> bool:
        """Whether a person can still say what the call was charged."""

        return self.outcome in (None, *WITHOUT_AMOUNT)


class LateRequestChargeCursor(BudgetReservationCursor):
    """Stable position in a key's late charges, oldest call first."""

    request_id: str

    @field_validator("request_id")
    @classmethod
    def validate_request_id(cls, value: str) -> str:
        return require_durable_nonblank(value, "request_id")

    def text(self) -> str:
        """The cursor as one word, for a command line or a URL."""

        return urlsafe_b64encode(self.model_dump_json().encode()).decode()

    @classmethod
    def from_text(cls, value: str) -> LateRequestChargeCursor:
        try:
            return cls.model_validate_json(urlsafe_b64decode(value))
        except ValueError:
            raise ValueError("The cursor must be the next_cursor of an earlier page.") from None


class LateRequestChargePage(BaseModel):
    """One page of late charges. ``next_cursor`` is ``None`` on the last page."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    entries: tuple[LateRequestCharge, ...] = ()
    next_cursor: LateRequestChargeCursor | None = None


class RequestChargeSettlement(BaseModel):
    """What a call counts for after somebody tried to settle it, and who said so."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    #: Whether this attempt settled it. When not, the rest is what an earlier one left.
    changed: StrictBool
    amount: Decimal
    outcome: ChargeOutcome
    settled_by: str | None = None
    reason: str | None = None


class LateChargeRow(NamedTuple):
    record: BudgetReservationRecord
    request_id: str
    provider_name: str
    held: Decimal
    charged: Decimal | None
    outcome: ChargeOutcome | None
    settled_by: str | None
    reason: str | None


class LateChargeRows(NamedTuple):
    rows: Sequence[LateChargeRow]
    now: datetime


class LateChargeQuery(NamedTuple):
    scope: BudgetScope
    key: str | None
    provider_name: str | None
    request_id: str | None
    include_settled: bool
    after: LateRequestChargeCursor | None
    limit: int


def late_charge_query(
    *,
    scope: BudgetScope,
    key: str | None,
    provider_name: str | None,
    request_id: str | None,
    include_settled: bool,
    after: LateRequestChargeCursor | None,
    limit: int,
) -> LateChargeQuery:
    scope, key = reservation_read_key(scope, key)
    if provider_name is not None:
        provider_name = require_clean_nonblank(provider_name, "provider_name")
    if request_id is not None:
        request_id = require_durable_nonblank(request_id, "request_id")
    if after is not None and type(after) is not LateRequestChargeCursor:
        raise TypeError("after must be a LateRequestChargeCursor.")
    limit = _validate_settlement_page_limit(limit)
    return LateChargeQuery(scope, key, provider_name, request_id, include_settled, after, limit)


def late_charge_page(read: LateChargeRows, *, limit: int) -> LateRequestChargePage:
    entries = []
    for row in read.rows[:limit]:
        since, until = row.record.window.bounds(now=read.now)
        share, _ = _reservation_share(row.record, since=since, until=until, expired_before=None)
        if row.outcome in WITHOUT_AMOUNT:
            row = row._replace(charged=None)  # The ledger keeps what it counts at there.
        counted = row.held if row.charged is None else row.charged
        entries.append(
            LateRequestCharge(
                **row._asdict(), counted=counted if share == "settled" else Decimal("0")
            )
        )
    if len(read.rows) <= limit:
        return LateRequestChargePage(entries=tuple(entries))
    last = entries[-1]
    return LateRequestChargePage(
        entries=tuple(entries),
        next_cursor=LateRequestChargeCursor(
            created_at=last.record.created_at,
            reservation_id=last.record.reservation_id,
            request_id=last.request_id,
        ),
    )


def late_charge_row(call: LateRequestCharge) -> dict[str, Any]:
    """One call as the API and the command line show it."""

    record = call.record
    return {
        "reservation_id": record.reservation_id,
        "request_id": call.request_id,
        "provider": call.provider_name,
        "model": record.model,
        "session_id": record.session_id,
        "agent": record.agent_name,
        "called_at": record.created_at.isoformat(),
        "limit_id": record.budget_limit_id,
        "window": record.window.storage_key,
        "currency": record.currency,
        "held": str(call.held),
        "charged": None if call.charged is None else str(call.charged),
        "counted": str(call.counted),
        "outcome": call.outcome or "pending",
        "open": call.open,
        "settled_by": call.settled_by,
        "reason": call.reason,
    }
