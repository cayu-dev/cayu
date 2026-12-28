"""What a budget key's reservations add up to, and the reservations themselves."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal
from typing import NamedTuple, get_args

from pydantic import BaseModel, ConfigDict, StrictBool, field_validator

from cayu._validation import require_durable_clean_nonblank as require_clean_nonblank
from cayu.budgets.base import (
    BudgetReservationRecord,
    BudgetReservationStatus,
    BudgetScope,
    BudgetSettlementKind,
    BudgetWindow,
    _CountedReservations,
    _exact_sum,
    _expired_before,
    _reservation_share,
    _utc_datetime,
    _validate_settlement_page_limit,
    copy_budget_window,
)


class BudgetLimitTotal(BaseModel):
    """What the ledger counts against one limit at the moment of the read."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    budget_limit_id: str
    window: BudgetWindow
    currency: str
    #: Charged by reconciled reservations that settled inside the window.
    settled: Decimal
    #: Held by active reservations, those with an unknown provider outcome included.
    reserved: Decimal
    #: Held by reservations whose lease ran out before provider dispatch. They count for
    #: nothing: the next reservation against this limit releases them.
    expired: Decimal

    @property
    def counted(self) -> Decimal:
        """What the next reservation is added to: ``settled`` plus ``reserved``."""

        return _exact_sum((self.settled, self.reserved))


class BudgetKeyTotal(BaseModel):
    """One consistent total of a budget key, with one entry per limit reserved against.

    Limits stay apart because they can differ in currency and window, and because one
    call reserves against each limit that covers it: adding two limits that covered the
    same calls would count those calls twice. ``limits`` is empty when nothing was ever
    reserved under the key.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    scope: BudgetScope
    key: str | None
    limits: tuple[BudgetLimitTotal, ...] = ()


class BudgetReservationEntry(BaseModel):
    """One listed reservation, how it settled and what it counts for now."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    record: BudgetReservationRecord
    #: ``None`` while the reservation is active.
    settlement_kind: BudgetSettlementKind | None
    #: Its part of ``BudgetLimitTotal.counted``: zero once it is released, expired or
    #: settled outside the window.
    counted: Decimal
    #: Still ``active``, but its lease ran out before provider dispatch.
    expired: StrictBool


class BudgetReservationCursor(BaseModel):
    """Stable position in a key's reservations, oldest first."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    created_at: datetime
    reservation_id: str

    @field_validator("created_at")
    @classmethod
    def validate_created_at(cls, value: datetime) -> datetime:
        return _utc_datetime(value, "created_at")

    @field_validator("reservation_id")
    @classmethod
    def validate_reservation_id(cls, value: str) -> str:
        return require_clean_nonblank(value, "reservation_id")


class BudgetReservationPage(BaseModel):
    """One page of reservations. ``next_cursor`` is ``None`` on the last page."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    entries: tuple[BudgetReservationEntry, ...] = ()
    next_cursor: BudgetReservationCursor | None = None


class ReservationRows(NamedTuple):
    #: Each with what charges read since its settlement change in the amount.
    rows: Sequence[tuple[BudgetReservationRecord, BudgetSettlementKind | None, Decimal]]
    #: The instants the ledger judges windows and leases by.
    accounting_now: datetime
    lease_now: datetime


class ReservationListQuery(NamedTuple):
    scope: BudgetScope
    key: str | None
    agent_name: str | None
    status: BudgetReservationStatus | None
    after: BudgetReservationCursor | None
    limit: int


def reservation_read_key(scope: BudgetScope, key: str | None) -> tuple[BudgetScope, str | None]:
    """Refuse a scope and key no limit can have, which would read as nothing spent."""

    if scope not in get_args(BudgetScope):
        raise ValueError(f"scope must be one of {', '.join(get_args(BudgetScope))}.")
    if scope in ("agent", "causal"):
        if key is None:
            raise ValueError(f"{scope.title()} budget reads require key.")
        return scope, require_clean_nonblank(key, "key")
    if key is not None:
        raise ValueError(f"{scope.title()} budget reads must not set key.")
    return scope, None


def reservation_list_query(
    *,
    scope: BudgetScope,
    key: str | None,
    agent_name: str | None,
    status: BudgetReservationStatus | None,
    after: BudgetReservationCursor | None,
    limit: int,
) -> ReservationListQuery:
    scope, key = reservation_read_key(scope, key)
    if agent_name is not None:
        agent_name = require_clean_nonblank(agent_name, "agent_name")
    if status is not None and status not in get_args(BudgetReservationStatus):
        raise ValueError(f"status must be one of {', '.join(get_args(BudgetReservationStatus))}.")
    if after is not None and type(after) is not BudgetReservationCursor:
        raise TypeError("after must be a BudgetReservationCursor.")
    limit = _validate_settlement_page_limit(limit)
    return ReservationListQuery(scope, key, agent_name, status, after, limit)


def key_total(
    scope: BudgetScope,
    key: str | None,
    counted: Mapping[tuple[str, str, str], _CountedReservations],
) -> BudgetKeyTotal:
    return BudgetKeyTotal(
        scope=scope,
        key=key,
        limits=tuple(
            BudgetLimitTotal(
                budget_limit_id=limit_id,
                window=copy_budget_window(window),
                currency=currency,
                **counted[limit_id, window, currency]._asdict(),
            )
            for limit_id, window, currency in sorted(counted)
        ),
    )


def reservation_page(
    read: ReservationRows, *, limit: int, ttl_seconds: int | None
) -> BudgetReservationPage:
    expired_before = _expired_before(read.lease_now, ttl_seconds)
    entries = []
    for record, settlement_kind, correction in read.rows[:limit]:
        since, until = record.window.bounds(now=read.accounting_now)
        share, amount = _reservation_share(
            record,
            since=since,
            until=until,
            expired_before=expired_before,
            correction=correction,
        )
        entries.append(
            BudgetReservationEntry(
                record=record,
                settlement_kind=settlement_kind,
                counted=amount if share in ("settled", "reserved") else Decimal("0"),
                expired=share == "expired",
            )
        )
    if len(read.rows) <= limit:
        return BudgetReservationPage(entries=tuple(entries))
    last = entries[-1].record
    return BudgetReservationPage(
        entries=tuple(entries),
        next_cursor=BudgetReservationCursor(
            created_at=last.created_at, reservation_id=last.reservation_id
        ),
    )
