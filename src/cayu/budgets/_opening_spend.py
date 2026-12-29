"""Monotonic opening spend entry for a calendar spending ceiling enabled mid-window."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from hashlib import sha256

from cayu.budgets.base import (
    BudgetReservationRecord,
    BudgetSettlementFallback,
    _EffectiveBudgetLimit,
    _utc_datetime,
    _validate_amount,
)

OPENING_SPEND_AGENT_NAME = "cayu:ceiling-opening"
OPENING_SPEND_PROVIDER_NAME = "cayu"
OPENING_SPEND_MODEL = "prior-spend"
OPENING_SPEND_REASON = "spend recorded before ceiling holds"


def opening_spend_record(
    limit: _EffectiveBudgetLimit, *, window_start: datetime, amount: Decimal
) -> BudgetReservationRecord:
    """Build the deterministic reconciled opening-spend record stamped at ``window_start``."""

    if limit.window.kind != "calendar":
        raise ValueError("Opening spend requires a calendar budget window.")
    window_start = _utc_datetime(window_start, "window_start")
    if limit.window.bounds(window_start)[0] != window_start:
        raise ValueError("window_start must be the exact start of the calendar window.")
    amount = _validate_amount(amount, "amount")
    if amount <= 0:
        raise ValueError("Opening spend amount must be positive.")

    material = f"{limit.budget_limit_id}|{limit.window.storage_key}|{window_start.isoformat()}"
    digest = sha256(material.encode("utf-8")).hexdigest()
    return BudgetReservationRecord(
        reservation_id=f"bopen_{digest[:32]}",
        budget_limit_id=limit.budget_limit_id,
        model_step_id=f"mstep_{digest[:32]}",
        model_attempt_id=f"matt_{digest[32:]}",
        scope=limit.scope,
        key=limit.key,
        window=limit.window,
        currency=limit.currency,
        session_id=f"cayu:ceiling-opening:{digest[:32]}",
        agent_name=OPENING_SPEND_AGENT_NAME,
        provider_name=OPENING_SPEND_PROVIDER_NAME,
        model=OPENING_SPEND_MODEL,
        settlement_fallback=BudgetSettlementFallback(settled_at=window_start),
        reserved_amount=amount,
        actual_amount=amount,
        status="reconciled",
        reason=OPENING_SPEND_REASON,
        created_at=window_start,
        updated_at=window_start,
    )


def validate_existing_opening_spend(
    existing: BudgetReservationRecord, expected: BudgetReservationRecord
) -> Decimal:
    """Verify an existing opening-spend row matches ``expected`` and return its standing amount."""

    if (
        existing.reservation_id != expected.reservation_id
        or existing.budget_limit_id != expected.budget_limit_id
        or existing.scope != expected.scope
        or existing.key != expected.key
        or existing.window != expected.window
        or existing.currency != expected.currency
        or existing.status != "reconciled"
        or existing.updated_at != expected.updated_at
        or existing.actual_amount is None
    ):
        raise RuntimeError(
            f"Existing opening-spend record {existing.reservation_id!r} conflicts with its limit."
        )
    return existing.actual_amount
