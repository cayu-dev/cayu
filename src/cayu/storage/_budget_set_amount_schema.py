"""Schema for self-hosted budget amounts keyed by application and limit name.

A table of its own, separate from ``cayu_budget_managed_amounts``: keyed by
``(application_name, limit_name)`` rather than ``budget_limit_id`` so an updated price book
never drops an operator-set cap, with no expiry clock.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from cayu.budgets.amounts import StoredSetAmount

#: The storage revision that adds the table. Budget ledgers require it.
SET_BUDGET_AMOUNT_REVISION = 187


def _ddl(revision: str, set_at: str) -> str:
    return f"""CREATE TABLE IF NOT EXISTS cayu_budget_set_amounts (
        application_name TEXT NOT NULL,
        limit_name TEXT NOT NULL,
        amount TEXT,
        revision {revision} NOT NULL CHECK (revision >= 1),
        set_by TEXT NOT NULL,
        set_at {set_at} NOT NULL,
        PRIMARY KEY (application_name, limit_name)
    )"""


SQLITE_SET_BUDGET_AMOUNT_DDL = _ddl("INTEGER", "TEXT") + ";"
POSTGRES_SET_BUDGET_AMOUNT_DDL = (_ddl("BIGINT", "TIMESTAMPTZ"),)

READ_SET_AMOUNT_SQL = (
    "SELECT amount, revision, set_by, set_at FROM cayu_budget_set_amounts "
    "WHERE application_name = ? AND limit_name = ?"
)
INSERT_SET_AMOUNT_SQL = (
    "INSERT INTO cayu_budget_set_amounts "
    "(application_name, limit_name, amount, revision, set_by, set_at) "
    "VALUES (?, ?, ?, ?, ?, ?)"
)
UPDATE_SET_AMOUNT_SQL = (
    "UPDATE cayu_budget_set_amounts "
    "SET amount = ?, revision = ?, set_by = ?, set_at = ? "
    "WHERE application_name = ? AND limit_name = ? AND revision = ?"
)


def stored_set_amount(row: Any) -> StoredSetAmount:
    amount, revision, set_by, set_at = row[0], row[1], row[2], row[3]
    parsed_at = datetime.fromisoformat(set_at) if isinstance(set_at, str) else set_at
    if parsed_at.tzinfo is None:
        parsed_at = parsed_at.replace(tzinfo=UTC)
    return StoredSetAmount(
        amount=None if amount is None else Decimal(amount),
        revision=int(revision),
        set_by=set_by,
        set_at=parsed_at.astimezone(UTC),
    )


__all__ = [
    "INSERT_SET_AMOUNT_SQL",
    "POSTGRES_SET_BUDGET_AMOUNT_DDL",
    "READ_SET_AMOUNT_SQL",
    "SET_BUDGET_AMOUNT_REVISION",
    "SQLITE_SET_BUDGET_AMOUNT_DDL",
    "UPDATE_SET_AMOUNT_SQL",
    "stored_set_amount",
]
