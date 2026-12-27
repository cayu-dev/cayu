"""Schema for the amounts Cayu Cloud gives application limits that reserve.

A table of its own, because an amount belongs to an application and a limit rather than to
a reservation, and binaries from before this revision never read it.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from cayu.budgets._managed_amounts import ManagedAmountAnswer

#: The storage revision that adds the table. Budget ledgers require it.
BUDGET_AMOUNT_REVISION = 181


def _ddl(revision: str, valid_until: str) -> str:
    return f"""CREATE TABLE IF NOT EXISTS cayu_budget_managed_amounts (
        application_id TEXT NOT NULL,
        budget_limit_id TEXT NOT NULL,
        amount TEXT,
        settings_revision {revision} NOT NULL,
        valid_until {valid_until} NOT NULL,
        PRIMARY KEY (application_id, budget_limit_id, settings_revision)
    )"""


SQLITE_BUDGET_AMOUNT_DDL = _ddl("INTEGER", "TEXT") + ";"
POSTGRES_BUDGET_AMOUNT_DDL = (_ddl("BIGINT", "TIMESTAMPTZ"),)

READ_SQL = (
    "SELECT amount, settings_revision, valid_until FROM cayu_budget_managed_amounts "
    "WHERE application_id = ? AND budget_limit_id = ?"
)
DELETE_SQL = (
    "DELETE FROM cayu_budget_managed_amounts WHERE application_id = ? AND budget_limit_id = ?"
)
INSERT_SQL = (
    "INSERT INTO cayu_budget_managed_amounts "
    "(application_id, budget_limit_id, amount, settings_revision, valid_until) "
    "VALUES (?, ?, ?, ?, ?)"
)


def stored_answer(row: Any) -> ManagedAmountAnswer:
    amount, revision, valid_until = row[0], row[1], row[2]
    return ManagedAmountAnswer(
        amount=None if amount is None else Decimal(amount),
        revision=revision,
        valid_until=(
            datetime.fromisoformat(valid_until) if isinstance(valid_until, str) else valid_until
        ),
    )


__all__ = [
    "BUDGET_AMOUNT_REVISION",
    "DELETE_SQL",
    "INSERT_SQL",
    "POSTGRES_BUDGET_AMOUNT_DDL",
    "READ_SQL",
    "SQLITE_BUDGET_AMOUNT_DDL",
    "stored_answer",
]
