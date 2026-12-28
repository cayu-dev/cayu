"""Schema for the calls whose charge a provider settles after its answer.

A table of its own, because only these calls have a row and their settlement stays as it
was written: binaries from before this revision never read it and count each such call in
full.
"""

from __future__ import annotations

#: The storage revision that adds the table. Budget ledgers require it.
REQUEST_CHARGE_REVISION = 184


def _ddl(amount: str, read_at: str) -> tuple[str, str]:
    return (
        f"""CREATE TABLE IF NOT EXISTS cayu_budget_request_charges (
        reservation_id TEXT NOT NULL,
        request_id TEXT NOT NULL,
        budget_limit_id TEXT NOT NULL,
        provider_name TEXT NOT NULL,
        counted_amount {amount} NOT NULL,
        estimated_amount {amount},
        charged_amount {amount},
        outcome TEXT,
        read_at {read_at},
        PRIMARY KEY (reservation_id, request_id),
        CHECK ((charged_amount IS NULL) = (outcome IS NULL)),
        CHECK ((charged_amount IS NULL) = (read_at IS NULL))
    )""",
        "CREATE INDEX IF NOT EXISTS idx_cayu_budget_request_charges_limit "
        "ON cayu_budget_request_charges (budget_limit_id)",
    )


SQLITE_REQUEST_CHARGE_DDL = "".join(f"{sql};\n" for sql in _ddl("TEXT", "TEXT"))
POSTGRES_REQUEST_CHARGE_DDL = _ddl("NUMERIC", "TIMESTAMPTZ")

KEEP_SQL = (
    "INSERT INTO cayu_budget_request_charges "
    "(reservation_id, request_id, budget_limit_id, provider_name, counted_amount, "
    "estimated_amount) SELECT reservation_id, ?, budget_limit_id, ?, ?, ? FROM cayu_budget_reservations "
    "WHERE reservation_id = ? ON CONFLICT (reservation_id, request_id) DO NOTHING"
)
SETTLE_SQL = (
    "UPDATE cayu_budget_request_charges SET charged_amount = ?, outcome = ?, read_at = ? "
    "WHERE reservation_id = ? AND request_id = ? AND charged_amount IS NULL"
)
#: One limit's kept charges, up to the conditions on ``reservation``.
CHARGES_SQL = (
    "FROM cayu_budget_request_charges AS charge "
    "JOIN cayu_budget_reservations AS reservation "
    "ON reservation.reservation_id = charge.reservation_id "
    "WHERE charge.budget_limit_id = ? AND reservation.status = 'reconciled'"
)
PENDING_SQL = (
    "SELECT charge.reservation_id, charge.request_id, charge.provider_name, "
    f"charge.counted_amount {CHARGES_SQL} AND charge.charged_amount IS NULL"
)
#: What ``correction`` sums, as an aggregate; a pending charge is NULL and changes nothing.
CORRECTION_SQL = "COALESCE(SUM(charge.charged_amount - charge.counted_amount), 0)"
#: What each call that is no longer pending was estimated at, and what it counts for.
ESTIMATED_SQL = (
    f"SELECT charge.estimated_amount, charge.charged_amount {CHARGES_SQL} "
    "AND charge.estimated_amount IS NOT NULL AND charge.charged_amount IS NOT NULL"
)
OLDEST_FIRST_SQL = " ORDER BY reservation.created_at, reservation.reservation_id, charge.request_id"

__all__ = [
    "CHARGES_SQL",
    "CORRECTION_SQL",
    "ESTIMATED_SQL",
    "KEEP_SQL",
    "OLDEST_FIRST_SQL",
    "PENDING_SQL",
    "POSTGRES_REQUEST_CHARGE_DDL",
    "REQUEST_CHARGE_REVISION",
    "SETTLE_SQL",
    "SQLITE_REQUEST_CHARGE_DDL",
]
