"""Schema for the calls whose charge a provider settles after its answer.

A table of its own, because only these calls have a row and their settlement stays as it
was written: binaries from before this revision never read it and count each such call in
full.
"""

from __future__ import annotations

from cayu.budgets._pending_charges import WITHOUT_AMOUNT

#: The storage revision that adds the table. Budget ledgers require it.
REQUEST_CHARGE_REVISION = 184
#: The one that adds who settled a charge by hand, and why. Budget ledgers require it.
CHARGE_BY_HAND_REVISION = 185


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

SQLITE_CHARGE_BY_HAND_ADDED_COLUMNS = (
    ("cayu_budget_request_charges", "settled_by", "TEXT"),
    ("cayu_budget_request_charges", "reason", "TEXT"),
)
POSTGRES_CHARGE_BY_HAND_DDL = tuple(
    f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {kind}"
    for table, column, kind in SQLITE_CHARGE_BY_HAND_ADDED_COLUMNS
)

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
#: A person's amount also replaces an answer without one, never an amount.
SETTLE_BY_HAND_SQL = (
    "UPDATE cayu_budget_request_charges SET charged_amount = COALESCE(?, counted_amount), "
    "outcome = 'by_hand', read_at = ?, settled_by = ?, reason = ? "
    "WHERE reservation_id = ? AND request_id = ? "
    f"AND (outcome IS NULL OR outcome IN {WITHOUT_AMOUNT!r})"
)
STANDING_SQL = (
    "SELECT charged_amount, outcome, settled_by, reason FROM cayu_budget_request_charges "
    "WHERE reservation_id = ? AND request_id = ? AND charged_amount IS NOT NULL"
)
#: The charges beside their reservations, under names no reservation column has.
LATE_CHARGE_COLUMNS = (
    "late_request_id, late_provider_name, late_held, late_charged, late_outcome, "
    "late_settled_by, late_reason"
)
LATE_CHARGES_SQL = (
    "FROM cayu_budget_reservations JOIN ("
    "SELECT reservation_id AS late_reservation_id, request_id AS late_request_id, "
    "provider_name AS late_provider_name, counted_amount AS late_held, charged_amount AS late_charged, outcome AS late_outcome, "
    "settled_by AS late_settled_by, reason AS late_reason FROM cayu_budget_request_charges"
    ") AS late ON late_reservation_id = reservation_id WHERE status = 'reconciled'"
)
LATE_CHARGE_OPEN_SQL = f" AND (late_outcome IS NULL OR late_outcome IN {WITHOUT_AMOUNT!r})"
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
    "CHARGE_BY_HAND_REVISION",
    "CORRECTION_SQL",
    "ESTIMATED_SQL",
    "KEEP_SQL",
    "LATE_CHARGES_SQL",
    "LATE_CHARGE_COLUMNS",
    "LATE_CHARGE_OPEN_SQL",
    "OLDEST_FIRST_SQL",
    "PENDING_SQL",
    "POSTGRES_CHARGE_BY_HAND_DDL",
    "POSTGRES_REQUEST_CHARGE_DDL",
    "REQUEST_CHARGE_REVISION",
    "SETTLE_BY_HAND_SQL",
    "SETTLE_SQL",
    "SQLITE_CHARGE_BY_HAND_ADDED_COLUMNS",
    "SQLITE_REQUEST_CHARGE_DDL",
    "STANDING_SQL",
]
