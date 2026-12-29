"""Additive storage schema and monotonic SQL for persistent cost checkpoints.

Checkpoints store durable aggregate totals per ``(scope_digest, pricing_digest, window_key)``
anchored at a safe sequence watermark and deletion generation, so repeated budget checks
across turns, sessions, and processes only reprice events since the last checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cayu.budgets.pricing import SessionCostTotals

#: The storage revision that adds ``cayu_cost_checkpoints``. Session stores require it.
COST_CHECKPOINT_REVISION = 193

#: Format version for ``totals_json`` stored in ``cayu_cost_checkpoints``.
COST_CHECKPOINT_VERSION = 1


def _ddl(int_type: str, timestamp_type: str) -> str:
    return f"""CREATE TABLE IF NOT EXISTS cayu_cost_checkpoints (
        scope_digest TEXT NOT NULL,
        pricing_digest TEXT NOT NULL,
        window_key TEXT NOT NULL,
        checkpoint_version INTEGER NOT NULL,
        generation {int_type} NOT NULL,
        window_since {timestamp_type},
        window_until {timestamp_type},
        through_sequence {int_type} NOT NULL,
        totals_json TEXT NOT NULL,
        PRIMARY KEY (scope_digest, pricing_digest, window_key)
    )"""


SQLITE_COST_CHECKPOINT_DDL = _ddl("INTEGER", "TEXT") + ";"
POSTGRES_COST_CHECKPOINT_DDL: tuple[str, ...] = (_ddl("BIGINT", "TIMESTAMPTZ"),)


@dataclass(frozen=True)
class StoredCostCheckpoint:
    """Validated durable checkpoint row for one scope, price book, and budget window."""

    scope_digest: str
    pricing_digest: str
    window_key: str
    checkpoint_version: int
    generation: int
    window_since: datetime | None
    window_until: datetime | None
    through_sequence: int
    totals: SessionCostTotals


@dataclass(frozen=True)
class CorruptCostCheckpoint:
    """Exact raw column values of a malformed row observed at the target primary key."""

    window_since_raw: Any
    window_until_raw: Any
    through_sequence_raw: Any
    totals_json_raw: Any


@dataclass(frozen=True)
class PendingCostCheckpointWrite:
    """Validated checkpoint update ready for conditional monotonic persistence."""

    checkpoint: StoredCostCheckpoint
    totals_json: str
    repair: CorruptCostCheckpoint | None = None


def format_checkpoint_timestamp_sqlite(value: datetime | None) -> str | None:
    """Format a UTC timestamp at fixed width so SQLite text order matches time order."""
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Cost checkpoint timestamp must be timezone-aware.")
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def parse_checkpoint_timestamp(raw: Any) -> datetime | None:
    """Parse a stored UTC timestamp from SQLite text or PostgreSQL TIMESTAMPTZ."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        if raw.tzinfo is None or raw.utcoffset() is None:
            raise ValueError("Stored cost checkpoint timestamp is naive.")
        return raw.astimezone(UTC)
    if type(raw) is str:
        parsed = datetime.fromisoformat(raw)
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("Stored cost checkpoint timestamp is naive.")
        return parsed.astimezone(UTC)
    raise ValueError("Stored cost checkpoint timestamp has unsupported type.")


def load_cost_checkpoints_sql(*, postgres: bool) -> str:
    p = "%s" if postgres else "?"
    return (
        "SELECT window_key, checkpoint_version, generation, window_since, window_until, "
        "through_sequence, totals_json "
        "FROM cayu_cost_checkpoints "
        f"WHERE scope_digest = {p} AND pricing_digest = {p}"
    )


def upsert_cost_checkpoint_sql(
    pending: PendingCostCheckpointWrite, *, postgres: bool
) -> tuple[str, tuple[object, ...]]:
    """Build a generation-fenced, strictly monotonic conditional UPSERT."""
    p = "%s" if postgres else "?"
    cp = pending.checkpoint
    since_param: object = (
        cp.window_since if postgres else format_checkpoint_timestamp_sqlite(cp.window_since)
    )
    until_param: object = (
        cp.window_until if postgres else format_checkpoint_timestamp_sqlite(cp.window_until)
    )
    params: list[object] = [
        cp.scope_digest,
        cp.pricing_digest,
        cp.window_key,
        cp.checkpoint_version,
        since_param,
        until_param,
        cp.through_sequence,
        pending.totals_json,
        cp.generation,
    ]
    repair_clause = ""
    if pending.repair is not None:
        if postgres:
            repair_clause = (
                " OR (cayu_cost_checkpoints.window_since IS NOT DISTINCT FROM CAST(%s AS TIMESTAMPTZ)"
                " AND cayu_cost_checkpoints.window_until IS NOT DISTINCT FROM CAST(%s AS TIMESTAMPTZ)"
                " AND cayu_cost_checkpoints.through_sequence IS NOT DISTINCT FROM CAST(%s AS BIGINT)"
                " AND cayu_cost_checkpoints.totals_json IS NOT DISTINCT FROM CAST(%s AS TEXT))"
            )
        else:
            repair_clause = (
                " OR (cayu_cost_checkpoints.window_since IS ?"
                " AND cayu_cost_checkpoints.window_until IS ?"
                " AND cayu_cost_checkpoints.through_sequence IS ?"
                " AND cayu_cost_checkpoints.totals_json IS ?)"
            )
        params.extend(
            (
                pending.repair.window_since_raw,
                pending.repair.window_until_raw,
                pending.repair.through_sequence_raw,
                pending.repair.totals_json_raw,
            )
        )
    if postgres:
        select_list = (
            "CAST(%s AS TEXT), CAST(%s AS TEXT), CAST(%s AS TEXT), CAST(%s AS INTEGER), "
            "generation, CAST(%s AS TIMESTAMPTZ), CAST(%s AS TIMESTAMPTZ), "
            "CAST(%s AS BIGINT), CAST(%s AS TEXT)"
        )
    else:
        select_list = f"{p}, {p}, {p}, {p}, generation, {p}, {p}, {p}, {p}"
    statement = (
        "INSERT INTO cayu_cost_checkpoints ("
        "scope_digest, pricing_digest, window_key, checkpoint_version, generation, "
        "window_since, window_until, through_sequence, totals_json"
        ") "
        f"SELECT {select_list} "
        "FROM cayu_accounting_state "
        f"WHERE singleton = 1 AND generation = {p} "
        "ON CONFLICT (scope_digest, pricing_digest, window_key) DO UPDATE SET "
        "checkpoint_version = EXCLUDED.checkpoint_version, "
        "generation = EXCLUDED.generation, "
        "window_since = EXCLUDED.window_since, "
        "window_until = EXCLUDED.window_until, "
        "through_sequence = EXCLUDED.through_sequence, "
        "totals_json = EXCLUDED.totals_json "
        "WHERE cayu_cost_checkpoints.checkpoint_version <> EXCLUDED.checkpoint_version "
        "OR EXCLUDED.generation > cayu_cost_checkpoints.generation "
        "OR ("
        "EXCLUDED.generation = cayu_cost_checkpoints.generation AND ("
        "("
        "EXCLUDED.window_since IS NULL AND EXCLUDED.window_until IS NULL AND ("
        "cayu_cost_checkpoints.window_since IS NOT NULL "
        "OR cayu_cost_checkpoints.window_until IS NOT NULL "
        "OR EXCLUDED.through_sequence > cayu_cost_checkpoints.through_sequence"
        ")"
        ") OR ("
        "EXCLUDED.window_since IS NOT NULL AND EXCLUDED.window_until IS NOT NULL AND ("
        "cayu_cost_checkpoints.window_since IS NULL "
        "OR cayu_cost_checkpoints.window_until IS NULL "
        "OR (EXCLUDED.window_since, EXCLUDED.window_until, EXCLUDED.through_sequence) > "
        "(cayu_cost_checkpoints.window_since, cayu_cost_checkpoints.window_until, "
        "cayu_cost_checkpoints.through_sequence)"
        ")"
        ")"
        f"{repair_clause}"
        "))"
    )
    return statement, tuple(params)


__all__ = [
    "COST_CHECKPOINT_REVISION",
    "COST_CHECKPOINT_VERSION",
    "POSTGRES_COST_CHECKPOINT_DDL",
    "SQLITE_COST_CHECKPOINT_DDL",
    "CorruptCostCheckpoint",
    "PendingCostCheckpointWrite",
    "StoredCostCheckpoint",
    "format_checkpoint_timestamp_sqlite",
    "load_cost_checkpoints_sql",
    "parse_checkpoint_timestamp",
    "upsert_cost_checkpoint_sql",
]
