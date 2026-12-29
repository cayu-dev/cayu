"""Packaged SQLite schema snapshot for single-transaction fresh database creation."""

from __future__ import annotations

import functools
import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import resources
from typing import Any

from cayu.sessions.transcript_queries import TRANSCRIPT_SEARCH_TOKENIZER_VERSION
from cayu.storage import _sqlite_records as sqlite_records
from cayu.storage import migrations as schema

SQLITE_SCHEMA_SNAPSHOT_FILENAME = "sqlite_schema.json"

# Tables populated per database or per runtime at open time rather than copied
# verbatim from the snapshot. The schema generator rejects any other table whose
# rows differ across independent replays.
DYNAMIC_SCHEMA_TABLES: frozenset[str] = frozenset(
    {
        "cayu_schema_migrations",
        "cayu_store_identity",
        "cayu_transcript_search_configuration",
    }
)

ScalarValue = str | int | float | None


@dataclass(frozen=True)
class StaticTableRows:
    """Deterministic seed rows inserted by migrations into one SQLite table."""

    table: str
    columns: tuple[str, ...]
    rows: tuple[tuple[ScalarValue, ...], ...]


@dataclass(frozen=True)
class SQLiteSchemaSnapshot:
    """Generated final-state SQLite DDL and deterministic seed rows."""

    revision: int
    statements: tuple[str, ...]
    rows: tuple[StaticTableRows, ...]


def _validate_scalar(value: Any, *, table: str) -> ScalarValue:
    if value is None or type(value) in {str, int, float}:
        return value
    raise ValueError(
        f"Unsupported SQLite schema snapshot value type {type(value).__name__!r} in table {table!r}"
    )


def parse_sqlite_schema_snapshot(raw: bytes | str) -> SQLiteSchemaSnapshot:
    """Parse and validate a serialized SQLite schema snapshot."""

    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    payload = json.loads(text)
    if type(payload) is not dict:
        raise ValueError("SQLite schema snapshot root must be a JSON object.")

    revision = payload.get("revision")
    if type(revision) is not int or revision < schema.BASELINE_REVISION:
        raise ValueError("SQLite schema snapshot 'revision' must be a positive integer.")

    raw_statements = payload.get("statements")
    if type(raw_statements) is not list or not all(type(item) is str for item in raw_statements):
        raise ValueError("SQLite schema snapshot 'statements' must be a list of SQL strings.")

    raw_rows = payload.get("rows")
    if type(raw_rows) is not list:
        raise ValueError("SQLite schema snapshot 'rows' must be a list.")

    parsed_rows: list[StaticTableRows] = []
    for entry in raw_rows:
        if type(entry) is not dict:
            raise ValueError("Each SQLite schema snapshot row entry must be an object.")
        table = entry.get("table")
        columns = entry.get("columns")
        table_rows = entry.get("rows")
        if type(table) is not str or not table:
            raise ValueError("SQLite schema snapshot row entry requires a non-empty table name.")
        if table in DYNAMIC_SCHEMA_TABLES:
            raise ValueError(
                f"Dynamic table {table!r} must not be stored in SQLite schema snapshot static rows."
            )
        if type(columns) is not list or not columns or not all(type(c) is str for c in columns):
            raise ValueError(f"SQLite schema snapshot columns for {table!r} must be string names.")
        if type(table_rows) is not list:
            raise ValueError(f"SQLite schema snapshot rows for {table!r} must be a list.")
        validated_rows: list[tuple[ScalarValue, ...]] = []
        for row in table_rows:
            if type(row) is not list or len(row) != len(columns):
                raise ValueError(
                    f"SQLite schema snapshot row for {table!r} must match its column count."
                )
            validated_rows.append(tuple(_validate_scalar(value, table=table) for value in row))
        parsed_rows.append(
            StaticTableRows(
                table=table,
                columns=tuple(columns),
                rows=tuple(validated_rows),
            )
        )

    return SQLiteSchemaSnapshot(
        revision=revision,
        statements=tuple(raw_statements),
        rows=tuple(parsed_rows),
    )


def render_sqlite_schema_snapshot(snapshot: SQLiteSchemaSnapshot) -> bytes:
    """Render a deterministic UTF-8 JSON representation of ``snapshot``."""

    payload = {
        "revision": snapshot.revision,
        "statements": list(snapshot.statements),
        "rows": [
            {
                "table": entry.table,
                "columns": list(entry.columns),
                "rows": [list(row) for row in entry.rows],
            }
            for entry in snapshot.rows
        ],
    }
    return (json.dumps(payload, indent=2) + "\n").encode("utf-8")


@functools.lru_cache(maxsize=1)
def load_sqlite_schema_snapshot() -> SQLiteSchemaSnapshot | None:
    """Load the packaged SQLite schema snapshot, returning ``None`` if absent."""

    resource = resources.files("cayu.data").joinpath(SQLITE_SCHEMA_SNAPSHOT_FILENAME)
    try:
        raw = resource.read_bytes()
    except FileNotFoundError:
        return None
    return parse_sqlite_schema_snapshot(raw)


def apply_sqlite_schema_snapshot(
    connection: sqlite3.Connection,
    snapshot: SQLiteSchemaSnapshot,
) -> None:
    """Create a fresh SQLite schema at ``snapshot.revision`` inside an active transaction."""

    for statement in snapshot.statements:
        connection.execute(statement)

    for seed in snapshot.rows:
        columns_sql = ", ".join(f'"{column}"' for column in seed.columns)
        placeholders = ", ".join("?" for _ in seed.columns)
        connection.executemany(
            f'INSERT INTO "{seed.table}" ({columns_sql}) VALUES ({placeholders})',
            seed.rows,
        )

    connection.execute(
        "INSERT INTO cayu_store_identity (singleton, store_id) "
        "VALUES (1, lower(hex(randomblob(16))))"
    )
    connection.execute(
        "INSERT INTO cayu_transcript_search_configuration (singleton, tokenizer_version) "
        "VALUES (1, ?)",
        (TRANSCRIPT_SEARCH_TOKENIZER_VERSION,),
    )
    applied_at = sqlite_records.format_datetime(datetime.now(UTC))
    connection.executemany(
        "INSERT INTO cayu_schema_migrations "
        "(revision, kind, compatible_from, checksum, applied_at) VALUES (?, ?, ?, ?, ?)",
        [
            (rev.revision, str(rev.kind), rev.compatible_from, None, applied_at)
            for rev in schema.pending(schema.UNINITIALIZED)
        ],
    )
    connection.execute(f"PRAGMA user_version = {snapshot.revision}")
