"""Generate or verify the packaged SQLite schema snapshot from a full migration replay."""

from __future__ import annotations

import argparse
import sqlite3
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "src" / "cayu" / "data" / "sqlite_schema.json"

if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cayu.storage import _sqlite_connection as sqlite_connection  # noqa: E402
from cayu.storage import _sqlite_schema_snapshot as sqlite_schema_snapshot  # noqa: E402
from cayu.storage import _sqlite_support as sqlite_support  # noqa: E402
from cayu.storage import migrations as schema  # noqa: E402


@dataclass(frozen=True)
class _DatabaseCapture:
    revision: int
    master: tuple[tuple[str, str, str, str | None], ...]
    shadow_tables: frozenset[str]
    statements: tuple[str, ...]
    table_order: tuple[str, ...]
    table_columns: dict[str, tuple[str, ...]]
    table_rows: dict[str, tuple[tuple[Any, ...], ...]]
    fk_lists: dict[str, tuple[tuple[Any, ...], ...]]
    migrations: tuple[tuple[Any, ...], ...]
    store_id: str


def _capture_database(connection: sqlite3.Connection) -> _DatabaseCapture:
    revision = sqlite_support.read_schema_state(connection).revision
    master = tuple(
        (str(row[0]), str(row[1]), str(row[2]), None if row[3] is None else str(row[3]))
        for row in connection.execute(
            "SELECT type, name, tbl_name, sql FROM main.sqlite_master ORDER BY rowid"
        ).fetchall()
    )
    shadow_tables = frozenset(
        str(row[1])
        for row in connection.execute("PRAGMA table_list").fetchall()
        if str(row[0]) == "main" and str(row[2]) == "shadow"
    )
    statements = tuple(
        sql
        for obj_type, name, _tbl_name, sql in master
        if sql is not None
        and not name.startswith("sqlite_")
        and not (obj_type == "table" and name in shadow_tables)
    )
    table_order = tuple(
        name
        for obj_type, name, _tbl_name, _sql in master
        if obj_type == "table" and not name.startswith("sqlite_") and name not in shadow_tables
    )
    table_columns: dict[str, tuple[str, ...]] = {}
    table_rows: dict[str, tuple[tuple[Any, ...], ...]] = {}
    fk_lists: dict[str, tuple[tuple[Any, ...], ...]] = {}
    for table in table_order:
        columns = tuple(
            str(row[1]) for row in connection.execute(f'PRAGMA table_info("{table}")').fetchall()
        )
        table_columns[table] = columns
        fk_lists[table] = tuple(
            tuple(row)
            for row in connection.execute(f'PRAGMA foreign_key_list("{table}")').fetchall()
        )
        if not columns:
            table_rows[table] = ()
            continue
        col_sql = ", ".join(f'"{column}"' for column in columns)
        try:
            rows = connection.execute(f'SELECT {col_sql} FROM "{table}" ORDER BY rowid').fetchall()
        except sqlite3.OperationalError:
            rows = connection.execute(
                f'SELECT {col_sql} FROM "{table}" ORDER BY {col_sql}'
            ).fetchall()
        table_rows[table] = tuple(tuple(row) for row in rows)
    migrations = tuple(
        tuple(row)
        for row in connection.execute(
            "SELECT revision, kind, compatible_from, checksum "
            "FROM cayu_schema_migrations ORDER BY revision"
        ).fetchall()
    )
    store_id = sqlite_support.read_store_identity(connection)
    return _DatabaseCapture(
        revision=revision,
        master=master,
        shadow_tables=shadow_tables,
        statements=statements,
        table_order=table_order,
        table_columns=table_columns,
        table_rows=table_rows,
        fk_lists=fk_lists,
        migrations=migrations,
        store_id=store_id,
    )


def _replay_fresh_database(path: Path) -> _DatabaseCapture:
    connection = sqlite_connection.connect(path)
    try:
        sqlite_support.reconcile_schema(connection, schema.SchemaMode.MIGRATE)
        return _capture_database(connection)
    finally:
        connection.close()


def _verify_snapshot(
    snapshot: sqlite_schema_snapshot.SQLiteSchemaSnapshot,
    replay_a: _DatabaseCapture,
    replay_b: _DatabaseCapture,
    verify_path: Path,
) -> None:
    connection = sqlite_connection.connect(verify_path)
    try:
        with sqlite_connection._transaction(connection):
            sqlite_schema_snapshot.apply_sqlite_schema_snapshot(connection, snapshot)
        sqlite_support.reconcile_schema(connection, schema.SchemaMode.VALIDATE)
        integrity = [tuple(row) for row in connection.execute("PRAGMA integrity_check").fetchall()]
        if integrity != [("ok",)]:
            raise RuntimeError(
                f"Generated SQLite schema snapshot failed integrity_check: {integrity}"
            )
        fk_check = [tuple(row) for row in connection.execute("PRAGMA foreign_key_check").fetchall()]
        if fk_check:
            raise RuntimeError(
                f"Generated SQLite schema snapshot failed foreign_key_check: {fk_check}"
            )
        user_version = int(connection.execute("PRAGMA user_version").fetchone()[0])
        if user_version != snapshot.revision:
            raise RuntimeError(
                f"Generated SQLite schema snapshot set user_version={user_version}, "
                f"expected {snapshot.revision}."
            )
        verified = _capture_database(connection)
    finally:
        connection.close()

    if verified.master != replay_a.master:
        raise RuntimeError("Generated SQLite schema snapshot catalog differs from full replay.")
    if verified.fk_lists != replay_a.fk_lists:
        raise RuntimeError("Generated SQLite schema snapshot foreign keys differ from full replay.")
    if verified.migrations != replay_a.migrations:
        raise RuntimeError(
            "Generated SQLite schema snapshot migration history differs from full replay."
        )
    if verified.store_id in {replay_a.store_id, replay_b.store_id}:
        raise RuntimeError("Generated SQLite schema snapshot reused a replay store identity.")
    for table in replay_a.table_order:
        if table in sqlite_schema_snapshot.DYNAMIC_SCHEMA_TABLES:
            continue
        if verified.table_rows.get(table) != replay_a.table_rows.get(table):
            raise RuntimeError(
                f"Generated SQLite schema snapshot rows for {table!r} differ from full replay."
            )


def build_schema_snapshot() -> sqlite_schema_snapshot.SQLiteSchemaSnapshot:
    """Build and verify the SQLite schema snapshot from two independent replays."""

    with tempfile.TemporaryDirectory(prefix="cayu-sqlite-schema-gen-") as temp_dir:
        root = Path(temp_dir)
        replay_a = _replay_fresh_database(root / "replay_a.sqlite")
        replay_b = _replay_fresh_database(root / "replay_b.sqlite")

        if (
            replay_a.revision != schema.LATEST_REVISION
            or replay_b.revision != schema.LATEST_REVISION
        ):
            raise RuntimeError(
                f"Replay ended at revisions ({replay_a.revision}, {replay_b.revision}), "
                f"expected LATEST_REVISION={schema.LATEST_REVISION}."
            )
        if replay_a.master != replay_b.master or replay_a.shadow_tables != replay_b.shadow_tables:
            raise RuntimeError(
                "Two independent SQLite schema replays produced different sqlite_master catalogs."
            )

        missing_dynamic = sorted(
            sqlite_schema_snapshot.DYNAMIC_SCHEMA_TABLES - set(replay_a.table_order)
        )
        if missing_dynamic:
            raise RuntimeError(
                "DYNAMIC_SCHEMA_TABLES names tables absent from the replayed schema: "
                + ", ".join(missing_dynamic)
            )

        unlisted_nondeterministic = [
            table
            for table in replay_a.table_order
            if replay_a.table_rows[table] != replay_b.table_rows[table]
            and table not in sqlite_schema_snapshot.DYNAMIC_SCHEMA_TABLES
        ]
        if unlisted_nondeterministic:
            raise RuntimeError(
                "Tables produced non-deterministic rows across two replays and are not listed "
                "in DYNAMIC_SCHEMA_TABLES: " + ", ".join(unlisted_nondeterministic)
            )

        static_rows: list[sqlite_schema_snapshot.StaticTableRows] = []
        for table in replay_a.table_order:
            if table in sqlite_schema_snapshot.DYNAMIC_SCHEMA_TABLES:
                continue
            rows = replay_a.table_rows[table]
            if not rows:
                continue
            validated_rows = tuple(
                tuple(sqlite_schema_snapshot._validate_scalar(value, table=table) for value in row)
                for row in rows
            )
            static_rows.append(
                sqlite_schema_snapshot.StaticTableRows(
                    table=table,
                    columns=replay_a.table_columns[table],
                    rows=validated_rows,
                )
            )

        snapshot = sqlite_schema_snapshot.SQLiteSchemaSnapshot(
            revision=replay_a.revision,
            statements=replay_a.statements,
            rows=tuple(static_rows),
        )
        _verify_snapshot(snapshot, replay_a, replay_b, root / "verify.sqlite")
        return snapshot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail instead of rewriting when the checked-in SQLite schema snapshot is stale.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to the SQLite schema snapshot JSON file.",
    )
    args = parser.parse_args(argv)

    try:
        snapshot = build_schema_snapshot()
        expected = sqlite_schema_snapshot.render_sqlite_schema_snapshot(snapshot)
    except (RuntimeError, ValueError, sqlite3.Error) as exc:
        print(f"failed to build SQLite schema snapshot: {exc}", file=sys.stderr)
        return 1

    output_path: Path = args.output
    if args.check:
        try:
            actual = output_path.read_bytes()
        except OSError as exc:
            print(f"could not read {output_path}: {exc}", file=sys.stderr)
            return 1
        if actual != expected:
            print(
                "SQLite schema snapshot is stale; run "
                "`uv run python scripts/generate_sqlite_schema.py`.",
                file=sys.stderr,
            )
            return 1
        print(
            f"validated {output_path} "
            f"(revision {snapshot.revision}, {len(snapshot.statements)} statements)"
        )
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(expected)
    print(
        f"wrote {output_path} "
        f"(revision {snapshot.revision}, {len(snapshot.statements)} statements, {len(expected)} bytes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
