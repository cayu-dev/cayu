"""Drop indexes that another index on the same table already provides.

Each index in ``REDUNDANT_INDEXES`` has key columns that lead another index on
its table, in the same order with the same operator class, collation and sort
direction, and neither index has a predicate. A B-tree serves every lookup and
order on its leading columns, so the planner reads the other index where it read
this one, and every insert updates one index fewer. A unique index is dropped
only when an equally unique index on exactly its keys remains, so no uniqueness
is lost.

The drop checks the database it runs on rather than trusting the history:
databases created before ``instance_id`` became a unique column carry only the
named unique index on it, and keep it.
"""

from __future__ import annotations

import sqlite3

#: The storage revision that drops these indexes. Several revisions are in
#: flight at once; this is the one number to change when renumbering.
REDUNDANT_INDEX_REVISION = 164

#: (table, index) pairs, each with the index that serves its lookups above it,
#: on both backends unless the index exists on only one.
REDUNDANT_INDEXES: tuple[tuple[str, str], ...] = (
    # The UNIQUE (session_id, session_order) constraint. PostgreSQL only.
    ("cayu_events", "idx_cayu_events_session_order"),
    # The UNIQUE constraint on the instance_id column.
    ("cayu_sessions", "idx_cayu_sessions_instance_id"),
    # idx_cayu_tasks_status_lease and the other status-led indexes.
    ("cayu_tasks", "idx_cayu_tasks_status"),
    # idx_cayu_tasks_session_created_id (session_id, created_at, id).
    ("cayu_tasks", "idx_cayu_tasks_session_id"),
    # idx_cayu_tasks_parent_created_id (parent_task_id, created_at, id).
    ("cayu_tasks", "idx_cayu_tasks_parent_task_id"),
    # idx_cayu_tasks_list_agent_updated (assigned_agent_name, updated_at, ...).
    ("cayu_tasks", "idx_cayu_tasks_assigned_agent_name"),
)

#: PostgreSQL indexes no query reads. Event cursors stopped reading
#: cayu_events.insert_xid when sequence reservations replaced it, and every
#: binary from the compatibility floor on reads the reservations instead.
UNREAD_POSTGRES_INDEXES: tuple[str, ...] = ("idx_cayu_events_insert_xid",)


def _postgres_drop_statement(table: str, index: str) -> str:
    return f"""
    DO $$
    DECLARE
        dropped pg_catalog.pg_index;
        keys integer;
    BEGIN
        SELECT * INTO dropped FROM pg_catalog.pg_index
        WHERE indexrelid = to_regclass('{index}') AND indrelid = to_regclass('{table}');
        IF NOT FOUND OR dropped.indexprs IS NOT NULL OR dropped.indpred IS NOT NULL THEN
            RETURN;
        END IF;
        keys := dropped.indnkeyatts;
        IF EXISTS (
            SELECT 1 FROM pg_catalog.pg_index AS kept
            WHERE kept.indrelid = dropped.indrelid
              AND kept.indexrelid <> dropped.indexrelid
              AND kept.indisvalid
              AND kept.indexprs IS NULL
              AND kept.indpred IS NULL
              AND kept.indnkeyatts >= keys
              AND (kept.indkey::int2[])[0:keys - 1] = (dropped.indkey::int2[])[0:keys - 1]
              AND (kept.indclass::oid[])[0:keys - 1] = (dropped.indclass::oid[])[0:keys - 1]
              AND (kept.indcollation::oid[])[0:keys - 1]
                  = (dropped.indcollation::oid[])[0:keys - 1]
              AND (kept.indoption::int2[])[0:keys - 1] = (dropped.indoption::int2[])[0:keys - 1]
              AND (
                  NOT dropped.indisunique
                  OR (kept.indisunique AND kept.indnkeyatts = keys)
              )
        ) THEN
            DROP INDEX {index};
        END IF;
    END
    $$
    """


#: Plain DROP INDEX in the revision's transaction: it holds the table lock only
#: to change the catalog, and the migration's lock timeout bounds the wait.
POSTGRES_REDUNDANT_INDEX_DDL: tuple[str, ...] = (
    *(_postgres_drop_statement(table, index) for table, index in REDUNDANT_INDEXES),
    *(f"DROP INDEX IF EXISTS {index}" for index in UNREAD_POSTGRES_INDEXES),
)


def _sqlite_indexes(
    connection: sqlite3.Connection, table: str
) -> dict[str, tuple[bool, bool, tuple[tuple[int, int, str | None], ...]]]:
    """(unique, partial, key columns) of each index on ``table``, by name."""

    return {
        str(row[1]): (
            bool(row[2]),
            bool(row[4]),
            tuple(
                (int(column[1]), int(column[3]), column[4])
                for column in connection.execute(f"PRAGMA index_xinfo({row[1]})")
                if column[5]
            ),
        )
        for row in connection.execute(f"PRAGMA index_list({table})").fetchall()
    }


def drop_sqlite_redundant_indexes(connection: sqlite3.Connection) -> None:
    """Drop each listed index another index on its table already provides."""

    for table, index in REDUNDANT_INDEXES:
        # Read again for each index, so one dropped earlier never counts as kept.
        indexes = _sqlite_indexes(connection, table)
        dropped = indexes.pop(index, None)
        if dropped is None:
            continue
        unique, partial, keys = dropped
        # An expression key has column id -2; its text is not compared here.
        if partial or any(key[0] < 0 for key in keys):
            continue
        if any(
            not kept_partial
            and kept_keys[: len(keys)] == keys
            and (not unique or (kept_unique and len(kept_keys) == len(keys)))
            for kept_unique, kept_partial, kept_keys in indexes.values()
        ):
            connection.execute(f"DROP INDEX {index}")


__all__ = [
    "POSTGRES_REDUNDANT_INDEX_DDL",
    "REDUNDANT_INDEXES",
    "REDUNDANT_INDEX_REVISION",
    "UNREAD_POSTGRES_INDEXES",
    "drop_sqlite_redundant_indexes",
]
