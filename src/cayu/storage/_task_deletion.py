"""The SQL that deletes finished tasks with the records their stores keep for them."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from cayu.storage._session_closure_sql import (
    TASK_CLOSURE_DEPENDENCIES,
    task_closure_deletion_steps,
)
from cayu.tasks._active_keys import ACTIVE_KEY_ROWS
from cayu.tasks.deletion import (
    attempt_chain,
    child_refusal,
    closed_retry_key,
    deleted_task_receipt,
    graph_refusal,
    load_attempts,
    occurrence_series_id,
    require_deletable,
    require_key_releasable,
    require_occurrence_deletable,
    unsettled_attempt_refusal,
)

if TYPE_CHECKING:
    from cayu.storage.tasks_postgres import PostgresTaskStore
    from cayu.storage.tasks_sqlite import SQLiteTaskStore
    from cayu.tasks.records import Task

#: Task-owned tables with no foreign key to the task. The receipts hold whole copies of
#: it, input and result included. Steps and progress are here as well as in their own
#: stores, since an app may open this database without those.
_UNREFERENCED_TASK_TABLES = (
    "cayu_task_terminalization_receipts",
    "cayu_task_interrupted_handoff_receipts",
    "cayu_task_interrupted_continuation_claims",
    "cayu_task_retry_settlements",
    "cayu_task_retry_reconciliation_rejections",
    "cayu_task_worker_stops",
    "cayu_task_steps",
    "cayu_task_progress",
)


def delete_task_rows_sqlite(store: SQLiteTaskStore, task_ids: Sequence[str]) -> None:
    """Delete these tasks and every record they own, inside the caller's transaction."""

    connection = store._connection
    ids = tuple(task_ids)
    placeholders = ", ".join("?" for _ in ids)
    discovered: set[tuple[str, str]] = set()
    for row in connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall():
        table = row["name"]
        if table == "cayu_tasks":
            continue
        for foreign_key in connection.execute(
            f"PRAGMA foreign_key_list('{table.replace(chr(39), chr(39) * 2)}')"
        ).fetchall():
            reference = (table, foreign_key["from"])
            if foreign_key["table"] == "cayu_tasks" and reference in TASK_CLOSURE_DEPENDENCIES:
                discovered.add(reference)
    for table, column, parent in task_closure_deletion_steps(discovered):
        owned = (
            f"({placeholders})"
            if parent is None
            else f'(SELECT "{column}" FROM "{parent}" WHERE task_id IN ({placeholders}))'
        )
        connection.execute(f'DELETE FROM "{table}" WHERE "{column}" IN {owned}', ids)
    for table in _UNREFERENCED_TASK_TABLES:
        connection.execute(f"DELETE FROM {table} WHERE task_id IN ({placeholders})", ids)
    connection.execute(f"DELETE FROM cayu_tasks WHERE id IN ({placeholders})", ids)


async def delete_task_rows_postgres(cur: Any, task_ids: Sequence[str]) -> None:
    """Delete these locked tasks and every record they own, inside the caller's transaction."""

    from psycopg import sql

    ids = list(task_ids)
    await cur.execute(
        """
        SELECT DISTINCT kcu.table_name, kcu.column_name
        FROM information_schema.table_constraints AS tc
        JOIN information_schema.key_column_usage AS kcu
          ON tc.constraint_name = kcu.constraint_name
         AND tc.table_schema = kcu.table_schema
        JOIN information_schema.constraint_column_usage AS ccu
          ON tc.constraint_name = ccu.constraint_name
         AND tc.constraint_schema = ccu.constraint_schema
        WHERE tc.constraint_type = 'FOREIGN KEY'
          AND tc.table_schema = current_schema()
          AND ccu.table_name = 'cayu_tasks'
          AND ccu.column_name = 'id'
        """
    )
    discovered = {
        (table, column)
        for table, column in await cur.fetchall()
        if (table, column) in TASK_CLOSURE_DEPENDENCIES
    }
    for table, column, parent in task_closure_deletion_steps(discovered):
        if parent is None:
            statement = sql.SQL("DELETE FROM {} WHERE {} = ANY(%s)").format(
                sql.Identifier(table), sql.Identifier(column)
            )
        else:
            statement = sql.SQL(
                "DELETE FROM {} WHERE {} IN (SELECT {} FROM {} WHERE task_id = ANY(%s))"
            ).format(
                sql.Identifier(table),
                sql.Identifier(column),
                sql.Identifier(column),
                sql.Identifier(parent),
            )
        await cur.execute(statement, (ids,))
    for table in _UNREFERENCED_TASK_TABLES:
        await cur.execute(
            sql.SQL("DELETE FROM {} WHERE task_id = ANY(%s)").format(sql.Identifier(table)),
            (ids,),
        )
    await cur.execute("DELETE FROM cayu_tasks WHERE id = ANY(%s)", (ids,))


def delete_task_sqlite(
    store: SQLiteTaskStore, task_id: str, *, allow_repeat: bool, check_only: bool
) -> tuple[str, ...]:
    """``TaskStore.delete_task`` inside the caller's transaction."""

    tasks = load_attempts(task_id, store._load_task_unlocked)
    if not tasks:
        return ()
    require_deletable(tasks)
    ids = tuple(task.id for task in tasks)
    marks = ", ".join("?" for _ in ids)

    def first(statement: str) -> str | None:
        row = store._connection.execute(statement, ids).fetchone()
        return None if row is None else row[0]

    for table in ("cayu_task_graph_members", "cayu_task_group_retry_lineage"):
        if first(f"SELECT task_id FROM {table} WHERE task_id IN ({marks}) LIMIT 1") is not None:
            raise graph_refusal()
    child = first(f"SELECT id FROM cayu_tasks WHERE parent_task_id IN ({marks}) LIMIT 1")
    if child is not None:
        raise child_refusal(child)
    if (
        first(
            "SELECT attempt_id FROM cayu_local_execution_attempts "
            f"WHERE NOT retry_admissible AND task_id IN ({marks}) LIMIT 1"
        )
        is not None
    ):
        raise unsettled_attempt_refusal()
    series_id = occurrence_series_id(tasks)
    state = None if series_id is None else store._load_task_series_unlocked(series_id)
    now = store._clock()
    require_occurrence_deletable(tasks, state, now=now, allow_repeat=allow_repeat)
    retry_key = tasks[0].invocation.event_retry_key
    if retry_key is not None:
        others = store._connection.execute(
            "SELECT id, status FROM cayu_tasks "
            "WHERE json_extract(invocation_json, '$.event_retry_key') = ? "
            f"AND id NOT IN ({marks}) ORDER BY id",
            (retry_key, *ids),
        ).fetchall()
        require_key_releasable(
            [(row["id"], row["status"]) for row in others], allow_repeat=allow_repeat
        )
    if check_only:
        return ids
    delete_task_rows_sqlite(store, ids)
    receipt = deleted_task_receipt(retry_key)
    if allow_repeat:
        store._connection.execute(
            f"DELETE FROM cayu_task_creation_operations WHERE task_id IN ({marks})", ids
        )
        if retry_key is not None:
            store._connection.execute(
                "DELETE FROM cayu_task_creation_operations WHERE request_sha256 = ?", (receipt,)
            )
    else:
        store._connection.executemany(
            "INSERT INTO cayu_task_creation_operations (task_id, request_sha256) VALUES (?, ?) "
            "ON CONFLICT (task_id) DO UPDATE SET request_sha256 = excluded.request_sha256",
            [(deleted, receipt) for deleted in ids],
        )
    if retry_key is not None and allow_repeat:
        store._connection.execute(
            "DELETE FROM cayu_task_retry_keys WHERE retry_key = ?", (retry_key,)
        )
        # The task ended, so a key of create_task_unless_active that points at it is free.
        store._connection.execute(
            "DELETE FROM cayu_task_retry_keys WHERE retry_key >= ? AND retry_key < ? "
            "AND json_extract(state_json, '$.event_key') = ?",
            (*ACTIVE_KEY_ROWS, retry_key),
        )
    elif retry_key is not None:
        closed = closed_retry_key(store._load_task_retry_key_unlocked(retry_key), now=now)
        if closed is not None:
            store._connection.execute(
                "UPDATE cayu_task_retry_keys SET state_json = ? WHERE retry_key = ?",
                (closed.model_dump_json(), retry_key),
            )
    return ids


async def delete_task_postgres(
    store: PostgresTaskStore,
    cur: Any,
    task_id: str,
    *,
    allow_repeat: bool,
    check_only: bool,
) -> tuple[str, ...]:
    """``TaskStore.delete_task`` inside a series mutation, which retries a moved series."""

    steps = attempt_chain(task_id)
    wanted = next(steps)
    try:
        while True:
            wanted = steps.send(await store._load_task(cur, wanted))
    except StopIteration as done:
        seen: list[Task] = done.value
    if not seen:
        return ()
    require_deletable(seen)
    # A finished task's attempts and series never change, so what was read names what to lock.
    series_id = occurrence_series_id(seen)
    states, locked = await store._lock_task_series(
        cur, () if series_id is None else (series_id,), also_tasks={task.id for task in seen}
    )
    tasks = [locked[task.id] for task in seen if task.id in locked]
    if not tasks:
        return ()
    require_deletable(tasks)
    ids = [task.id for task in tasks]

    async def first(statement: str) -> str | None:
        await cur.execute(statement, (ids,))
        row = await cur.fetchone()
        return None if row is None else row[0]

    for table in ("cayu_task_graph_members", "cayu_task_group_retry_lineage"):
        if await first(f"SELECT task_id FROM {table} WHERE task_id = ANY(%s) LIMIT 1") is not None:
            raise graph_refusal()
    # Creating a child locks its parent's row, which this transaction holds.
    child = await first("SELECT id FROM cayu_tasks WHERE parent_task_id = ANY(%s) LIMIT 1")
    if child is not None:
        raise child_refusal(child)
    if (
        await first(
            "SELECT attempt_id FROM cayu_local_execution_attempts "
            "WHERE NOT retry_admissible AND task_id = ANY(%s) LIMIT 1"
        )
        is not None
    ):
        raise unsettled_attempt_refusal()
    now = await store._verified_evidence_now(cur)
    require_occurrence_deletable(
        tasks, states.get(series_id or ""), now=now, allow_repeat=allow_repeat
    )
    retry_key = tasks[0].invocation.event_retry_key
    if retry_key is not None:
        # ``_lock_task_series`` locked the key with its tasks, so none joins or settles now.
        await cur.execute(
            "SELECT id, status FROM cayu_tasks WHERE invocation->>'event_retry_key' = %s "
            "AND NOT id = ANY(%s) ORDER BY id",
            (retry_key, ids),
        )
        require_key_releasable(await cur.fetchall(), allow_repeat=allow_repeat)
    if check_only:
        return tuple(ids)
    await delete_task_rows_postgres(cur, ids)
    receipt = deleted_task_receipt(retry_key)
    if allow_repeat:
        await cur.execute(
            "DELETE FROM cayu_task_creation_operations WHERE task_id = ANY(%s)", (ids,)
        )
        if retry_key is not None:
            await cur.execute(
                "DELETE FROM cayu_task_creation_operations WHERE request_sha256 = %s", (receipt,)
            )
    else:
        await cur.execute(
            "INSERT INTO cayu_task_creation_operations (task_id, request_sha256) "
            "SELECT unnest(%s::text[]), %s "
            "ON CONFLICT (task_id) DO UPDATE SET request_sha256 = excluded.request_sha256",
            (ids, receipt),
        )
    if retry_key is not None and allow_repeat:
        await cur.execute("DELETE FROM cayu_task_retry_keys WHERE retry_key = %s", (retry_key,))
        # The task ended, so a key of create_task_unless_active that points at it is free.
        await cur.execute(
            "DELETE FROM cayu_task_retry_keys WHERE retry_key >= %s AND retry_key < %s "
            "AND state_json::jsonb->>'event_key' = %s",
            (*ACTIVE_KEY_ROWS, retry_key),
        )
    elif retry_key is not None:
        closed = closed_retry_key(await store._load_task_retry_key_row(cur, retry_key), now=now)
        if closed is not None:
            await cur.execute(
                "UPDATE cayu_task_retry_keys SET state_json = %s WHERE retry_key = %s",
                (closed.model_dump_json(), retry_key),
            )
    return tuple(ids)
