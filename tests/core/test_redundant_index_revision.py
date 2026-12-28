"""The redundant-index revision drops only indexes no query needs."""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from pathlib import Path

import pytest

import cayu
from cayu.storage import migrations
from cayu.storage._redundant_index_schema import (
    POSTGRES_REDUNDANT_INDEX_DDL,
    REDUNDANT_INDEX_REVISION,
    REDUNDANT_INDEXES,
    UNREAD_POSTGRES_INDEXES,
    drop_sqlite_redundant_indexes,
)

_DROPPED = {index for _, index in REDUNDANT_INDEXES} | set(UNREAD_POSTGRES_INDEXES)
_CONDITIONAL = {"idx_cayu_sessions_instance_id", "idx_cayu_events_session_order"}


def test_revision_is_additive_and_keeps_the_floor() -> None:
    revision = migrations.revision(REDUNDANT_INDEX_REVISION)
    previous = migrations.revision(REDUNDANT_INDEX_REVISION - 1)
    assert revision.kind is migrations.RevisionKind.ADDITIVE
    assert revision.compatible_from == previous.compatible_from
    # The previous binary still opens a database at this revision.
    migrations.validate(
        migrations.SchemaState(
            revision=REDUNDANT_INDEX_REVISION, compatible_from=revision.compatible_from
        ),
        app_latest=previous.revision,
        app_min_supported=previous.compatible_from,
    )


def test_no_query_or_schema_check_names_a_dropped_index() -> None:
    """Only the history that created them and this revision may name them."""

    package = Path(cayu.__file__).parent
    allowed = {
        package / "storage" / "_postgres_schema_history.py",
        package / "storage" / "_sqlite_schema_history.py",
        package / "storage" / "_redundant_index_schema.py",
    }
    named = {
        (str(path.relative_to(package)), index)
        for path in package.rglob("*.py")
        if path not in allowed
        for index in _DROPPED
        if index in path.read_text(encoding="utf-8")
    }
    assert named == set()


def _sqlite_indexes(connection: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in connection.execute(f"PRAGMA index_list({table})")}


def test_sqlite_drops_a_named_index_only_when_a_unique_one_on_its_keys_remains() -> None:
    with contextlib.closing(sqlite3.connect(":memory:")) as connection:
        # A database whose instance_id column was added later has only the named index.
        connection.execute("CREATE TABLE cayu_sessions (id TEXT PRIMARY KEY, instance_id TEXT)")
        connection.execute(
            "CREATE UNIQUE INDEX idx_cayu_sessions_instance_id ON cayu_sessions(instance_id)"
        )
        connection.execute("CREATE INDEX other ON cayu_sessions(instance_id, id)")
        drop_sqlite_redundant_indexes(connection)
        assert "idx_cayu_sessions_instance_id" in _sqlite_indexes(connection, "cayu_sessions")

    with contextlib.closing(sqlite3.connect(":memory:")) as connection:
        connection.execute(
            "CREATE TABLE cayu_sessions (id TEXT PRIMARY KEY, instance_id TEXT NOT NULL UNIQUE)"
        )
        connection.execute(
            "CREATE UNIQUE INDEX idx_cayu_sessions_instance_id ON cayu_sessions(instance_id)"
        )
        drop_sqlite_redundant_indexes(connection)
        assert "idx_cayu_sessions_instance_id" not in _sqlite_indexes(connection, "cayu_sessions")
        connection.execute("INSERT INTO cayu_sessions VALUES ('a', 'same')")
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("INSERT INTO cayu_sessions VALUES ('b', 'same')")


def _migrated_sqlite_database(tmp_path: Path) -> Path:
    from cayu.sessions.queries import SessionQuery
    from cayu.storage.sqlite import SQLiteSessionStore

    path = tmp_path / "sessions.sqlite"

    async def create() -> None:
        store = SQLiteSessionStore(path)
        try:
            # Any read opens the database and migrates it to the latest revision.
            await store.list_sessions(SessionQuery(limit=1))
        finally:
            await store.close()

    asyncio.run(create())
    return path


def test_sqlite_migrated_schema_has_no_dropped_index_and_keeps_uniqueness(tmp_path) -> None:
    path = _migrated_sqlite_database(tmp_path)
    with contextlib.closing(sqlite3.connect(path)) as connection:
        tables = {table for table, _ in REDUNDANT_INDEXES}
        present = set().union(*(_sqlite_indexes(connection, table) for table in tables))
        assert present & _DROPPED == set()
        plan = " ".join(
            str(row[-1])
            for row in connection.execute(
                "EXPLAIN QUERY PLAN SELECT id FROM cayu_sessions WHERE instance_id = ?", ("x",)
            )
        )
        assert "USING INDEX sqlite_autoindex_cayu_sessions" in plan, plan


#: Every index on the two busiest insert paths, with the module whose queries read
#: it. Each one costs every insert; add an index here with its reader.
_READERS = {
    "cayu_events": {
        "cayu_events_pkey": "postgres.py: events by global sequence",
        "cayu_events_session_id_event_id_key": "postgres.py: an event's identity",
        "cayu_events_session_id_session_order_key": "postgres.py: a session's events in order",
        "idx_cayu_events_agent_name": "_session_store_sql.py: event queries by agent",
        "idx_cayu_events_environment_name": "_session_store_sql.py: event queries by environment",
        "idx_cayu_events_tool_name": "_session_store_sql.py: event queries by tool",
        "idx_cayu_events_workflow_name": "_session_store_sql.py: event queries by workflow",
        "idx_cayu_events_type_timestamp": "_sqlite_session_queries.py: events by type and time",
        "idx_cayu_events_session_sequence": "_postgres_session_queries.py: history pages",
        "idx_cayu_events_session_interaction_sequence": (
            "_postgres_session_messages.py: an interaction's events"
        ),
        "idx_cayu_events_session_steps": "_postgres_page_reads.py: step counts",
        "idx_cayu_events_child_lifecycle": "_postgres_session_schema.py: child lifecycle",
        "idx_cayu_events_queue_acceptance": "_postgres_session_messages.py: queued input",
        "idx_cayu_events_budget_reservation_identity": (
            "_postgres_event_publication.py: reservation ids"
        ),
        "idx_cayu_events_cost_attempt": "_cost_accounting_sql.py: cost per model attempt",
        "idx_cayu_events_cost_sequence": "_cost_accounting_sql.py: cost events in order",
        "idx_cayu_events_pending_action_barrier": "sqlite.py: pending-action barriers",
        "idx_cayu_events_pending_action_lookup": "sqlite.py: pending actions by key",
        "idx_cayu_events_pending_action_round_scope": "sqlite.py: a tool round's actions",
        "idx_cayu_events_pending_action_attempt_scope": "sqlite.py: a model attempt's actions",
        "idx_cayu_events_workflow_attempt_marker": "sqlite.py: workflow attempt markers",
        "idx_cayu_events_workflow_step_attempt": "sqlite.py: workflow step replay by attempt",
        "idx_cayu_events_workflow_step_replay": "sqlite.py: workflow step replay",
    },
    "cayu_tasks": {
        "cayu_tasks_pkey": "tasks_postgres.py: a task by id",
        "idx_cayu_tasks_type": "tasks_postgres.py: lease recovery by type, with status_lease",
        "idx_cayu_tasks_status_lease": "tasks_postgres.py: expired leases",
        "idx_cayu_tasks_worker_id": "tasks_postgres.py: a worker's tasks",
        "idx_cayu_tasks_claim_availability": "tasks_postgres.py: claimable tasks",
        "idx_cayu_tasks_next_schedule": "tasks_postgres.py: the next scheduled task",
        "idx_cayu_tasks_concurrency_key": "tasks_postgres.py: busy concurrency keys",
        "idx_cayu_tasks_dispatch_order": "_dispatch_order_schema.py: earlier dispatches",
        "idx_cayu_tasks_event_retry_key": "tasks_postgres.py: retries of one event",
        "idx_cayu_tasks_contracted_session": "_postgres_verified_work.py: contracted tasks",
        "idx_cayu_tasks_interrupted_handoff_recovery": "tasks_postgres.py: lease recovery",
        "idx_cayu_tasks_interrupted_handoff_continuation": (
            "tasks_postgres.py: interrupted handoff continuation"
        ),
        "idx_cayu_tasks_interrupted_handoff_generation": "tasks_postgres.py: a handoff's task",
        "idx_cayu_tasks_session_created_id": "_postgres_task_graphs.py: a session's tasks",
        "idx_cayu_tasks_parent_created_id": "_postgres_task_graphs.py: a task's children",
        "idx_cayu_tasks_list_updated": "_task_index_sql.py: task lists",
        "idx_cayu_tasks_list_agent_updated": "_task_index_sql.py: task lists by agent",
        "idx_cayu_tasks_list_status_updated": "_task_index_sql.py: task lists by status",
        "idx_cayu_tasks_list_type_updated": "_task_index_sql.py: task lists by type",
        "idx_cayu_tasks_list_internal_updated": "_task_index_sql.py: task lists by kind",
        "idx_cayu_tasks_list_internal_status_updated": (
            "_task_index_sql.py: task lists by kind and status"
        ),
        "idx_cayu_tasks_list_search": "_task_index_sql.py: task search (SQLite)",
    },
}


def _assert_every_index_names_its_reader(table: str, indexes: set[str]) -> None:
    storage = Path(cayu.__file__).parent / "storage"
    readers = _READERS[table]
    assert indexes - set(readers) == set(), "name the reader of each new index"
    for reader in readers.values():
        assert (storage / reader.split(":")[0]).is_file(), reader


def test_sqlite_event_and_task_indexes_each_name_a_reader(tmp_path) -> None:
    path = _migrated_sqlite_database(tmp_path)
    with contextlib.closing(sqlite3.connect(path)) as connection:
        for table in _READERS:
            indexes = {
                index
                for index in _sqlite_indexes(connection, table)
                if not index.startswith("sqlite_")
            }
            _assert_every_index_names_its_reader(table, indexes)


def _postgres_indexes(dsn: str) -> dict[str, tuple[str, bool]]:
    import psycopg

    with psycopg.connect(dsn) as connection:
        rows = connection.execute(
            """
            SELECT index_class.relname, table_class.relname, index_state.indisunique
            FROM pg_index AS index_state
            JOIN pg_class AS index_class ON index_class.oid = index_state.indexrelid
            JOIN pg_class AS table_class ON table_class.oid = index_state.indrelid
            WHERE table_class.relnamespace = to_regnamespace(current_schema())
            """
        ).fetchall()
    return {str(name): (str(table), bool(unique)) for name, table, unique in rows}


def test_postgres_drops_a_named_index_only_when_another_provides_it(request) -> None:
    import psycopg

    dsn = request.getfixturevalue("postgres_test_dsn")
    with psycopg.connect(dsn, autocommit=True) as connection:
        connection.execute("CREATE TABLE cayu_sessions (id TEXT PRIMARY KEY, instance_id TEXT)")
        connection.execute(
            "CREATE UNIQUE INDEX idx_cayu_sessions_instance_id ON cayu_sessions(instance_id)"
        )
        # A longer unique index does not make instance_id unique on its own.
        connection.execute("CREATE UNIQUE INDEX longer ON cayu_sessions(instance_id, id)")
        connection.execute(
            "CREATE TABLE cayu_events (sequence BIGINT PRIMARY KEY, session_id TEXT, "
            "session_order BIGINT)"
        )
        connection.execute(
            "CREATE INDEX idx_cayu_events_session_order ON cayu_events(session_id, session_order)"
        )
        # A different collation orders the keys differently.
        connection.execute(
            'CREATE UNIQUE INDEX other_order ON cayu_events(session_id COLLATE "C", session_order)'
        )
        for statement in POSTGRES_REDUNDANT_INDEX_DDL:
            connection.execute(statement)
        assert set(_postgres_indexes(dsn)) >= _CONDITIONAL

        connection.execute("ALTER TABLE cayu_sessions ADD UNIQUE (instance_id)")
        connection.execute("ALTER TABLE cayu_events ADD UNIQUE (session_id, session_order)")
        for statement in POSTGRES_REDUNDANT_INDEX_DDL:
            connection.execute(statement)
        assert _CONDITIONAL & set(_postgres_indexes(dsn)) == set()


def test_postgres_migrated_schema_has_no_dropped_index_and_reads_the_constraints(
    request,
) -> None:
    import psycopg

    from cayu.storage.postgres import PostgresSessionStore

    dsn = request.getfixturevalue("postgres_dsn")

    async def create() -> None:
        store = PostgresSessionStore(dsn, schema_mode=migrations.SchemaMode.CREATE)
        try:
            await store.ensure_schema()
        finally:
            await store.close()

    asyncio.run(create())
    indexes = _postgres_indexes(dsn)
    assert _DROPPED & set(indexes) == set()
    assert indexes["cayu_sessions_instance_id_key"] == ("cayu_sessions", True)
    assert indexes["cayu_events_session_id_session_order_key"] == ("cayu_events", True)
    with psycopg.connect(dsn) as connection:
        connection.execute("SET enable_seqscan = off")
        plans = {
            constraint: "\n".join(
                str(row[0]) for row in connection.execute(f"EXPLAIN {query}").fetchall()
            )
            for constraint, query in (
                (
                    "cayu_sessions_instance_id_key",
                    "SELECT id FROM cayu_sessions WHERE instance_id = 'x'",
                ),
                (
                    "cayu_events_session_id_session_order_key",
                    "SELECT sequence FROM cayu_events WHERE session_id = 'x' "
                    "ORDER BY session_order LIMIT 10",
                ),
            )
        }
    for constraint, plan in plans.items():
        assert f"using {constraint}" in plan, plan
    for table in _READERS:
        _assert_every_index_names_its_reader(
            table, {name for name, (owner, _) in indexes.items() if owner == table}
        )


pytestmark = pytest.mark.store_semantics


#: Exact duplicates of a unique constraint that binaries at revisions 161 to 163 still
#: look for by name. Opening a store no longer requires them, so a later revision can
#: drop them once the oldest binary that may open the database is past this change.
_NO_LONGER_REQUIRED = (
    "idx_cayu_work_attempts_task_latest",
    "idx_cayu_knowledge_chunks_entry_revision_index",
    "idx_cayu_knowledge_index_readiness_identity_sequence",
)


def test_sqlite_store_opens_without_the_duplicates_it_no_longer_requires(tmp_path) -> None:
    path = _migrated_sqlite_database(tmp_path)
    with contextlib.closing(sqlite3.connect(path)) as connection:
        for index in _NO_LONGER_REQUIRED:
            connection.execute(f"DROP INDEX {index}")
        connection.commit()
    # Opening the store again validates the schema without the dropped indexes.
    _migrated_sqlite_database(tmp_path)


def test_postgres_store_opens_without_the_duplicates_it_no_longer_requires(request) -> None:
    import psycopg

    from cayu.storage.postgres import PostgresSessionStore

    dsn = request.getfixturevalue("postgres_dsn")

    async def open_store(mode: migrations.SchemaMode) -> None:
        store = PostgresSessionStore(dsn, schema_mode=mode)
        try:
            await store.ensure_schema()
        finally:
            await store.close()

    asyncio.run(open_store(migrations.SchemaMode.CREATE))
    with psycopg.connect(dsn) as connection:
        for index in _NO_LONGER_REQUIRED:
            connection.execute(f"DROP INDEX {index}")
    asyncio.run(open_store(migrations.SchemaMode.VALIDATE))
