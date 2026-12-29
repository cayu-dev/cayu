from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import pytest

from cayu.storage import migrations as schema
from cayu.storage._diagnostic_inspection import diagnostic_store_inspection
from cayu.storage._postgres_base import (
    _configure_store_connection,
    _PostgresStoreBase,
    read_schema_state,
)
from cayu.storage.budget_postgres import PostgresBudgetLedger
from cayu.storage.evals_postgres import PostgresEvalStore
from cayu.storage.event_watchers_postgres import PostgresEventWatcherStore
from cayu.storage.knowledge_postgres import PostgresKnowledgeStore
from cayu.storage.postgres import PostgresSessionStore
from cayu.storage.tasks_postgres import PostgresTaskStore
from cayu.storage.work_context_postgres import PostgresAgentWorkContextStore


class _RecordingConnection:
    def __init__(self) -> None:
        self.prepare_threshold = 5
        self.statements: list[str] = []
        self.commit_count = 0

    async def execute(self, statement: str) -> None:
        self.statements.append(statement)

    async def commit(self) -> None:
        self.commit_count += 1


class _RecordingPool:
    def __init__(self, connection: _RecordingConnection) -> None:
        self.connection_value = connection

    @asynccontextmanager
    async def connection(self):
        yield self.connection_value


def test_read_only_connection_policy_is_transaction_scoped() -> None:
    async def exercise() -> None:
        connection = _RecordingConnection()
        await _configure_store_connection(connection)

        assert connection.prepare_threshold is None
        assert connection.statements == []
        assert connection.commit_count == 0

        store = object.__new__(_PostgresStoreBase)
        store._pool = _RecordingPool(connection)
        store._read_only = True

        async with store._connection() as acquired:
            assert acquired is connection
            assert connection.statements == ["SET TRANSACTION READ ONLY"]

    asyncio.run(exercise())


@pytest.mark.parametrize("store_type", (PostgresEventWatcherStore,))
def test_read_only_is_rejected_for_unsupported_postgres_stores(store_type: type) -> None:
    with pytest.raises(ValueError, match=f"not supported by {store_type.__name__}"):
        store_type("postgresql://example/cayu", read_only=True)


def test_read_only_postgres_task_store_guards_every_transaction() -> None:
    # `cayu task` inspects through it; every connection goes through `_connection()`.
    store = PostgresTaskStore("postgresql://example/cayu", read_only=True)

    assert store._read_only is True


def test_read_only_postgres_knowledge_store_guards_every_transaction() -> None:
    # `cayu knowledge` inspects through it; every connection goes through `_connection()`.
    store = PostgresKnowledgeStore("postgresql://example/cayu", read_only=True)

    assert store._read_only is True


def test_explicit_read_only_postgres_session_declares_read_only_durability() -> None:
    store = PostgresSessionStore("postgresql://example/cayu", read_only=True)

    assert store._read_only is True
    assert store.service_durability.value == "read_only"

    asyncio.run(store.close())


@pytest.mark.parametrize(
    "store_type",
    (
        PostgresAgentWorkContextStore,
        PostgresBudgetLedger,
        PostgresEvalStore,
        PostgresEventWatcherStore,
        PostgresKnowledgeStore,
        PostgresTaskStore,
    ),
)
def test_diagnostic_inspection_forces_builtin_postgres_stores_read_only(
    store_type: type,
) -> None:
    with diagnostic_store_inspection() as inspection:
        store = store_type("postgresql://example/cayu")
        assert store._read_only is True
        if isinstance(store, (PostgresSessionStore, PostgresTaskStore)):
            assert store.service_durability.value == "durable"
        assert store._schema_mode.value == "validate"
        assert store._owns_pool is True
        inspection.verify()

    async def close() -> None:
        await store.close()

    asyncio.run(close())


def test_diagnostic_inspection_rejects_a_caller_owned_postgres_pool() -> None:
    from psycopg_pool import AsyncConnectionPool

    pool = AsyncConnectionPool("", open=False)
    with (
        diagnostic_store_inspection(),
        pytest.raises(ValueError, match="store-owned Postgres connection pool"),
    ):
        PostgresSessionStore(pool=pool)


class _EncodingCursor:
    def __init__(
        self,
        *,
        parameter_status: object,
        rows: list[tuple[object, ...] | None],
    ) -> None:
        class _Info:
            def parameter_status(self, name: str) -> object:
                assert name == "server_encoding"
                return parameter_status

        class _Conn:
            info = _Info()

        self.connection = _Conn()
        self.queries: list[str] = []
        self._rows = list(rows)

    async def execute(self, query: str) -> None:
        self.queries.append(query)

    async def fetchone(self) -> tuple[object, ...] | None:
        return self._rows.pop(0)


def test_read_schema_state_uses_parameter_status_without_extra_query() -> None:
    cur = _EncodingCursor(parameter_status="UTF8", rows=[(None,)])

    state = asyncio.run(read_schema_state(cur))

    assert state == schema.SchemaState(revision=schema.UNINITIALIZED, compatible_from=0)
    assert cur.queries == ["SELECT to_regclass('cayu_schema_migrations')"]


@pytest.mark.parametrize("reported", ["SQL_ASCII", b"SQL_ASCII", "LATIN1"])
def test_read_schema_state_rejects_non_utf8_parameter_status_without_query(
    reported: str | bytes,
) -> None:
    cur = _EncodingCursor(parameter_status=reported, rows=[])
    expected_name = reported.decode("ascii") if isinstance(reported, bytes) else reported

    with pytest.raises(schema.UnsupportedDatabaseEncoding) as exc_info:
        asyncio.run(read_schema_state(cur))

    assert str(exc_info.value) == (
        f"This database's encoding is {expected_name}; Cayu needs UTF8. "
        "Create it with `createdb -E UTF8 -T template0 NAME`."
    )
    assert cur.queries == []


def test_read_schema_state_falls_back_to_show_server_encoding_for_utf8() -> None:
    cur = _EncodingCursor(parameter_status=None, rows=[("UTF8",), (None,)])

    state = asyncio.run(read_schema_state(cur))

    assert state == schema.SchemaState(revision=schema.UNINITIALIZED, compatible_from=0)
    assert cur.queries == [
        "SHOW server_encoding",
        "SELECT to_regclass('cayu_schema_migrations')",
    ]


@pytest.mark.parametrize("reported", [b"SQL_ASCII", "LATIN1"])
def test_read_schema_state_falls_back_to_show_server_encoding_and_refuses_non_utf8(
    reported: str | bytes,
) -> None:
    cur = _EncodingCursor(parameter_status=None, rows=[(reported,)])
    expected_name = reported.decode("ascii") if isinstance(reported, bytes) else reported

    with pytest.raises(schema.UnsupportedDatabaseEncoding) as exc_info:
        asyncio.run(read_schema_state(cur))

    assert str(exc_info.value) == (
        f"This database's encoding is {expected_name}; Cayu needs UTF8. "
        "Create it with `createdb -E UTF8 -T template0 NAME`."
    )
    assert cur.queries == ["SHOW server_encoding"]


def test_reconcile_schema_create_mode_runs_no_ddl_before_encoding_refusal() -> None:
    class _CreateModeCursor:
        def __init__(self, connection: object) -> None:
            self.connection = connection
            self.queries: list[str] = []

        async def __aenter__(self) -> _CreateModeCursor:
            return self

        async def __aexit__(self, *exc: object) -> None:
            return None

        async def execute(self, query: str, params: object = None) -> None:
            self.queries.append(query)

        async def fetchone(self) -> tuple[object, ...]:
            return (True,)

    class _CreateModeConnection:
        class _Info:
            def parameter_status(self, name: str) -> str:
                assert name == "server_encoding"
                return "LATIN1"

        info = _Info()

        def __init__(self) -> None:
            self.created_cursor = _CreateModeCursor(self)

        def cursor(self) -> _CreateModeCursor:
            return self.created_cursor

        async def commit(self) -> None:
            raise AssertionError("commit must not run when encoding is refused")

    async def exercise() -> None:
        connection = _CreateModeConnection()
        store = object.__new__(_PostgresStoreBase)
        store._pool = _RecordingPool(connection)  # type: ignore[arg-type]
        store._read_only = False
        store._schema_mode = schema.SchemaMode.CREATE
        store._bulk_connections = asyncio.Semaphore(1)

        with pytest.raises(schema.UnsupportedDatabaseEncoding, match="LATIN1"):
            await store._reconcile_schema()

        assert connection.created_cursor.queries == ["SELECT pg_try_advisory_xact_lock(%s)"]

    asyncio.run(exercise())
