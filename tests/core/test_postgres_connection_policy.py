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


class _FakePgConn:
    def __init__(self, owner: _FakePooledConnection) -> None:
        self._owner = owner
        self.finish_calls = 0

    def finish(self) -> None:
        from psycopg.pq import TransactionStatus

        self.finish_calls += 1
        self._owner.closed = True
        self._owner.info.transaction_status = TransactionStatus.UNKNOWN


class _FakeConnInfo:
    def __init__(self) -> None:
        from psycopg.pq import PipelineStatus, TransactionStatus

        self.transaction_status = TransactionStatus.IDLE
        self.pipeline_status = PipelineStatus.OFF


class _FakePooledConnection:
    def __init__(
        self,
        pool: _FakeCloseReturnsPool,
        *,
        fail_rollback: bool = False,
        fail_restore: bool = False,
        autocommit: bool = False,
    ) -> None:
        self._pool = pool
        self.closed = False
        self.autocommit = autocommit
        self.isolation_level: object = None
        self.info = _FakeConnInfo()
        self.lock = asyncio.Lock()
        self.pgconn = _FakePgConn(self)
        self.fail_rollback = fail_rollback
        self.fail_restore = fail_restore
        self.close_calls = 0
        self.set_isolation_calls: list[object] = []
        self.set_autocommit_calls: list[bool] = []

    async def set_isolation_level(self, value: object) -> None:
        self.set_isolation_calls.append(value)
        if self.fail_restore and value is None:
            raise RuntimeError("restore failed")
        self.isolation_level = value

    async def set_autocommit(self, value: bool) -> None:
        self.set_autocommit_calls.append(value)
        if self.fail_restore and value is False:
            raise RuntimeError("autocommit restore failed")
        self.autocommit = value

    async def __aenter__(self) -> _FakePooledConnection:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        from psycopg.pq import TransactionStatus

        del exc, tb
        if self.closed:
            return
        if exc_type is not None:
            if self.fail_rollback:
                # Matches psycopg AsyncConnection.__aexit__: logs and swallows Exception
                # while leaving the connection non-idle and unclosed.
                self.info.transaction_status = TransactionStatus.INERROR
                return
            self.info.transaction_status = TransactionStatus.IDLE
        else:
            self.info.transaction_status = TransactionStatus.IDLE

    async def close(self) -> None:
        self.close_calls += 1
        if self._pool.close_returns:
            await self._pool.putconn(self)
            return
        self.closed = True


class _FakeCloseReturnsPool:
    def __init__(
        self,
        *,
        close_returns: bool = True,
        fail_rollback: bool = False,
        fail_restore: bool = False,
    ) -> None:
        self.close_returns = close_returns
        self.conn = _FakePooledConnection(
            self,
            fail_rollback=fail_rollback,
            fail_restore=fail_restore,
        )
        self.putconn_calls: list[tuple[bool, object]] = []

    async def putconn(self, conn: _FakePooledConnection) -> None:
        self.putconn_calls.append((conn.closed, conn.isolation_level))

    @asynccontextmanager
    async def connection(self):
        try:
            yield self.conn
        finally:
            await self.putconn(self.conn)


def test_checkout_discards_non_idle_close_returns_connection_without_double_putconn() -> None:
    from cayu.storage._postgres_base import checkout_read_committed_connection

    async def exercise() -> None:
        pool = _FakeCloseReturnsPool(close_returns=True, fail_rollback=True)
        with pytest.raises(ValueError, match="boom"):
            async with checkout_read_committed_connection(pool):
                raise ValueError("boom")

        assert len(pool.putconn_calls) == 1
        assert pool.conn.close_calls == 0
        assert pool.conn.pgconn.finish_calls == 1
        assert pool.putconn_calls[0][0] is True

    asyncio.run(exercise())


def test_checkout_preserves_primary_error_and_discards_when_restore_fails() -> None:
    from cayu.storage._postgres_base import checkout_read_committed_connection

    async def exercise() -> None:
        pool = _FakeCloseReturnsPool(close_returns=True, fail_restore=True)
        with pytest.raises(ValueError, match="primary"):
            async with checkout_read_committed_connection(pool):
                raise ValueError("primary")

        assert len(pool.putconn_calls) == 1
        assert pool.conn.pgconn.finish_calls == 1
        assert pool.conn.closed is True

    asyncio.run(exercise())


def test_checkout_discards_connection_when_restore_fails_on_normal_exit() -> None:
    from cayu.storage._postgres_base import checkout_read_committed_connection

    async def exercise() -> None:
        pool = _FakeCloseReturnsPool(close_returns=True, fail_restore=True)
        async with checkout_read_committed_connection(pool):
            pass

        assert len(pool.putconn_calls) == 1
        assert pool.conn.pgconn.finish_calls == 1
        assert pool.conn.closed is True

    asyncio.run(exercise())


def test_checkout_skips_async_restore_and_discards_on_cancellation() -> None:
    from cayu.storage._postgres_base import checkout_read_committed_connection

    async def exercise() -> None:
        pool = _FakeCloseReturnsPool(close_returns=True)
        with pytest.raises(asyncio.CancelledError):
            async with checkout_read_committed_connection(pool):
                raise asyncio.CancelledError

        # Only the initial READ COMMITTED set ran; restore was skipped in favour of finish().
        assert len(pool.conn.set_isolation_calls) == 1
        assert pool.conn.pgconn.finish_calls == 1
        assert pool.conn.closed is True

    asyncio.run(exercise())


def test_checkout_discards_when_pipeline_open_or_lock_held() -> None:
    from psycopg.pq import PipelineStatus

    from cayu.storage._postgres_base import checkout_read_committed_connection

    async def exercise() -> None:
        pool_pipeline = _FakeCloseReturnsPool(close_returns=True)
        async with checkout_read_committed_connection(pool_pipeline) as conn:
            conn.info.pipeline_status = PipelineStatus.ON

        assert len(pool_pipeline.conn.set_isolation_calls) == 1
        assert pool_pipeline.conn.pgconn.finish_calls == 1

        pool_locked = _FakeCloseReturnsPool(close_returns=True)
        await pool_locked.conn.lock.acquire()
        try:
            async with checkout_read_committed_connection(pool_locked):
                pass
        finally:
            pool_locked.conn.lock.release()

        assert len(pool_locked.conn.set_isolation_calls) == 1
        assert pool_locked.conn.pgconn.finish_calls == 1

    asyncio.run(exercise())


def test_server_checked_connection_skips_rollback_when_cancelled_or_busy() -> None:
    from psycopg.pq import PipelineStatus, TransactionStatus

    from cayu.storage._postgres_alias_checks import ServerCheckedConnection

    class _FakeCursor:
        async def __aenter__(self) -> _FakeCursor:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def execute(self, query: object, params: object = None) -> None:
            del query, params

    class _FakePipeline:
        def __init__(self, exc: BaseException) -> None:
            self._exc = exc

        async def __aenter__(self) -> _FakePipeline:
            return self

        async def __aexit__(self, *args: object) -> None:
            raise self._exc

    class _FakeConn:
        def __init__(
            self,
            *,
            exc: BaseException,
            status: TransactionStatus,
            pipeline_status: PipelineStatus = PipelineStatus.OFF,
        ) -> None:
            self.closed = False
            self.info = _FakeConnInfo()
            self.info.transaction_status = status
            self.info.pipeline_status = pipeline_status
            self._exc = exc
            self.rollback_calls = 0

        def cursor(self, *args: object, **kwargs: object) -> _FakeCursor:
            del args, kwargs
            return _FakeCursor()

        def pipeline(self) -> _FakePipeline:
            return _FakePipeline(self._exc)

        async def rollback(self) -> None:
            self.rollback_calls += 1

    async def exercise() -> None:
        # CancelledError must not call rollback().
        cancelled = _FakeConn(exc=asyncio.CancelledError(), status=TransactionStatus.INERROR)
        with pytest.raises(asyncio.CancelledError):
            await ServerCheckedConnection(cancelled).execute("UPDATE t SET x = 1")
        assert cancelled.rollback_calls == 0

        # ACTIVE, UNKNOWN, and open-pipeline states must not call rollback().
        for status, pstatus in (
            (TransactionStatus.ACTIVE, PipelineStatus.OFF),
            (TransactionStatus.UNKNOWN, PipelineStatus.OFF),
            (TransactionStatus.INERROR, PipelineStatus.ON),
        ):
            busy = _FakeConn(exc=RuntimeError("db err"), status=status, pipeline_status=pstatus)
            with pytest.raises(RuntimeError, match="db err"):
                await ServerCheckedConnection(busy).execute("UPDATE t SET x = 1")
            assert busy.rollback_calls == 0

        # INERROR with PipelineStatus.OFF must still roll back.
        inerror = _FakeConn(exc=RuntimeError("db err"), status=TransactionStatus.INERROR)
        with pytest.raises(RuntimeError, match="db err"):
            await ServerCheckedConnection(inerror).execute("UPDATE t SET x = 1")
        assert inerror.rollback_calls == 1

        # executemany() and named cursors must refuse instead of bypassing READ COMMITTED.
        conn = _FakeConn(exc=RuntimeError("unused"), status=TransactionStatus.IDLE)
        checked = ServerCheckedConnection(conn)
        with pytest.raises(RuntimeError, match="single-statement"):
            async with checked.cursor() as cur:
                await cur.executemany("UPDATE t SET x = %s", [(1,)])
        with pytest.raises(RuntimeError, match="single-statement"):
            async with checked.cursor(name="named") as cur:
                await cur.execute("SELECT 1")

    asyncio.run(exercise())


def test_autocommit_connection_discards_without_double_putconn_on_cancel_busy_or_restore_failure() -> (
    None
):
    from typing import Any

    from psycopg.pq import PipelineStatus, TransactionStatus

    def make_store(pool: _FakeCloseReturnsPool) -> Any:
        store: Any = object.__new__(_PostgresStoreBase)
        store._pool = pool
        store._bulk_connections = asyncio.Semaphore(1)
        return store

    async def exercise() -> None:
        # Non-idle connection on close_returns=True pool must finish pgconn, not call close().
        non_idle_pool = _FakeCloseReturnsPool(close_returns=True)
        store = make_store(non_idle_pool)
        with pytest.raises(RuntimeError, match="locked"):
            async with store._autocommit_connection() as conn:
                conn.info.transaction_status = TransactionStatus.INTRANS
                raise RuntimeError("locked")
        assert len(non_idle_pool.putconn_calls) == 1
        assert non_idle_pool.conn.close_calls == 0
        assert non_idle_pool.conn.pgconn.finish_calls == 1
        assert non_idle_pool.putconn_calls[0][0] is True

        # Cancellation must synchronously finish pgconn without awaiting set_autocommit.
        cancelled_pool = _FakeCloseReturnsPool(close_returns=True)
        store = make_store(cancelled_pool)
        with pytest.raises(asyncio.CancelledError):
            async with store._autocommit_connection() as conn:
                conn.info.transaction_status = TransactionStatus.INTRANS
                raise asyncio.CancelledError
        assert cancelled_pool.conn.set_autocommit_calls == [True]
        assert len(cancelled_pool.putconn_calls) == 1
        assert cancelled_pool.conn.close_calls == 0
        assert cancelled_pool.conn.pgconn.finish_calls == 1
        assert cancelled_pool.putconn_calls[0][0] is True

        # Open pipeline or held connection lock must discard without set_autocommit.
        pipeline_pool = _FakeCloseReturnsPool(close_returns=True)
        store = make_store(pipeline_pool)
        async with store._autocommit_connection() as conn:
            conn.info.pipeline_status = PipelineStatus.ON
        assert pipeline_pool.conn.set_autocommit_calls == [True]
        assert len(pipeline_pool.putconn_calls) == 1
        assert pipeline_pool.conn.close_calls == 0
        assert pipeline_pool.conn.pgconn.finish_calls == 1

        locked_pool = _FakeCloseReturnsPool(close_returns=True)
        store = make_store(locked_pool)
        await locked_pool.conn.lock.acquire()
        try:
            async with store._autocommit_connection():
                pass
        finally:
            locked_pool.conn.lock.release()
        assert locked_pool.conn.set_autocommit_calls == [True]
        assert len(locked_pool.putconn_calls) == 1
        assert locked_pool.conn.close_calls == 0
        assert locked_pool.conn.pgconn.finish_calls == 1

        # set_autocommit restore failure must preserve primary error and discard connection.
        restore_fail_pool = _FakeCloseReturnsPool(close_returns=True, fail_restore=True)
        store = make_store(restore_fail_pool)
        with pytest.raises(ValueError, match="primary"):
            async with store._autocommit_connection():
                raise ValueError("primary")
        assert len(restore_fail_pool.putconn_calls) == 1
        assert restore_fail_pool.conn.close_calls == 0
        assert restore_fail_pool.conn.pgconn.finish_calls == 1
        assert restore_fail_pool.putconn_calls[0][0] is True

        # set_autocommit restore failure on normal exit also discards instead of leaking autocommit.
        normal_restore_fail = _FakeCloseReturnsPool(close_returns=True, fail_restore=True)
        store = make_store(normal_restore_fail)
        async with store._autocommit_connection():
            pass
        assert len(normal_restore_fail.putconn_calls) == 1
        assert normal_restore_fail.conn.close_calls == 0
        assert normal_restore_fail.conn.pgconn.finish_calls == 1
        assert normal_restore_fail.putconn_calls[0][0] is True

    asyncio.run(exercise())


def test_uninitialized_postgres_store_stub_defaults_read_only_and_bulk_slot() -> None:
    from typing import Any

    from cayu.storage._read_lanes import bulk_reads

    async def exercise() -> None:
        connection = _RecordingConnection()
        store: Any = object.__new__(_PostgresStoreBase)
        store._pool = _RecordingPool(connection)

        async with store._connection() as acquired:
            assert acquired is connection
            assert connection.statements == []

        with bulk_reads():
            async with store._connection() as acquired:
                assert acquired is connection
                assert connection.statements == []

            autocommit_pool = _FakeCloseReturnsPool(close_returns=True)
            store._pool = autocommit_pool
            async with store._autocommit_connection() as acquired:
                assert acquired is autocommit_pool.conn
            assert autocommit_pool.conn.set_autocommit_calls == [True, False]

    asyncio.run(exercise())
