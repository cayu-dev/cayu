"""SQLAlchemy on an application database: its Engine and Session, with this package's rules.

Each connection of the engine is one transaction of the ``AppDatabase``, which begins and ends
it. So isolation, the check for nested transactions, ``lock``, and what an unknown commit or a
replaced transaction raises are the same as for plain SQL. See ``docs/app-database.md``."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from contextlib import AbstractContextManager, suppress
from datetime import UTC
from typing import TYPE_CHECKING, Any, TypeVar

from cayu.app_database.database import (
    AppDatabase,
    refuse_coroutine_function,
    refuse_open_transaction,
    run_unit_in_thread,
)
from cayu.app_database.errors import AppDatabaseError, TransactionBroken
from cayu.storage.targets import SessionStoreBackend

try:
    from sqlalchemy import DateTime, create_engine
    from sqlalchemy.dialects import registry
    from sqlalchemy.dialects.postgresql.base import PGReadOnlyConnectionCharacteristic
    from sqlalchemy.dialects.postgresql.psycopg import PGDialect_psycopg
    from sqlalchemy.dialects.sqlite.base import DATETIME
    from sqlalchemy.dialects.sqlite.pysqlite import SQLiteDialect_pysqlite
    from sqlalchemy.pool import NullPool
    from sqlalchemy.types import TIMESTAMP
    from sqlalchemy.util import immutabledict
except ModuleNotFoundError as exc:
    if (exc.name or "").partition(".")[0] != "sqlalchemy":
        raise
    raise ModuleNotFoundError(
        'cayu.app_database.sqlalchemy requires the sqlalchemy extra. Install "cayu[sqlalchemy]".',
        name=exc.name,
    ) from exc

if TYPE_CHECKING:
    from sqlalchemy import Engine
    from sqlalchemy.orm import Session

__all__ = ["create_app_engine", "run_in_thread"]

_T = TypeVar("_T")


def create_app_engine(database: AppDatabase) -> Engine:
    """The Engine on ``database``, the same one each time; nothing connects before it is used.

    A session holds the thread's one transaction from its first statement, and a connection
    from ``connect()``, until it commits, rolls back or closes. Close the database, not this.
    """

    # Atomic, so callers that arrive together get one Engine and its cache of statements.
    engines: dict[str, Any] = vars(database)
    return engines.get("_engine") or engines.setdefault(
        "_engine", engine_on(database, migrating=False)
    )


async def run_in_thread(
    session_factory: Callable[[], Session], work: Callable[[Session], _T]
) -> _T:
    """Run ``work(session)`` in a worker thread, in one transaction, as ``AppDatabase.run`` does.

    The session is closed before this returns. Loaded objects can be read afterwards only when
    the factory was made with ``expire_on_commit=False``.
    """

    refuse_coroutine_function(work)
    refuse_open_transaction()

    def unit() -> _T:
        with session_factory() as session, session.begin():
            result = work(session)
            if not session.is_active:
                session.commit()  # Raises: a flush failed and undid all. The block would not.
            return result

    return await run_unit_in_thread(unit)


def engine_on(database: AppDatabase, *, migrating: bool) -> Engine:
    on_sqlite = database.backend is SessionStoreBackend.SQLITE
    options = {} if on_sqlite else {"use_native_hstore": False}  # It is set per connection.
    return create_engine(
        "sqlite+cayu_app://" if on_sqlite else "postgresql+cayu_app://",
        creator=lambda: _Transaction(database._transaction(migrating=migrating)),
        # The database pools the connections. A pool here would keep a transaction open.
        poolclass=NullPool,
        pool_reset_on_return=None,
        **options,
    )


class _RollBack(Exception):
    pass


class _Transaction:
    """What SQLAlchemy takes for a driver connection: one transaction, and unusable after it.

    The driver's own connection goes back to a pool then, where another thread may have it
    before SQLAlchemy closes this. The slots refuse a setting that would reach no driver.
    """

    __slots__ = ("__weakref__", "_connection", "_context", "begun")

    # The library sends BEGIN itself, so the driver's own setting would say otherwise.
    autocommit = False

    def __init__(self, context: AbstractContextManager[Any]) -> None:
        self._context = context
        self._connection = context.__enter__()
        self.begun = False

    def cursor(self, *args: Any) -> Any:
        connection = self.driver_connection
        if isinstance(connection, sqlite3.Connection):
            cursor = connection.cursor(*args)
            cursor.row_factory = None
            return cursor
        from psycopg.rows import tuple_row

        return connection.cursor(*args, row_factory=tuple_row)

    @property
    def driver_connection(self) -> Any:
        if self._connection is None:
            raise AppDatabaseError(
                "This connection's transaction has ended. Take a new connection from the engine "
                "for the next one, or use a Session, which does."
            )
        return self._connection

    def __getattr__(self, name: str) -> Any:
        if self._connection is None and name in ("closed", "broken"):
            return False  # SQLAlchemy asks after a failed commit whether the server is gone.
        return getattr(self.driver_connection, name)

    def begin(self) -> None:
        _ = self.driver_connection
        self.begun = True

    def commit(self) -> None:
        if self._connection is not None:
            self._connection = None
            self._context.__exit__(None, None, None)

    def rollback(self) -> None:
        if self._connection is not None:
            self._connection = None
            with suppress(_RollBack):
                self._context.__exit__(_RollBack, _RollBack(), None)

    close = rollback


def _refuse_ended(connection: Any) -> None:
    """Without its transaction the driver would keep each statement by itself."""

    if isinstance(connection, sqlite3.Connection):
        ended = not connection.in_transaction
    else:
        ended = connection.info.transaction_status.name == "IDLE"
    if ended:
        raise TransactionBroken(
            "A statement ended the transaction (COMMIT or ROLLBACK), or SQLite undid it after an "
            "error that was caught. Nothing more runs on this connection."
        )


class _AppDialect:
    """Leaves the beginning and the end of a transaction to the application database."""

    def get_driver_connection(self, connection: Any) -> Any:
        return connection.driver_connection

    def do_begin(self, dbapi_connection: Any) -> None:
        dbapi_connection.dbapi_connection.begin()

    def do_commit(self, dbapi_connection: Any) -> None:
        dbapi_connection.commit()

    def do_rollback(self, dbapi_connection: Any) -> None:
        # SQLAlchemy looks at the server on its first connection and rolls back after that,
        # before the caller's transaction has begun.
        if dbapi_connection.dbapi_connection.begun:
            dbapi_connection.rollback()

    def do_close(self, dbapi_connection: Any) -> None:
        dbapi_connection.close()

    do_terminate = do_close

    def do_execute(self, cursor: Any, *arguments: Any) -> None:
        _refuse_ended(cursor.connection)
        dialect: Any = super()
        dialect.do_execute(cursor, *arguments)

    def do_execute_no_params(self, cursor: Any, *arguments: Any) -> None:
        _refuse_ended(cursor.connection)
        dialect: Any = super()
        dialect.do_execute_no_params(cursor, *arguments)

    def do_executemany(self, cursor: Any, *arguments: Any) -> None:
        _refuse_ended(cursor.connection)
        dialect: Any = super()
        dialect.do_executemany(cursor, *arguments)

    def do_begin_twophase(self, connection: Any, xid: Any, **_options: Any) -> Any:
        raise AppDatabaseError("An application database has no two-phase transactions.")

    do_prepare_twophase = do_commit_twophase = do_rollback_twophase = do_begin_twophase

    def do_recover_twophase(self, connection: Any) -> Any:
        self.do_begin_twophase(connection, None)

    def set_isolation_level(self, dbapi_connection: Any, value: Any) -> None:
        dbapi_connection.close()  # Whoever still refers to it would hold the transaction.
        raise AppDatabaseError(
            "The transaction has begun already. Choose its isolation level, or DEFERRABLE, on "
            "the pool that AppDatabase(pool=...) is given."
        )


class _ReadOnly(PGReadOnlyConnectionCharacteristic):
    def reset_characteristic(self, dialect: Any, dbapi_conn: Any) -> None:
        """Nothing to do: it ends with the transaction, which can't be made writable again."""


class PostgresDialect(_AppDialect, PGDialect_psycopg):
    driver = "cayu_app"
    connection_characteristics = immutabledict(
        {**PGDialect_psycopg.connection_characteristics, "postgresql_readonly": _ReadOnly()}
    )
    supports_statement_cache = True

    def on_connect(self) -> None:
        # It would add another notice handler each time a pooled connection is used.
        return None

    def set_deferrable(self, connection: Any, value: Any) -> None:
        self.set_isolation_level(connection, value)

    def set_readonly(self, connection: Any, value: Any) -> None:
        connection.execute(f"SET TRANSACTION READ {'ONLY' if value else 'WRITE'}")

    def get_readonly(self, connection: Any) -> bool:
        cursor = connection.cursor()
        return cursor.execute("SHOW transaction_read_only").fetchone()[0] == "on"


class _UTCDateTime(DATETIME):
    """SQLite keeps no offset. A ``timezone=True`` column holds UTC there and returns it."""

    def bind_processor(self, dialect: Any) -> Any:
        store: Any = super().bind_processor(dialect)

        def process(value: Any) -> Any:
            if self.timezone and getattr(value, "tzinfo", None) is not None:
                value = value.astimezone(UTC).replace(tzinfo=None)
            return store(value)

        return process

    def result_processor(self, dialect: Any, coltype: Any) -> Any:
        load: Any = super().result_processor(dialect, coltype)

        def process(value: Any) -> Any:
            value = load(value)
            if not self.timezone or value is None:
                return value
            # Plain SQL may have stored an offset.
            return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)

        return process


class SQLiteDialect(_AppDialect, SQLiteDialect_pysqlite):
    driver = "cayu_app"
    supports_statement_cache = True
    colspecs = {
        **SQLiteDialect_pysqlite.colspecs,
        DateTime: _UTCDateTime,
        TIMESTAMP: _UTCDateTime,
    }


registry.register("postgresql.cayu_app", __name__, "PostgresDialect")
registry.register("sqlite.cayu_app", __name__, "SQLiteDialect")
