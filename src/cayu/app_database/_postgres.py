"""Transactions on a pool of PostgreSQL connections."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from cayu.app_database._marker import MARK, UNMARK, broken
from cayu.app_database.errors import AppDatabaseError, CommitOutcomeUnknown, TransactionBroken
from cayu.storage.targets import SessionStoreTargetError, configured_database_pool_max

try:
    import psycopg
    from psycopg.pq import TransactionStatus
    from psycopg.rows import dict_row, tuple_row
    from psycopg_pool import ConnectionPool
except ModuleNotFoundError as exc:
    if (exc.name or "").partition(".")[0] not in {"psycopg", "psycopg_pool"}:
        raise
    raise SessionStoreTargetError(
        'A PostgreSQL application database requires the postgres extra. Install "cayu[postgres]".'
    ) from exc


class PostgresBackend:
    """Transactions on the caller's pool, or on one of its own opened at first use."""

    def __init__(self, url: str | None, pool: Any) -> None:
        if pool is not None and not isinstance(pool, ConnectionPool):
            raise TypeError("pool must be a psycopg_pool.ConnectionPool.")
        self.identity = ("postgresql", id(pool) if url is None else url)
        self._url = url
        self._pool: ConnectionPool[Any] | None = pool
        self._opening = threading.Lock()
        self._closed = False

    @contextmanager
    def transaction(self, *, migrating: bool) -> Iterator[psycopg.Connection[Any]]:
        pool = self._ready()
        connection, autocommit = self._begin(pool, migrating or self._url is not None)
        try:
            yield connection
            _commit(connection)
        except BaseException as error:
            _undo(connection, error)
            # As in psycopg, Rollback only asks for this. A revision that raises it has failed.
            if migrating or not isinstance(error, psycopg.Rollback):
                raise
        finally:
            _give_back(pool, connection, autocommit)

    def close(self) -> None:
        with self._opening:
            self._closed = True
            pool = None if self._url is None else self._pool
        if pool is not None:
            # Connections in use are closed when their transaction gives them back.
            pool.close()

    def _ready(self) -> ConnectionPool[Any]:
        with self._opening:
            if self._closed:
                raise AppDatabaseError("This application database is closed.")
            if self._pool is None:
                self._pool = ConnectionPool(
                    self._url or "",
                    min_size=1,
                    max_size=configured_database_pool_max(),
                    open=True,
                    # Behind a transaction-pooling proxy a statement prepared on one server
                    # connection is missing on the next.
                    kwargs={
                        "autocommit": True,
                        "prepare_threshold": None,
                        "row_factory": dict_row,
                    },
                )
            return self._pool

    def _begin(
        self, pool: ConnectionPool[Any], read_committed: bool
    ) -> tuple[psycopg.Connection[Any], bool]:
        """Begin on a connection that works. When BEGIN finds one dead nothing has run, so
        another is taken; the pool holds at most ``max_size`` dead ones after a restart."""

        for remaining in range(pool.max_size, -1, -1):
            connection = pool.getconn()
            autocommit = connection.autocommit
            try:
                # Without autocommit psycopg would begin a transaction of its own.
                connection.autocommit = True
                _run(connection, f"{_begin_statement(connection, read_committed)}; {MARK}")
                return connection, autocommit
            except BaseException as error:
                dead = connection.closed
                _undo(connection, error)
                _give_back(pool, connection, autocommit)
                if not (dead and remaining and isinstance(error, psycopg.OperationalError)):
                    raise
        raise AssertionError("unreachable")


def _begin_statement(connection: psycopg.Connection[Any], read_committed: bool) -> str:
    """BEGIN as psycopg would write it from the connection's own settings."""

    isolation = connection.isolation_level
    if read_committed:
        # Whatever the server's default, a read after waiting for a lock must see new rows.
        isolation = psycopg.IsolationLevel.READ_COMMITTED
    parts = ["BEGIN"]
    if isolation is not None:
        parts.append(f"ISOLATION LEVEL {psycopg.IsolationLevel(isolation).name.replace('_', ' ')}")
    if connection.read_only is not None:
        parts.append("READ ONLY" if connection.read_only else "READ WRITE")
    if connection.deferrable is not None:
        parts.append("DEFERRABLE" if connection.deferrable else "NOT DEFERRABLE")
    return " ".join(parts)


def _run(connection: psycopg.Connection[Any], statements: str) -> None:
    # Several statements in one message, which a prepared one can't hold. After one fails the
    # server skips the rest.
    with connection.cursor(row_factory=tuple_row) as cursor:
        cursor.execute(statements.encode(), prepare=False)


def _commit(connection: psycopg.Connection[Any]) -> None:
    if connection.closed:
        raise TransactionBroken(
            "The connection was lost and the block caught the error. Nothing was kept."
        )
    if connection.info.transaction_status == TransactionStatus.ACTIVE:
        raise AppDatabaseError(
            "The block left a query running: read a stream or a copy to its end, or close it. "
            "Nothing was kept."
        )
    try:
        _run(connection, f"{UNMARK}; COMMIT")
    except psycopg.Error as error:
        if connection.closed:
            raise CommitOutcomeUnknown(
                "The connection was lost while committing; the transaction may have been kept."
            ) from error
        if reason := broken(error):
            raise reason from error
        raise  # The server refused the commit and undid the transaction.


def _undo(connection: psycopg.Connection[Any], error: BaseException) -> None:
    """Leave no transaction on ``connection``; one that can't roll back is closed."""

    if connection.closed or connection.info.transaction_status == TransactionStatus.IDLE:
        return
    if connection.info.transaction_status == TransactionStatus.ACTIVE:
        # A statement would wait forever for the one that is running. The server rolls back.
        connection.close()
        return
    try:
        _run(connection, "ROLLBACK")
    except BaseException as failure:
        connection.close()
        error.add_note(f"Rolling back failed too, so the connection was closed: {failure!r}")


def _give_back(
    pool: ConnectionPool[Any], connection: psycopg.Connection[Any], autocommit: bool
) -> None:
    if connection.info.transaction_status == TransactionStatus.IDLE:
        connection.autocommit = autocommit
    pool.putconn(connection)
