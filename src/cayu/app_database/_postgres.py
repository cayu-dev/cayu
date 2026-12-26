"""Transactions on a pool of PostgreSQL connections."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from weakref import WeakSet

from cayu.app_database._marker import MARK, UNMARK, broken
from cayu.app_database.errors import AppDatabaseError, CommitOutcomeUnknown, TransactionBroken
from cayu.storage.targets import SessionStoreTargetError, configured_database_pool_max

try:
    import psycopg
    from psycopg.pq import PipelineStatus, TransactionStatus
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
        cursors = _Cursors(connection, own_pool=self._url is not None)
        try:
            yield connection
            _commit(connection, close_held=cursors.held)
            cursors.held = False
        except BaseException as error:
            _undo(connection, error)
            # As in psycopg, Rollback only asks for this. A revision that raises it has failed.
            if migrating or not isinstance(error, psycopg.Rollback):
                raise
        finally:
            cursors.close()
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
            if self._url is not None:
                connection.cursor_factory = psycopg.Cursor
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


class _Cursors:
    """The cursors of one transaction. One left open would run in the next user's transaction,
    because the connection goes back to a pool.

    Weakly, because a cursor keeps its last page after it is closed. A forgotten one runs no
    more, and the server closes it with the transaction, unless it was made ``WITH HOLD``.
    """

    def __init__(self, connection: psycopg.Connection[Any], *, own_pool: bool) -> None:
        self._connection = connection
        self._cursors: WeakSet[Any] = WeakSet()
        self._named: WeakSet[psycopg.ServerCursor[Any]] = WeakSet()
        # Whether one made WITH HOLD may be open on the server after the transaction.
        self.held = False
        before = connection.cursor_factory, connection.server_cursor_factory
        # The library's own pool has no other user: there, a connection kept after its
        # transaction makes no cursor until the next one begins.
        self._after = (_no_cursor, psycopg.ServerCursor) if own_pool else before
        connection.cursor_factory = self._remembering(before[0], self._cursors.add)
        connection.server_cursor_factory = self._remembering(before[1], self._add_named)

    def _add_named(self, cursor: psycopg.ServerCursor[Any]) -> None:
        self._named.add(cursor)
        self.held = self.held or cursor.withhold

    @staticmethod
    def _remembering(factory: Callable[..., Any], remember: Callable[[Any], None]) -> Any:
        def make(*args: Any, **options: Any) -> Any:
            cursor = factory(*args, **options)
            remember(cursor)
            return cursor

        return make

    def close(self) -> None:
        connection: Any = self._connection
        connection.cursor_factory, connection.server_cursor_factory = self._after
        left_open = [cursor for cursor in self._named if not cursor.closed]
        if left_open or self.held:
            # Closing one takes the connection's lock, which a stream left open holds, and used
            # again it would send a query first. Without its connection it can't.
            _drop(connection)
        for cursor in (*self._cursors, *left_open):
            psycopg.Cursor.close(cursor)  # Only marks it: no lock and no query.


def _no_cursor(*_args: Any, **_options: Any) -> Any:
    raise AppDatabaseError(
        "This connection's transaction has ended. Use it only inside its `transaction()` block."
    )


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


def _commit(connection: psycopg.Connection[Any], *, close_held: bool) -> None:
    if connection.closed:
        raise TransactionBroken(
            "The connection was lost and the block caught the error. Nothing was kept."
        )
    if _is_busy(connection):
        raise AppDatabaseError(
            "The block left a query running: read a stream or a copy to its end, or close it, "
            "and leave a pipeline. Nothing was kept."
        )
    try:
        _run(connection, f"{UNMARK}; {'CLOSE ALL; ' if close_held else ''}COMMIT")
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

    if connection.closed:
        return
    if _is_busy(connection):
        # A statement would wait forever for the one that is running. The server rolls back.
        _drop(connection)
        return
    if connection.info.transaction_status == TransactionStatus.IDLE:
        return
    try:
        _run(connection, "ROLLBACK")
    except BaseException as failure:
        _drop(connection)
        error.add_note(f"Rolling back failed too, so the connection was closed: {failure!r}")


def _is_busy(connection: psycopg.Connection[Any]) -> bool:
    """Whether a statement would wait for something that the block left open."""

    return (
        connection.info.transaction_status == TransactionStatus.ACTIVE
        or connection.info.pipeline_status != PipelineStatus.OFF
        or connection.lock.locked()  # By a generator of psycopg's, such as `notifies()`.
    )


def _drop(connection: psycopg.Connection[Any]) -> None:
    """Close the connection itself; ``close()`` may only give it back to its pool."""

    connection.pgconn.finish()


def _give_back(
    pool: ConnectionPool[Any], connection: psycopg.Connection[Any], autocommit: bool
) -> None:
    if connection.info.transaction_status == TransactionStatus.IDLE:
        connection.autocommit = autocommit
    pool.putconn(connection)
