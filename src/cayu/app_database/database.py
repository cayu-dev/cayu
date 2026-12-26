"""The application's database: transactions for plain SQL, and its revisions."""

from __future__ import annotations

import asyncio
import inspect
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast
from urllib.parse import quote

from cayu._task_wait import await_shielded_task_outcome, redeliver_task_cancellation
from cayu.app_database._names import checked_name
from cayu.app_database.errors import AppDatabaseError
from cayu.storage.targets import (
    CANONICAL_SQLITE_PATH,
    DATABASE_URL_ENV,
    SessionStoreBackend,
    SessionStoreTargetError,
    application_store_target,
    configured_database_direct_url,
    configured_database_url,
    parse_database_url,
    prefer_direct_server,
    require_sqlite_store_allowed,
)

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

    from cayu.app_database._postgres import PostgresBackend
    from cayu.app_database._sqlite import SQLiteBackend
    from cayu.app_database.revisions import AppRevision

_T = TypeVar("_T")

# (thread, database) of every open transaction in this process.
_open_transactions: set[tuple[int, tuple[object, ...]]] = set()


class AppDatabase:
    """The application's own tables, in ``schema`` of a PostgreSQL database or a SQLite file.

    Give it a ``postgresql://`` or absolute ``sqlite:///`` ``url``, or a psycopg ``pool`` that
    the caller opens and closes. Nothing connects before the first transaction.
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        schema: str = "app",
        pool: ConnectionPool[Any] | None = None,
    ) -> None:
        if (url is None) == (pool is None):
            raise ValueError("Give an application database either a url or a pool.")
        self.schema = checked_name(schema, "schema")
        target = None if url is None else parse_database_url(url, source="url")
        self._backend: PostgresBackend | SQLiteBackend
        if target is not None and target.sqlite_path is not None:
            _require_file(target.sqlite_path)
            require_sqlite_store_allowed("AppDatabase")
            from cayu.app_database._sqlite import SQLiteBackend

            self.backend = SessionStoreBackend.SQLITE
            self._backend = SQLiteBackend(target.sqlite_path, self.schema)
        else:
            from cayu.app_database._postgres import PostgresBackend

            self.backend = SessionStoreBackend.POSTGRES
            dsn = None if target is None else target.postgres_dsn
            self._backend = PostgresBackend(dsn, pool)

    @contextmanager
    def transaction(self) -> Iterator[Any]:
        """One transaction on the driver's own connection, committed when the block ends.

        An error undoes it and is raised again; nothing is ever run twice. On SQLite it holds
        the file's only write lock from the start, reads included, so keep it short. A thread
        has one transaction at a time on a database: opening a second one raises.
        """

        with self._transaction() as connection:
            yield connection

    @contextmanager
    def _transaction(self, *, migrating: bool = False) -> Iterator[Any]:
        held = self._not_nested()
        _open_transactions.add(held)
        try:
            with self._backend.transaction(migrating=migrating) as connection:
                yield connection
        finally:
            _open_transactions.discard(held)

    def _not_nested(self) -> tuple[int, tuple[object, ...]]:
        held = (threading.get_ident(), self._backend.identity)
        if held in _open_transactions:
            raise AppDatabaseError(
                "This thread already has a transaction open on this database. Pass its connection "
                "on, and end it before an await."
            )
        return held

    async def run(self, work: Callable[[Any], _T]) -> _T:
        """Run ``work(connection)`` in a worker thread, in one transaction.

        A thread can't be stopped, so a cancelled caller waits for the transaction to end. A
        note on its ``CancelledError`` then tells a person whether it committed; code that
        needs to know reads the database.
        """

        refuse_coroutine_function(work)
        # A transaction this thread holds across the await would make the worker wait for it.
        self._not_nested()

        def unit() -> _T:
            with self.transaction() as connection:
                return work(connection)

        return await run_unit_in_thread(unit)

    def migrate(
        self,
        revisions: Sequence[AppRevision],
        *,
        allow_newer: bool = False,
        history: str = "schema_revisions",
    ) -> tuple[int, ...]:
        """Apply the ``revisions`` this database doesn't have yet; returns their numbers.

        A revision's number is its place in the list, from 1, and ``history`` is the table in
        the schema that records it. Each runs in its own transaction with its record, and
        processes that start together take turns. A database with more revisions than the list
        raises ``SchemaTooNew`` unless ``allow_newer``. Only the count is compared: keep the
        list append-only, because a changed or reordered revision goes unnoticed.
        """

        from cayu.app_database.revisions import apply_revisions

        return apply_revisions(
            lambda: self._transaction(migrating=True),
            revisions,
            schema=self.schema,
            allow_newer=allow_newer,
            history=history,
            on_sqlite=self.backend is SessionStoreBackend.SQLITE,
        )

    def close(self) -> None:
        """Refuse new transactions and close the connections; a caller's pool stays open.

        A transaction that is running finishes normally, and then its connection closes.
        Use an object only in the process that made it.
        """

        self._backend.close()

    def __enter__(self) -> AppDatabase:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def refuse_coroutine_function(work: Callable[..., Any]) -> None:
    if inspect.iscoroutinefunction(work):
        raise TypeError("work must be a synchronous function.")


def refuse_open_transaction() -> None:
    """Raise when this thread has a transaction open on any application database."""

    # A copy, because other threads begin and end theirs meanwhile.
    if any(thread == threading.get_ident() for thread, _database in _open_transactions.copy()):
        raise AppDatabaseError("End this thread's open transaction before an await.")


async def run_unit_in_thread(transaction: Callable[[], _T]) -> _T:
    """Run a whole ``transaction`` in a worker thread, and wait for it even when cancelled."""

    def unit() -> tuple[_T | None, BaseException | None]:
        # Returned, because a future can't carry every exception: StopIteration leaves it
        # pending, and CancelledError looks like the caller's own.
        try:
            return transaction(), None
        except BaseException as error:
            return None, error

    outcome = await await_shielded_task_outcome(asyncio.ensure_future(asyncio.to_thread(unit)))
    result, failure = outcome.result or (None, outcome.error)
    if outcome.cancellation is not None:
        outcome.cancellation.add_note(
            "The application database transaction committed before the cancellation."
            if failure is None
            else f"The application database transaction ended with {failure!r}."
        )
        await redeliver_task_cancellation(
            outcome.cancellation_requests_consumed, cancellation=outcome.cancellation
        )
        raise outcome.cancellation from failure
    if failure is not None:
        raise failure
    return cast("_T", result)


def _require_file(path: Path) -> Path:
    if path.name == ":memory:":
        raise SessionStoreTargetError(
            "An application database can't be :memory:; use a file in a temporary folder."
        )
    return path


def app_database_url(project_root: Path | None = None, *, direct: bool = False) -> str:
    """The application tables' database, from the variables Cayu's own stores read.

    ``CAYU_DATABASE_URL`` names PostgreSQL, or the SQLite file Cayu uses. For SQLite, and
    without the variable, the tables get a file of their own: ``cayu-app.db`` beside Cayu's
    ``cayu.db``, by default in ``project_root``'s ``data/``. Without ``project_root`` only
    PostgreSQL will do. ``direct`` prefers ``CAYU_DATABASE_DIRECT_URL``, the server's address
    behind a pooling proxy; as in ``cayu storage migrate``, that can't replace a SQLite file.
    """

    target = None
    if project_root is not None:
        local = project_root.resolve() / CANONICAL_SQLITE_PATH
        target = application_store_target(configured_database_url(), sqlite_path=local)
    elif (value := configured_database_url()) is not None:
        target = parse_database_url(value, source=f"environment:{DATABASE_URL_ENV}")
    if target is None or (project_root is None and target.postgres_dsn is None):
        raise SessionStoreTargetError(
            f"{DATABASE_URL_ENV} must name a PostgreSQL database for the application's tables."
        )
    if direct:
        target = prefer_direct_server(target, configured_database_direct_url())
    if target.sqlite_path is None:
        return cast("str", target.postgres_dsn)
    path = _require_file(target.sqlite_path)
    return f"sqlite://{quote(str(path.with_name(f'{path.stem}-app{path.suffix}')))}"
