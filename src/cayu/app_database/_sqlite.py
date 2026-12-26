"""One SQLite file, attached under the application's schema name."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from cayu.app_database._marker import MARK, UNMARK, broken
from cayu.app_database._names import quoted
from cayu.app_database.errors import AppDatabaseError, CommitOutcomeUnknown
from cayu.storage._sqlite_connection import (
    _SQLITE_BUSY_TIMEOUT_MS,
    _enable_wal_mode,
    _is_sqlite_busy_error,
)


class SQLiteBackend:
    """Each transaction opens the file and closes it again.

    So the next one never meets an earlier one's connection, or a file that was replaced.
    ``main`` is an empty read-only database in memory and the file is attached as
    ``schema``: ``app.notes`` names the table on both databases, and a table created without
    the schema is refused instead of being lost with the memory.
    """

    def __init__(self, path: Path, schema: str) -> None:
        self._path = path
        self.identity = ("sqlite", str(path))
        self._schema = schema
        # SQLite's own wait is a poll that can starve a thread among many; this is a queue.
        self._turn = threading.Lock()
        self._closed = False

    @contextmanager
    def transaction(self, *, migrating: bool) -> Iterator[sqlite3.Connection]:
        with self._turn:
            if self._closed:
                raise AppDatabaseError("This application database is closed.")
            connection = self._open(foreign_keys=not migrating)
            try:
                yield connection
                _commit(connection)
            finally:
                _close(connection)

    def close(self) -> None:
        self._closed = True

    def _open(self, *, foreign_keys: bool) -> sqlite3.Connection:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(
            "file::memory:?mode=ro", uri=True, check_same_thread=False, isolation_level=None
        )
        try:
            connection.row_factory = sqlite3.Row
            connection.execute(f"PRAGMA busy_timeout = {_SQLITE_BUSY_TIMEOUT_MS}")
            connection.execute(f"ATTACH DATABASE ? AS {quoted(self._schema)}", (str(self._path),))
            _enable_wal_mode(connection, schema=self._schema)
            # SQLite rebuilds a table to alter it, which enforced foreign keys would undo.
            connection.execute(f"PRAGMA foreign_keys = {'ON' if foreign_keys else 'OFF'}")
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(MARK)
        except BaseException as error:
            _close(connection)
            if isinstance(error, sqlite3.OperationalError) and _is_sqlite_busy_error(error):
                error.add_note(
                    f"Another connection held {self._path} for {_SQLITE_BUSY_TIMEOUT_MS} ms. "
                    "Nothing ran."
                )
            raise
        return connection


def _commit(connection: sqlite3.Connection) -> None:
    try:
        connection.execute(UNMARK)
    except sqlite3.Error as error:
        if reason := broken(error):
            raise reason from error
        raise
    try:
        connection.execute("COMMIT")
    except sqlite3.Error as error:
        if connection.in_transaction:
            raise  # Refused, and undone when the connection closes.
        raise CommitOutcomeUnknown(
            "SQLite failed while committing; the transaction may have been kept."
        ) from error


def _close(connection: sqlite3.Connection) -> None:
    """End the transaction, then close: a cursor someone still refers to keeps a closed
    connection, and the write lock of an open transaction, alive."""

    try:
        if connection.in_transaction:
            connection.rollback()
    finally:
        connection.close()
