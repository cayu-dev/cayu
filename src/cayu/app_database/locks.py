"""Keyed locks that last as long as the transaction that takes them."""

from __future__ import annotations

import sqlite3
import sys
from typing import Any

from cayu._validation import require_nonblank
from cayu.app_database._names import checked_name
from cayu.app_database.errors import AppDatabaseError


def lock(connection: Any, key: str, *, schema: str = "app") -> None:
    """Wait for, then hold, the lock on ``key`` until ``connection``'s transaction ends.

    For a read that decides a write when the row may not exist yet: lock, then read, then
    write. Take several locks in one order everywhere. On SQLite this only checks that a
    transaction is open: one ``AppDatabase.transaction()`` opened already holds the file.
    """

    _take(connection, key, schema, "pg_advisory_xact_lock(hashtextextended(%s, 0)) IS NOT NULL")


def try_lock(connection: Any, key: str, *, schema: str = "app") -> bool:
    """Take the lock on ``key`` unless another transaction holds it; never waits.

    Always true on SQLite, where any other transaction had to end before this one began.
    """

    return _take(connection, key, schema, "pg_try_advisory_xact_lock(hashtextextended(%s, 0))")


def _take(connection: Any, key: str, schema: str, function: str) -> bool:
    name = f"{checked_name(schema, 'schema')}:{require_nonblank(key, 'key')}"
    connection = _driver_connection(connection)
    if isinstance(connection, sqlite3.Connection):
        if not connection.in_transaction:
            raise AppDatabaseError("A lock needs an open transaction, which it lasts as long as.")
        return True
    # A psycopg connection can't exist before psycopg was imported.
    psycopg = sys.modules.get("psycopg")
    if psycopg is None or not isinstance(connection, psycopg.Connection):
        raise TypeError(
            "connection must be a psycopg or sqlite3 connection, or a SQLAlchemy Session or Connection."
        )
    if connection.autocommit and connection.info.transaction_status.name == "IDLE":
        raise AppDatabaseError("A lock needs an open transaction, which it lasts as long as.")
    # Not the connection's own cursor type, which may write parameters another way.
    with psycopg.Cursor(connection, row_factory=psycopg.rows.tuple_row) as cursor:
        row = cursor.execute(
            "SELECT CASE WHEN current_setting('transaction_isolation') LIKE 'read %%' "
            f"THEN {function} END",
            (name,),
        ).fetchone()
    if row is None or row[0] is None:
        raise AppDatabaseError(
            "A lock needs READ COMMITTED. This transaction reads the state from before the lock "
            "was free. Begin it with READ COMMITTED, or leave the lock out and run the "
            "transaction again when PostgreSQL reports a serialization failure."
        )
    return row[0]


def _driver_connection(connection: Any) -> Any:
    """The driver's connection under a SQLAlchemy Session or Connection."""

    # Neither can exist before its module was imported.
    orm, core = sys.modules.get("sqlalchemy.orm"), sys.modules.get("sqlalchemy")
    if orm is not None and isinstance(connection, orm.Session):
        connection = connection.connection()  # Begins the session's transaction.
    if core is not None and isinstance(connection, core.Connection):
        if not connection.in_transaction():
            raise AppDatabaseError("A lock needs an open transaction, which it lasts as long as.")
        return connection.connection.driver_connection
    return connection
