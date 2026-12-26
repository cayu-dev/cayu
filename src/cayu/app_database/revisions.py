"""Numbered revisions of one schema, each applied once and whole."""

from __future__ import annotations

import inspect
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from dataclasses import KW_ONLY, dataclass
from typing import Any

from cayu.app_database._marker import check_still_marked
from cayu.app_database._names import checked_name, quoted
from cayu.app_database.errors import AppDatabaseError
from cayu.app_database.locks import lock
from cayu.storage.migrations import SchemaTooNew
from cayu.storage.targets import configured_database_migration_lock_timeout

RevisionStep = str | Callable[[Any], None]


@dataclass(frozen=True)
class AppRevision:
    """One change to the application's tables: a script, or a function given the connection.

    ``sql`` runs on both databases; ``postgres`` or ``sqlite`` takes its place on one of them.
    An empty script changes nothing there. A step runs inside the revision's transaction and
    must not end it.
    """

    sql: RevisionStep | None = None
    _: KW_ONLY
    postgres: RevisionStep | None = None
    sqlite: RevisionStep | None = None

    def __post_init__(self) -> None:
        for step in (self.sql, self.postgres, self.sqlite):
            if step is not None and not isinstance(step, str) and not callable(step):
                raise TypeError("A revision's step must be a script or a function.")
            if inspect.iscoroutinefunction(step):
                raise TypeError("A revision's function must be synchronous.")


def apply_revisions(
    transaction: Callable[[], AbstractContextManager[Any]],
    revisions: Sequence[AppRevision],
    *,
    schema: str,
    allow_newer: bool,
    history: str,
    on_sqlite: bool,
) -> tuple[int, ...]:
    """Apply the pending ``revisions``, one transaction each, and return their numbers."""

    steps = []
    for number, revision in enumerate(revisions, start=1):
        own = revision.sqlite if on_sqlite else revision.postgres
        step = revision.sql if own is None else own
        if step is None:
            raise ValueError(
                f"Revision {number} has no step for {'SQLite' if on_sqlite else 'PostgreSQL'}; "
                "pass an empty script if it changes nothing there."
            )
        steps.append(step)
    table = quoted(schema, checked_name(history, "history"))
    applied: list[int] = []
    while True:
        with transaction() as connection:
            current = _current_revision(connection, schema, table, history, on_sqlite)
            if current > len(steps) and not allow_newer:
                raise SchemaTooNew(
                    f"Schema {schema!r} is at revision {current} and this application knows "
                    f"{len(steps)}. Deploy the newer application, or pass allow_newer=True if "
                    "its revisions only add."
                )
            if current >= len(steps):
                return tuple(applied)
            number = current + 1
            _apply(connection, steps[current], number, schema, on_sqlite)
            connection.execute(f"INSERT INTO {table} (revision) VALUES ({number})")
        applied.append(number)


def _current_revision(
    connection: Any, schema: str, table: str, history: str, on_sqlite: bool
) -> int:
    if on_sqlite:
        # The transaction holds the file, so a second process is still waiting to begin.
        connection.execute(
            f"CREATE TABLE IF NOT EXISTS {table} (revision INTEGER PRIMARY KEY, "
            "applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
    else:
        prepare_schema(connection, schema)
        if not scalars(
            connection,
            "SELECT 1 FROM pg_tables WHERE schemaname = %s AND tablename = %s",
            (schema, history),
        ):
            connection.execute(
                f"CREATE TABLE {table} (revision INTEGER PRIMARY KEY, "
                "applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
            )
    found = scalars(connection, f"SELECT revision FROM {table} ORDER BY revision")
    if found != list(range(1, len(found) + 1)):
        raise AppDatabaseError(
            f"The history in {table} is damaged: its revisions must run from 1 without a gap, "
            f"and it has {len(found)} up to {found[-1]}. Nothing was changed."
        )
    return len(found)


def prepare_schema(connection: Any, schema: str) -> None:
    """Take a PostgreSQL migration's turn, and create the schema if it is missing."""

    lock(connection, "schema", schema=schema)
    # After the lock, whose wait it would bound too.
    timeout = configured_database_migration_lock_timeout()
    scalars(connection, "SELECT set_config('lock_timeout', %s, true)", (f"{timeout}s",))
    # Created only when missing: a role may use a schema it has no right to create.
    if not scalars(connection, "SELECT 1 FROM pg_namespace WHERE nspname = %s", (schema,)):
        connection.execute(f"CREATE SCHEMA {quoted(schema)}")
        # Raised in this transaction, so the new schema is gone again.
        if scalars(connection, "SELECT current_schema()") == [schema]:
            raise AppDatabaseError(
                f"Creating schema {schema!r} would make it this role's default schema, where "
                "Cayu's stores would look for their tables. Use a role or a schema with "
                "another name. If no Cayu store uses this role, create the schema yourself."
            )


def scalars(connection: Any, statement: str, parameters: tuple[Any, ...] = ()) -> list[Any]:
    if isinstance(connection, sqlite3.Connection):
        rows = connection.execute(statement, parameters)
    else:
        from psycopg import Cursor
        from psycopg.rows import tuple_row

        # Not the connection's own cursor type, which may write parameters another way.
        rows = Cursor(connection, row_factory=tuple_row).execute(statement.encode(), parameters)
    return [row[0] for row in rows.fetchall()]


def _apply(connection: Any, step: RevisionStep, number: int, schema: str, on_sqlite: bool) -> None:
    violations = foreign_key_violations(connection, schema) if on_sqlite else 0
    if not isinstance(step, str):
        step(connection)
    elif on_sqlite:
        for statement in _statements(step):
            connection.execute(statement)
    elif step.strip():
        connection.execute(step, prepare=False)  # Prepared, a script may hold one statement.
    # Before the history is written: the step may have left no transaction to write it in.
    check_still_marked(connection, f"Revision {number}")
    if on_sqlite and foreign_key_violations(connection, schema) > violations:
        raise AppDatabaseError(
            f"Revision {number} leaves rows whose foreign key names no row. It was undone."
        )


def foreign_key_violations(connection: sqlite3.Connection, schema: str) -> int:
    return len(connection.execute(f"PRAGMA {quoted(schema)}.foreign_key_check").fetchall())


def _statements(script: str) -> Iterator[str]:
    """``script``'s statements. ``executescript`` would commit the open transaction first."""

    pending = ""
    for part in script.splitlines(keepends=True):
        while part:
            head, semicolon, part = part.partition(";")
            pending += head + semicolon
            if semicolon and sqlite3.complete_statement(pending):
                yield pending
                pending = ""
    if pending.strip():
        yield pending
