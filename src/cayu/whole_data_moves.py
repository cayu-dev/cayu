"""Whole data moves: a copy that is checked and then kept whole, or not at all.

A `cayu.data_moves.DataMove` works item by item, and what it moved stays moved. A
`WholeDataMove` fills an application database's tables in one transaction, checks them there
and commits only then. `run_whole_data_move` runs it. See `docs/data-moves.md`.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Generic, TypeVar
from uuid import uuid4

from cayu._whole_data_move_checks import (
    hold_numbering,
    numberings,
    refuse_other_kinds,
    refuse_wider_delete,
)
from cayu.app_database import AppDatabase, CommitOutcomeUnknown, TransactionBroken, lock, try_lock
from cayu.app_database._marker import check_still_marked
from cayu.app_database._names import DATA_MOVES, checked_name, quoted
from cayu.app_database.errors import AppDatabaseError
from cayu.app_database.revisions import scalars
from cayu.storage.targets import SessionStoreBackend

__all__ = [
    "MoveOutcome",
    "WholeDataMove",
    "WholeDataMoveReport",
    "restart_identities",
    "run_whole_data_move",
    "settle_whole_data_move",
]

SourceT = TypeVar("SourceT")
_LOCK = "data-moves"
_COLUMNS = ("run_id", "move", "rows", "at", "unfinished")
# While a run's row refers to a run that doesn't exist, the database refuses every COMMIT. So no
# run may have this id, which the table checks.
_ONLY_THE_MOVE, _NO_RUN = "cayu_only_the_move_commits", "''"


class MoveOutcome(StrEnum):
    """What became of a run's transaction."""

    KEPT = "kept"
    UNDONE = "undone"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class WholeDataMove(Generic[SourceT]):
    """A copy into `tables` of `target`'s database, and the check that decides about it.

    `source` is entered once, so `copy(source, connection)` and `verify(source, connection)`
    read the same. Both get the driver's connection inside the one transaction, which they
    must not end. `verify` can only read, and returns the problems it finds. `tables` are all
    the tables `copy` fills, parents before the tables that refer to them. `target` returns an
    open database, which stays the caller's to close.
    """

    name: str
    target: Callable[[], AppDatabase]
    tables: Sequence[str]
    source: Callable[[], AbstractContextManager[SourceT]]
    copy: Callable[[SourceT, Any], None]
    verify: Callable[[SourceT, Any], Iterable[str]]


@dataclass(slots=True)
class WholeDataMoveReport:
    """What a run did. `outcome` is `None` until its transaction ended."""

    name: str
    run_id: str
    dry_run: bool = False
    replace: bool = False
    outcome: MoveOutcome | None = None
    rows: dict[str, int] = field(default_factory=dict)
    verify_problems: list[str] = field(default_factory=list)
    # Why it wasn't kept, or isn't known to be.
    reason: str | None = None
    # `copy` or `verify` ended the transaction. What it wrote after that was kept by itself, so
    # the marker says nothing about it, nor does `settle_whole_data_move`.
    ended_itself: bool = False

    @property
    def clean(self) -> bool:
        """Kept, or a dry run in which everything matched."""

        return self.outcome is MoveOutcome.KEPT or (
            self.dry_run
            and self.outcome is MoveOutcome.UNDONE
            and not self.verify_problems
            and self.reason is None
        )


class _Undo(Exception):
    """Rolls back a run that ended as it should: a dry run, or one with problems."""


def run_whole_data_move(
    move: WholeDataMove[SourceT],
    *,
    dry_run: bool = False,
    replace: bool = False,
    run_id: str | None = None,
    waiting: Callable[[], None] | None = None,
) -> WholeDataMoveReport:
    """Run `move` in one transaction and report whether it was kept.

    It refuses tables that have rows, unless `replace` empties them first. `dry_run` does all
    of it and keeps nothing. An error is reported, not raised, because what matters then is
    whether anything was kept. When the answer to COMMIT is lost, the run looks its marker up;
    `UNKNOWN` means that this wasn't possible, and `settle_whole_data_move` can do it later.
    `waiting` is called before a wait for another run, or for a transaction that writes to the
    tables or takes their numbers. Ctrl-C and a cancel pass through without a report: give a new `run_id` of your own to
    settle such a run.
    """

    run_id = uuid4().hex[:16] if run_id is None else run_id
    report = WholeDataMoveReport(move.name, run_id, dry_run, replace)
    try:
        with move.source() as source:
            _run(move, source, report, waiting)
    except Exception as error:
        # Closing the source comes after the end of the transaction, and doesn't change it.
        report.outcome = report.outcome or MoveOutcome.UNDONE
        report.reason = report.reason or _said(error)
    return report


def settle_whole_data_move(
    move: WholeDataMove[Any], run_id: str, *, waiting: Callable[[], None] | None = None
) -> MoveOutcome:
    """Whether the run `run_id` was kept, once it isn't running any more.

    The run left a marker in its own transaction, so this is exact for the database that
    `move.target` names now, which must be the one the run wrote to. A run that isn't there may
    not have begun yet, so `UNDONE` is written down too, and the database then refuses that run.
    Raises when it can't look.
    """

    return _settle(move.target(), run_id, waiting, close_for=move.name)


def restart_identities(connection: Any, table: str, *, schema: str = "app") -> None:
    """Number `table`'s next rows after the ones it has, after a load that brought its own ids.

    Never back to a lower number, and undone with the transaction, as `setval` is not. For
    identity columns and numeric defaults that take a sequence. SQLite does this by itself.
    Refuses a sequence with a cache: an open connection may hold numbers that the rows now use.
    """

    if isinstance(connection, sqlite3.Connection):
        return
    name = quoted(checked_name(schema, "schema"), checked_name(table, "a table's name"))
    for column, is_number, sequence, step in numberings(connection, schema, table):
        if not is_number:
            continue
        up = step > 0
        (furthest,) = scalars(connection, f"SELECT {'max' if up else 'min'}({column}) FROM {name}")
        (following,) = scalars(
            connection,
            f"SELECT CASE WHEN is_called THEN last_value + ({step}) ELSE last_value END "
            f"FROM {sequence}",
        )
        if furthest is not None and (furthest >= following if up else furthest <= following):
            beyond = int(furthest) + (1 if up else -1)
            connection.execute(f"ALTER SEQUENCE {sequence} RESTART WITH {beyond}")


def _run(
    move: WholeDataMove[SourceT],
    source: SourceT,
    report: WholeDataMoveReport,
    waiting: Callable[[], None] | None,
) -> None:
    database = move.target()
    reached_the_end = False
    try:
        with database.transaction() as connection:
            _fill(move, source, connection, database, report, waiting)
            if report.dry_run or report.verify_problems:
                raise _Undo
            reached_the_end = True
        # A block that raises psycopg's Rollback is undone and ends without an exception.
        report.outcome = MoveOutcome.KEPT if reached_the_end else MoveOutcome.UNDONE
        if not reached_the_end:
            report.reason = "The copy or the check asked for a rollback (psycopg.Rollback)."
    except _Undo:
        report.outcome = MoveOutcome.UNDONE
    except CommitOutcomeUnknown as error:
        report.reason = _said(error)
        try:
            report.outcome = _settle(database, report.run_id, waiting)
        except Exception as failure:
            report.outcome = MoveOutcome.UNKNOWN
            report.reason += f" Looking it up failed: {_said(failure)}"
    except TransactionBroken as error:
        report.ended_itself = error.ended_itself
        report.outcome = MoveOutcome.UNKNOWN if error.ended_itself else MoveOutcome.UNDONE
        report.reason = _said(error)
    except Exception as error:
        report.outcome = MoveOutcome.UNDONE
        report.reason = _said(error)


def _fill(
    move: WholeDataMove[SourceT],
    source: SourceT,
    connection: Any,
    database: AppDatabase,
    report: WholeDataMoveReport,
    waiting: Callable[[], None] | None,
) -> None:
    schema, tables = database.schema, tuple(move.tables)
    on_sqlite = database.backend is SessionStoreBackend.SQLITE
    names = [quoted(schema, checked_name(table, "a table's name")) for table in tables]
    if not names or len(set(names)) < len(names):
        raise ValueError("A whole data move names the tables it fills, each once.")
    _take_turn(connection, schema, waiting)
    marker = quoted(schema, DATA_MOVES)
    if (found := _marker_columns(connection, schema)) and set(found) != set(_COLUMNS):
        raise AppDatabaseError(f"Table {marker} isn't the one that data moves write. Rename it.")
    if on_sqlite:
        # Until the commit, so that tables may refer to each other.
        connection.execute("PRAGMA defer_foreign_keys = ON")
    else:
        # Rows that a policy hides would pass for none. Now the server refuses such a query.
        connection.execute("SET LOCAL row_security = off")
        _lock_tables(connection, names, waiting)
    held = [
        table
        for table, name in zip(tables, names, strict=True)
        if scalars(connection, f"SELECT 1 FROM {name} LIMIT 1")
    ]
    if held and not report.replace:
        raise AppDatabaseError(
            f"These tables have rows: {', '.join(held)}. A run with `replace` deletes them first."
        )
    # Nothing is written before these: no rollback would take back what they refuse.
    refuse_other_kinds(connection, schema, tables)
    if report.replace:
        refuse_wider_delete(connection, schema, tables)
    if not on_sqlite:
        hold_numbering(connection, schema, tables, waiting)
    if not found:
        _create_marker_table(connection, schema)
    mark = "?" if on_sqlite else "%s"

    def finished(yes: bool) -> None:
        changed = connection.execute(
            f"UPDATE {marker} SET unfinished = {'NULL' if yes else _NO_RUN}, rows = {mark} "
            f"WHERE run_id = {mark}",
            (json.dumps(report.rows), report.run_id),
        )
        if changed.rowcount != 1:
            raise AppDatabaseError(f"The copy removed this run's row from {marker}.")

    _insert_marker(connection, schema, report.run_id, move.name, _NO_RUN)
    if report.replace:
        # Not TRUNCATE: a transaction whose snapshot is older would then find the tables empty.
        for name in reversed(names):
            connection.execute(f"DELETE FROM {name}")
    orphans = _orphans(connection, schema) if on_sqlite else Counter()
    if any(row_id is None for _table, row_id, *_key in orphans):
        raise AppDatabaseError(
            "A table without row ids has rows whose foreign key names no row. SQLite doesn't say "
            "which, so new ones would go unnoticed. Repair them first; PRAGMA "
            f"{quoted(schema)}.foreign_key_check finds the tables."
        )
    _step(connection, "The copy", lambda: move.copy(source, connection))
    for table, name in zip(tables, names, strict=True):
        restart_identities(connection, table, schema=schema)
        (report.rows[table],) = scalars(connection, f"SELECT count(*) FROM {name}")
    finished(True)
    if not on_sqlite:
        # A dry run would never see what is only checked at the commit.
        connection.execute("SET CONSTRAINTS ALL IMMEDIATE")
        connection.execute(f"SET CONSTRAINTS {quoted(schema, _ONLY_THE_MOVE)} DEFERRED")
    elif _orphans(connection, schema) - orphans:
        raise AppDatabaseError("The copy leaves rows whose foreign key names no row.")
    finished(False)
    report.verify_problems = _step(
        connection, "The check", lambda: _verify(move, source, connection, on_sqlite)
    )
    finished(True)


def _step(connection: Any, what: str, work: Callable[[], Any]) -> Any:
    """What `work()` returns. It must leave the transaction open, also when it raises."""

    try:
        result = work()
    except Exception as error:
        if isinstance(error, sqlite3.IntegrityError) and "FOREIGN KEY" in str(error):
            error.add_note(f"{what} may have tried to commit, which only the move does.")
        try:
            _check_usable(connection, what)
        except TransactionBroken as reason:
            if reason.ended_itself:
                reason.add_note(f"It raised {_said(error)}")
                raise reason from error
        except Exception:
            pass  # The first error says more.
        raise
    _check_usable(connection, what)
    return result


def _verify(
    move: WholeDataMove[SourceT], source: SourceT, connection: Any, on_sqlite: bool
) -> list[str]:
    """What `verify` finds, while the connection only reads.

    An error leaves that as it is: the transaction ends with it, and the setting too.
    """

    if on_sqlite:
        connection.execute("PRAGMA query_only = ON")
    else:
        # Rolled back to afterwards, which also forgives a failed statement `verify` caught.
        connection.execute("SAVEPOINT cayu_verify")
        connection.execute("SET TRANSACTION READ ONLY")
    found = move.verify(source, connection)
    if isinstance(found, str):
        raise TypeError("verify returns a list of problems, not one string.")
    problems = [str(problem) for problem in found]
    if on_sqlite:
        connection.execute("PRAGMA query_only = OFF")
    else:
        _refuse_running(connection, "The check")
        connection.execute("ROLLBACK TO SAVEPOINT cayu_verify")
    return problems


def _check_usable(connection: Any, what: str) -> None:
    _refuse_running(connection, what)
    check_still_marked(connection, what)


def _refuse_running(connection: Any, what: str) -> None:
    """The next statement would wait for ever for what a step left open on PostgreSQL."""

    if isinstance(connection, sqlite3.Connection):
        return
    from cayu.app_database._postgres import _is_busy

    if _is_busy(connection):
        raise AppDatabaseError(f"{what} left a stream, a copy or a pipeline open. Close it first.")


def _orphans(connection: sqlite3.Connection, schema: str) -> Counter[tuple[Any, ...]]:
    """The rows whose foreign key names no row."""

    found = connection.execute(f"PRAGMA {quoted(schema)}.foreign_key_check")
    return Counter(tuple(row) for row in found)


def _lock_tables(connection: Any, names: list[str], waiting: Callable[[], None] | None) -> None:
    from psycopg.errors import LockNotAvailable

    # Others go on reading the rows from before the move, and wait to write.
    statement = f"LOCK TABLE {', '.join(names)} IN EXCLUSIVE MODE"
    try:
        with connection.transaction():
            connection.execute(f"{statement} NOWAIT")
    except LockNotAvailable:
        if waiting is not None:
            waiting()
        connection.execute(statement)


def _take_turn(connection: Any, schema: str, waiting: Callable[[], None] | None) -> None:
    if not isinstance(connection, sqlite3.Connection) and scalars(
        connection, "SELECT pg_is_in_recovery()"
    ) == [True]:
        raise AppDatabaseError("This server is a replica. Use the primary, which has every commit.")
    if not try_lock(connection, _LOCK, schema=schema):
        if waiting is not None:
            waiting()
        lock(connection, _LOCK, schema=schema)


def _marker_columns(connection: Any, schema: str) -> list[str]:
    """The columns of the marker table; none when there is no such table."""

    if isinstance(connection, sqlite3.Connection):
        return scalars(connection, "SELECT name FROM pragma_table_info(?, ?)", (DATA_MOVES, schema))
    return scalars(
        connection,
        "SELECT attname::text FROM pg_attribute WHERE attrelid = to_regclass(%s) "
        "AND attnum > 0 AND NOT attisdropped",
        (quoted(schema, DATA_MOVES),),
    )


def _create_marker_table(connection: Any, schema: str) -> None:
    marker = quoted(schema, DATA_MOVES)
    # SQLite's foreign keys name a table of the same schema without it.
    parent = quoted(DATA_MOVES) if isinstance(connection, sqlite3.Connection) else marker
    connection.execute(
        f"CREATE TABLE {marker} (run_id TEXT NOT NULL PRIMARY KEY "
        f"CHECK (run_id <> {_NO_RUN}), move TEXT NOT NULL, rows TEXT, "
        f"at TEXT NOT NULL, unfinished TEXT CONSTRAINT {_ONLY_THE_MOVE} "
        f"REFERENCES {parent} (run_id) DEFERRABLE INITIALLY DEFERRED)"
    )


def _insert_marker(connection: Any, schema: str, run_id: str, move: str, unfinished: str) -> None:
    if not run_id:
        raise ValueError("A run id must not be empty.")
    mark = "?" if isinstance(connection, sqlite3.Connection) else "%s"
    connection.execute(
        f"INSERT INTO {quoted(schema, DATA_MOVES)} (run_id, move, at, unfinished) "
        f"VALUES ({mark}, {mark}, {mark}, {unfinished})",
        (run_id, move, datetime.now(UTC).isoformat()),
    )


def _settle(
    database: AppDatabase,
    run_id: str,
    waiting: Callable[[], None] | None,
    *,
    close_for: str | None = None,
) -> MoveOutcome:
    """What the marker says. `close_for`, a move's name, writes a missing one down as undone."""

    schema = database.schema
    with database.transaction() as connection:
        # A server may still be committing after its client has lost it, and the marker is
        # invisible until then. The lock isn't free before that.
        _take_turn(connection, schema, waiting)
        mark = "?" if isinstance(connection, sqlite3.Connection) else "%s"
        has_table = bool(_marker_columns(connection, schema))
        # Only a run that finished has its row counts, and only one that didn't is `unfinished`.
        found = has_table and scalars(
            connection,
            "SELECT CASE WHEN unfinished IS NOT NULL THEN 'unknown' "
            "WHEN rows IS NULL THEN 'undone' ELSE 'kept' END "
            f"FROM {quoted(schema, DATA_MOVES)} WHERE run_id = {mark}",
            (run_id,),
        )
        if not found and close_for is not None:
            if not has_table:
                _create_marker_table(connection, schema)
            _insert_marker(connection, schema, run_id, close_for, "NULL")
    # A server that was told to skip foreign keys can keep an unfinished one: unknown.
    return MoveOutcome(found[0]) if found else MoveOutcome.UNDONE


def _said(error: BaseException) -> str:
    return " ".join([f"{type(error).__name__}: {error}", *getattr(error, "__notes__", ())])
