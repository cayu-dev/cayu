"""Whole data moves: a copy that is checked and then kept whole, or not at all.

A `cayu.data_moves.DataMove` works item by item, and what it moved stays moved. A
`WholeDataMove` fills an application database's tables in one transaction, checks them there
and commits only then. `run_whole_data_move` runs it. See `docs/data-moves.md`.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from types import EllipsisType
from typing import Any, Generic, TypeVar
from uuid import uuid4

from cayu._whole_data_move_checks import (
    hold_numbering,
    numberings,
    refuse_other_kinds,
    refuse_wider_delete,
)
from cayu.app_database import AppDatabase, CommitOutcomeUnknown, TransactionBroken, lock, try_lock
from cayu.app_database._foreign_keys import foreign_key_violations, refuse_new_violations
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
    # Which database it was, as `settle_whole_data_move` takes it. Neither an address nor a
    # password. `None` until the move reached it, or when its server doesn't say.
    database: Mapping[str, Any] | None = None

    @property
    def clean(self) -> bool:
        """Kept, or a dry run in which everything matched."""

        return self.outcome is MoveOutcome.KEPT or (
            self.dry_run
            and self.outcome is MoveOutcome.UNDONE
            and not self.verify_problems
            and self.reason is None
        )


class SameDatabase(StrEnum):
    """Whether the database that answers is the one that a run wrote to."""

    SAME = "same"
    ANOTHER = "another"
    CANT_TELL = "can't tell"


def same_database(
    recorded: Mapping[str, Any] | None, answers: Mapping[str, Any] | None
) -> SameDatabase:
    """The one place that decides it. Only `SAME` lets a missing marker prove anything."""

    if recorded is None or answers is None:
        return SameDatabase.CANT_TELL
    return SameDatabase.SAME if recorded == answers else SameDatabase.ANOTHER


@dataclass(frozen=True, slots=True)
class Found:
    """What `look_up` found, and which database said so."""

    outcome: MoveOutcome
    database: Mapping[str, Any] | None
    same: SameDatabase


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
    `UNKNOWN` means that this wasn't possible, and `settle_whole_data_move` can do it later, with
    `database=report.database`.
    `waiting` is called before a wait for another run, or for a transaction that writes to the
    tables or takes their numbers. Ctrl-C and a cancel pass through without a report: give a new `run_id` of your own to
    settle such a run.
    """

    run_id = uuid4().hex[:16] if run_id is None else run_id
    report = WholeDataMoveReport(move.name, run_id, dry_run, replace)
    run_and_report(move, report, waiting)
    return report


def run_and_report(
    move: WholeDataMove[Any],
    report: WholeDataMoveReport,
    waiting: Callable[[], None] | None = None,
    reached: Callable[[], None] | None = None,
) -> None:
    """Run `move` into `report`. `reached` is called once its database is known, before a write.

    An error from `reached` undoes the run like any other.
    """

    try:
        with move.source() as source:
            _run(move, source, report, waiting, reached)
    except Exception as error:
        # Closing the source comes after the end of the transaction, and doesn't change it.
        report.outcome = report.outcome or MoveOutcome.UNDONE
        report.reason = report.reason or _said(error)


def settle_whole_data_move(
    move: WholeDataMove[Any],
    run_id: str,
    *,
    database: Mapping[str, Any] | None | EllipsisType = ...,
    waiting: Callable[[], None] | None = None,
) -> MoveOutcome:
    """Whether the run `run_id` was kept, once it isn't running any more.

    The run left a marker in its own transaction, so this is exact for the database that
    `move.target` names now, which must be the one the run wrote to. A run that isn't there may
    not have begun yet, so `UNDONE` is written down too, and the database then refuses that run.
    Raises when it can't look.

    `database` is the one that the run's report names. When another one answers and doesn't have
    the run, that proves nothing: the outcome is `UNKNOWN`, and nothing is written. `None`, from a
    report whose server didn't say which database it is, proves as little. Without `database`
    you say that it is the right one.
    """

    given = database is not ...
    return look_up(
        move.target(),
        run_id,
        waiting,
        recorded=database if given else None,
        vouched=not given,
        close_for=move.name,
    ).outcome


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
    reached: Callable[[], None] | None,
) -> None:
    database = move.target()
    reached_the_end = False
    try:
        with database.transaction() as connection:
            _fill(move, source, connection, database, report, waiting, reached)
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
            # The new connection may have reached another database than the lost one.
            report.outcome = look_up(
                database,
                report.run_id,
                waiting,
                recorded=report.database,
            ).outcome
            if report.outcome is MoveOutcome.UNKNOWN:
                report.reason += (
                    " The database that answers now doesn't show it, or can't be shown to be the one "
                    "that the run wrote to."
                )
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
    reached: Callable[[], None] | None,
) -> None:
    schema, tables = database.schema, tuple(move.tables)
    on_sqlite = database.backend is SessionStoreBackend.SQLITE
    names = [quoted(schema, checked_name(table, "a table's name")) for table in tables]
    if not names or len(set(names)) < len(names):
        raise ValueError("A whole data move names the tables it fills, each once.")
    _take_turn(connection, schema, waiting)
    marker = quoted(schema, DATA_MOVES)
    mark = "?" if on_sqlite else "%s"
    has_marker_table = _has_marker_table(connection, schema)
    if has_marker_table and scalars(
        connection, f"SELECT 1 FROM {marker} WHERE run_id = {mark}", (report.run_id,)
    ):
        raise AppDatabaseError(
            f"The run_id {report.run_id!r} was used before in this database. Take a new one."
        )
    report.database = _identity(connection, schema)
    if reached is not None:
        reached()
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
    if not has_marker_table:
        _create_marker_table(connection, schema)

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
    violations = foreign_key_violations(connection, schema) if on_sqlite else None
    _step(connection, "The copy", lambda: move.copy(source, connection))
    for table, name in zip(tables, names, strict=True):
        restart_identities(connection, table, schema=schema)
        (report.rows[table],) = scalars(connection, f"SELECT count(*) FROM {name}")
    finished(True)
    if violations is not None:
        refuse_new_violations(connection, schema, violations, "The copy")
    else:
        # A dry run would never see what is only checked at the commit.
        connection.execute("SET CONSTRAINTS ALL IMMEDIATE")
        connection.execute(f"SET CONSTRAINTS {quoted(schema, _ONLY_THE_MOVE)} DEFERRED")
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


def _has_marker_table(connection: Any, schema: str) -> bool:
    """Whether there is a marker table. Another table of its name is refused."""

    marker = quoted(schema, DATA_MOVES)
    if isinstance(connection, sqlite3.Connection):
        found = scalars(
            connection, "SELECT name FROM pragma_table_info(?, ?)", (DATA_MOVES, schema)
        )
    else:
        found = scalars(
            connection,
            "SELECT attname::text FROM pg_attribute WHERE attrelid = to_regclass(%s) "
            "AND attnum > 0 AND NOT attisdropped",
            (marker,),
        )
    if found and set(found) != set(_COLUMNS):
        raise AppDatabaseError(f"Table {marker} isn't the one that data moves write. Rename it.")
    return bool(found)


def _identity(connection: Any, schema: str) -> dict[str, Any] | None:
    """What tells this database from every other one, however it was reached."""

    if isinstance(connection, sqlite3.Connection):
        files = {name: file for _number, name, file in connection.execute("PRAGMA database_list")}
        path = os.path.realpath(files[schema])
        # Another file may have been put at the same path.
        info = os.stat(path)
        return {
            "kind": "sqlite",
            "file": path,
            "device": info.st_dev,
            "inode": info.st_ino,
            "schema": schema,
        }
    from psycopg import Error

    try:
        with connection.transaction():
            (found,) = scalars(
                connection,
                "SELECT ARRAY[system_identifier::text, oid::text, datname] FROM "
                "pg_control_system(), pg_database WHERE datname = current_database()",
            )
    except Error:
        return None  # The role may not read it, or the server has no such function.
    system, number, name = found
    return {
        "kind": "postgresql",
        "system": system,
        "database": number,
        "name": name,
        "schema": schema,
    }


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


def look_up(
    database: AppDatabase,
    run_id: str,
    waiting: Callable[[], None] | None,
    *,
    recorded: Mapping[str, Any] | None,
    vouched: bool = False,
    close_for: str | None = None,
) -> Found:
    """What the marker says about a run that wrote to the database `recorded`.

    A marker proves by itself that a run was kept. That it wasn't is only proven by the database
    it ran in (`same_database`), or by a person who says that this is it (`vouched`).
    `close_for`, a move's name, then writes that down.
    """

    schema = database.schema
    with database.transaction() as connection:
        # A server may still be committing after its client has lost it, and the marker is
        # invisible until then. The lock isn't free before that.
        _take_turn(connection, schema, waiting)
        identity = _identity(connection, schema)
        same = same_database(recorded, identity)
        mark = "?" if isinstance(connection, sqlite3.Connection) else "%s"
        has_table = _has_marker_table(connection, schema)
        # Only a run that finished has its row counts, and only one that didn't is `unfinished`.
        found = has_table and scalars(
            connection,
            "SELECT CASE WHEN unfinished IS NOT NULL THEN 'unknown' "
            "WHEN rows IS NULL THEN 'undone' ELSE 'kept' END "
            f"FROM {quoted(schema, DATA_MOVES)} WHERE run_id = {mark}",
            (run_id,),
        )
        # A server that was told to skip foreign keys can keep an unfinished one: unknown.
        outcome = MoveOutcome(found[0]) if found else MoveOutcome.UNDONE
        if outcome is MoveOutcome.UNDONE and same is not SameDatabase.SAME and not vouched:
            return Found(MoveOutcome.UNKNOWN, identity, same)
        if not found and close_for is not None:
            if not has_table:
                _create_marker_table(connection, schema)
            _insert_marker(connection, schema, run_id, close_for, "NULL")
    return Found(outcome, identity, same)


def _said(error: BaseException) -> str:
    """The error in words. A driver's error loses the parts in which it quotes rows."""

    said = str(error)
    # SQLAlchemy's error holds the statement with its parameters, and the driver's error.
    driver = getattr(error, "orig", None) or error
    if isinstance(driver, sqlite3.Error):
        said = str(driver)
    diag = getattr(driver, "diag", None)
    if primary := getattr(diag, "message_primary", None):
        # 22: a value that doesn't fit, which the message ends with.
        ends_with_value = str(getattr(diag, "sqlstate", "")).startswith("22")
        said = primary.partition(': "')[0] if ends_with_value else primary
    return " ".join([f"{type(error).__name__}: {said}", *getattr(error, "__notes__", ())])
