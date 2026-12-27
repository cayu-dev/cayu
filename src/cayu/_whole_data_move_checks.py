"""What a whole data move looks at before its first write, because no rollback takes it back."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

from cayu.app_database._names import checked_name, quoted
from cayu.app_database.errors import AppDatabaseError
from cayu.app_database.revisions import scalars

_WRITES = {sqlite3.SQLITE_DELETE, sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE}
# The listed tables with all their partitions and the tables that inherit from them, which a
# DELETE reaches. A reference to a table above them is there too: PostgreSQL keeps a constraint
# for each partition of the table that a foreign key names. In `updated` a foreign key to one of
# them sets its columns to NULL or their default.
_FAMILY = """WITH RECURSIVE listed AS (SELECT unnest(%s::regclass[])::oid AS oid),
down AS (SELECT oid FROM listed UNION
    SELECT inhrelid FROM pg_inherits JOIN down ON inhparent = down.oid),
updated AS (SELECT conrelid AS oid FROM pg_constraint WHERE contype = 'f'
    AND confrelid IN (SELECT oid FROM down) AND confdeltype IN ('n', 'd'))
"""


class Numbering(NamedTuple):
    """A sequence that a column's default takes its value from."""

    column: str
    is_number: bool
    sequence: str
    step: int


def numberings(connection: Any, schema: str, table: str) -> list[Numbering]:
    """The sequences of `table`'s defaults on PostgreSQL. One that hands out blocks is refused."""

    name = quoted(checked_name(schema, "schema"), checked_name(table, "a table's name"))
    found = scalars(
        connection,
        "SELECT DISTINCT ARRAY[quote_ident(attname), (typcategory = 'N')::text, "
        "seqrelid::regclass::text, seqincrement::text, seqcache::text] "
        "FROM pg_attribute JOIN pg_type ON pg_type.oid = atttypid "
        "LEFT JOIN pg_attrdef ON adrelid = attrelid AND adnum = attnum "
        "JOIN pg_depend ON (classid = 'pg_attrdef'::regclass AND objid = pg_attrdef.oid "
        "AND refclassid = 'pg_class'::regclass) OR (classid = 'pg_class'::regclass "
        "AND deptype = 'i' AND refobjid = attrelid AND refobjsubid = attnum) "
        "JOIN pg_sequence ON seqrelid = "
        "CASE WHEN classid = 'pg_attrdef'::regclass THEN refobjid ELSE objid END "
        "WHERE attrelid = %s::regclass",
        (name,),
    )
    for column, _is_number, sequence, _step, cache in found:
        if int(cache) > 1:
            raise AppDatabaseError(
                f"Sequence {sequence} of {table}.{column} hands out {cache} numbers at a time, so "
                "a server's connection may hold some that the copied rows then use. Run ALTER "
                f"SEQUENCE {sequence} CACHE 1 first. Connections that are open keep the numbers "
                "they hold until they reconnect, so restart the servers after it."
            )
    return [
        Numbering(column, is_number == "true", sequence, int(step))
        for column, is_number, sequence, step, _cache in found
    ]


def hold_numbering(
    connection: Any, schema: str, tables: Sequence[str], waiting: Callable[[], None] | None
) -> None:
    """Make the numbers that `tables`' defaults take part of the PostgreSQL transaction.

    `nextval` isn't rolled back. But an ALTER SEQUENCE that rewrites the sequence is, with all
    that was taken from it since, and until then nobody else takes a number.
    """

    sequences = sorted(
        {found.sequence for table in tables for found in numberings(connection, schema, table)}
    )
    if waiting is not None and scalars(
        connection,
        "SELECT 1 FROM pg_locks WHERE relation = ANY(%s::regclass[]::oid[]) "
        "AND database = (SELECT oid FROM pg_database WHERE datname = current_database()) "
        "AND mode <> 'AccessShareLock' AND pid <> pg_backend_pid() LIMIT 1",
        (sequences,),
    ):
        waiting()
    for sequence in sequences:
        file = scalars(connection, "SELECT pg_relation_filenode(%s::regclass)", (sequence,))
        # The value it has: `numberings` refused every other one.
        connection.execute(f"ALTER SEQUENCE {sequence} CACHE 1")
        if scalars(connection, "SELECT pg_relation_filenode(%s::regclass)", (sequence,)) == file:
            raise AppDatabaseError(
                f"This server didn't rewrite sequence {sequence}, so the numbers that a copy takes "
                "from it could not be given back."
            )


def refuse_other_kinds(connection: Any, schema: str, tables: Sequence[str]) -> None:
    """Refuse a view, and a table whose rows are kept somewhere else than in this database."""

    if isinstance(connection, sqlite3.Connection):
        found = {
            row[0].lower(): row[1] == "table" and not re.match(r"(?i)\s*create\s+virtual", row[2])
            for row in connection.execute(
                f"SELECT name, type, sql FROM {quoted(schema)}.sqlite_master "
                "WHERE type IN ('table', 'view')"
            )
        }
        others = [table for table in tables if not found.get(table.lower())]
    else:
        others = scalars(
            connection,
            _FAMILY + "SELECT oid::regclass::text FROM down JOIN pg_class USING (oid) "
            "WHERE relkind NOT IN ('r', 'p')",
            ([quoted(schema, table) for table in tables],),
        )
    if others:
        raise AppDatabaseError(
            f"A move fills ordinary tables. These are views, or virtual or foreign tables: "
            f"{', '.join(sorted(others))}."
        )


def refuse_wider_delete(connection: Any, schema: str, tables: Sequence[str]) -> None:
    """Refuse when deleting the rows of `tables` would change, or may change, other tables."""

    if isinstance(connection, sqlite3.Connection):
        others, unknown = _reached_on_sqlite(connection, schema, tables), []
    else:
        names = [quoted(schema, table) for table in tables]
        others = scalars(
            connection,
            _FAMILY + "SELECT oid::regclass::text FROM down JOIN pg_class USING (oid) "
            "WHERE NOT relispartition AND oid NOT IN (SELECT oid FROM listed) UNION "
            "SELECT conrelid::regclass::text FROM pg_constraint WHERE contype = 'f' "
            "AND confrelid IN (SELECT oid FROM down) "
            "AND conrelid NOT IN (SELECT oid FROM down)",
            (names,),
        )
        # 8 and 16 are the bits of a trigger for DELETE and UPDATE, '4' and '2' such rules.
        unknown = scalars(
            connection,
            _FAMILY + "SELECT format('trigger %%I on %%s', tgname, tgrelid::regclass) "
            "FROM pg_trigger WHERE tgrelid IN (SELECT oid FROM down) AND NOT tgisinternal "
            "AND tgenabled <> 'D' AND (tgtype & 8 <> 0 OR tgtype & 16 <> 0 "
            "AND tgrelid IN (SELECT oid FROM updated)) UNION "
            "SELECT format('rule %%I on %%s', rulename, ev_class::regclass) FROM pg_rewrite "
            "WHERE ev_class IN (SELECT oid FROM down) AND ev_enabled <> 'D' "
            "AND (ev_type = '4' OR ev_type = '2' AND ev_class IN (SELECT oid FROM updated))",
            (names,),
        )
    if others:
        raise AppDatabaseError(
            f"These tables depend on the ones to replace: {', '.join(sorted(others))}. Add them "
            "to the move's tables, or remove the reference or the trigger."
        )
    if unknown:
        raise AppDatabaseError(
            f"These may change other tables when rows are deleted: {', '.join(sorted(unknown))}. "
            "Disable them for the move, or delete the rows yourself and run without `replace`."
        )


def _reached_on_sqlite(
    connection: sqlite3.Connection, schema: str, tables: Sequence[str]
) -> list[str]:
    listed = {table.lower() for table in tables}
    reached: set[str] = set()

    def note(action: int, table: str | None, *_where: Any) -> int:
        if action in _WRITES and table is not None:
            reached.add(table)
        return sqlite3.SQLITE_OK

    # SQLite names every table that a statement writes to, through triggers and foreign keys
    # too, while it prepares it. EXPLAIN runs nothing.
    connection.set_authorizer(note)
    try:
        for table in tables:
            connection.execute(f"EXPLAIN DELETE FROM {quoted(schema, table)}").fetchall()
    finally:
        connection.set_authorizer(None)
    # A foreign key without an action writes nothing: its rows would be left without a parent.
    for table in scalars(
        connection, f"SELECT name FROM {quoted(schema)}.sqlite_master WHERE type = 'table'"
    ):
        keys = connection.execute("SELECT * FROM pragma_foreign_key_list(?, ?)", (table, schema))
        if any(key[2].lower() in listed for key in keys.fetchall()):
            reached.add(table)
    return [table for table in reached if table.lower() not in listed]
