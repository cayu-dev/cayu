"""Which rows of a SQLite file have a foreign key that names no row, before and after a change."""

from __future__ import annotations

import sqlite3
from collections import Counter
from typing import Any, NamedTuple

from cayu.app_database._names import DATA_MOVES, quoted
from cayu.app_database.errors import AppDatabaseError


class Violation(NamedTuple):
    """One row and one of its foreign keys, by what a rebuilt table keeps.

    The row is known by its primary key, and by its row id only without one. SQLite numbers
    foreign keys by their place in the table, so one is known as it is declared: `parent_columns`
    is empty for `REFERENCES parent`, whether or not that table is there to name its key.
    """

    table: str
    row: tuple[tuple[str, Any], ...]
    key: tuple[tuple[str, Any], ...]
    parent: str
    parent_columns: tuple[str, ...]


def foreign_key_violations(connection: sqlite3.Connection, schema: str) -> Counter[Violation]:
    """Every violation in ``schema``. Without any it reads what SQLite's own check reads.

    The marker table of whole data moves isn't the application's, and a move keeps its own row
    broken on purpose until it ends, so it is left out.
    """

    broken = connection.execute(f"PRAGMA {quoted(schema)}.foreign_key_check")
    # Whether the table has row ids, by table and foreign key.
    found = {(row[0], row[3]): row[1] is not None for row in broken if row[0] != DATA_MOVES}
    violations: Counter[Violation] = Counter()
    for (table, number), has_row_ids in found.items():
        violations.update(_of_one_key(connection, schema, table, number, has_row_ids))
    return violations


def refuse_new_violations(
    connection: sqlite3.Connection, schema: str, before: Counter[Violation], what: str
) -> None:
    """Raise when a violation is there that ``before`` doesn't have. Fewer are fine."""

    after = foreign_key_violations(connection, schema)
    new = after - before
    if not new:
        return
    message = (
        f"{what} leaves rows whose foreign key names no row, and was undone. {_described(new)}."
    )
    gone = before - after
    if gone:
        message += (
            f" Before it there were others: {_described(gone)}. Whether these are the same rows "
            "under another name, key or value can't be told. Repair or delete the earlier ones "
            f"first, in a change of its own; PRAGMA {quoted(schema)}.foreign_key_check finds them."
        )
    raise AppDatabaseError(message)


def _described(violations: Counter[Violation]) -> str:
    """For each table and foreign key, how many rows and the first of them."""

    groups: dict[tuple[Any, ...], list[Violation]] = {}
    for violation in violations.elements():
        names = tuple(name for name, _ in violation.key)
        group = (violation.table, names, violation.parent, violation.parent_columns)
        groups.setdefault(group, []).append(violation)
    lines = []
    for (table, names, parent, targets), found in groups.items():
        target = f"{parent} ({', '.join(targets)})" if targets else parent
        first = ", ".join(f"{name}={value!r}" for name, value in (*found[0].row, *found[0].key))
        lines.append(f"{table}.{'+'.join(names)} to {target}: {len(found)}, the first with {first}")
    return "; ".join(lines)


def _of_one_key(
    connection: sqlite3.Connection, schema: str, table: str, number: int, has_row_ids: bool
) -> list[Violation]:
    parts = connection.execute(
        'SELECT "table", "from", "to" FROM pragma_foreign_key_list(?, ?) WHERE id = ? ORDER BY seq',
        (table, schema, number),
    ).fetchall()
    parent, columns = parts[0][0], [part[1] for part in parts]
    parent_keys, parent_names = _columns(connection, schema, parent)
    declared = [part[2] for part in parts if part[2] is not None]
    # Without named columns it refers to the parent's primary key.
    parent_columns = declared or parent_keys
    keys, names = _columns(connection, schema, table)
    child = f"{quoted(schema)}.{_quote(table)} AS child"
    # A column may have taken one of the names, or all of them.
    free = [name for name in ("rowid", "_rowid_", "oid") if name not in names]
    selected: list[str] = []
    row_ids: list[Any] = []
    if has_row_ids and free:
        row_id = free[0]
        selected.append(f"child.{row_id}")
        rows = (
            f"FROM pragma_foreign_key_check(?, ?) AS bad JOIN {child} ON child.{row_id} = bad.rowid"
        )
        where, parameters = "bad.fkid = ?", (table, schema, number)
    else:
        if has_row_ids:
            row_ids = sorted(
                row[0]
                for row in connection.execute(
                    "SELECT rowid FROM pragma_foreign_key_check(?, ?) WHERE fkid = ?",
                    (table, schema, number),
                )
            )
        # SQLite's check gives no way to the row. As there, the value takes the type of the parent's
        # column, which the plus allows, and is compared in that column's collation.
        selected.append("NULL")
        # Without an index a table is read in the order of its row ids.
        rows, parameters = f"FROM {child} NOT INDEXED", ()
        where = " AND ".join(f"child.{_quote(column)} IS NOT NULL" for column in columns)
        if parent_names:  # Without the parent every value names no row.
            matches = " AND ".join(
                f"parent.{_quote(theirs)} = +child.{_quote(ours)}"
                for ours, theirs in zip(columns, parent_columns, strict=True)
            )
            where += (
                f" AND NOT EXISTS (SELECT 1 FROM {quoted(schema)}.{_quote(parent)} AS parent "
                f"WHERE {matches})"
            )
    selected += [f"child.{_quote(column)}" for column in (*keys, *columns)]
    violations = []
    broken = connection.execute(
        f"SELECT {', '.join(selected)} {rows} WHERE {where}", parameters
    ).fetchall()
    for place, found in enumerate(broken):
        row_id_value, *values = tuple(found)
        if row_ids:
            row_id_value = row_ids[place]
        row = tuple(zip((key.lower() for key in keys), values, strict=False))
        if not row or any(value is None for _, value in row):  # SQLite takes NULL as a key.
            row = (*row, ("row id", row_id_value))
        violations.append(
            Violation(
                table.lower(),
                row,
                tuple(zip((c.lower() for c in columns), values[len(keys) :], strict=True)),
                parent.lower(),
                tuple(column.lower() for column in declared),
            )
        )
    return violations


def _columns(connection: sqlite3.Connection, schema: str, table: str) -> tuple[list[str], set[str]]:
    """The columns of the primary key in its order, and all names; nothing without the table."""

    found = connection.execute(
        "SELECT name, pk FROM pragma_table_xinfo(?, ?)", (table, schema)
    ).fetchall()
    keys = sorted((row for row in found if row[1]), key=lambda row: row[1])
    return [row[0] for row in keys], {row[0].lower() for row in found}


def _quote(name: str) -> str:
    # `quoted` is for names this package chose; a table may have any.
    return '"' + name.replace('"', '""') + '"'
