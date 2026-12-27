"""SQLite store for application notices."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TypeVar

from cayu._notice_details import only_settled, settled_details
from cayu._notice_questions import STORED_DEADLINE
from cayu.notices import (
    Notice,
    NoticeStatus,
    NoticeStore,
    notice_key,
    stored_notice_details,
    with_notice_details,
)
from cayu.storage import _sqlite_connection as sqlite_connection
from cayu.storage import _sqlite_support as sqlite_support
from cayu.storage import migrations as schema
from cayu.storage._notice_schema import (
    EARLIER_NOTICES_REVISION,
    EARLIER_NOTICES_TABLE,
    NOTICES_TABLE,
    keep_replaced_notice_sql,
)
from cayu.storage._phase_timing import TimedStoreLock
from cayu.storage._sqlite_connection import _run_off_thread_with_connection_ownership
from cayu.storage.targets import require_sqlite_store_allowed

_T = TypeVar("_T")
_SELECT = f"SELECT notice_json, text_audience, details_json FROM {NOTICES_TABLE}"
_SELECT_EARLIER = (
    f"SELECT notice_json, text_audience, details_json, replaced_at FROM {EARLIER_NOTICES_TABLE}"
)
_KEEP_REPLACED = keep_replaced_notice_sql("json_extract(notice_json, '$.occurrence')", "?")


def _notice(row: tuple) -> Notice:
    """A stored notice, with the audience of its text and its details kept beside the record."""

    notice = with_notice_details(Notice.model_validate_json(row[0]), row[2])
    return notice if row[1] is None else notice.model_copy(update={"text_audience": row[1]})


def _earlier_notice(row: tuple) -> Notice:
    return _notice(row).model_copy(update={"replaced_at": datetime.fromisoformat(row[3])})


class SQLiteNoticeStore(NoticeStore):
    """Notices on SQLite, sharing Cayu's schema revision history.

    Point it at the application's database file. Like the other SQLite stores,
    ``CREATE`` initializes an empty database and otherwise validates; an older
    database requires ``cayu storage migrate``.
    """

    keeps_details = True
    keeps_earlier = True

    def __init__(
        self,
        path: str | Path,
        *,
        schema_mode: schema.SchemaMode = schema.SchemaMode.CREATE,
        read_only: bool = False,
    ) -> None:
        """Open the notice store at ``path``. ``read_only=True`` opens an existing database
        for reading only, as ``cayu knowledge`` inspects it; it requires
        ``schema_mode=SchemaMode.VALIDATE``, and writes fail."""

        require_sqlite_store_allowed("SQLiteNoticeStore")
        if isinstance(path, Path):
            db_path = path
        elif type(path) is str and path.strip():
            db_path = Path(path)
        else:
            raise TypeError("SQLiteNoticeStore path must be a nonblank path.")
        if not isinstance(schema_mode, schema.SchemaMode):
            raise TypeError("schema_mode must be a SchemaMode.")
        if type(read_only) is not bool:
            raise TypeError("read_only must be a bool.")
        if read_only and schema_mode is not schema.SchemaMode.VALIDATE:
            raise ValueError("read_only SQLite stores require schema_mode=validate.")
        self.path = db_path
        self._lock = TimedStoreLock()
        self._closed = False
        if not read_only:
            self._connection = sqlite_connection.connect(db_path)
        elif sqlite_support.current_diagnostic_store_inspection() is not None:
            self._connection = sqlite_connection.connect_read_only_inspection(db_path)
        else:
            self._connection = sqlite_connection.connect(db_path, read_only=True)
        try:
            sqlite_support.reconcile_schema(
                self._connection, schema_mode, app_min_supported=EARLIER_NOTICES_REVISION
            )
        except BaseException:
            self._connection.close()
            raise

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await _run_off_thread_with_connection_ownership(
            self._lock, self._connection, lambda connection: connection.close()
        )

    async def _run(self, operation: Callable[[sqlite3.Connection], _T]) -> _T:
        if self._closed:
            raise RuntimeError("SQLiteNoticeStore is closed.")
        return await _run_off_thread_with_connection_ownership(
            self._lock, self._connection, operation
        )

    async def get_notice(self, key: str) -> Notice | None:
        key = notice_key(key)

        def load(connection: sqlite3.Connection) -> Notice | None:
            with sqlite_connection._transaction(connection, begin_immediate=False):
                row = connection.execute(
                    f"{_SELECT} WHERE notice_key = ?",
                    (key,),
                ).fetchone()
            return None if row is None else _notice(row)

        return await self._run(load)

    async def _list(
        self, statuses: tuple[NoticeStatus, ...], after: str | None, limit: int
    ) -> list[Notice]:
        marks = ", ".join("?" for _ in statuses)

        def load(connection: sqlite3.Connection) -> list[Notice]:
            with sqlite_connection._transaction(connection, begin_immediate=False):
                rows = connection.execute(
                    f"{_SELECT} WHERE status IN ({marks}) "
                    "AND notice_key > ? ORDER BY notice_key LIMIT ?",
                    (*statuses, "" if after is None else after, limit),
                ).fetchall()
            return [_notice(row) for row in rows]

        return await self._run(load)

    async def _list_role(
        self, role: str, statuses: tuple[NoticeStatus, ...], after: str | None, limit: int
    ) -> list[Notice]:
        marks = ", ".join("?" for _ in statuses)

        def load(connection: sqlite3.Connection) -> list[Notice]:
            with sqlite_connection._transaction(connection, begin_immediate=False):
                rows = connection.execute(
                    f"{_SELECT} WHERE role = ? AND status IN ({marks}) "
                    "AND notice_key > ? ORDER BY notice_key LIMIT ?",
                    (role, *statuses, "" if after is None else after, limit),
                ).fetchall()
            return [_notice(row) for row in rows]

        return await self._run(load)

    async def _list_prefixed(
        self,
        ranges: tuple[tuple[str, str], ...],
        statuses: tuple[NoticeStatus, ...],
        after: str | None,
        limit: int,
    ) -> list[Notice]:
        marks = ", ".join("?" for _ in statuses)
        within = " OR ".join("(notice_key > ? AND notice_key < ?)" for _ in ranges)
        bounds = tuple(bound for pair in ranges for bound in pair)

        def load(connection: sqlite3.Connection) -> list[Notice]:
            with sqlite_connection._transaction(connection, begin_immediate=False):
                rows = connection.execute(
                    f"{_SELECT} WHERE status IN ({marks}) "
                    f"AND notice_key > ? AND ({within}) ORDER BY notice_key LIMIT ?",
                    (*statuses, "" if after is None else after, *bounds, limit),
                ).fetchall()
            return [_notice(row) for row in rows]

        return await self._run(load)

    async def _count(self, statuses: tuple[NoticeStatus, ...]) -> int:
        marks = ", ".join("?" for _ in statuses)

        def count(connection: sqlite3.Connection) -> int:
            with sqlite_connection._transaction(connection, begin_immediate=False):
                row = connection.execute(
                    f"SELECT COUNT(*) FROM {NOTICES_TABLE} WHERE status IN ({marks})", statuses
                ).fetchone()
            return int(row[0])

        return await self._run(count)

    async def _open_with_deadline(self) -> list[Notice]:
        def load(connection: sqlite3.Connection) -> list[Notice]:
            with sqlite_connection._transaction(connection, begin_immediate=False):
                rows = connection.execute(
                    f"{_SELECT} WHERE status = 'open' AND details_json LIKE ?",
                    (STORED_DEADLINE,),
                ).fetchall()
            return [_notice(row) for row in rows]

        return await self._run(load)

    async def _earlier(self, key: str, before: int | None, limit: int) -> list[Notice]:
        def load(connection: sqlite3.Connection) -> list[Notice]:
            with sqlite_connection._transaction(connection, begin_immediate=False):
                rows = connection.execute(
                    f"{_SELECT_EARLIER} WHERE notice_key = ? AND (? IS NULL OR occurrence < ?) "
                    "ORDER BY occurrence DESC LIMIT ?",
                    (key, before, before, limit),
                ).fetchall()
            return [_earlier_notice(row) for row in rows]

        return await self._run(load)

    async def _change(
        self, key: str, change: Callable[[Notice | None], Notice | None]
    ) -> Notice | None:
        def write(connection: sqlite3.Connection) -> Notice | None:
            with sqlite_connection._transaction(connection):
                row = connection.execute(
                    f"{_SELECT} WHERE notice_key = ?",
                    (key,),
                ).fetchone()
                current = None if row is None else _notice(row)
                changed = change(current)
                if changed is None:
                    return current
                if current is not None and changed.occurrence > current.occurrence:
                    connection.execute(_KEEP_REPLACED, (changed.raised_at.isoformat(), key))
                settled = only_settled(current, changed)
                connection.execute(
                    f"INSERT INTO {NOTICES_TABLE} "
                    "(notice_key, status, notice_json, text_audience, role, details_json) "
                    "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (notice_key) DO UPDATE SET "
                    "status = excluded.status, notice_json = excluded.notice_json, "
                    "text_audience = excluded.text_audience, "
                    f"role = CASE WHEN ? THEN {NOTICES_TABLE}.role ELSE excluded.role END, "
                    "details_json = excluded.details_json",
                    (
                        key,
                        changed.status,
                        changed.model_dump_json(),
                        changed.text_audience,
                        changed.role,
                        settled_details(row[2], changed)
                        if settled and row is not None
                        else stored_notice_details(changed),
                        settled,
                    ),
                )
            return changed

        return await self._run(write)


__all__ = ["SQLiteNoticeStore"]
