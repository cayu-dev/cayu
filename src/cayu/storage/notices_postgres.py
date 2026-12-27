"""PostgreSQL store for application notices."""

from __future__ import annotations

import json
from datetime import datetime

from psycopg.rows import tuple_row

from cayu._notice_details import only_settled, settled_details
from cayu._notice_questions import STORED_DEADLINE
from cayu.notices import (
    Notice,
    NoticeChange,
    NoticeStatus,
    NoticeStore,
    notice_key,
    stored_notice_details,
    with_notice_details,
)
from cayu.storage._notice_schema import (
    EARLIER_NOTICES_TABLE,
    NOTICE_ERASURE_REVISION,
    NOTICES_TABLE,
    SELECT_HIGHEST_ERASED,
    keep_replaced_notice_sql,
)
from cayu.storage._postgres_base import _PostgresStoreBase

_SELECT = f"SELECT notice_json, text_audience, details_json FROM {NOTICES_TABLE}"
_SELECT_EARLIER = (
    f"SELECT notice_json, text_audience, details_json, replaced_at FROM {EARLIER_NOTICES_TABLE}"
)
_KEEP_REPLACED = keep_replaced_notice_sql("(notice_json::json ->> 'occurrence')::bigint", "%s")
#: One change of a key at a time, also of one not written yet.
_LOCK_KEY = "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))"


def _notice(row: tuple) -> Notice:
    """A stored notice, with the audience of its text and its details kept beside the record."""

    notice = with_notice_details(Notice.model_validate_json(row[0]), row[2])
    return notice if row[1] is None else notice.model_copy(update={"text_audience": row[1]})


def _earlier_notice(row: tuple) -> Notice:
    return _notice(row).model_copy(update={"replaced_at": datetime.fromisoformat(row[3])})


class PostgresNoticeStore(_PostgresStoreBase, NoticeStore):
    """Notices shared by worker processes on PostgreSQL.

    The table joins Cayu's shared revision history; the default ``schema_mode`` is
    ``VALIDATE`` and ``cayu storage migrate`` creates or upgrades it.
    """

    keeps_details = True
    keeps_earlier = True
    _min_required_revision = NOTICE_ERASURE_REVISION
    # Read-only runs each operation in a READ ONLY transaction, so a write fails there.
    _supports_read_only = True

    async def get_notice(self, key: str) -> Notice | None:
        key = notice_key(key)
        async with self._ready_connection() as conn, conn.cursor(row_factory=tuple_row) as cur:
            await cur.execute(f"{_SELECT} WHERE notice_key = %s", (key,))
            row = await cur.fetchone()
            await conn.commit()
        return None if row is None else _notice(row)

    async def _list(
        self, statuses: tuple[NoticeStatus, ...], after: str | None, limit: int
    ) -> list[Notice]:
        async with self._ready_connection() as conn, conn.cursor(row_factory=tuple_row) as cur:
            await cur.execute(
                f"{_SELECT} WHERE status = ANY(%s) AND notice_key > %s "
                "ORDER BY notice_key LIMIT %s",
                (list(statuses), "" if after is None else after, limit),
            )
            rows = await cur.fetchall()
            await conn.commit()
        return [_notice(row) for row in rows]

    async def _list_role(
        self, role: str, statuses: tuple[NoticeStatus, ...], after: str | None, limit: int
    ) -> list[Notice]:
        async with self._ready_connection() as conn, conn.cursor(row_factory=tuple_row) as cur:
            await cur.execute(
                f"{_SELECT} WHERE role = %s AND status = ANY(%s) AND notice_key > %s "
                "ORDER BY notice_key LIMIT %s",
                (role, list(statuses), "" if after is None else after, limit),
            )
            rows = await cur.fetchall()
            await conn.commit()
        return [_notice(row) for row in rows]

    async def _list_prefixed(
        self,
        ranges: tuple[tuple[str, str], ...],
        statuses: tuple[NoticeStatus, ...],
        after: str | None,
        limit: int,
    ) -> list[Notice]:
        within = " OR ".join("(notice_key > %s AND notice_key < %s)" for _ in ranges)
        bounds = tuple(bound for pair in ranges for bound in pair)
        async with self._ready_connection() as conn, conn.cursor(row_factory=tuple_row) as cur:
            await cur.execute(
                f"{_SELECT} WHERE status = ANY(%s) AND notice_key > %s AND ({within}) "
                "ORDER BY notice_key LIMIT %s",
                (list(statuses), "" if after is None else after, *bounds, limit),
            )
            rows = await cur.fetchall()
            await conn.commit()
        return [_notice(row) for row in rows]

    async def _count(self, statuses: tuple[NoticeStatus, ...]) -> int:
        async with self._ready_connection() as conn, conn.cursor(row_factory=tuple_row) as cur:
            await cur.execute(
                f"SELECT COUNT(*) FROM {NOTICES_TABLE} WHERE status = ANY(%s)", (list(statuses),)
            )
            row = await cur.fetchone()
            await conn.commit()
        assert row is not None
        return int(row[0])

    async def _open_with_deadline(self) -> list[Notice]:
        async with self._ready_connection() as conn, conn.cursor(row_factory=tuple_row) as cur:
            await cur.execute(
                f"{_SELECT} WHERE status = 'open' AND details_json LIKE %s", (STORED_DEADLINE,)
            )
            rows = await cur.fetchall()
            await conn.commit()
        return [_notice(row) for row in rows]

    async def _earlier(self, key: str, before: int | None, limit: int) -> list[Notice]:
        async with self._ready_connection() as conn, conn.cursor(row_factory=tuple_row) as cur:
            await cur.execute(
                f"{_SELECT_EARLIER} WHERE notice_key = %s "
                "AND (%s::bigint IS NULL OR occurrence < %s::bigint) "
                "ORDER BY occurrence DESC LIMIT %s",
                (key, before, before, limit),
            )
            rows = await cur.fetchall()
            await conn.commit()
        return [_earlier_notice(row) for row in rows]

    async def _change(self, key: str, change: NoticeChange) -> Notice | None:
        async with self._ready_connection() as conn:
            try:
                async with conn.cursor(row_factory=tuple_row) as cur:
                    # Lock the row, or the key of one not written yet, for this change.
                    await cur.execute(_LOCK_KEY, (f"{NOTICES_TABLE}:{key}",))
                    await cur.execute(f"{_SELECT} WHERE notice_key = %s", (key,))
                    row = await cur.fetchone()
                    current = None if row is None else _notice(row)
                    erased = None
                    if current is None:
                        await cur.execute(SELECT_HIGHEST_ERASED)
                        erased = await cur.fetchone()
                    changed = change(current, 1 if erased is None else erased[0] + 1)
                    if changed is not None:
                        if current is not None and changed.occurrence > current.occurrence:
                            await cur.execute(_KEEP_REPLACED, (changed.raised_at.isoformat(), key))
                        settled = only_settled(current, changed)
                        await cur.execute(
                            f"INSERT INTO {NOTICES_TABLE} "
                            "(notice_key, status, notice_json, text_audience, role, details_json) "
                            "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (notice_key) DO UPDATE SET "
                            "status = EXCLUDED.status, notice_json = EXCLUDED.notice_json, "
                            "text_audience = EXCLUDED.text_audience, "
                            f"role = CASE WHEN %s THEN {NOTICES_TABLE}.role ELSE EXCLUDED.role END, "
                            "details_json = EXCLUDED.details_json",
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
                await conn.commit()
            except BaseException:
                await conn.rollback()
                raise
        return current if changed is None else changed

    async def delete_notice(self, key: str) -> bool:
        key = notice_key(key)
        async with self._ready_connection() as conn, conn.cursor() as cur:
            # A change that has read the notice would write it back after the deletion.
            await cur.execute(_LOCK_KEY, (f"{NOTICES_TABLE}:{key}",))
            await cur.execute(
                f"DELETE FROM {NOTICES_TABLE} WHERE notice_key = %s RETURNING notice_json", (key,)
            )
            row = await cur.fetchone()
            if row is not None:
                await cur.execute(
                    f"DELETE FROM {EARLIER_NOTICES_TABLE} WHERE notice_key = %s", (key,)
                )
                await cur.execute(
                    "INSERT INTO cayu_notice_erasures (id, highest_occurrence) VALUES (1, %s) "
                    "ON CONFLICT (id) DO UPDATE SET highest_occurrence = GREATEST("
                    "cayu_notice_erasures.highest_occurrence, EXCLUDED.highest_occurrence)",
                    (json.loads(row[0])["occurrence"],),
                )
            await conn.commit()
        return row is not None


__all__ = ["PostgresNoticeStore"]
