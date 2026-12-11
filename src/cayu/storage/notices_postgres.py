"""PostgreSQL store for application notices."""

from __future__ import annotations

from collections.abc import Callable

from psycopg.rows import tuple_row

from cayu.notices import Notice, NoticeStatus, NoticeStore, notice_key
from cayu.storage._notice_schema import NOTICE_TEXT_AUDIENCE_REVISION, NOTICES_TABLE
from cayu.storage._postgres_base import _PostgresStoreBase

_SELECT = f"SELECT notice_json, text_audience FROM {NOTICES_TABLE}"


def _notice(row: tuple) -> Notice:
    """A stored notice, with the audience of its text kept beside the record."""

    notice = Notice.model_validate_json(row[0])
    return notice if row[1] is None else notice.model_copy(update={"text_audience": row[1]})


class PostgresNoticeStore(_PostgresStoreBase, NoticeStore):
    """Notices shared by worker processes on PostgreSQL.

    The table joins Cayu's shared revision history; the default ``schema_mode`` is
    ``VALIDATE`` and ``cayu storage migrate`` creates or upgrades it.
    """

    _min_required_revision = NOTICE_TEXT_AUDIENCE_REVISION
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

    async def _change(
        self, key: str, change: Callable[[Notice | None], Notice | None]
    ) -> Notice | None:
        async with self._ready_connection() as conn:
            try:
                async with conn.cursor(row_factory=tuple_row) as cur:
                    # Lock the row, or the key of one not written yet, for this change.
                    await cur.execute(
                        "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                        (f"{NOTICES_TABLE}:{key}",),
                    )
                    await cur.execute(f"{_SELECT} WHERE notice_key = %s", (key,))
                    row = await cur.fetchone()
                    current = None if row is None else _notice(row)
                    changed = change(current)
                    if changed is not None:
                        await cur.execute(
                            f"INSERT INTO {NOTICES_TABLE} "
                            "(notice_key, status, notice_json, text_audience) "
                            "VALUES (%s, %s, %s, %s) ON CONFLICT (notice_key) DO UPDATE SET "
                            "status = EXCLUDED.status, notice_json = EXCLUDED.notice_json, "
                            "text_audience = EXCLUDED.text_audience",
                            (
                                key,
                                changed.status,
                                changed.model_dump_json(),
                                changed.text_audience,
                            ),
                        )
                await conn.commit()
            except BaseException:
                await conn.rollback()
                raise
        return current if changed is None else changed


__all__ = ["PostgresNoticeStore"]
