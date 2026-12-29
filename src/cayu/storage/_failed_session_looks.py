"""Which failed sessions a sweep still has to look at, in each session store.

``_failed_session_look_schema`` says what the mark on a session's row means.
"""

from __future__ import annotations

import secrets
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, NamedTuple

from cayu.sessions import _page_reads as page_reads
from cayu.sessions.queries import SessionQuery, copy_session_query
from cayu.sessions.records import Session, SessionStatus
from cayu.storage import _session_store_sql as session_store_sql
from cayu.storage._failed_session_look_schema import (
    FAILED_SESSION_LOOK_INDEX,
    FAILED_STATUS_SQL,
)

if TYPE_CHECKING:
    from cayu.sessions.queries import SessionListResult


class FailedSessionLooks(NamedTuple):
    """A page of failed sessions to look at, in the query's order."""

    sessions: list[Session]
    #: By session ID. One without a stamp changed since it was listed, or is being changed: it
    #: can't be settled, and is listed again.
    stamps: dict[str, int]
    next_cursor: str | None


def _new_stamp() -> int:
    return -1 - secrets.randbelow(2**62)


def _of_failed(query: SessionQuery) -> SessionQuery:
    return copy_session_query(query).model_copy(update={"status": SessionStatus.FAILED})


def _to_look_at(
    dialect: session_store_sql.SessionStoreSqlDialect,
    marker: str,
    *,
    rules: int,
    seen_since: datetime | None,
) -> session_store_sql.SqlClause:
    # Both databases use the partial index only for the literal status.
    sql = f"cayu_sessions.{FAILED_STATUS_SQL} AND cayu_sessions.failure_look < {marker}"
    if seen_since is None:
        return session_store_sql.SqlClause(sql, (rules,))
    return session_store_sql.SqlClause(
        f"{sql} AND (cayu_sessions.failure_look >= 0 OR cayu_sessions.updated_at >= {marker})",
        (rules, dialect.datetime_param(seen_since)),
    )


def _as_listed(sessions: Sequence[Session], rows: Sequence[Any]) -> dict[str, int]:
    """The marks of the sessions that are still as they were listed."""

    listed = {session.id: (session.instance_id, session.run_epoch) for session in sessions}
    return {row[0]: row[3] for row in rows if listed[row[0]] == (row[1], row[2])}


def _looks(page: SessionListResult, marks: Mapping[str, int]) -> FailedSessionLooks:
    stamps = {session_id: mark for session_id, mark in marks.items() if mark < 0}
    return FailedSessionLooks(page.sessions, stamps, page.next_cursor)


class MemoryFailedSessionLooksMixin:
    """No triggers here: a mark counts while its session has the records that it was made on."""

    _lock: Any
    _sessions: Any
    _checkpoints: Any
    _read_session_query_state: Any
    _failure_looks: dict[str, tuple[int, tuple[Any, ...], Any]]

    @staticmethod
    def _marked_as(session: Session) -> tuple[Any, ...]:
        return (session.instance_id, session.status, session.run_epoch)

    def _failure_look(self, session: Session) -> int:
        mark, marked_as, checkpoint = self._failure_looks.get(session.id, (0, (), None))
        # A write replaces the checkpoint and never changes it in place.
        unchanged = (
            marked_as == self._marked_as(session)
            and self._checkpoints.get(session.id) is checkpoint
        )
        return mark if unchanged else 0

    async def _look_at_failed_sessions(
        self, query: SessionQuery, *, rules: int, seen_since: datetime | None = None
    ) -> FailedSessionLooks | None:
        from cayu.sessions import _memory_session_queries as memory_session_queries

        if await page_reads.page_reads_are_bounded():
            return None

        def to_look_at(session: Session) -> bool:
            mark = self._failure_look(session)
            return mark < rules and (
                mark >= 0 or seen_since is None or session.updated_at >= seen_since
            )

        page = await memory_session_queries.list_sessions(
            self._read_session_query_state,
            _of_failed(query),
            checkpoint_marker=None,
            only=to_look_at,
        )
        stamp, marks = _new_stamp(), {}
        async with self._lock:
            for listed in page.sessions:
                session = self._sessions.get(listed.id)
                if session is None or self._marked_as(session) != self._marked_as(listed):
                    continue
                if (mark := self._failure_look(session)) >= 0:
                    mark = stamp
                    self._failure_looks[session.id] = (
                        mark,
                        self._marked_as(session),
                        self._checkpoints.get(session.id),
                    )
                marks[session.id] = mark
        return _looks(page, marks)

    async def _settle_failed_session_looks(self, stamps: Mapping[str, int], *, rules: int) -> None:
        async with self._lock:
            for session_id, stamp in stamps.items():
                session = self._sessions.get(session_id)
                if session is not None and self._failure_look(session) == stamp:
                    self._failure_looks[session_id] = (rules, *self._failure_looks[session_id][1:])


class SQLiteFailedSessionLooksMixin:
    _ownership_clock: Any
    _run_read: Any
    _run_write: Any

    async def _look_at_failed_sessions(
        self, query: SessionQuery, *, rules: int, seen_since: datetime | None = None
    ) -> FailedSessionLooks | None:
        from cayu.storage import _sqlite_session_queries as session_queries

        if await page_reads.page_reads_are_bounded():
            return None
        page = await session_queries.list_sessions(
            self._run_read,
            ownership_clock=self._ownership_clock,
            query=_of_failed(query),
            checkpoint_marker=None,
            extra_clause=_to_look_at(
                session_queries.SQL_DIALECT, "?", rules=rules, seen_since=seen_since
            ),
            index=FAILED_SESSION_LOOK_INDEX,
        )
        if not page.sessions:
            return _looks(page, {})
        ids = [session.id for session in page.sessions]
        among = f"id IN ({', '.join('?' * len(ids))}) AND {FAILED_STATUS_SQL}"

        def read(connection: Any) -> dict[str, int]:
            return _as_listed(
                page.sessions,
                connection.execute(
                    "SELECT id, instance_id, run_epoch, failure_look FROM cayu_sessions "
                    f"WHERE {among}",
                    ids,
                ).fetchall(),
            )

        marks = await self._run_read(read)
        if any(mark >= 0 for mark in marks.values()):
            await self._write_failure_looks(
                "UPDATE cayu_sessions SET failure_look = ? "
                f"WHERE {among} AND failure_look >= 0 AND failure_look < ?",
                [(_new_stamp(), *ids, rules)],
            )
            marks = await self._run_read(read)
        return _looks(page, marks)

    async def _settle_failed_session_looks(self, stamps: Mapping[str, int], *, rules: int) -> None:
        await self._write_failure_looks(
            "UPDATE cayu_sessions SET failure_look = ? WHERE id = ? AND failure_look = ?",
            [(rules, session_id, stamp) for session_id, stamp in stamps.items()],
        )

    async def _write_failure_looks(self, sql: str, rows: Sequence[tuple[Any, ...]]) -> None:
        def write(connection: Any) -> None:
            try:
                connection.execute("BEGIN IMMEDIATE")
                connection.executemany(sql, rows)
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

        await self._run_write(write)


class PostgresFailedSessionLooksMixin:
    _ready_connection: Any

    async def _look_at_failed_sessions(
        self, query: SessionQuery, *, rules: int, seen_since: datetime | None = None
    ) -> FailedSessionLooks | None:
        from cayu.storage import _postgres_session_queries as session_queries

        if await page_reads.page_reads_are_bounded():
            return None
        page = await session_queries.list_sessions(
            self._ready_connection,
            _of_failed(query),
            checkpoint_marker=None,
            extra_clause=_to_look_at(
                session_queries.SQL_DIALECT, "%s", rules=rules, seen_since=seen_since
            ),
        )
        if not page.sessions:
            return _looks(page, {})
        async with self._ready_connection() as conn, conn.cursor() as cur:
            # A locked row belongs to somebody who changes the session. Neither wait for them
            # nor stamp what they are about to replace, and leave a stamp from an earlier look
            # out too: whoever finishes that session would wait for the same lock. The lock
            # taken here goes with the commit, before anybody finishes a session.
            await cur.execute(
                "SELECT id, instance_id, run_epoch, failure_look FROM cayu_sessions "
                f"WHERE id = ANY(%s) AND {FAILED_STATUS_SQL} ORDER BY id FOR UPDATE SKIP LOCKED",
                ([session.id for session in page.sessions],),
            )
            marks = _as_listed(page.sessions, await cur.fetchall())
            unstamped = [session_id for session_id, mark in marks.items() if 0 <= mark < rules]
            if unstamped:
                stamp = _new_stamp()
                await cur.execute(
                    "UPDATE cayu_sessions SET failure_look = %s WHERE id = ANY(%s)",
                    (stamp, unstamped),
                )
                marks.update(dict.fromkeys(unstamped, stamp))
            await conn.commit()
        return _looks(page, marks)

    async def _settle_failed_session_looks(self, stamps: Mapping[str, int], *, rules: int) -> None:
        async with self._ready_connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "UPDATE cayu_sessions SET failure_look = %s WHERE id IN ("
                "SELECT id FROM cayu_sessions JOIN "
                "unnest(%s::text[], %s::bigint[]) AS look(session_id, stamp) "
                "ON id = session_id AND failure_look = stamp ORDER BY id "
                "FOR UPDATE OF cayu_sessions SKIP LOCKED)",
                (rules, list(stamps), list(stamps.values())),
            )
            await conn.commit()
