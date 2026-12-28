"""Durable PostgreSQL event-watcher claims, settlements and dead letters."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from typing import Any

from cayu._validation import require_durable_clean_nonblank as require_clean_nonblank
from cayu.observability.watchers import (
    EventWatcherClaim,
    EventWatcherDeadLetter,
    EventWatcherDelivery,
    EventWatcherDeliveryStatus,
    EventWatcherQuery,
    EventWatcherSettlement,
    EventWatcherSettleReason,
    EventWatcherState,
    EventWatcherStore,
    EventWatcherTransition,
    claim_event_watcher_transition,
    copy_event_watcher_claim,
    copy_event_watcher_record,
    dump_event_watcher_queries,
    forget_event_watcher_query,
    load_event_watcher_queries,
    refuse_to_forget_a_delivery,
    renew_event_watcher_transition,
    replay_event_watcher_settlement,
    settle_event_watcher_transition,
    settle_pending_event_transition,
    with_event_watcher_query,
)
from cayu.observability.watchers import _clean_error as clean_watcher_error
from cayu.observability.watchers import _validate_max_attempts as validate_watcher_max_attempts
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.records import EventRecord
from cayu.storage import _postgres_base as postgres_base
from cayu.storage import _postgres_support as pg_support
from cayu.storage._event_watcher_schema import EVENT_WATCHER_QUERY_REVISION
from cayu.storage._phase_timing import PostgresTimingScope
from cayu.storage._postgres_unreturned_claims import limit_row_lock_wait


@dataclass(frozen=True)
class _CommittingClaim:
    """A claim and the watcher's state that it replaces."""

    before: EventWatcherState
    claim: EventWatcherClaim


class PostgresEventWatcherStore(postgres_base._PostgresStoreBase, EventWatcherStore):
    """Postgres-backed durable watcher state for hosted multi-worker apps."""

    async def load_state(self, watcher_name: str) -> EventWatcherState:
        watcher_name = require_clean_nonblank(watcher_name, "watcher_name")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT
                    watcher_name,
                    cursor_sequence,
                    pending_event_id,
                    pending_event_sequence,
                    pending_attempt,
                    pending_claim_id,
                    delivery_status,
                    lease_expires_at,
                    last_error,
                    dead_lettered_count,
                    updated_at,
                    queries_json
                FROM cayu_event_watcher_state
                WHERE watcher_name = %s
                """,
                (watcher_name,),
            )
            row = await cur.fetchone()
            if row is None:
                return EventWatcherState(watcher_name=watcher_name)
            return _event_watcher_state_from_row(row)

    async def register_watcher(self, watcher_name: str, query: EventQuery) -> None:
        watcher_name = require_clean_nonblank(watcher_name, "watcher_name")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            now = await self._watcher_database_now(cur)
            state = await self._load_watcher_state_for_update(cur, watcher_name, now=now)
            queries = with_event_watcher_query(state.queries, query, now=now)
            if queries is not None:
                await cur.execute(
                    "UPDATE cayu_event_watcher_state SET queries_json = %s WHERE watcher_name = %s",
                    (dump_event_watcher_queries(queries), watcher_name),
                )
            await conn.commit()

    async def list_watchers(self) -> list[EventWatcherState]:
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT
                    watcher_name,
                    cursor_sequence,
                    pending_event_id,
                    pending_event_sequence,
                    pending_attempt,
                    pending_claim_id,
                    delivery_status,
                    lease_expires_at,
                    last_error,
                    dead_lettered_count,
                    updated_at,
                    queries_json
                FROM cayu_event_watcher_state
                ORDER BY watcher_name COLLATE "C"
                """
            )
            return [_event_watcher_state_from_row(row) for row in await cur.fetchall()]

    async def forget_watcher(self, watcher_name: str) -> bool:
        watcher_name = require_clean_nonblank(watcher_name, "watcher_name")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT delivery_status, lease_expires_at
                FROM cayu_event_watcher_state
                WHERE watcher_name = %s
                FOR UPDATE
                """,
                (watcher_name,),
            )
            row = await cur.fetchone()
            if row is None:
                return False
            refuse_to_forget_a_delivery(
                EventWatcherState(
                    watcher_name=watcher_name,
                    delivery_status=None if row[0] is None else EventWatcherDeliveryStatus(row[0]),
                    lease_expires_at=pg_support.to_utc_optional(row[1]),
                ),
                now=await self._watcher_database_now(cur),
            )
            await cur.execute(
                "DELETE FROM cayu_event_watcher_settlements WHERE watcher_name = %s",
                (watcher_name,),
            )
            await cur.execute(
                "DELETE FROM cayu_event_watcher_dead_letters WHERE watcher_name = %s",
                (watcher_name,),
            )
            await cur.execute(
                "DELETE FROM cayu_event_watcher_state WHERE watcher_name = %s", (watcher_name,)
            )
            await conn.commit()
            return True

    async def forget_watcher_query(
        self, watcher_name: str, query_id: str, *, confirm: str | None = None
    ) -> EventWatcherQuery | None:
        watcher_name = require_clean_nonblank(watcher_name, "watcher_name")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT delivery_status, lease_expires_at, queries_json
                FROM cayu_event_watcher_state
                WHERE watcher_name = %s
                FOR UPDATE
                """,
                (watcher_name,),
            )
            row = await cur.fetchone()
            if row is None:
                return None
            found = forget_event_watcher_query(
                EventWatcherState(
                    watcher_name=watcher_name,
                    delivery_status=None if row[0] is None else EventWatcherDeliveryStatus(row[0]),
                    lease_expires_at=pg_support.to_utc_optional(row[1]),
                    queries=load_event_watcher_queries(row[2]),
                ),
                query_id,
                confirm=confirm,
                now=await self._watcher_database_now(cur),
            )
            if found is None:
                return None
            await cur.execute(
                "UPDATE cayu_event_watcher_state SET queries_json = %s WHERE watcher_name = %s",
                (dump_event_watcher_queries(found[0]), watcher_name),
            )
            await conn.commit()
            return found[1]

    _min_required_revision = EVENT_WATCHER_QUERY_REVISION

    @staticmethod
    async def _watcher_database_now(cur: Any) -> datetime:
        await cur.execute("SELECT clock_timestamp()")
        row = await cur.fetchone()
        if row is None:
            raise RuntimeError("PostgreSQL did not return authoritative watcher time.")
        return pg_support.to_utc(row[0])

    async def claim_event(
        self,
        *,
        watcher_name: str,
        record: EventRecord,
        lease_seconds: float,
        max_attempts: int = 3,
        read_after: int = 0,
        releases: int | None = None,
    ) -> EventWatcherClaim | EventWatcherDelivery | None:
        watcher_name = require_clean_nonblank(watcher_name, "watcher_name")
        record = copy_event_watcher_record(record)
        max_attempts = validate_watcher_max_attempts(max_attempts)
        async with self._give_backs.claims(self._give_back_unreturned_claim) as committing:
            transition = await self._transition(
                watcher_name,
                lambda state, now, settled: claim_event_watcher_transition(
                    state,
                    record,
                    now=now,
                    lease_seconds=lease_seconds,
                    max_attempts=max_attempts,
                    read_after=read_after,
                    releases=releases,
                    settled=settled,
                ),
                sequence=record.sequence,
                committing=committing,
            )
        return transition.outcome

    async def _give_back_unreturned_claim(self, lost: _CommittingClaim) -> None:
        await self._give_backs.give_back(partial(self._undo_claim, lost))

    async def _undo_claim(self, lost: _CommittingClaim, *, wait: bool) -> bool:
        """Put back what the claim replaced, so that its attempt doesn't count.

        Attempts are limited, and no handler ran for this one. Another claim, or a watcher
        that was forgotten, stays as it is. ``limit_row_lock_wait`` says why the row is
        locked first. Return ``False`` if it stayed locked.
        """

        from psycopg.errors import LockNotAvailable

        claim, before = lost.claim, lost.before
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            await limit_row_lock_wait(conn, claim.lease_expires_at, wait=wait)
            try:
                # A watcher's first claim also inserts its row. Inserting it here waits for that.
                state = await self._load_watcher_state_for_update(
                    cur, claim.watcher_name, now=await self._watcher_database_now(cur)
                )
            except LockNotAvailable:
                await conn.rollback()
                return False
            if state.pending_claim_id != claim.claim_id:
                await conn.rollback()
                return True
            await self._upsert_watcher_state(
                cur,
                state.model_copy(
                    update={
                        "pending_event_id": before.pending_event_id,
                        "pending_event_sequence": before.pending_event_sequence,
                        "pending_attempt": before.pending_attempt,
                        "pending_claim_id": before.pending_claim_id,
                        "delivery_status": before.delivery_status,
                        "lease_expires_at": before.lease_expires_at,
                        "last_error": before.last_error,
                        "updated_at": max(await self._watcher_database_now(cur), state.updated_at),
                    }
                ),
            )
            await conn.commit()
        return True

    async def settle_pending_event(
        self,
        watcher_name: str,
        *,
        event_id: str,
        event_sequence: int,
        reason: EventWatcherSettleReason,
        untouched_seconds: float = 0,
        move_cursor: bool = False,
    ) -> EventWatcherDelivery | None:
        watcher_name = require_clean_nonblank(watcher_name, "watcher_name")
        transition = await self._transition(
            watcher_name,
            lambda state, now, _settled: settle_pending_event_transition(
                state,
                event_id=event_id,
                event_sequence=event_sequence,
                reason=reason,
                untouched_seconds=untouched_seconds,
                move_cursor=move_cursor,
                now=now,
            ),
        )
        assert not isinstance(transition.outcome, EventWatcherClaim)
        return transition.outcome

    async def _transition(
        self,
        watcher_name: str,
        step: Callable[[EventWatcherState, datetime, bool], EventWatcherTransition],
        *,
        sequence: int | None = None,
        committing: list[_CommittingClaim] | None = None,
    ) -> EventWatcherTransition:
        """Apply ``step``. It is told whether the event ``sequence`` has a dead letter, which
        is looked up only when the watcher ever had one. A claim is added to ``committing``
        before it is committed."""

        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            state = await self._load_watcher_state_for_update(
                cur, watcher_name, now=await self._watcher_database_now(cur)
            )
            settled = False
            if sequence is not None and state.dead_lettered_count > 0:
                await cur.execute(
                    "SELECT 1 FROM cayu_event_watcher_dead_letters "
                    "WHERE watcher_name = %s AND event_sequence = %s",
                    (watcher_name, sequence),
                )
                settled = await cur.fetchone() is not None
            now = max(await self._watcher_database_now(cur), state.updated_at)
            transition = step(state, now, settled)
            await self._upsert_watcher_state(cur, transition.state)
            if transition.dead_letter is not None:
                await self._insert_dead_letter(cur, transition.dead_letter)
            if committing is not None and isinstance(transition.outcome, EventWatcherClaim):
                committing.append(_CommittingClaim(before=state, claim=transition.outcome))
            await conn.commit()
            return transition

    async def renew_claim(
        self, claim: EventWatcherClaim, *, lease_seconds: float
    ) -> EventWatcherClaim:
        claim = copy_event_watcher_claim(claim)
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            state = await self._load_watcher_state_for_update(
                cur, claim.watcher_name, now=await self._watcher_database_now(cur)
            )
            transition = renew_event_watcher_transition(
                state,
                claim,
                now=max(await self._watcher_database_now(cur), state.updated_at),
                lease_seconds=lease_seconds,
            )
            await self._upsert_watcher_state(cur, transition.state)
            await conn.commit()
            assert isinstance(transition.outcome, EventWatcherClaim)
            return transition.outcome

    async def mark_success(self, claim: EventWatcherClaim) -> EventWatcherDelivery:
        return await self._settle_watcher(claim, error=None, max_attempts=None)

    async def mark_failure(
        self,
        claim: EventWatcherClaim,
        *,
        error: str,
        max_attempts: int,
    ) -> EventWatcherDelivery:
        return await self._settle_watcher(
            claim,
            error=clean_watcher_error(error),
            max_attempts=validate_watcher_max_attempts(max_attempts),
        )

    async def _settle_watcher(
        self,
        claim: EventWatcherClaim,
        *,
        error: str | None,
        max_attempts: int | None,
    ) -> EventWatcherDelivery:
        claim = copy_event_watcher_claim(claim)
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            state = await self._load_watcher_state_for_update(
                cur, claim.watcher_name, now=await self._watcher_database_now(cur)
            )
            await cur.execute(
                "SELECT receipt_json FROM cayu_event_watcher_settlements WHERE watcher_name = %s AND claim_id = %s",
                (claim.watcher_name, claim.claim_id),
            )
            row = await cur.fetchone()
            if row is not None:
                result = replay_event_watcher_settlement(
                    EventWatcherSettlement.model_validate(row[0]),
                    claim,
                    error=error,
                    max_attempts=max_attempts,
                )
                await conn.commit()
                return result
            transition = settle_event_watcher_transition(
                state,
                claim,
                now=max(await self._watcher_database_now(cur), state.updated_at),
                error=error,
                max_attempts=max_attempts,
            )
            assert isinstance(transition.outcome, EventWatcherDelivery)
            receipt = EventWatcherSettlement(
                claim=claim,
                operation="success" if error is None else "failure",
                error=error,
                max_attempts=max_attempts,
                delivery=transition.outcome,
            )
            await self._upsert_watcher_state(cur, transition.state)
            if transition.dead_letter is not None:
                await self._insert_dead_letter(cur, transition.dead_letter)
            await cur.execute(
                "INSERT INTO cayu_event_watcher_settlements (watcher_name, claim_id, receipt_json) VALUES (%s, %s, %s::jsonb)",
                (claim.watcher_name, claim.claim_id, receipt.model_dump_json()),
            )
            await conn.commit()
            return transition.outcome

    async def list_dead_letters(
        self,
        watcher_name: str,
        *,
        include_resolved: bool = False,
        limit: int = 100,
    ) -> list[EventWatcherDeadLetter]:
        watcher_name = require_clean_nonblank(watcher_name, "watcher_name")
        limit = _validate_dead_letter_limit(limit)
        await self._ensure_ready()
        clause = "" if include_resolved else "AND resolved_at IS NULL"
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            await cur.execute(
                f"""
                SELECT
                    watcher_name,
                    event_id,
                    event_sequence,
                    attempts,
                    error,
                    dead_lettered_at,
                    resolved_at
                FROM cayu_event_watcher_dead_letters
                WHERE watcher_name = %s
                {clause}
                ORDER BY event_sequence ASC
                LIMIT %s
                """,
                (watcher_name, limit),
            )
            rows = await cur.fetchall()
            return [_event_watcher_dead_letter_from_row(row) for row in rows]

    async def resolve_dead_letter(
        self,
        watcher_name: str,
        event_sequence: int,
    ) -> EventWatcherDeadLetter:
        watcher_name = require_clean_nonblank(watcher_name, "watcher_name")
        event_sequence = _validate_event_sequence(event_sequence)
        await self._ensure_ready()
        now = datetime.now(UTC)
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT
                    watcher_name,
                    event_id,
                    event_sequence,
                    attempts,
                    error,
                    dead_lettered_at,
                    resolved_at
                FROM cayu_event_watcher_dead_letters
                WHERE watcher_name = %s AND event_sequence = %s
                FOR UPDATE
                """,
                (watcher_name, event_sequence),
            )
            row = await cur.fetchone()
            if row is None:
                raise ValueError(
                    f"No dead-letter record for watcher {watcher_name!r} "
                    f"at sequence {event_sequence}."
                )
            record = _event_watcher_dead_letter_from_row(row)
            if record.resolved_at is None:
                await cur.execute(
                    """
                    UPDATE cayu_event_watcher_dead_letters
                    SET resolved_at = %s
                    WHERE watcher_name = %s AND event_sequence = %s
                    """,
                    (now, watcher_name, event_sequence),
                )
                record = record.model_copy(update={"resolved_at": now}, deep=True)
            await conn.commit()
            return record

    async def _insert_dead_letter(self, cur: Any, dead_letter: EventWatcherDeadLetter) -> None:
        await cur.execute(
            """
            INSERT INTO cayu_event_watcher_dead_letters (
                watcher_name,
                event_sequence,
                event_id,
                attempts,
                error,
                dead_lettered_at,
                resolved_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (watcher_name, event_sequence) DO UPDATE SET
                event_id = excluded.event_id,
                attempts = excluded.attempts,
                error = excluded.error,
                dead_lettered_at = excluded.dead_lettered_at,
                resolved_at = excluded.resolved_at
            """,
            (
                dead_letter.watcher_name,
                dead_letter.event_sequence,
                dead_letter.event_id,
                dead_letter.attempts,
                dead_letter.error,
                pg_support.to_utc(dead_letter.dead_lettered_at),
                pg_support.to_utc_optional(dead_letter.resolved_at),
            ),
        )

    async def _load_watcher_state_for_update(
        self,
        cur: Any,
        watcher_name: str,
        *,
        now: datetime,
    ) -> EventWatcherState:
        await cur.execute(
            """
            INSERT INTO cayu_event_watcher_state (
                watcher_name,
                cursor_sequence,
                pending_attempt,
                dead_lettered_count,
                updated_at
            )
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (watcher_name) DO NOTHING
            """,
            (watcher_name, 0, 0, 0, now),
        )
        await cur.execute(
            """
            SELECT
                watcher_name,
                cursor_sequence,
                pending_event_id,
                pending_event_sequence,
                pending_attempt,
                pending_claim_id,
                delivery_status,
                lease_expires_at,
                last_error,
                dead_lettered_count,
                updated_at,
                queries_json
            FROM cayu_event_watcher_state
            WHERE watcher_name = %s
            FOR UPDATE
            """,
            (watcher_name,),
        )
        row = await cur.fetchone()
        if row is None:
            raise RuntimeError(f"Failed to initialize event watcher state: {watcher_name}")
        return _event_watcher_state_from_row(row)

    async def _upsert_watcher_state(self, cur: Any, state: EventWatcherState) -> None:
        await cur.execute(
            """
            INSERT INTO cayu_event_watcher_state (
                watcher_name,
                cursor_sequence,
                pending_event_id,
                pending_event_sequence,
                pending_attempt,
                pending_claim_id,
                delivery_status,
                lease_expires_at,
                last_error,
                dead_lettered_count,
                updated_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (watcher_name) DO UPDATE SET
                cursor_sequence = excluded.cursor_sequence,
                pending_event_id = excluded.pending_event_id,
                pending_event_sequence = excluded.pending_event_sequence,
                pending_attempt = excluded.pending_attempt,
                pending_claim_id = excluded.pending_claim_id,
                delivery_status = excluded.delivery_status,
                lease_expires_at = excluded.lease_expires_at,
                last_error = excluded.last_error,
                dead_lettered_count = excluded.dead_lettered_count,
                updated_at = excluded.updated_at
            """,
            (
                state.watcher_name,
                state.cursor_sequence,
                state.pending_event_id,
                state.pending_event_sequence,
                state.pending_attempt,
                state.pending_claim_id,
                None if state.delivery_status is None else str(state.delivery_status),
                pg_support.to_utc_optional(state.lease_expires_at),
                state.last_error,
                state.dead_lettered_count,
                pg_support.to_utc(state.updated_at),
            ),
        )


def _event_watcher_state_from_row(row: tuple[Any, ...]) -> EventWatcherState:
    return EventWatcherState(
        watcher_name=row[0],
        cursor_sequence=row[1],
        pending_event_id=row[2],
        pending_event_sequence=row[3],
        pending_attempt=row[4],
        pending_claim_id=row[5],
        delivery_status=None if row[6] is None else EventWatcherDeliveryStatus(row[6]),
        lease_expires_at=pg_support.to_utc_optional(row[7]),
        last_error=row[8],
        dead_lettered_count=row[9],
        updated_at=pg_support.to_utc(row[10]),
        queries=load_event_watcher_queries(row[11]),
    )


def _event_watcher_dead_letter_from_row(row: tuple[Any, ...]) -> EventWatcherDeadLetter:
    return EventWatcherDeadLetter(
        watcher_name=row[0],
        event_id=row[1],
        event_sequence=row[2],
        attempts=row[3],
        error=row[4],
        dead_lettered_at=pg_support.to_utc(row[5]),
        resolved_at=pg_support.to_utc_optional(row[6]),
    )


def _validate_dead_letter_limit(value: int) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("limit must be an integer greater than or equal to 1.")
    return value


def _validate_event_sequence(value: int) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("event_sequence must be an integer greater than or equal to 1.")
    return value
