"""Stored workspace claims: one row per claim, and one per place it is at or inside of.

Two claims overlap if one is at a place that the other is at or inside of. Taking one reads
and writes only these tables, under a lock that is held for that transaction.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from cayu.sessions._workspace_claims import (
    WorkspaceClaim,
    require_no_native_claim,
    session_owes_files,
)

WORKSPACE_CLAIMS_REVISION = 190

_TABLES = (
    """
CREATE TABLE IF NOT EXISTS cayu_workspace_claims (
    claim_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES cayu_sessions(id) ON DELETE CASCADE,
    claim_json TEXT NOT NULL
)
""",
    "CREATE INDEX IF NOT EXISTS idx_cayu_workspace_claims_session "
    "ON cayu_workspace_claims(session_id)",
    """
CREATE TABLE IF NOT EXISTS cayu_workspace_claim_places (
    place TEXT NOT NULL,
    claim_id TEXT NOT NULL REFERENCES cayu_workspace_claims(claim_id) ON DELETE CASCADE,
    inside INTEGER NOT NULL CHECK (inside IN (0, 1)),
    PRIMARY KEY (place, claim_id)
)
""",
    "CREATE INDEX IF NOT EXISTS idx_cayu_workspace_claim_places_claim "
    "ON cayu_workspace_claim_places(claim_id)",
)
POSTGRES_WORKSPACE_CLAIMS_DDL = _TABLES
SQLITE_WORKSPACE_CLAIMS_DDL = ";\n".join(_TABLES) + ";\n"

_SQLITE_OVERLAPPING = (
    "SELECT DISTINCT c.claim_json FROM json_each(?) AS ours "
    "JOIN cayu_workspace_claim_places p "
    "ON p.place = json_extract(ours.value, '$[0]') "
    "AND p.inside + json_extract(ours.value, '$[2]') < 2 "
    "JOIN cayu_workspace_claims c ON c.claim_id = p.claim_id"
)
_POSTGRES_OVERLAPPING = (
    "SELECT DISTINCT c.claim_json FROM unnest(%s::text[], %s::int[]) "
    "AS ours(place, inside) JOIN cayu_workspace_claim_places p "
    "ON p.place = ours.place AND p.inside + ours.inside < 2 "
    "JOIN cayu_workspace_claims c ON c.claim_id = p.claim_id"
)

# ``session_owes_files``, for the write that releases a claim.
_SQLITE_OWES_FILES = (
    "EXISTS (SELECT 1 FROM cayu_checkpoints c JOIN cayu_sessions s ON s.id = c.session_id "
    "WHERE c.session_id = cayu_workspace_claims.session_id AND ("
    "(json_extract(c.state_json, '$.pending_completion_finalization') IS NOT NULL "
    "AND json_extract(c.state_json, '$.pending_completion_finalization.copy_back_ended') IS NULL) "
    "OR (json_extract(c.state_json, '$.unsaved_bind') IS NOT NULL AND s.status <> 'completed' "
    "AND (s.status NOT IN ('failed', 'interrupted') "
    "OR (json_extract(c.state_json, '$.unsaved_bind.owed_after_stop') "
    "AND (s.status = 'interrupted' "
    "OR COALESCE(json_extract(c.state_json, '$.unsaved_bind.reattaches'), 1)))))))"
)
_POSTGRES_OWES_FILES = (
    "EXISTS (SELECT 1 FROM cayu_checkpoints c JOIN cayu_sessions s ON s.id = c.session_id "
    "WHERE c.session_id = cayu_workspace_claims.session_id AND ("
    "(c.state->'pending_completion_finalization' IS NOT NULL "
    "AND c.state->'pending_completion_finalization'->'copy_back_ended' IS NULL) "
    "OR (c.state->'unsaved_bind' IS NOT NULL AND s.status <> 'completed' "
    "AND (s.status NOT IN ('failed', 'interrupted') "
    "OR ((c.state->'unsaved_bind'->>'owed_after_stop')::boolean "
    "AND (s.status = 'interrupted' "
    "OR COALESCE((c.state->'unsaved_bind'->>'reattaches')::boolean, true)))))))"
)


def _places(claim: WorkspaceClaim) -> list[tuple[str, str, int]]:
    at = claim.at
    return [(place, claim.claim_id, 0) for place in at] + [
        (place, claim.claim_id, 1) for place in claim.around
    ]


def _settle(
    claim: WorkspaceClaim, stored: Iterable[WorkspaceClaim], passing_on: Iterable[WorkspaceClaim]
) -> tuple[tuple[WorkspaceClaim, ...], list[str], tuple[WorkspaceClaim, ...]]:
    """The claims in the way of ``claim``. If there are none: which rows go, and what is written.

    ``passing_on`` are the holders that the caller found lost. One that has changed since is in
    the way again.
    """

    lost, in_the_way = tuple(passing_on), []
    gone, written = set[str](), []
    for other in {other.claim_id: other for other in stored}.values():
        if claim.would_overwrite(other):
            in_the_way.append(other)
        elif claim.replaces(other):
            gone.add(other.claim_id)
            claim = claim.after(other)
        elif not claim.overlaps(other):
            continue
        elif other in lost and not claim.overlaps(other.pass_source_on()):
            gone.add(other.claim_id)
            written.append(other.pass_source_on())
        else:
            in_the_way.append(other)
    return tuple(in_the_way), sorted(gone), (*written, claim)


class MemoryWorkspaceClaimsMixin:
    _lock: Any
    _sessions: Any
    _checkpoints: Any
    _workspace_claims: dict[str, WorkspaceClaim]
    supports_workspace_claims = True

    async def _workspace_claims_at(self, claim: WorkspaceClaim) -> tuple[WorkspaceClaim, ...]:
        async with self._lock:
            return tuple(c for c in self._workspace_claims.values() if claim.overlaps(c))

    async def _take_workspace_claim(
        self, claim: WorkspaceClaim, *, passing_on: Iterable[WorkspaceClaim] = ()
    ) -> tuple[WorkspaceClaim, ...]:
        async with self._lock:
            if claim.session_id not in self._sessions:
                raise KeyError(f"Session not found: {claim.session_id}")
            held = self._workspace_claims
            taken, gone, written = _settle(claim, held.values(), passing_on)
            if taken:
                return taken
            for claim_id in gone:
                del held[claim_id]
            for other in written:
                held[other.claim_id] = other
            return ()

    async def _release_workspace_claims(
        self, claims: Iterable[WorkspaceClaim], *, unless_files_are_owed: bool
    ) -> frozenset[str]:
        async with self._lock:
            released = set()
            for ended in claims:
                claim = self._workspace_claims.get(ended.claim_id)
                if claim is None or claim.taking != ended.taking:
                    released.add(ended.claim_id)
                    continue
                if unless_files_are_owed and session_owes_files(
                    self._sessions[claim.session_id].status,
                    self._checkpoints.get(claim.session_id),
                ):
                    continue
                del self._workspace_claims[claim.claim_id]
                released.add(claim.claim_id)
            return frozenset(released)

    async def _load_workspace_claims(self, session_id: str) -> tuple[WorkspaceClaim, ...]:
        async with self._lock:
            return tuple(c for c in self._workspace_claims.values() if c.session_id == session_id)

    def _require_no_native_claim_unlocked(self, session_id: str) -> None:
        require_no_native_claim(
            session_id, (c for c in self._workspace_claims.values() if c.session_id == session_id)
        )

    def _forget_workspace_claims_unlocked(self, session_id: str) -> None:
        for claim in tuple(self._workspace_claims.values()):
            if claim.session_id == session_id:
                del self._workspace_claims[claim.claim_id]


class SQLiteWorkspaceClaimsMixin:
    _connection: Any
    _run_read: Any
    _run_write: Any
    supports_workspace_claims = True

    async def _workspace_claims_at(self, claim: WorkspaceClaim) -> tuple[WorkspaceClaim, ...]:
        rows = await self._run_read(
            lambda connection: connection.execute(
                _SQLITE_OVERLAPPING, (json.dumps(_places(claim)),)
            ).fetchall()
        )
        return tuple(WorkspaceClaim.model_validate_json(row[0]) for row in rows)

    async def _take_workspace_claim(
        self, claim: WorkspaceClaim, *, passing_on: Iterable[WorkspaceClaim] = ()
    ) -> tuple[WorkspaceClaim, ...]:
        places = _places(claim)

        def statement(connection):
            try:
                connection.execute("BEGIN IMMEDIATE")
                if (
                    connection.execute(
                        "SELECT 1 FROM cayu_sessions WHERE id = ?", (claim.session_id,)
                    ).fetchone()
                    is None
                ):
                    raise KeyError(f"Session not found: {claim.session_id}")
                found = connection.execute(
                    _SQLITE_OVERLAPPING,
                    (json.dumps(places),),
                ).fetchall()
                own = connection.execute(
                    "SELECT claim_json FROM cayu_workspace_claims "
                    "WHERE session_id = ? OR claim_id = ?",
                    (claim.session_id, claim.claim_id),
                ).fetchall()
                stored = [WorkspaceClaim.model_validate_json(r[0]) for r in (*found, *own)]
                taken, gone, written = _settle(claim, stored, passing_on)
                if not taken:
                    connection.executemany(
                        "DELETE FROM cayu_workspace_claims WHERE claim_id = ?",
                        [(claim_id,) for claim_id in gone],
                    )
                    connection.executemany(
                        "INSERT INTO cayu_workspace_claims VALUES (?, ?, ?)",
                        [(c.claim_id, c.session_id, c.model_dump_json()) for c in written],
                    )
                    connection.executemany(
                        "INSERT INTO cayu_workspace_claim_places VALUES (?, ?, ?)",
                        [place for c in written for place in _places(c)],
                    )
                connection.commit()
                return taken
            except BaseException:
                connection.rollback()
                raise

        return await self._run_write(statement)

    async def _release_workspace_claims(
        self, claims: Iterable[WorkspaceClaim], *, unless_files_are_owed: bool
    ) -> frozenset[str]:
        ended = json.dumps([(claim.claim_id, claim.taking) for claim in claims])
        wanted = (
            "(claim_id, json_extract(claim_json, '$.taking')) IN (SELECT "
            "json_extract(value, '$[0]'), json_extract(value, '$[1]') FROM json_each(?))"
        )
        condition = f" AND NOT {_SQLITE_OWES_FILES}" if unless_files_are_owed else ""

        def statement(connection):
            try:
                connection.execute(
                    f"DELETE FROM cayu_workspace_claims WHERE {wanted}{condition}", (ended,)
                )
                left = connection.execute(
                    f"SELECT claim_id FROM cayu_workspace_claims WHERE {wanted}", (ended,)
                ).fetchall()
                connection.commit()
                return frozenset(claim_id for claim_id, _ in json.loads(ended)) - {
                    row[0] for row in left
                }
            except BaseException:
                connection.rollback()
                raise

        return await self._run_write(statement)

    async def _load_workspace_claims(self, session_id: str) -> tuple[WorkspaceClaim, ...]:
        rows = await self._run_read(
            lambda connection: connection.execute(
                "SELECT claim_json FROM cayu_workspace_claims WHERE session_id = ?", (session_id,)
            ).fetchall()
        )
        return tuple(WorkspaceClaim.model_validate_json(row[0]) for row in rows)

    def _require_no_native_claim_unlocked(self, session_id: str) -> None:
        rows = self._connection.execute(
            "SELECT claim_json FROM cayu_workspace_claims WHERE session_id = ?", (session_id,)
        )
        require_no_native_claim(
            session_id, [WorkspaceClaim.model_validate_json(row[0]) for row in rows]
        )


class PostgresWorkspaceClaimsMixin:
    _ensure_ready: Any
    _connection: Any
    supports_workspace_claims = True

    async def _workspace_claims_at(self, claim: WorkspaceClaim) -> tuple[WorkspaceClaim, ...]:
        places = _places(claim)
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                _POSTGRES_OVERLAPPING,
                ([place for place, _, _ in places], [inside for _, _, inside in places]),
            )
            return tuple(WorkspaceClaim.model_validate_json(row[0]) for row in await cur.fetchall())

    async def _take_workspace_claim(
        self, claim: WorkspaceClaim, *, passing_on: Iterable[WorkspaceClaim] = ()
    ) -> tuple[WorkspaceClaim, ...]:
        places = _places(claim)
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            # The session first, as a deletion does, which then waits for these tables.
            await cur.execute(
                "SELECT 1 FROM cayu_sessions WHERE id = %s FOR KEY SHARE", (claim.session_id,)
            )
            if await cur.fetchone() is None:
                raise KeyError(f"Session not found: {claim.session_id}")
            await cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended('cayu-workspace-claims', 0))"
            )
            await cur.execute(
                _POSTGRES_OVERLAPPING,
                ([place for place, _, _ in places], [inside for _, _, inside in places]),
            )
            found = await cur.fetchall()
            await cur.execute(
                "SELECT claim_json FROM cayu_workspace_claims WHERE session_id = %s OR claim_id = %s",
                (claim.session_id, claim.claim_id),
            )
            stored = [
                WorkspaceClaim.model_validate_json(r[0]) for r in (*found, *await cur.fetchall())
            ]
            taken, gone, written = _settle(claim, stored, passing_on)
            if not taken:
                await cur.execute(
                    "DELETE FROM cayu_workspace_claims WHERE claim_id = ANY(%s)",
                    (gone,),
                )
                await cur.executemany(
                    "INSERT INTO cayu_workspace_claims VALUES (%s, %s, %s)",
                    [(c.claim_id, c.session_id, c.model_dump_json()) for c in written],
                )
                await cur.executemany(
                    "INSERT INTO cayu_workspace_claim_places VALUES (%s, %s, %s)",
                    [place for c in written for place in _places(c)],
                )
            await conn.commit()
            return taken

    async def _release_workspace_claims(
        self, claims: Iterable[WorkspaceClaim], *, unless_files_are_owed: bool
    ) -> frozenset[str]:
        ended = [(claim.claim_id, claim.taking) for claim in claims]
        takings = [claim_id for claim_id, _ in ended], [taking for _, taking in ended]
        wanted = (
            "(claim_id, claim_json::jsonb->>'taking') IN "
            "(SELECT * FROM unnest(%s::text[], %s::text[]))"
        )
        condition = f" AND NOT {_POSTGRES_OWES_FILES}" if unless_files_are_owed else ""
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                f"DELETE FROM cayu_workspace_claims WHERE {wanted}{condition}", takings
            )
            await cur.execute(f"SELECT claim_id FROM cayu_workspace_claims WHERE {wanted}", takings)
            left = {row[0] for row in await cur.fetchall()}
            await conn.commit()
            return frozenset(takings[0]) - left

    async def _load_workspace_claims(self, session_id: str) -> tuple[WorkspaceClaim, ...]:
        await self._ensure_ready()
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT claim_json FROM cayu_workspace_claims WHERE session_id = %s", (session_id,)
            )
            return tuple(WorkspaceClaim.model_validate_json(row[0]) for row in await cur.fetchall())

    async def _workspace_claims_of(
        self, cur: Any, session_ids: list[str]
    ) -> dict[str, list[WorkspaceClaim]]:
        await cur.execute(
            "SELECT claim_json FROM cayu_workspace_claims WHERE session_id = ANY(%s)",
            (session_ids,),
        )
        claims: dict[str, list[WorkspaceClaim]] = {}
        for (stored,) in await cur.fetchall():
            claim = WorkspaceClaim.model_validate_json(stored)
            claims.setdefault(claim.session_id, []).append(claim)
        return claims
