"""A set read of closure inventories is what reading each session alone returns."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from tests.core.session_closure_conformance import create_closure_session
from tests.core.test_tool_effect_store_conformance import _stores

from cayu.events import Event
from cayu.sessions._closure_records import ClosureRecordsTooLarge

pytestmark = pytest.mark.store_semantics
_BOUNDS = {"max_records": 8, "max_bytes": 1024 * 1024}


async def _seed(store, count: int, *, large: int | None = None) -> list[str]:
    prefix = uuid4().hex
    session_ids = [f"{prefix}-{index}" for index in range(count)]
    for index, session_id in enumerate(session_ids):
        await create_closure_session(store, session_id)
        extra = 12 if index == large else 2
        for index in range(extra):
            await store.append_event(
                session_id,
                Event(
                    id=f"{session_id}-{index}",
                    session_id=session_id,
                    type="custom.set_read",
                    payload={"index": index},
                ),
            )
    return session_ids


class _Counted:
    """A cursor that records each statement it runs."""

    def __init__(self, cursor, executed: list[str]) -> None:
        self._cursor, self._executed = cursor, executed

    async def execute(self, query, *args, **kwargs):
        self._executed.append(str(query))
        return await self._cursor.execute(query, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._cursor, name)


async def _read_set(store, session_ids, *, executed: list[str] | None = None, **bounds):
    if hasattr(store, "_load_session_closure_records_set_unlocked"):
        async with store._lock:
            return store._load_session_closure_records_set_unlocked(
                store._connection, session_ids, **bounds
            )
    await store._ensure_ready()
    async with store._connection() as conn, conn.cursor() as cur:
        if executed is not None:
            cur = _Counted(cur, executed)
        return await store._load_session_closure_records_set(cur, session_ids, **bounds)


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_a_set_read_returns_what_each_session_reads_alone(backend, tmp_path, request):
    dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario():
        async with _stores(backend, tmp_path / "set-read.db", dsn) as open_store:
            store = open_store()
            session_ids = await _seed(store, 4, large=2)
            together = await _read_set(store, [*session_ids, "missing"], **_BOUNDS)
            for session_id in [*session_ids, "missing"]:
                try:
                    alone = await store.load_session_closure_records(session_id, **_BOUNDS)
                except ClosureRecordsTooLarge:
                    assert isinstance(together[session_id], ClosureRecordsTooLarge)
                    continue
                assert together[session_id] == alone
            assert isinstance(together[session_ids[2]], ClosureRecordsTooLarge)
            assert together[session_ids[0]]["counts"]["events"] == 3
            assert together["missing"]["counts"]["session"] == 0
            summary = await _read_set(store, session_ids[:2], summary=True, **_BOUNDS)
            assert summary[session_ids[0]] == {
                key: together[session_ids[0]][key] for key in ("counts", "record_bytes")
            }

    asyncio.run(scenario())


def test_a_set_read_takes_as_many_statements_for_many_sessions_as_for_one(tmp_path, request):
    dsn = request.getfixturevalue("postgres_dsn")

    async def scenario():
        async with _stores("postgres", tmp_path / "unused.db", dsn) as open_store:
            store = open_store()
            session_ids = await _seed(store, 6)
            one: list[str] = []
            many: list[str] = []
            await _read_set(store, session_ids[:1], executed=one, **_BOUNDS)
            await _read_set(store, session_ids, executed=many, **_BOUNDS)
            assert len(many) == len(one)

    asyncio.run(scenario())
