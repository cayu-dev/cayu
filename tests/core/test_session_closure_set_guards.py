"""PostgreSQL checks a set of deletions as it checks each one alone, in a few statements."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from tests.core.session_closure_conformance import create_closure_session
from tests.core.test_session_closure_set_reads import _Counted
from tests.core.test_tool_effect_store_conformance import _stores

from cayu.sessions.records import SessionStatus

pytestmark = pytest.mark.store_semantics


async def _failures(store, session_ids, *, executed=None, deleting=()):
    async with store._connection() as conn, conn.cursor() as cur:
        sessions = [await store._load(cur, session_id) for session_id in session_ids]
        items = [(session, None) for session in sessions]
        failures = await store._session_deletion_failures(
            cur if executed is None else _Counted(cur, executed),
            items,
            check_child_edges=True,
            deleting=deleting,
        )
        alone = {}
        for session, receipt in items:
            try:
                await store._require_session_deletable(
                    cur, session, closure_receipt=receipt, check_child_edges=True
                )
            except ValueError as exc:
                alone[session.id] = str(exc)
        await conn.rollback()
    return {key: str(value) for key, value in failures.items()}, alone


def test_a_set_check_refuses_what_each_check_alone_refuses(tmp_path, request):
    dsn = request.getfixturevalue("postgres_dsn")

    async def scenario():
        async with _stores("postgres", tmp_path / "unused.db", dsn) as open_store:
            store = open_store()
            await store._ensure_ready()
            prefix = uuid4().hex
            done, running, parent, child = (
                f"{prefix}-{name}" for name in ("done", "running", "parent", "child")
            )
            for session_id in (done, running, parent):
                await create_closure_session(store, session_id)
            await create_closure_session(store, child, parent)
            await store.update_status(running, SessionStatus.RUNNING)
            together, alone = await _failures(store, [done, running, parent])
            assert together == alone
            assert set(together) == {running, parent}
            assert "child edges" in together[parent]
            # With its child in the set, the parent goes with it.
            together, _alone = await _failures(store, [parent, child], deleting=(parent, child))
            assert together == {}

    asyncio.run(scenario())


def test_a_set_check_takes_as_many_statements_for_many_sessions_as_for_one(tmp_path, request):
    dsn = request.getfixturevalue("postgres_dsn")

    async def scenario():
        async with _stores("postgres", tmp_path / "unused.db", dsn) as open_store:
            store = open_store()
            await store._ensure_ready()
            prefix = uuid4().hex
            session_ids = [f"{prefix}-{index}" for index in range(6)]
            for session_id in session_ids:
                await create_closure_session(store, session_id)
            one: list[str] = []
            many: list[str] = []
            await _failures(store, session_ids[:1], executed=one)
            await _failures(store, session_ids, executed=many)
            assert one and len(many) == len(one)

    asyncio.run(scenario())


def test_a_set_check_holds_at_most_one_document_of_checkpoints_at_once(
    tmp_path, request, monkeypatch
):
    dsn = request.getfixturevalue("postgres_dsn")

    async def scenario():
        async with _stores("postgres", tmp_path / "unused.db", dsn) as open_store:
            store = open_store()
            await store._ensure_ready()
            prefix = uuid4().hex
            session_ids = [f"{prefix}-{index}" for index in range(4)]
            for session_id in session_ids:
                await create_closure_session(store, session_id)
                await store.checkpoint(session_id, {"note": session_id})
            await store.update_status(session_ids[1], SessionStatus.RUNNING)
            together: list[str] = []
            expected, _alone = await _failures(store, session_ids, executed=together)
            # A budget smaller than any session checks each session as a group alone.
            from cayu import _validation

            monkeypatch.setattr(
                _validation,
                "DURABLE_DOCUMENT_LIMITS",
                _validation.DurableJsonLimits(1, _validation.DURABLE_DOCUMENT_LIMITS.max_nodes),
            )
            grouped: list[str] = []
            failures, _alone = await _failures(store, session_ids, executed=grouped)
            assert failures == expected and set(failures) == {session_ids[1]}
            checkpoint_reads = [query for query in grouped if "FROM cayu_checkpoints" in query]
            # One sizing read, then one group per session that passed admission.
            assert len(checkpoint_reads) == 1 + len(session_ids) - 1

    asyncio.run(scenario())
