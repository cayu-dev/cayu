import asyncio

import pytest
from tests.runtime.test_orphaned_session_reconciliation import _application, _orphan, _slot

from cayu import EventType, SessionStatus
from cayu.sessions.requests import InterruptSessionRequest
from cayu.storage import SQLiteSessionStore


def test_reconcile_interrupting_orphan_after_losing_registration(sqlite_resources, tmp_path):
    path = tmp_path / "sessions.sqlite"
    _orphan(path, "scan", crash="tool")

    async def scenario():
        async with sqlite_resources as resources:
            store = resources.own(SQLiteSessionStore(path))
            original = _application(store, environment=_slot())
            try:
                # The worker that should finish this interruption has died.
                stop = InterruptSessionRequest(session_id="scan", reason="Stop the job")
                with pytest.raises(TimeoutError):
                    async for _ in original.interrupt_session(stop):
                        pass
                assert (await store.load("scan")).status is SessionStatus.INTERRUPTING
                assert "pending_session_interrupt" in await store.load_checkpoint("scan")
            finally:
                await original.aclose()

            reader = _application(store)
            try:
                first = await reader.reconcile_orphaned_sessions(inactive_for_seconds=0)
                second = await reader.reconcile_orphaned_sessions(inactive_for_seconds=0)
                assert (await store.load("scan")).status is SessionStatus.FAILED
                events = await store.load_events("scan")
                failures = [e for e in events if e.type is EventType.SESSION_FAILED]
                assert len(failures) == 1, [r.message for r in (*first, *second)]
                assert failures[0].payload["error_type"] == "SessionAbandoned"
                assert "pending_session_interrupt" not in await store.load_checkpoint("scan")
                assert second == ()
            finally:
                await reader.aclose()

    asyncio.run(scenario())
