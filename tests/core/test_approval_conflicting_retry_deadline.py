"""A conflicting approval retry must leave the accepted run's deadline alone."""

from contextlib import aclosing

import pytest
from tests.core.test_continuation_deadlines import _app, _run
from tests.core.test_continuation_deadlines import skip_ahead as skip_ahead

from cayu import EventType
from cayu.approvals import ToolApprovalRequest
from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded
from cayu.sessions import InMemorySessionStore
from cayu.storage import SQLiteSessionStore


@pytest.mark.anyio
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
async def test_conflicting_approval_cannot_shorten_accepted_deadline(backend, tmp_path, skip_ahead):
    store = (
        InMemorySessionStore()
        if backend == "memory"
        else SQLiteSessionStore(tmp_path / "sessions.db")
    )
    sid = "conflicting-decision"
    app = _app(store)
    try:
        paused = await _run(app, sid, "approval", execution_deadline=ExecutionDeadline.after(3600))
        pause = next(e for e in paused if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)
        accepted = ToolApprovalRequest(
            session_id=sid,
            approval_id=pause.payload["approval_id"],
            tool_round_id=pause.payload["tool_round_id"],
            tool_call_id=pause.payload["tool_call_id"],
            decision="approve",
            reason="reviewed",
        )
        async with aclosing(app.resolve_tool_approval(accepted)) as stream:
            async for event in stream:
                if event.type is EventType.TOOL_CALL_APPROVED:
                    break
        assert event.type is EventType.TOOL_CALL_APPROVED
        original = (await store.load(sid)).execution_deadline
        conflicting = accepted.model_copy(
            update={"reason": "other review", "execution_deadline": ExecutionDeadline.after(60)}
        )
        try:
            refusal = [e async for e in app.resolve_tool_approval(conflicting)]
        except (ValueError, RuntimeError):
            pass
        else:
            assert refusal[-1].type is EventType.SESSION_INTERRUPTED
            assert "different resolution request" in refusal[-1].payload["error"]
        stored = (await store.load(sid)).execution_deadline
        assert not any(e.type is EventType.TOOL_CALL_STARTED for e in await store.load_events(sid))
        skip_ahead(120)
        assert not original.expired
        try:
            retried = [e async for e in app.resolve_tool_approval(accepted)]
        except ExecutionDeadlineExceeded:
            assert stored.expires_at == original.expires_at, "refused decision changed the deadline"
            raise
        assert retried[-1].type is EventType.SESSION_COMPLETED
        assert stored.expires_at == original.expires_at
    finally:
        await app.aclose()
        if backend == "sqlite":
            await store.close()
