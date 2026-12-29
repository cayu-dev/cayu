"""An operator stop accepted during approval continuation precedes tool dispatch."""

import pytest
from tests.core.test_fork_controller_tool_call_limit import Hooks
from tests.core.test_tool_approval_profile_adoption import _app, _approve, _FileBug, _pause
from tests.runtime.operator_interrupt_support import OperatorInterrupt

from cayu.events import EventType
from cayu.runtime._tool_execution import APPROVED_ARGUMENTS_NOTICE
from cayu.sessions.memory import InMemorySessionStore


@pytest.mark.anyio
@pytest.mark.parametrize("stop_at", [EventType.TOOL_CALL_APPROVED, EventType.TOOL_CALL_STARTED])
async def test_operator_stop_after_grant_prevents_new_tool_dispatch(stop_at):
    store = InMemorySessionStore()
    tool = _FileBug()
    hooks = Hooks()
    worker = _app(store, tool=tool, runtime_hooks=[hooks])
    api = _app(store)
    try:
        approval = _approve(await _pause(worker))
        hooks.seen.clear()
        operator = OperatorInterrupt(api, store, session_id=approval.session_id)
        events = []
        async for event in worker.resolve_tool_approval(approval):
            events.append(event)
            if event.type is stop_at:
                assert not tool.calls
                await operator.commit()
        await operator.settle()
        assert operator.tasks
        assert events[-1].payload.get("interruption_type") == "operator_requested"
        if stop_at is EventType.TOOL_CALL_STARTED:
            stored = await store.load_events(approval.session_id)
            blocked = [event for event in stored if event.type is EventType.TOOL_CALL_BLOCKED]
            assert len(blocked) == 1, [e.type for e in stored]
            assert blocked[0].payload["blocked_by"] == "operator_stop"
            start = next(e for e in stored if e.type == stop_at)
            for key in ("approval_id", "tool_call_id", "tool_round_id", "idempotency_key"):
                assert blocked[0].payload[key] == start.payload[key]
            # Retrying the original decision consumes the blocked result, never the tool.
            resumed = [e.type async for e in worker.resolve_tool_approval(approval)]
            assert EventType.TOOL_CALL_STARTED not in resumed
            assert resumed[-1] == EventType.SESSION_COMPLETED
        assert tool.calls == [], [event.type for event in events]
        assert hooks.seen == []
    finally:
        await worker.aclose()
        await api.aclose()


@pytest.mark.anyio
async def test_stop_preserves_the_edited_approval_notice():
    from tests.core.test_tool_approval_edit_terminals import _app, _pause, _SendTool

    store = InMemorySessionStore()
    tool = _SendTool()
    worker = _app(tool, store=store)
    api = _app(_SendTool(), store=store)
    try:
        approval = await _pause(worker, "stop-edited")
        operator = OperatorInterrupt(api, store, session_id=approval.session_id)
        async for event in worker.resolve_tool_approval(approval):
            if event.type is EventType.TOOL_CALL_STARTED:
                await operator.commit()
        await operator.settle()
        stored = await store.load_events(approval.session_id)
        [blocked] = [e for e in stored if e.type is EventType.TOOL_CALL_BLOCKED]
        assert blocked.payload["approved_with_changes"] is True
        assert APPROVED_ARGUMENTS_NOTICE in blocked.payload["result"]["content"]
        assert tool.calls == []
    finally:
        await worker.aclose()
        await api.aclose()
