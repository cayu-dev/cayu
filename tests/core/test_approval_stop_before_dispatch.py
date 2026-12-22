"""An operator stop accepted during approval continuation precedes tool dispatch."""

import pytest
from tests.core.test_tool_approval_profile_adoption import _app, _approve, _FileBug, _pause
from tests.runtime.operator_interrupt_support import OperatorInterrupt

from cayu.events import EventType
from cayu.sessions.memory import InMemorySessionStore


@pytest.mark.anyio
async def test_operator_stop_after_grant_prevents_new_tool_dispatch():
    store = InMemorySessionStore()
    tool = _FileBug()
    worker = _app(store, tool=tool)
    api = _app(store)
    try:
        approval = _approve(await _pause(worker))
        operator = OperatorInterrupt(api, store, session_id=approval.session_id)
        events = []
        async for event in worker.resolve_tool_approval(approval):
            events.append(event)
            if event.type is EventType.TOOL_CALL_APPROVED:
                assert not tool.calls
                await operator.commit()
        await operator.settle()
        assert operator.tasks
        assert events[-1].payload.get("interruption_type") == "operator_requested"
        assert tool.calls == [], [event.type for event in events]
    finally:
        await worker.aclose()
        await api.aclose()
