"""A refused retry cannot change the profile needed by the accepted approval."""

import pytest
from tests.core.test_tool_approval_profile_adoption import (
    _AdoptExplicitRequests,
    _app,
    _approve,
    _collect,
    _FileBug,
    _intent,
    _pause,
    _StopBeforeDispatch,
)

from cayu import EventType
from cayu.approvals import (
    ToolApprovalDecision,
    ToolApprovalDecisionConflict,
    ToolApprovalProfileAdoptionRefused,
)


@pytest.mark.anyio
async def test_conflicting_approval_does_not_adopt_new_limits():
    store = _StopBeforeDispatch(before=EventType.SESSION_RESUMED)
    tool = _FileBug()
    app = _app(store, tool=tool, profile_policy=_AdoptExplicitRequests())
    try:
        accepted = _approve(await _pause(app), reason="Reviewed")
        sid = accepted.session_id
        first = await _collect(app.resolve_tool_approval(accepted))
        assert store.stopped and first[-1].type is EventType.SESSION_INTERRUPTED
        before = await store.load_checkpoint(sid)
        assert before["approval_resolution_intent"]["decision"] == "approve"
        conflicting = accepted.model_copy(
            update={"reason": "Another review", "max_steps": 3, "profile_adoption": _intent()}
        )
        with pytest.raises(ToolApprovalProfileAdoptionRefused):
            await _collect(app.resolve_tool_approval(conflicting))
        assert tool.calls == []
        after = await store.load_checkpoint(sid)
        assert after["approval_resolution_intent"] == before["approval_resolution_intent"]
        assert after["pending_tool_approval"] == before["pending_tool_approval"]
        retried = await _collect(app.resolve_tool_approval(accepted))
        assert retried[-1].type is EventType.SESSION_COMPLETED
        assert tool.calls == [{"title": "Crash on save"}]
    finally:
        await app.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "stop", [EventType.SESSION_RESUMED, EventType.TOOL_CALL_APPROVED, EventType.TOOL_CALL_STARTED]
)
async def test_an_opposite_decision_is_refused_before_the_first_start(stop):
    store = _StopBeforeDispatch(before=stop)
    tool = _FileBug()
    app = _app(store, tool=tool, profile_policy=_AdoptExplicitRequests())
    try:
        accepted = _approve(await _pause(app), reason="Reviewed")
        sid = accepted.session_id
        first = await _collect(app.resolve_tool_approval(accepted))
        assert store.stopped and first[-1].type is EventType.SESSION_INTERRUPTED
        before = await store.load_checkpoint(sid)
        events = await store.load_events(sid)
        denied = accepted.model_copy(update={"decision": ToolApprovalDecision.DENY})
        with pytest.raises(ToolApprovalDecisionConflict) as error:
            await _collect(app.resolve_tool_approval(denied))
        assert error.value.stored_decision is ToolApprovalDecision.APPROVE
        assert before == await store.load_checkpoint(sid)
        assert events == await store.load_events(sid)
        assert tool.calls == []
        retried = await _collect(app.resolve_tool_approval(accepted))
        assert retried[-1].type is EventType.SESSION_COMPLETED
        assert tool.calls == [{"title": "Crash on save"}]
    finally:
        await app.aclose()
