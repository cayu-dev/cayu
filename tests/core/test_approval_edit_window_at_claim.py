"""Check an edit's own window at decision time, including work after reauthorization."""

from datetime import UTC, datetime, timedelta

import pytest
from tests.core.test_tool_approval_profile_adoption import (
    _app,
    _approve,
    _AskFirst,
    _collect,
    _FileBug,
    _pause,
)

from cayu import EventType
from cayu.approvals.tools import ToolApprovalArgumentsRefused
from cayu.sessions import InMemorySessionStore, SessionStatus
from cayu.tools.policy import ToolPolicyDecision, ToolPolicyResult


@pytest.mark.anyio
@pytest.mark.parametrize("delay", [0, 12])
async def test_edit_window_covers_the_stored_decision(delay):
    now = datetime.now(UTC)
    store, tool = InMemorySessionStore(), _FileBug()
    checks = []

    class Windows(_AskFirst):
        async def authorize(self, request):
            title = request.arguments["title"]
            checks.append(title)
            return ToolPolicyResult(
                decision=ToolPolicyDecision.REQUIRE_APPROVAL,
                approval_expires_in_seconds=10 if title == "Edited" else 600,
            )

    app = _app(store, tool=tool, tool_policy=Windows(), clock=lambda: now)
    try:
        request = _approve(await _pause(app), arguments={"title": "Edited"})
        sid = request.session_id
        [opening] = [
            e
            for e in await store.load_events(sid)
            if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
        ]
        now = opening.timestamp + timedelta(seconds=1)
        coordinator = app._recovery_coordinator
        read = coordinator.approval_knowledge
        read_times = []

        async def read_coverage(*args):
            nonlocal now
            result = await read(*args)
            now += timedelta(seconds=delay)
            read_times.append(now)
            return result

        coordinator.approval_knowledge = read_coverage
        if not delay:
            events = await _collect(app.resolve_tool_approval(request))
            assert events[-1].type is EventType.SESSION_COMPLETED
            assert tool.calls == [{"title": "Edited"}]
            return
        try:  # noqa: SIM105
            await _collect(app.resolve_tool_approval(request))
        except ToolApprovalArgumentsRefused:
            pass
        assert checks == ["Crash on save", "Edited"]
        assert read_times == [now] and now > opening.timestamp + timedelta(seconds=10)
        assert tool.calls == []
        checkpoint = await store.load_checkpoint(sid)
        assert (
            "pending_tool_approval" in checkpoint and "approval_resolution_intent" not in checkpoint
        )
        assert (await store.load(sid)).status is SessionStatus.INTERRUPTED
    finally:
        await app.aclose()
