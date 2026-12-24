"""An approval that declares an application revision still expires as a denial."""

from datetime import UTC, datetime, timedelta

import pytest
from tests.core.test_tool_approval_profile_adoption import (
    _approve,
    _collect,
    _FileBug,
    _pause,
    _Reporter,
)
from tests.runtime.runtime_tool_support import ExpiringApprovalPolicy

from cayu import AgentSpec, CayuApp, EventType
from cayu.approvals import approval_revision_metadata
from cayu.sessions import InMemorySessionStore, SessionStatus


@pytest.mark.anyio
@pytest.mark.parametrize("declare_revision", [False, True])
async def test_expired_approval_with_revision_closes_and_replays(declare_revision):
    now = datetime.now(UTC)
    store = InMemorySessionStore()
    app = CayuApp(session_store=store, clock=lambda: now, enable_logging=False)
    tool = _FileBug()
    app.register_provider(_Reporter(), default=True)
    app.register_agent(
        AgentSpec(name="reporter", model="fake-model"),
        tools=[tool],
        tool_policy=ExpiringApprovalPolicy(expires_in_seconds=60),
    )
    try:
        metadata = approval_revision_metadata(proposed_digest="v1", approved_digest="v2")
        request = _approve(await _pause(app), metadata=metadata if declare_revision else {})
        now += timedelta(minutes=2)
        resolved = await _collect(app.resolve_tool_approval(request))
        assert not tool.calls
        assert resolved[-1].type is EventType.SESSION_COMPLETED, resolved[-1].payload.get("error")
        kinds = [e.type for e in resolved]
        assert kinds.index(EventType.TOOL_CALL_APPROVAL_EXPIRED) < kinds.index(
            EventType.TOOL_CALL_APPROVAL_DENIED
        )
        assert (await store.load(request.session_id)).status is SessionStatus.COMPLETED
        before = await store.load_events(request.session_id)
        replay = await _collect(app.resolve_tool_approval(request))
        assert [e.type for e in replay] == [EventType.SESSION_CHECKPOINTED]
        assert await store.load_events(request.session_id) == before
    finally:
        await app.aclose()
