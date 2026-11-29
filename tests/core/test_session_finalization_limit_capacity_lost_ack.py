"""Lost terminal acknowledgements must not retain approval publication capacity."""

from datetime import UTC, datetime, timedelta

import pytest
from tests.core.test_session_finalization_approval_staged_effect import _SerialSideEffectTool
from tests.runtime.runtime_provider_support import VersionedFakeProvider

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, SessionStatus
from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest
from cayu.budgets.run_limits import RunLimits
from cayu.messages import ToolResultPart
from cayu.providers import ModelStreamEvent
from cayu.sessions import InMemorySessionStore
from cayu.storage import SQLiteSessionStore
from cayu.tools import AlwaysRequireApprovalToolPolicy


@pytest.mark.anyio
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("limit_expired", [False, True], ids=["within-limit", "expired-limit"])
@pytest.mark.parametrize("lost_ack_call_id", ["first", "second"])
async def test_approval_retry_reconciles_committed_terminal_capacity(
    tmp_path, monkeypatch, backend, limit_expired, lost_ack_call_id
):
    now = [datetime.now(UTC)]
    store = (
        InMemorySessionStore()
        if backend == "memory"
        else SQLiteSessionStore(tmp_path / "approval-lost-ack-capacity.sqlite")
    )
    provider = VersionedFakeProvider(
        [
            [
                ModelStreamEvent.tool_call(id="first", name="side_effect", arguments={}),
                ModelStreamEvent.tool_call(id="second", name="side_effect", arguments={}),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()],
        ]
    )
    app = CayuApp(session_store=store, clock=lambda: now[0], enable_logging=False)
    tool = _SerialSideEffectTool()
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[tool],
        tool_policy=AlwaysRequireApprovalToolPolicy(),
    )
    original_append = store.append_event
    lost_ack_event_id = None

    async def lose_terminal_acknowledgement(session_id, event):
        nonlocal lost_ack_event_id
        result = await original_append(session_id, event)
        if (
            lost_ack_event_id is None
            and event.type is EventType.TOOL_CALL_COMPLETED
            and event.payload.get("tool_call_id") == lost_ack_call_id
        ):
            lost_ack_event_id = event.id
            raise OSError("temporary terminal acknowledgement failure")
        return result

    try:
        _ = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="lost-ack-capacity",
                    messages=[Message.text("user", "run both calls")],
                    limits=RunLimits(max_elapsed_seconds=600, scope="session"),
                )
            )
        ]
        pending = (await store.load_checkpoint("lost-ack-capacity"))["pending_tool_approval"]
        request = ToolApprovalRequest(
            session_id="lost-ack-capacity",
            approval_id=pending["approval_id"],
            tool_round_id=pending["tool_round_id"],
            tool_call_id=pending["tool_call_id"],
            decision=ToolApprovalDecision.APPROVE,
        )
        monkeypatch.setattr(store, "append_event", lose_terminal_acknowledgement)
        interrupted = [event async for event in app.resolve_tool_approval(request)]
        assert interrupted[-1].type is EventType.SESSION_INTERRUPTED
        assert len(tool.calls) == 2
        assert lost_ack_event_id is not None
        assert any(
            event.id == lost_ack_event_id for event in await store.load_events(request.session_id)
        )
        before = app.tool_terminal_publication_status()
        assert before.staged_count == (2 if lost_ack_call_id == "first" else 1)
        assert before.staged_bytes > 0
        assert before.active_round_reservations == 1
        if limit_expired:
            now[0] = (await store.load(request.session_id)).created_at + timedelta(seconds=601)

        recovered = [event async for event in app.resolve_tool_approval(request)]
        assert recovered[-1].type is (
            EventType.SESSION_INTERRUPTED if limit_expired else EventType.SESSION_COMPLETED
        )
        assert (await store.load(request.session_id)).status is (
            SessionStatus.INTERRUPTED if limit_expired else SessionStatus.COMPLETED
        )
        assert "pending_tool_round" not in await store.load_checkpoint(request.session_id), [
            event.payload["error"] for event in recovered if "error" in event.payload
        ]
        assert len(tool.calls) == 2
        assert len(provider.requests) == (1 if limit_expired else 2)
        results = [
            part
            for message in await store.load_transcript(request.session_id)
            for part in message.content
            if isinstance(part, ToolResultPart)
        ]
        assert [part.tool_call_id for part in results] == ["first", "second"]
        assert results[0].content == "recorded" and not results[0].is_error
        if lost_ack_call_id == "second":
            assert results[1].content == "recorded" and not results[1].is_error
        terminals = [
            event
            for event in await store.load_events(request.session_id)
            if event.type in {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED}
        ]
        assert [event.payload["tool_call_id"] for event in terminals] == ["first", "second"]
        assert terminals[0].type is EventType.TOOL_CALL_COMPLETED
        assert any(event.id == lost_ack_event_id for event in terminals)
        after = app.tool_terminal_publication_status()
        assert (
            after.staged_count,
            after.staged_bytes,
            after.active_round_reservations,
            after.reserved_round_bytes,
        ) == (0, 0, 0, 0), f"Published approval round still holds capacity: {after}"
    finally:
        await app.aclose()
        if backend == "sqlite":
            await store.close()
