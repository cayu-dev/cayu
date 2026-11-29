"""An approval limit close must drain the original staged-publication lease."""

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
async def test_approval_retry_releases_capacity_after_all_stages_publish(
    tmp_path, monkeypatch, backend, limit_expired
):
    now = [datetime.now(UTC)]
    store = (
        InMemorySessionStore()
        if backend == "memory"
        else SQLiteSessionStore(tmp_path / "approval-limit-capacity.sqlite")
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
    fail_first_terminal = True

    async def fail_before_terminal_append(session_id, event):
        nonlocal fail_first_terminal
        if fail_first_terminal and event.type is EventType.TOOL_CALL_COMPLETED:
            fail_first_terminal = False
            raise OSError("temporary terminal append failure")
        return await original_append(session_id, event)

    try:
        _ = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="limit-capacity",
                    messages=[Message.text("user", "run both calls")],
                    limits=RunLimits(max_elapsed_seconds=600, scope="session"),
                )
            )
        ]
        pending = (await store.load_checkpoint("limit-capacity"))["pending_tool_approval"]
        request = ToolApprovalRequest(
            session_id="limit-capacity",
            approval_id=pending["approval_id"],
            tool_round_id=pending["tool_round_id"],
            tool_call_id=pending["tool_call_id"],
            decision=ToolApprovalDecision.APPROVE,
        )
        monkeypatch.setattr(store, "append_event", fail_before_terminal_append)
        interrupted = [event async for event in app.resolve_tool_approval(request)]
        assert interrupted[-1].type is EventType.SESSION_INTERRUPTED
        assert len(tool.calls) == 2
        before = app.tool_terminal_publication_status()
        # Retaining the lease while these results are private is intentional.
        assert before.staged_count == 2
        assert before.active_round_reservations == 1
        if limit_expired:
            now[0] = (await store.load(request.session_id)).created_at + timedelta(seconds=601)

        # The same live app retries a temporary storage error. There is no
        # process restart that could discard its original in-memory governor.
        recovered = [event async for event in app.resolve_tool_approval(request)]
        assert recovered[-1].type is (
            EventType.SESSION_INTERRUPTED if limit_expired else EventType.SESSION_COMPLETED
        )
        assert (await store.load(request.session_id)).status is (
            SessionStatus.INTERRUPTED if limit_expired else SessionStatus.COMPLETED
        )
        assert "pending_tool_round" not in await store.load_checkpoint(request.session_id)
        results = [
            part
            for message in await store.load_transcript(request.session_id)
            for part in message.content
            if isinstance(part, ToolResultPart)
        ]
        assert len(results) == 2
        assert results[0].content == "recorded" and not results[0].is_error
        after = app.tool_terminal_publication_status()
        assert (
            after.staged_count,
            after.active_round_reservations,
            after.reserved_round_bytes,
        ) == (0, 0, 0), f"Published approval round still holds process-wide capacity: {after}"
    finally:
        await app.aclose()
        if backend == "sqlite":
            await store.close()
