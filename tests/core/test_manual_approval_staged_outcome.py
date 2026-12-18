"""An unpublished terminal in a paused approval still owns the call's result."""

import pytest
from tests.runtime.runtime_provider_support import FakeProvider
from tests.runtime.runtime_recovery_support import FailingTerminalToolEventStore
from tests.runtime.runtime_tool_support import PureRecordingTool, RequireApprovalPolicy

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals.tools import (
    ToolApprovalRecoveryOutcome,
    ToolApprovalRecoveryRequest,
    ToolApprovalRequest,
)
from cayu.environments import Environment, EnvironmentSpec
from cayu.providers import ModelStreamEvent
from cayu.vaults import StaticVault


@pytest.mark.anyio
async def test_manual_approval_cannot_replace_staged_call():
    store = FailingTerminalToolEventStore()
    app = CayuApp(session_store=store, enable_logging=False)
    provider = FakeProvider(
        [
            [
                ModelStreamEvent.tool_call(id="first", name="side_effect", arguments={}),
                ModelStreamEvent.tool_call(id="second", name="side_effect", arguments={}),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()],
        ]
    )
    tool = PureRecordingTool()
    app.register_provider(provider, default=True)
    app.register_environment(
        Environment(EnvironmentSpec(name="dynamic"), vault=StaticVault({"key": "unused"})),
        default=True,
    )
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[tool],
        tool_policy=RequireApprovalPolicy(),
    )
    sid = "approval-staged"
    try:
        paused = [
            e
            async for e in app.run(
                RunRequest(
                    session_id=sid,
                    agent_name="assistant",
                    messages=[Message.text("user", "run both")],
                )
            )
        ]
        approval = next(e for e in paused if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)
        identity = {
            k: approval.payload[k] for k in ("approval_id", "tool_round_id", "tool_call_id")
        }
        request = ToolApprovalRequest(session_id=sid, decision="approve", **identity)
        first = [e async for e in app.resolve_tool_approval(request)]
        assert first[-1].type is EventType.SESSION_INTERRUPTED and store.failed_terminal_once
        assert len(tool.calls) == 2
        checkpoint = await store.load_checkpoint(sid)
        staged = checkpoint["pending_tool_round"]["staged_terminals"]
        assert [s["tool_call_id"] for s in staged] == ["first", "second"]
        assert not any(
            e.type is EventType.TOOL_CALL_COMPLETED for e in await store.load_events(sid)
        )

        # The operator sees a start but no completion. Recovery should refuse
        # a new outcome or reuse the original, not create conflicting evidence.
        recovery = ToolApprovalRecoveryRequest(
            session_id=sid,
            **identity,
            outcome=ToolApprovalRecoveryOutcome.COMPLETED,
            message="verified result",
        )
        try:  # noqa: SIM105
            _ = [e async for e in app.recover_tool_approval(recovery)]
        except (RuntimeError, ValueError):
            pass
        retried = [e async for e in app.resolve_tool_approval(request)]
        assert len(tool.calls) == 2
        assert len(provider.requests) == 2, retried[-1].payload.get("error")
        terminals = [
            e for e in await store.load_events(sid) if e.type is EventType.TOOL_CALL_COMPLETED
        ]
        assert [e.id for e in terminals] == [s["event"]["id"] for s in staged]
    finally:
        await app.aclose()
