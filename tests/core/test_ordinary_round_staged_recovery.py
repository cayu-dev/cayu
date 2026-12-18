"""An ordinary round with durable staged results can still be resumed after append loss."""

import pytest
from tests.runtime.runtime_provider_support import VersionedFakeProvider
from tests.runtime.runtime_recovery_support import FailingTerminalToolEventStore
from tests.runtime.runtime_tool_support import PureRecordingTool

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals.tools import ToolApprovalRecoveryOutcome
from cayu.environments import Environment, EnvironmentSpec
from cayu.providers import ModelStreamEvent
from cayu.sessions.requests import ResumeRequest
from cayu.tools.rounds import ToolRoundRecoveryRequest
from cayu.vaults import StaticVault


@pytest.mark.anyio
@pytest.mark.parametrize("manual", [False, True])
async def test_manual_recovery_keeps_staged_ordinary_results_resumable(manual):
    sid = "staged-ordinary"
    store = FailingTerminalToolEventStore()
    app = CayuApp(session_store=store, enable_logging=False)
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
    app.register_provider(provider, default=True)
    app.register_environment(
        Environment(EnvironmentSpec(name="dynamic"), vault=StaticVault({"key": "unused"})),
        default=True,
    )
    tool = PureRecordingTool()
    app.register_agent(AgentSpec(name="assistant", model="fake-model"), tools=[tool])
    try:
        request = RunRequest(
            session_id=sid, agent_name="assistant", messages=[Message.text("user", "run both")]
        )
        events = [e async for e in app.run(request)]
        assert store.failed_terminal_once and len(tool.calls) == 2
        pending = (await store.load_checkpoint(sid))["pending_tool_round"]
        stages = pending["staged_terminals"]
        assert {s["tool_call_id"] for s in stages} == {"first", "second"}
        if manual:
            start = next(e for e in events if e.type is EventType.TOOL_CALL_STARTED)
            recovery = ToolRoundRecoveryRequest(
                session_id=sid,
                round_id=start.payload["tool_round_id"],
                tool_call_id=start.payload["tool_call_id"],
                outcome=ToolApprovalRecoveryOutcome.COMPLETED,
                message="recorded",
            )
            try:  # noqa: SIM105
                events = [e async for e in app.recover_tool_round(recovery)]
            except RuntimeError:
                # Refusing the already settled call is fine; it must remain resumable.
                pass
        if len(provider.requests) == 1:
            resume = ResumeRequest(session_id=sid, messages=[Message.text("user", "continue")])
            events = [e async for e in app.resume(resume)]
        assert len(provider.requests) == 2, events[-1].payload
        assert events[-1].type is EventType.SESSION_COMPLETED
        assert len(tool.calls) == 2
        assert "pending_tool_round" not in await store.load_checkpoint(sid)
    finally:
        await app.aclose()
