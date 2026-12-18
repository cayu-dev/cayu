"""A user-input close by manual recovery still consumes the earlier external receipt."""

from contextlib import aclosing

import pytest
from tests.core.test_approval_adoption_prior_effect import _LostAcknowledgement, _TrackerLookup
from tests.core.test_tool_effect_reconciliation_registration import _spec
from tests.core.test_user_input import _ScriptedProvider
from tests.runtime.runtime_tool_support import PureRecordingTool

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals import ToolApprovalRecoveryOutcome, UserInputRecoveryRequest, UserInputResponse
from cayu.runtime.tool_effects import (
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationRequest,
)
from cayu.sessions import InMemorySessionStore
from cayu.tools import UserInputTool


@pytest.mark.anyio
async def test_replay_reconciled_call_after_manual_recovery_of_different_sibling():
    sid = "input-replay-sibling"
    store = InMemorySessionStore()
    app = CayuApp(session_store=store, enable_logging=False)
    provider = _ScriptedProvider(
        [
            ("report", "file_bug", {"title": "Save fails"}),
            ("compute", "side_effect", {}),
            ("question", "ask_user", {"question": "Which build?"}),
        ]
    )
    report, compute = _LostAcknowledgement(), PureRecordingTool()
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[report, compute, UserInputTool()],
        tool_effect_reconcilers={
            "file_bug": ToolEffectReconciliationRegistration(
                reconciler=_TrackerLookup(), spec=_spec(supports_lookup=True)
            )
        },
    )
    try:
        request = RunRequest(
            agent_name="assistant", session_id=sid, messages=[Message.text("user", "Report it")]
        )
        paused = [e async for e in app.run(request)]
        prompt = next(e for e in paused if e.type is EventType.SESSION_AWAITING_USER_INPUT)
        answer = UserInputResponse(session_id=sid, input_id=prompt.payload["input_id"], answer="43")
        interrupted = [e async for e in app.resolve_user_input(answer)]
        start = next(e for e in interrupted if e.type is EventType.TOOL_CALL_STARTED)
        target = await app.inspect_tool_effect(
            sid,
            tool_round_id=start.payload["tool_round_id"],
            tool_call_id=start.payload["tool_call_id"],
        )
        lookup = ToolEffectReconciliationRequest(
            **target.model_dump(), lookup=True, user_input_response=answer
        )
        async with aclosing(app.reconcile_tool_effect(lookup)) as stream:
            async for event in stream:
                if event.type is EventType.TOOL_CALL_COMPLETED and event.tool_name == "file_bug":
                    selected = event
                if event.type is EventType.TOOL_CALL_STARTED and event.tool_name == "side_effect":
                    compute_id = event.payload["tool_call_id"]
                    break
            else:
                pytest.fail("Did not reach the next sibling")
        stuck = [e async for e in app.resolve_user_input(answer)]
        assert stuck[-1].payload["manual_recovery_required"]
        recovery = UserInputRecoveryRequest(
            session_id=sid,
            input_id=answer.input_id,
            answer=answer.answer,
            tool_call_id=compute_id,
            outcome=ToolApprovalRecoveryOutcome.COMPLETED,
            message="verified calculation",
        )
        finished = [e async for e in app.recover_user_input(recovery)]
        assert finished[-1].type is EventType.SESSION_COMPLETED, finished[-1].payload
        assert len(provider.requests) == 2 and len(report.calls) == 1
        before = await store.load_events(sid)
        replay = [e async for e in app.reconcile_tool_effect(lookup)]
        assert [e.id for e in replay] == [selected.id]
        assert await store.load_events(sid) == before
    finally:
        await app.aclose()
