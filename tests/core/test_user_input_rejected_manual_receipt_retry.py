"""A rejected manual result must not replace an answer needed for receipt recovery."""

import pytest
from tests.core.test_recovery_owner_settlement import _calls, _done, _External, _Reconciler
from tests.core.test_tool_effect_reconciliation_registration import _spec
from tests.runtime.runtime_provider_support import FakeProvider

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals.tools import ToolApprovalRecoveryOutcome
from cayu.approvals.user_input import UserInputRecoveryRequest, UserInputResponse
from cayu.runtime._tool_effect_state import ToolEffectReconciliationRequired
from cayu.runtime.tool_effects import (
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationRequest,
)
from cayu.sessions import InMemorySessionStore
from cayu.tools import UserInputTool


@pytest.mark.anyio
@pytest.mark.parametrize("try_manual", [False, True])
async def test_unknown_sibling_still_accepts_receipt_after_manual_refusal(try_manual):
    store = InMemorySessionStore()
    session_id = "input-receipt-retry"
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(FakeProvider([_calls("record", "ask_user"), _done()]), default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[_External(), UserInputTool()],
        tool_effect_reconcilers={
            "record": ToolEffectReconciliationRegistration(
                reconciler=_Reconciler(), spec=_spec(supports_lookup=True)
            )
        },
    )
    try:
        events = [
            e
            async for e in app.run(
                RunRequest(
                    session_id=session_id,
                    agent_name="assistant",
                    messages=[Message.text("user", "go")],
                )
            )
        ]
        pause = next(e for e in events if e.type is EventType.SESSION_AWAITING_USER_INPUT)
        answer = UserInputResponse(
            session_id=session_id, input_id=pause.payload["input_id"], answer="yes"
        )
        events = [e async for e in app.resolve_user_input(answer)]
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        started = next(
            e for e in events if e.type is EventType.TOOL_CALL_STARTED and e.tool_name == "record"
        )
        assert any(
            e.type is EventType.TOOL_EFFECT_OUTCOME_UNKNOWN
            for e in await store.load_events(session_id)
        )
        if try_manual:
            manual = UserInputRecoveryRequest(
                session_id=session_id,
                input_id=answer.input_id,
                answer=answer.answer,
                tool_call_id=started.payload["tool_call_id"],
                outcome=ToolApprovalRecoveryOutcome.COMPLETED,
                message="confirmed externally",
            )
            with pytest.raises(ToolEffectReconciliationRequired):
                _ = [e async for e in app.recover_user_input(manual)]
            assert not any(
                e.payload.get("manual_recovery") for e in await store.load_events(session_id)
            )
        # Use fresh versions, not the ones from before the rejected operation.
        target = await app.inspect_tool_effect(
            session_id,
            tool_round_id=started.payload["tool_round_id"],
            tool_call_id=started.payload["tool_call_id"],
        )
        request = ToolEffectReconciliationRequest(
            **target.model_dump(), lookup=True, user_input_response=answer
        )
        recovered = [e async for e in app.reconcile_tool_effect(request)]
        assert recovered[-1].type is EventType.SESSION_COMPLETED
        assert (
            sum(
                e.type is EventType.TOOL_CALL_STARTED and e.tool_name == "record"
                for e in await store.load_events(session_id)
            )
            == 1
        )
    finally:
        await app.aclose()
