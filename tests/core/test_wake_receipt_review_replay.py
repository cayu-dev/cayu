"""An accepted sleep timer has no human answer review, including at receipt replay."""

import pytest
from tests.core.test_recovery_owner_settlement import _External, _Reconciler
from tests.core.test_sleep_until import _AllowEveryReview, _Clock, _sleeping
from tests.core.test_tool_effect_reconciliation_registration import _spec
from tests.core.test_user_input import _ScriptedProvider

from cayu import AgentSpec, CayuApp, EventType
from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
from cayu.approvals.review import HumanReviewContext
from cayu.approvals.user_input import PendingUserInput, UserInputResponse, session_wake_tool_result
from cayu.runtime.tool_effects import (
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationRequest,
)
from cayu.sessions import InMemorySessionStore
from cayu.tasks import InMemoryTaskStore
from cayu.tasks.session_wakes import (
    SESSION_WAKE_ACTOR_SUBJECT,
    SessionWakeNotContinued,
    deliver_session_wake,
)
from cayu.tools import SleepUntilTool


@pytest.mark.anyio
@pytest.mark.parametrize("reviewed", [False, True])
async def test_consumed_wake_receipt_replays_with_its_recovery_review(reviewed):
    clock, store = _Clock(), InMemorySessionStore()
    app = CayuApp(
        session_store=store,
        task_store=InMemoryTaskStore(clock=clock),
        clock=clock,
        enable_logging=False,
        human_review_policy=_AllowEveryReview() if reviewed else None,
    )
    provider = _ScriptedProvider(
        [("sleep", "sleep_until", {"duration_seconds": 1}), ("send", "record", {})]
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="sleeper", model="test"),
        tools=[SleepUntilTool(), _External()],
        tool_effect_reconcilers={
            "record": ToolEffectReconciliationRegistration(
                reconciler=_Reconciler(), spec=_spec(supports_lookup=True)
            )
        },
    )
    try:
        sid = "wake-replay"
        pending = PendingUserInput.model_validate(await _sleeping(app, store, sid))
        clock.advance(1)
        with pytest.raises(SessionWakeNotContinued):
            await deliver_session_wake(app, session_id=sid, wake_id=pending.input_id)
        response = UserInputResponse(
            session_id=sid,
            input_id=pending.input_id,
            answer=session_wake_tool_result(pending),
            resolved_by=ResolutionActor(
                subject=SESSION_WAKE_ACTOR_SUBJECT, source=ResolutionActorSource.SYSTEM
            ),
        )
        target = await app.inspect_tool_effect(
            sid, tool_round_id=pending.tool_round_id, tool_call_id="send"
        )
        reference = None
        if reviewed:
            view = await app.inspect_human_review(
                sid, context=HumanReviewContext(recipient="operator", purpose="recovery")
            )
            reference = view.reference
            assert reference is not None
        request = ToolEffectReconciliationRequest(
            **target.model_dump(),
            lookup=True,
            user_input_response=response,
            review_reference=reference,
        )
        events = [e async for e in app.reconcile_tool_effect(request)]
        assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload
        terminal = next(e for e in events if e.type is EventType.TOOL_CALL_COMPLETED)
        before = await store.load_events(sid)
        replay = [e async for e in app.reconcile_tool_effect(request)]
        assert replay == [terminal]
        assert await store.load_events(sid) == before
    finally:
        await app.aclose()
