"""Replaying a recorded reconciliation observation rechecks current review permission."""

import asyncio

import pytest
from tests.core.test_human_review import CONTEXT
from tests.core.test_human_review_recovery import (
    RecordedReviewEffectReconciler,
    RecoveryPolicy,
    interrupted_decision,
    receipt_recovery_request,
)
from tests.core.test_recovery_owner_settlement import _External
from tests.core.test_sleep_until import _Clock, _sleeping
from tests.core.test_tool_effect_reconciliation_registration import _Reconciler as _NotFoundLookup
from tests.core.test_tool_effect_reconciliation_registration import _spec
from tests.core.test_user_input import _ScriptedProvider

from cayu import AgentSpec, CayuApp
from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
from cayu.approvals.review import HumanReviewDenied
from cayu.approvals.tools import ToolApprovalRecoveryOutcome, ToolApprovalRecoveryRequest
from cayu.approvals.user_input import (
    PendingUserInput,
    UserInputRecoveryRequest,
    UserInputResponse,
    session_wake_tool_result,
)
from cayu.events import EventType
from cayu.runtime.tool_effects import (
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationRequest,
    ToolEffectReconciliationResult,
)
from cayu.sessions import InMemorySessionStore
from cayu.tasks import InMemoryTaskStore
from cayu.tasks.session_wakes import (
    SESSION_WAKE_ACTOR_SUBJECT,
    SessionWakeNotContinued,
    deliver_session_wake,
)
from cayu.tools import SleepUntilTool


@pytest.mark.parametrize("approval", [False, True])
def test_observation_replay_rechecks_review_permission(monkeypatch, approval):
    async def observe(self, *, context, receipt):
        return ToolEffectReconciliationResult(outcome="not_found", observation="outcome_unknown")

    monkeypatch.setattr(RecordedReviewEffectReconciler, "reconcile", observe)

    async def scenario():
        app, store, policy, tool, original, view = await interrupted_decision(approval=approval)
        common = {
            "session_id": view.session_id,
            "tool_call_id": "call_first",
            "outcome": ToolApprovalRecoveryOutcome.COMPLETED,
            "message": "Completed externally.",
            "review_reference": view.reference,
        }
        if approval:
            recovery = ToolApprovalRecoveryRequest(
                **common,
                approval_id=view.interaction_id,
                tool_round_id=view.tool_round_id,
            )
        else:
            recovery = UserInputRecoveryRequest(
                **common,
                input_id=view.interaction_id,
                answer=original.answer,
                answer_review_reference=original.review_reference,
            )
        request = await receipt_recovery_request(app, recovery)
        events = [event async for event in app.reconcile_tool_effect(request)]
        assert any(event.type is EventType.TOOL_EFFECT_RECONCILIATION_OBSERVED for event in events)
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        before = await store.load_events("review-session")
        policy.can_decide = False
        with pytest.raises(HumanReviewDenied):
            _ = [event async for event in app.reconcile_tool_effect(request)]
        assert await store.load_events("review-session") == before
        assert tool.calls == [{"value": "first"}]

    asyncio.run(scenario())


@pytest.mark.anyio
@pytest.mark.parametrize("reviewed", [False, True])
async def test_wake_observation_replay_requires_only_current_recovery_permission(reviewed):
    sid = "review-session"
    clock, store = _Clock(), InMemorySessionStore()
    policy = RecoveryPolicy() if reviewed else None
    async with CayuApp(
        session_store=store,
        task_store=InMemoryTaskStore(clock=clock),
        clock=clock,
        enable_logging=False,
        human_review_policy=policy,
    ) as app:
        app.register_provider(
            _ScriptedProvider(
                [("sleep", "sleep_until", {"duration_seconds": 1}), ("send", "record", {})]
            ),
            default=True,
        )
        app.register_agent(
            AgentSpec(name="sleeper", model="test"),
            tools=[SleepUntilTool(), _External()],
            tool_effect_reconcilers={
                "record": ToolEffectReconciliationRegistration(
                    reconciler=_NotFoundLookup(), spec=_spec(supports_lookup=True)
                )
            },
        )
        pending = PendingUserInput.model_validate(await _sleeping(app, store, sid))
        clock.advance(1)
        with pytest.raises(SessionWakeNotContinued):
            await deliver_session_wake(app, session_id=sid, wake_id=pending.input_id)
        target = await app.inspect_tool_effect(
            sid, tool_round_id=pending.tool_round_id, tool_call_id="send"
        )
        reference = None
        if policy is not None:
            reference = (await app.inspect_human_review(sid, context=CONTEXT)).reference
            assert reference is not None
        request = ToolEffectReconciliationRequest(
            **target.model_dump(),
            lookup=True,
            review_reference=reference,
            user_input_response=UserInputResponse(
                session_id=sid,
                input_id=pending.input_id,
                answer=session_wake_tool_result(pending),
                resolved_by=ResolutionActor(
                    subject=SESSION_WAKE_ACTOR_SUBJECT, source=ResolutionActorSource.SYSTEM
                ),
            ),
        )
        events = [event async for event in app.reconcile_tool_effect(request)]
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        [observation] = [
            e for e in events if e.type is EventType.TOOL_EFFECT_RECONCILIATION_OBSERVED
        ]
        assert observation.payload["result"]["outcome"] == "not_found"
        before = await store.load_events(sid)
        assert [event async for event in app.reconcile_tool_effect(request)] == [observation]
        if policy is not None:
            policy.can_decide = False
            with pytest.raises(HumanReviewDenied):
                _ = [event async for event in app.reconcile_tool_effect(request)]
        assert await store.load_events(sid) == before
