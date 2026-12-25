"""A wake interrupted during an external call should stay actionable until settled."""

import asyncio

import pytest
from tests.core.test_recovery_owner_settlement import _External
from tests.core.test_sleep_until import _Clock, _sleeping, _work
from tests.core.test_tool_effect_reconciliation_registration import _Reconciler, _spec
from tests.core.test_user_input import _ScriptedProvider

from cayu import AgentSpec, CayuApp, EventType
from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
from cayu.approvals.user_input import PendingUserInput, UserInputResponse, session_wake_tool_result
from cayu.runtime.tool_effects import (
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationRequest,
)
from cayu.sessions import InMemorySessionStore, PendingActionKind, PendingActionQuery
from cayu.tasks import InMemoryTaskStore
from cayu.tasks.session_wakes import (
    SESSION_WAKE_ACTOR_SUBJECT,
    reconcile_session_wakes,
    session_wake_attempts,
)
from cayu.tools import SleepUntilTool


@pytest.mark.anyio
async def test_woken_call_still_needs_attention_after_not_found():
    clock, store = _Clock(), InMemorySessionStore()
    app = CayuApp(
        session_store=store,
        task_store=InMemoryTaskStore(clock=clock),
        clock=clock,
        enable_logging=False,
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
        sid = "wake-not-found"
        pending = PendingUserInput.model_validate(await _sleeping(app, store, sid))
        clock.advance(1)
        assert await asyncio.wait_for(_work(app), 10) == 1
        # The first delivery lost the external acknowledgement. The retry sees
        # the durable start and correctly hands the unresolved call to a person.
        attempts = await session_wake_attempts(app, pending.input_id)
        if len(attempts) == 2:
            clock.now = attempts[-1].available_at
            assert await asyncio.wait_for(_work(app), 10) == 1
        attempts = await session_wake_attempts(app, pending.input_id)
        assert attempts[-1].result == {"outcome": "manual_recovery_required"}
        assert await reconcile_session_wakes(app) == 0
        query = PendingActionQuery(session_id=sid)
        [action] = (await store.query_pending_actions(query)).actions
        assert action.kind is PendingActionKind.MANUAL_RECOVERY
        assert action.tool_call_id == "send"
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
        lookup = ToolEffectReconciliationRequest(
            **target.model_dump(), lookup=True, user_input_response=response
        )
        events = [e async for e in app.reconcile_tool_effect(lookup)]
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        assert events[-1].payload["tool_effect_reconciliation"]["outcome"] == "not_found"
        page = await store.query_pending_actions(query)
        created = await reconcile_session_wakes(app)
        assert ([(a.kind, a.tool_call_id) for a in page.actions], created) == (
            [(PendingActionKind.MANUAL_RECOVERY, "send")],
            0,
        )
    finally:
        await app.aclose()
