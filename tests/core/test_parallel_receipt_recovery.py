"""A verified receipt for one call does not settle an unrelated pending result."""

import asyncio

import pytest
from tests.core.test_recovery_owner_settlement import _calls, _done, _External, _Reconciler
from tests.core.test_tool_effect_reconciliation_registration import _spec
from tests.runtime.runtime_provider_support import VersionedFakeProvider
from tests.runtime.runtime_tool_support import PureRecordingTool

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals.tools import ToolApprovalRecoveryOutcome
from cayu.runtime.tool_effects import (
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationRequest,
)
from cayu.sessions import InMemorySessionStore
from cayu.tools import ToolEffect
from cayu.tools.rounds import ToolRoundRecoveryRequest


@pytest.mark.anyio
async def test_receipt_preserves_manual_recovery_of_parallel_call():
    sid = "mixed-receipt"
    entered = asyncio.Event()
    dispatched = []

    class Writer(PureRecordingTool):
        spec = PureRecordingTool.spec.model_copy(update={"effect": ToolEffect.IDEMPOTENT})

        async def run(self, ctx, args):
            dispatched.append(ctx.idempotency_key)
            entered.set()
            await asyncio.Event().wait()

    class External(_External):
        async def run(self, ctx, args):
            await asyncio.wait_for(entered.wait(), timeout=5)
            return await super().run(ctx, args)

    provider = VersionedFakeProvider([_calls("record", "side_effect"), _done()])
    store = InMemorySessionStore()
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[External(), Writer()],
        tool_effect_reconcilers={
            "record": ToolEffectReconciliationRegistration(
                reconciler=_Reconciler(), spec=_spec(supports_lookup=True)
            )
        },
    )
    try:
        request = RunRequest(
            session_id=sid, agent_name="assistant", messages=[Message.text("user", "run both")]
        )
        initial = [e async for e in app.run(request)]
        assert initial[-1].type is EventType.SESSION_INTERRUPTED
        assert len(dispatched) == 1
        events = await store.load_events(sid)
        starts = {e.tool_name: e.payload for e in events if e.type is EventType.TOOL_CALL_STARTED}
        assert set(starts) == {"record", "side_effect"}
        assert not (await store.load_checkpoint(sid))["pending_tool_round"]["staged_terminals"]
        assert not any(
            e.type in {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED} for e in events
        )
        target = await app.inspect_tool_effect(
            sid,
            tool_round_id=starts["record"]["tool_round_id"],
            tool_call_id=starts["record"]["tool_call_id"],
        )
        lookup = ToolEffectReconciliationRequest(**target.model_dump(), lookup=True)
        partial = [e async for e in app.reconcile_tool_effect(lookup)]
        assert any(e.type is EventType.TOOL_EFFECT_RECEIPT_VALIDATED for e in partial)
        assert len(provider.requests) == 1, [(e.type, e.tool_name) for e in partial]
        assert partial[-1].type is EventType.SESSION_INTERRUPTED
        assert partial[-1].payload["manual_recovery_required"] is True
        manual = ToolRoundRecoveryRequest(
            session_id=sid,
            round_id=target.tool_round_id,
            tool_call_id=starts["side_effect"]["tool_call_id"],
            outcome=ToolApprovalRecoveryOutcome.COMPLETED,
            message="Write confirmed",
        )
        completed = [e async for e in app.recover_tool_round(manual)]
        assert completed[-1].type is EventType.SESSION_COMPLETED
        assert len(provider.requests) == 2 and len(dispatched) == 1
    finally:
        await app.aclose()
