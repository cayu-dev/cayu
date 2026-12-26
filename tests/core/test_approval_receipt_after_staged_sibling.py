"""The last receipt in an approved round should close over a staged result."""

import pytest
from tests.core.test_recovery_owner_settlement import _calls, _done, _External, _Reconciler
from tests.core.test_tool_effect_reconciliation_registration import _spec
from tests.runtime.runtime_provider_support import VersionedFakeProvider
from tests.runtime.runtime_tool_support import PureRecordingTool

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals import ToolApprovalRequest
from cayu.runtime.tool_effects import (
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationRequest,
)
from cayu.sessions import InMemorySessionStore
from cayu.tools import AlwaysRequireApprovalToolPolicy


@pytest.mark.anyio
async def test_approval_closes_when_receipt_settles_last_unresolved_call():
    sid = "last-receipt"
    provider = VersionedFakeProvider([_calls("side_effect", "record"), _done()])
    store = InMemorySessionStore()
    first = PureRecordingTool()
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[first, _External()],
        tool_policy=AlwaysRequireApprovalToolPolicy(),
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
        gate = next(e.payload for e in initial if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)
        approval = ToolApprovalRequest(
            session_id=sid,
            decision="approve",
            **{k: gate[k] for k in ("approval_id", "tool_round_id", "tool_call_id")},
        )
        interrupted = [e async for e in app.resolve_tool_approval(approval)]
        assert interrupted[-1].type is EventType.SESSION_INTERRUPTED
        assert len(first.calls) == 1
        [stage] = (await store.load_checkpoint(sid))["pending_tool_round"]["staged_terminals"]
        assert stage["tool_call_id"] == "call_side_effect"
        assert stage["event"]["payload"]["result"]["content"] == "recorded"
        start = next(
            e.payload
            for e in interrupted
            if e.type is EventType.TOOL_CALL_STARTED and e.tool_name == "record"
        )
        target = await app.inspect_tool_effect(
            sid, tool_round_id=start["tool_round_id"], tool_call_id=start["tool_call_id"]
        )
        lookup = ToolEffectReconciliationRequest(**target.model_dump(), lookup=True)
        finished = [e async for e in app.reconcile_tool_effect(lookup)]
        assert any(e.type is EventType.TOOL_EFFECT_RECEIPT_VALIDATED for e in finished)
        assert finished[-1].type is EventType.SESSION_COMPLETED, finished[-1].payload.get("error")
        assert len(first.calls) == 1 and len(provider.requests) == 2
    finally:
        await app.aclose()
