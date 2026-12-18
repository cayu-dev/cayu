"""A limit stop consumes a reconciled approval result just like an ordinary close."""

import asyncio
from datetime import UTC, datetime, timedelta

from tests.core.test_approval_adoption_prior_effect import _LostAcknowledgement, _TrackerLookup
from tests.core.test_tool_approval_profile_adoption import _approve, _AskFirst, _collect, _Reporter
from tests.core.test_tool_effect_reconciliation_registration import _spec

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.budgets.run_limits import RunLimits
from cayu.runtime._tool_effect_state import ToolEffectStateOwner
from cayu.runtime.tool_effects import (
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationRequest,
)
from cayu.sessions.memory import InMemorySessionStore


def test_limit_closed_approval_replays_consumed_receipt():
    async def scenario():
        now = datetime.now(UTC)
        store = InMemorySessionStore()
        tool = _LostAcknowledgement()
        provider = _Reporter()
        app = CayuApp(session_store=store, clock=lambda: now, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="reporter", model="fake-model", system_prompt="File bugs."),
            tools=[tool],
            tool_policy=_AskFirst(),
            tool_effect_reconcilers={
                "file_bug": ToolEffectReconciliationRegistration(
                    reconciler=_TrackerLookup(), spec=_spec(supports_lookup=True)
                )
            },
        )
        session_id = "bug-report"
        try:
            initial = await _collect(
                app.run(
                    RunRequest(
                        agent_name="reporter",
                        session_id=session_id,
                        messages=[Message.text("user", "Save crashes the editor.")],
                        limits=RunLimits(max_elapsed_seconds=600, scope="session"),
                    )
                )
            )
            gate = next(e for e in initial if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)
            interrupted = await _collect(app.resolve_tool_approval(_approve(gate.payload)))
            assert interrupted[-1].type is EventType.SESSION_INTERRUPTED
            session = await store.load(session_id)
            approval = (await store.load_checkpoint(session_id))["pending_tool_approval"]
            effect = await ToolEffectStateOwner(store).resolve_call(
                session, tool_round_id=approval["tool_round_id"], tool_call_id="call-1"
            )
            assert effect.state == "outcome_unknown"
            request = ToolEffectReconciliationRequest(
                session_id=session_id,
                session_instance_id=session.instance_id,
                tool_round_id=effect.intent.tool_round_id,
                tool_call_id=effect.intent.tool_call_id,
                tool_name=effect.intent.tool_name,
                idempotency_key=effect.intent.idempotency_key,
                expected_run_epoch=session.run_epoch,
                expected_revision=effect.revision,
                lookup=True,
            )
            now = session.created_at + timedelta(seconds=601)
            recovered = await _collect(app.reconcile_tool_effect(request))
            [terminal] = [e for e in recovered if e.type is EventType.TOOL_CALL_COMPLETED]
            assert recovered[-1].type is EventType.SESSION_INTERRUPTED, recovered[-1].payload
            receipt = await store.load_runtime_publication_receipt(
                session_id, f"approval-close:{approval['approval_id']}"
            )
            assert receipt is not None, recovered[-1].payload
            assert receipt.intent["requested_decision"] == "approve"
            assert receipt.intent["decision"] == "limit_reached"
            before = await store.load_events(session_id)
            replay = await _collect(app.reconcile_tool_effect(request))
            assert replay == [terminal]
            assert await store.load_events(session_id) == before
            assert len(tool.calls) == len(provider.requests) == 1
        finally:
            await app.aclose()

    asyncio.run(scenario())
