"""Receipt recovery retains the request policies of queued successor interactions."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest
from tests.core.test_targeted_tool_grants import _codec
from tests.core.test_tool_effect_reconciliation_registration import _spec
from tests.core.test_tool_round_execution_identities import _SequencedProvider, _tool_call_response

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.providers.base import ModelStreamEvent
from cayu.runtime import BeforeStopDecision, LoopPolicy
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.tool_effects import (
    ToolEffectReceipt,
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationRequest,
    ToolEffectReconciliationResult,
)
from cayu.sessions import EnqueueSessionMessageRequest, InMemorySessionStore, SessionStatus
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.base import Tool, ToolEffect, ToolSpec


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("explicit_policies", [False, True], ids=["retained", "explicit"])
def test_queued_successor_retains_request_policies_for_receipt_recovery(
    backend, explicit_policies, tmp_path
):
    async def scenario():
        store = (
            InMemorySessionStore(public_authority_alias_codec=_codec())
            if backend == "memory"
            else SQLiteSessionStore(
                tmp_path / "receipts.sqlite", public_authority_alias_codec=_codec()
            )
        )
        dispatches = []
        lookups = []
        policy_calls = []

        class CompletionPolicy(LoopPolicy):
            @property
            def execution_profile_identity(self):
                return ExecutionProfileBehaviorIdentity(
                    name="tests:queued-receipt-completion-policy",
                    behavior_version="1",
                    implementation_version="1",
                )

            async def before_stop(self, context):
                policy_calls.append(context.session.id)
                return BeforeStopDecision.complete()

        class External(Tool):
            spec = ToolSpec(name="record", effect=ToolEffect.EXTERNAL)

            async def run(self, ctx, args):
                dispatches.append(ctx.idempotency_key)
                raise ConnectionError("external acknowledgement lost")

        class Reconciler:
            async def reconcile(self, *, context, receipt):
                lookups.append(context.tool_call_id)
                return ToolEffectReconciliationResult(
                    outcome="completed",
                    observation="sent",
                    receipt=ToolEffectReceipt(
                        receipt_id="queued-operation-receipt",
                        receipt_schema="deployment",
                        receipt_schema_version=1,
                        tool_call_id=context.tool_call_id,
                        tool_name=context.tool_name,
                        idempotency_key=context.idempotency_key,
                        outcome="completed",
                        message="external operation confirmed",
                        source="reconciler",
                        observed_at=datetime(2026, 9, 9, tzinfo=UTC),
                    ),
                )

        policies = (CompletionPolicy(),)
        provider = _SequencedProvider(
            [
                [ModelStreamEvent.text_delta("first answer"), ModelStreamEvent.completed()],
                _tool_call_response(7),
                [ModelStreamEvent.text_delta("recorded"), ModelStreamEvent.completed()],
            ]
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[External()],
            tool_effect_reconcilers={
                "record": ToolEffectReconciliationRegistration(
                    reconciler=Reconciler(), spec=_spec(supports_lookup=True)
                )
            },
        )
        session_id = "queued-receipt-policy"
        try:
            initial = []
            queued = False
            async for event in app.run(
                RunRequest(
                    session_id=session_id,
                    agent_name="assistant",
                    messages=[Message.text("user", "answer the first question")],
                    loop_policies=policies,
                )
            ):
                initial.append(event)
                if event.type is EventType.MODEL_STARTED and not queued:
                    await app.enqueue_session_message(
                        EnqueueSessionMessageRequest(
                            session_id=session_id,
                            idempotency_key="record-next",
                            content="record the value",
                            delivery_mode="on_idle",
                        )
                    )
                    queued = True
            assert len(dispatches) == 1
            started = next(event for event in initial if event.type is EventType.TOOL_CALL_STARTED)
            first = next(
                event for event in initial if event.type is EventType.INTERACTION_COMPLETED
            )
            assert started.interaction_id != first.interaction_id
            assert (await store.load(session_id)).status is SessionStatus.INTERRUPTED
            target = await app.inspect_tool_effect(
                session_id,
                tool_round_id=started.payload["tool_round_id"],
                tool_call_id=started.payload["tool_call_id"],
            )
            recovered = [
                event
                async for event in app.reconcile_tool_effect(
                    ToolEffectReconciliationRequest(
                        **target.model_dump(),
                        lookup=True,
                        **({"loop_policies": policies} if explicit_policies else {}),
                    )
                )
            ]
            assert (await store.load(session_id)).status is SessionStatus.COMPLETED, recovered
            assert len(dispatches) == len(lookups) == 1
            assert policy_calls == [session_id, session_id]
        finally:
            await app.aclose()
            if backend == "sqlite":
                await store.close()

    asyncio.run(scenario())
