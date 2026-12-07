"""Receipt settlement preserves the policies of the interrupted invocation."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest
from pydantic import SecretStr
from tests.core._workload_secret_support import RequireApprovalPolicy
from tests.core.test_tool_effect_reconciliation_registration import _spec
from tests.core.test_tool_round_execution_identities import _SequencedProvider, _tool_call_response

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.providers.base import ModelStreamEvent
from cayu.runtime import BeforeStopDecision, LoopPolicy
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicAuthorityAliasKeyring
from cayu.runtime.tool_effects import (
    ToolEffectReceipt,
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationRequest,
    ToolEffectReconciliationResult,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.base import Tool, ToolEffect, ToolSpec


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("approval", [False, True], ids=["ordinary", "approval"])
@pytest.mark.parametrize("policy_scope", ["agent", "request"])
def test_receipt_recovery_retains_invocation_loop_policy(
    backend, approval, policy_scope, sqlite_resources
):
    async def scenario(store):
        dispatches = []
        lookups = []
        policy_calls = []

        class CompletionPolicy(LoopPolicy):
            @property
            def execution_profile_identity(self):
                return ExecutionProfileBehaviorIdentity(
                    name="tests:receipt-completion-policy",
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
                        receipt_id="policy-receipt",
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

        policy = CompletionPolicy()
        request_policies = (policy,) if policy_scope == "request" else ()
        provider = _SequencedProvider(
            [
                _tool_call_response(7),
                [
                    ModelStreamEvent.text_delta("done"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ],
            ]
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[External()],
            loop_policies=(policy,) if policy_scope == "agent" else (),
            tool_policy=RequireApprovalPolicy() if approval else None,
            tool_effect_reconcilers={
                "record": ToolEffectReconciliationRegistration(
                    reconciler=Reconciler(), spec=_spec(supports_lookup=True)
                )
            },
        )
        session_id = "receipt-request-policy"
        try:
            initial = [
                event
                async for event in app.run(
                    RunRequest(
                        session_id=session_id,
                        agent_name="assistant",
                        messages=[Message.text("user", "record the value")],
                        loop_policies=request_policies,
                    )
                )
            ]
            if approval:
                pending = (await store.load_checkpoint(session_id))["pending_tool_approval"]
                initial = [
                    event
                    async for event in app.resolve_tool_approval(
                        ToolApprovalRequest(
                            session_id=session_id,
                            approval_id=pending["approval_id"],
                            tool_round_id=pending["tool_round_id"],
                            tool_call_id=pending["tool_call_id"],
                            decision=ToolApprovalDecision.APPROVE,
                            loop_policies=request_policies,
                        )
                    )
                ]
            assert len(dispatches) == 1
            started = next(e for e in initial if e.type is EventType.TOOL_CALL_STARTED)
            target = await app.inspect_tool_effect(
                session_id,
                tool_round_id=started.payload["tool_round_id"],
                tool_call_id=started.payload["tool_call_id"],
            )
            request = ToolEffectReconciliationRequest(**target.model_dump(), lookup=True)
            recovered = [event async for event in app.reconcile_tool_effect(request)]
            assert (await store.load(session_id)).status is SessionStatus.COMPLETED, [
                (event.type.value, event.payload) for event in recovered
            ]
            assert len(dispatches) == len(lookups) == 1
            assert policy_calls == [session_id]
        finally:
            await app.aclose()

    async def run():
        codec = PublicAuthorityAliasCodec(
            PublicAuthorityAliasKeyring(active_key_id="test", keys={"test": SecretStr("A" * 43)})
        )
        async with sqlite_resources:
            store = (
                InMemorySessionStore(public_authority_alias_codec=codec)
                if backend == "memory"
                else sqlite_resources.own(
                    SQLiteSessionStore(
                        sqlite_resources.path("sessions.db"), public_authority_alias_codec=codec
                    )
                )
            )
            await scenario(store)

    asyncio.run(run())
