"""Receipt recovery must keep a gateway's outer model-call linkage."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

import pytest
from pydantic import SecretStr
from tests.core.test_targeted_tool_grants import _GatewayRememberTool, _Provider
from tests.core.test_tool_effect_reconciliation_registration import _spec

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.messages import ToolResultPart
from cayu.providers.base import ModelStreamEvent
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
from cayu.tools.base import ToolEffect
from cayu.tools.exposure import StaticToolExposurePolicy
from cayu.tools.grants import TargetedToolGrant


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("gateway", [False, True], ids=["direct-control", "gateway"])
def test_receipt_recovery_closes_the_original_gateway_round(backend, gateway, sqlite_resources):
    async def scenario(store):
        calls = []
        lookups = []

        class ExternalRemember(_GatewayRememberTool):
            spec = _GatewayRememberTool.spec.model_copy(
                update={"effect": ToolEffect.EXTERNAL, "max_terminal_payload_bytes": 4096}
            )

            async def run(self, ctx, args):
                calls.append(ctx.idempotency_key)
                raise ConnectionError("remote operation committed but acknowledgement was lost")

        class Provider(_Provider):
            async def stream(self, request):
                self.requests.append(request)
                if len(self.requests) == 1:
                    arguments = {"fact": "verified fact"}
                    if gateway:
                        context = next(
                            message.content[0].text
                            for message in request.messages
                            if message.role == "user"
                            and message.content[0].text.startswith(
                                "Cayu runtime targeted-tool context"
                            )
                        )
                        [descriptor] = json.loads(context.rsplit("\n", 1)[1])["tools"]
                        arguments = {"tool_ref": descriptor["tool_ref"], "arguments": arguments}
                    yield ModelStreamEvent.tool_call(
                        id="remember-call",
                        name="call_tool" if gateway else "remember",
                        arguments=arguments,
                    )
                    yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
                else:
                    yield ModelStreamEvent.text_delta("done")
                    yield ModelStreamEvent.completed({"finish_reason": "stop"})

        class Reconciler:
            async def reconcile(self, *, context, receipt):
                lookups.append(context.tool_call_id)
                return ToolEffectReconciliationResult(
                    outcome="completed",
                    observation="sent",
                    receipt=ToolEffectReceipt(
                        receipt_id="remember-receipt",
                        receipt_schema="deployment",
                        receipt_schema_version=1,
                        tool_call_id=context.tool_call_id,
                        tool_name=context.tool_name,
                        idempotency_key=context.idempotency_key,
                        outcome="completed",
                        message="verified fact was remembered",
                        source="reconciler",
                        observed_at=datetime(2026, 9, 9, tzinfo=UTC),
                    ),
                )

        provider = Provider()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        options = (
            {
                "targeted_tool_mode": "call_tool",
                "tool_exposure_policy": StaticToolExposurePolicy(profile_id="targeted", tools=()),
            }
            if gateway
            else {}
        )
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[ExternalRemember()],
            tool_effect_reconcilers={
                "remember": ToolEffectReconciliationRegistration(
                    reconciler=Reconciler(), spec=_spec(supports_lookup=True)
                )
            },
            **options,
        )
        session_id = "gateway-receipt"
        try:
            initial = [
                event
                async for event in app.run(
                    RunRequest(
                        session_id=session_id,
                        agent_name="assistant",
                        messages=[Message.text("user", "remember this")],
                        tool_grants=(
                            TargetedToolGrant(request_id="remember-once", tool_id="cayu:remember"),
                        )
                        if gateway
                        else (),
                    )
                )
            ]
            assert initial[-1].type is EventType.SESSION_INTERRUPTED
            assert len(calls) == len(provider.requests) == 1
            started = next(event for event in initial if event.type is EventType.TOOL_CALL_STARTED)
            target = await app.inspect_tool_effect(
                session_id,
                tool_round_id=started.payload["tool_round_id"],
                tool_call_id=started.payload["tool_call_id"],
            )
            recovery = ToolEffectReconciliationRequest(**target.model_dump(), lookup=True)
            recovered = [event async for event in app.reconcile_tool_effect(recovery)]
            assert len(calls) == len(lookups) == 1
            assert (await store.load(session_id)).status is SessionStatus.COMPLETED, [
                (event.type.value, event.payload)
                for event in recovered
                if event.type in {EventType.SESSION_FAILED, EventType.SESSION_INTERRUPTED}
            ]
            assert len(provider.requests) == 2
            transcript = await store.load_transcript(session_id)
            results = [
                part
                for message in transcript
                for part in message.content
                if isinstance(part, ToolResultPart)
            ]
            assert len(results) == 1
            assert results[0].tool_name == ("call_tool" if gateway else "remember")
            assert results[0].content == "verified fact was remembered"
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
