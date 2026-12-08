"""Manual outcomes retain the model-call identity of gateway invocations."""

from __future__ import annotations

import asyncio
import json

import pytest
from pydantic import SecretStr
from tests.core.test_targeted_tool_grants import _GatewayRememberTool, _Provider

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals.tools import (
    ToolApprovalDecision,
    ToolApprovalRecoveryOutcome,
    ToolApprovalRecoveryRequest,
    ToolApprovalRequest,
)
from cayu.messages import ToolResultPart
from cayu.providers.base import ModelStreamEvent
from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicAuthorityAliasKeyring
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.exposure import StaticToolExposurePolicy
from cayu.tools.grants import TargetedToolGrant
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy
from cayu.tools.rounds import ToolRoundRecoveryRequest


class _LostTerminal:
    invocation_lifecycle_command_version = 1
    failed_terminal_once = False

    async def append_events(self, session_id, events):
        if not self.failed_terminal_once and any(
            event.type is EventType.TOOL_CALL_COMPLETED for event in events
        ):
            self.failed_terminal_once = True
            raise ConnectionError("terminal tool event unavailable")
        await super().append_events(session_id, events)


class _MemoryStore(_LostTerminal, InMemorySessionStore):
    invocation_lifecycle_command_version = 1


class _SQLiteStore(_LostTerminal, SQLiteSessionStore):
    invocation_lifecycle_command_version = 1


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("gateway", [False, True], ids=["direct", "gateway"])
@pytest.mark.parametrize("gate", ["ordinary", "approval"])
def test_manual_recovery_closes_the_original_model_call(backend, gateway, gate, sqlite_resources):
    async def scenario(store):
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

        provider = Provider()
        tool = _GatewayRememberTool()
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
            tools=[tool],
            tool_policy=AlwaysRequireApprovalToolPolicy() if gate == "approval" else None,
            **options,
        )
        session_id = "manual-gateway"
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
            approval = None
            if gate == "approval":
                approval = next(
                    event
                    for event in initial
                    if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
                )
                initial = [
                    event
                    async for event in app.resolve_tool_approval(
                        ToolApprovalRequest(
                            session_id=session_id,
                            approval_id=approval.payload["approval_id"],
                            tool_round_id=approval.payload["tool_round_id"],
                            tool_call_id=approval.payload["tool_call_id"],
                            decision=ToolApprovalDecision.APPROVE,
                        )
                    )
                ]
            assert store.failed_terminal_once
            assert len(tool.calls) == len(provider.requests) == 1
            started = next(event for event in initial if event.type is EventType.TOOL_CALL_STARTED)
            fields = {
                "session_id": session_id,
                "tool_call_id": started.payload["tool_call_id"],
                "outcome": ToolApprovalRecoveryOutcome.COMPLETED,
                "message": "verified fact was remembered",
            }
            if approval is None:
                stream = app.recover_tool_round(
                    ToolRoundRecoveryRequest(round_id=started.payload["tool_round_id"], **fields)
                )
            else:
                stream = app.recover_tool_approval(
                    ToolApprovalRecoveryRequest(
                        approval_id=approval.payload["approval_id"],
                        tool_round_id=started.payload["tool_round_id"],
                        **fields,
                    )
                )
            recovered = [event async for event in stream]
            assert (await store.load(session_id)).status is SessionStatus.COMPLETED, [
                (event.type.value, event.payload)
                for event in recovered
                if event.type in {EventType.SESSION_FAILED, EventType.SESSION_INTERRUPTED}
            ]
            assert len(tool.calls) == 1
            assert len(provider.requests) == 2
            results = [
                part
                for message in await store.load_transcript(session_id)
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
                _MemoryStore(public_authority_alias_codec=codec)
                if backend == "memory"
                else sqlite_resources.own(
                    _SQLiteStore(
                        sqlite_resources.path("sessions.db"), public_authority_alias_codec=codec
                    )
                )
            )
            await scenario(store)

    asyncio.run(run())
