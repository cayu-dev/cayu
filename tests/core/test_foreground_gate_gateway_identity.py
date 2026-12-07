"""Foreground child recovery keeps the model-facing targeted-call identity."""

from __future__ import annotations

import asyncio
import json

import pytest
from pydantic import SecretStr
from tests.core.test_foreground_subagent_recovery import _identity, _Provider

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals.tools import ToolApprovalRequest
from cayu.approvals.user_input import UserInputResponse
from cayu.messages import ToolResultPart
from cayu.providers.base import ModelStreamEvent
from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicAuthorityAliasKeyring
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.queries import SessionQuery
from cayu.sessions.records import SessionStatus
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.exposure import StaticToolExposurePolicy
from cayu.tools.grants import TargetedToolGrant
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy
from cayu.tools.subagents import SubagentSpec, SubagentTool
from cayu.tools.user_input import UserInputTool


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("gateway", [False, True], ids=["direct", "gateway"])
def test_foreground_child_gate_recovery_retains_gateway_identity(
    backend, gateway, sqlite_resources
):
    async def scenario(store):
        class Provider(_Provider):
            async def stream(self, request):
                if not self.requests and gateway:
                    context = next(
                        message.content[0].text
                        for message in request.messages
                        if message.role == "user"
                        and message.content[0].text.startswith("Cayu runtime targeted-tool context")
                    )
                    [descriptor] = json.loads(context.rsplit("\n", 1)[1])["tools"]
                    self._responses[0][0] = ModelStreamEvent.tool_call(
                        id="delegate",
                        name="call_tool",
                        arguments={
                            "tool_ref": descriptor["tool_ref"],
                            "arguments": {"agent": "child", "task": "work"},
                        },
                    )
                async for event in super().stream(request):
                    yield event

        calls = [
            ModelStreamEvent.tool_call(
                id="delegate", name="subagent", arguments={"agent": "child", "task": "work"}
            )
        ]
        provider = Provider(
            [
                [*calls, ModelStreamEvent.completed()],
                [
                    ModelStreamEvent.tool_call(
                        id="child-question", name="ask_user", arguments={"question": "Continue?"}
                    ),
                    ModelStreamEvent.completed(),
                ],
                [ModelStreamEvent.text_delta("child done"), ModelStreamEvent.completed()],
                [ModelStreamEvent.text_delta("parent done"), ModelStreamEvent.completed()],
            ]
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="parent", model="test"),
            tools=[
                SubagentTool(
                    app,
                    agents={"child": SubagentSpec(agent_name="child")},
                    execution_profile_identity=_identity("gateway-subagent"),
                ),
                UserInputTool(),
            ],
            tool_policy=AlwaysRequireApprovalToolPolicy(tools=["subagent"]),
            **(
                {
                    "targeted_tool_mode": "call_tool",
                    "tool_exposure_policy": StaticToolExposurePolicy(
                        profile_id="targeted-child", tools=("ask_user",)
                    ),
                }
                if gateway
                else {}
            ),
        )
        app.register_agent(AgentSpec(name="child", model="test"), tools=[UserInputTool()])
        try:
            initial = [
                event
                async for event in app.run(
                    RunRequest(
                        session_id="parent",
                        agent_name="parent",
                        messages=[Message.text("user", "go")],
                        tool_grants=(
                            TargetedToolGrant(request_id="delegate-once", tool_id="cayu:subagent"),
                        )
                        if gateway
                        else (),
                    )
                )
            ]
            approval = next(e for e in initial if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)
            resolution = app.resolve_tool_approval(
                ToolApprovalRequest(
                    session_id="parent",
                    approval_id=approval.payload["approval"]["approval_id"],
                    tool_round_id=approval.payload["tool_round_id"],
                    tool_call_id=approval.payload["tool_call_id"],
                    decision="approve",
                )
            )
            resumed = [event async for event in resolution]
            assert any(
                e.payload.get("interruption_type") == "waiting_on_child_action" for e in resumed
            )
            [child] = (await store.list_sessions(SessionQuery(parent_session_id="parent"))).sessions
            checkpoint = await store.load_checkpoint(child.id)
            [
                event
                async for event in app.resolve_user_input(
                    UserInputResponse(
                        session_id=child.id,
                        input_id=checkpoint["pending_user_input"]["input_id"],
                        answer="yes",
                    )
                )
            ]
            assert (await store.load(child.id)).status is SessionStatus.COMPLETED
            events = await store.load_events("parent")
            assert (await store.load("parent")).status is SessionStatus.COMPLETED, [
                (event.type.value, event.payload.get("error"), event.payload.get("error_type"))
                for event in events
                if event.type in {EventType.SESSION_FAILED, EventType.SESSION_INTERRUPTED}
            ]
            results = [
                part
                for message in await store.load_transcript("parent")
                for part in message.content
                if isinstance(part, ToolResultPart) and part.tool_call_id == "delegate"
            ]
            assert len(results) == 1
            assert results[0].tool_name == ("call_tool" if gateway else "subagent")
            assert "child done" in results[0].content
            assert len(provider.requests) == 4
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
