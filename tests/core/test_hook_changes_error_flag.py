"""An ``after_tool_call`` hook may turn a success into an error, and an error into a success."""

from __future__ import annotations

import asyncio

import pytest

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import EventType
from cayu.observability.hooks import AfterToolCallDecision, BeforeToolCallDecision, RuntimeHook
from cayu.providers import ModelStreamEvent
from cayu.sessions import SessionStatus
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools import AlwaysRequireApprovalToolPolicy, Tool, ToolEffect, ToolResult, ToolSpec


class _Lookup(Tool):
    def __init__(self, *, is_error: bool, effect: ToolEffect) -> None:
        super().__init__(
            ToolSpec(
                name="lookup",
                description="Look something up.",
                input_schema={"type": "object"},
                effect=effect,
                parallel_safe=effect is ToolEffect.NONE,
            )
        )
        self.is_error = is_error

    async def run(self, ctx, args) -> ToolResult:
        return ToolResult(content="from the tool", is_error=self.is_error)


class _Judge(RuntimeHook):
    def __init__(self, *, is_error: bool, short_circuit: bool) -> None:
        self.is_error, self.short_circuit = is_error, short_circuit

    async def before_tool_call(self, context):
        if not self.short_circuit:
            return None
        cached = ToolResult(content="cached", is_error=not self.is_error)
        return BeforeToolCallDecision(action="short_circuit", synthetic_result=cached)

    async def after_tool_call(self, context):
        judged = ToolResult(content="from the hook", is_error=self.is_error)
        return AfterToolCallDecision(action="modify", modified_result=judged)


@pytest.mark.parametrize("to_error", [True, False])
@pytest.mark.parametrize(
    "case", ["one call", "two calls", "outside effect", "short circuit", "approved"]
)
def test_the_session_goes_on_and_the_event_follows_the_hooks_result(case, to_error, tmp_path):
    calls = 2 if case == "two calls" else 1
    asked = [
        *(
            ModelStreamEvent.tool_call(id=f"call-{number}", name="lookup", arguments={})
            for number in range(calls)
        ),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]
    answered = [
        ModelStreamEvent.text_delta("Done."),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]

    async def scenario():
        provider = ScriptedModelProvider([asked, answered])
        store = SQLiteSessionStore(tmp_path / "sessions.sqlite")
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        effect = ToolEffect.EXTERNAL if case == "outside effect" else ToolEffect.NONE
        app.register_agent(
            AgentSpec(name="assistant", model="model"),
            tools=[_Lookup(is_error=not to_error, effect=effect)],
            tool_policy=AlwaysRequireApprovalToolPolicy() if case == "approved" else None,
            runtime_hooks=[_Judge(is_error=to_error, short_circuit=case == "short circuit")],
        )
        request = RunRequest(
            agent_name="assistant", session_id="s", messages=[Message.text("user", "Look.")]
        )
        events = [event async for event in app.run(request)]
        if case == "approved":
            [asks] = [e for e in events if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]
            approve = ToolApprovalRequest(
                session_id="s",
                approval_id=asks.payload["approval_id"],
                tool_round_id=asks.payload["tool_round_id"],
                tool_call_id=asks.payload["tool_call_id"],
                decision=ToolApprovalDecision.APPROVE,
            )
            async for _ in app.resolve_tool_approval(approve):
                pass
        assert (await store.load("s")).status is SessionStatus.COMPLETED
        ended = [
            event
            for event in await store.load_events("s")
            if event.type in {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED}
        ]
        kind = EventType.TOOL_CALL_FAILED if to_error else EventType.TOOL_CALL_COMPLETED
        assert [event.type for event in ended] == [kind] * calls
        assert {event.payload["result"]["is_error"] for event in ended} == {to_error}
        told = [
            part
            for message in provider.requests[-1].messages
            for part in message.content
            if part.type == "tool_result"
        ]
        assert [(part.content, part.is_error) for part in told] == [
            ("from the hook", to_error)
        ] * calls

    asyncio.run(scenario())
