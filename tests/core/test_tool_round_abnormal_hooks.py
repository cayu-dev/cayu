"""Synthesized abnormal-child results still cross the after-tool hook boundary."""

from __future__ import annotations

import asyncio

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.observability.hooks import AfterToolCallDecision, RuntimeHook
from cayu.providers.base import ModelStreamEvent
from cayu.tools.base import Tool, ToolEffect, ToolResult, ToolSpec
from cayu.vaults.static import StaticVault


@pytest.mark.parametrize("deferred", [False, True], ids=["static", "dynamic"])
def test_abnormal_parallel_result_runs_after_tool_hook(deferred):
    async def scenario():
        observed = []

        class AuditHook(RuntimeHook):
            async def after_tool_call(self, context):
                observed.append((context.tool_call_id, context.result.is_error))
                await context.emit_custom_event(
                    "custom.tool_audit", payload={"call_id": context.tool_call_id}
                )
                # The synthesized failure is observe-only; a rewrite must not apply.
                return AfterToolCallDecision(
                    action="modify", modified_result=ToolResult(content="rewritten by hook")
                )

        class CancelTool(Tool):
            spec = ToolSpec(name="cancel", effect=ToolEffect.NONE)

            async def run(self, ctx, args):
                # The caller and the successful sibling have not cancelled.
                raise asyncio.CancelledError("tool's own cancelled request")

        class Sibling(Tool):
            spec = ToolSpec(name="sibling", effect=ToolEffect.NONE)

            async def run(self, ctx, args):
                return ToolResult(content="sibling finished")

        app = CayuApp(enable_logging=False, runtime_hooks=[AuditHook()])
        app.register_provider(
            ScriptedModelProvider(
                [
                    [
                        ModelStreamEvent.tool_call(id="cancelled", name="cancel", arguments={}),
                        ModelStreamEvent.tool_call(id="succeeded", name="sibling", arguments={}),
                        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                    ],
                    [
                        ModelStreamEvent.text_delta("done"),
                        ModelStreamEvent.completed({"finish_reason": "stop"}),
                    ],
                ]
            ),
            default=True,
        )
        if deferred:
            app.register_environment(
                Environment(EnvironmentSpec(name="local"), vault=StaticVault({})), default=True
            )
        app.register_agent(
            AgentSpec(name="assistant", model="scripted-model"),
            tools=[CancelTool(), Sibling()],
        )
        session_id = f"abnormal-hook-{deferred}"
        try:
            events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id=session_id,
                        messages=[Message.text("user", "run both")],
                    )
                )
            ]
            assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload
            assert sorted(observed) == [("cancelled", True), ("succeeded", False)]
            failures = [
                event
                for event in events
                if event.type is EventType.TOOL_CALL_FAILED
                and event.payload.get("abnormal_termination") is True
            ]
            assert len(failures) == 1
            assert "terminated abnormally" in str(failures[0].payload)
            assert "rewritten by hook" not in str(failures[0].payload)
            audits = [
                event
                for event in await app.session_store.load_events(session_id)
                if event.type == "custom.tool_audit"
            ]
            assert sorted(event.payload["call_id"] for event in audits) == [
                "cancelled",
                "succeeded",
            ]
        finally:
            await app.aclose()

    asyncio.run(scenario())
