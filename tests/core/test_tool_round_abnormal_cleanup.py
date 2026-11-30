"""Abnormal-child terminal synthesis retains the child's runner cleanup receipt."""

from __future__ import annotations

import asyncio

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.messages import ToolResultPart
from cayu.providers.base import ModelStreamEvent
from cayu.runners.base import ExecCommand, ExecResult, Runner, attach_cancellation_artifacts
from cayu.tools.base import Tool, ToolEffect, ToolResult, ToolSpec
from cayu.vaults.static import StaticVault

CLEANUP = {
    "type": "cayu.runner_cleanup.v1",
    "adapter": "lambda-microvm",
    "action": "kill_command",
    "status": "completed",
    "timeout_s": 5.0,
}


@pytest.mark.parametrize("effect", [ToolEffect.NONE, ToolEffect.IDEMPOTENT])
@pytest.mark.parametrize("deferred", [False, True], ids=["static", "dynamic"])
def test_abnormal_parallel_child_keeps_its_cleanup_receipt(effect, deferred):
    async def scenario():
        cleanups = []

        class CancelledRunner(Runner):
            async def exec(self, command: ExecCommand, **kwargs) -> ExecResult:
                # An independently cancelled adapter request, not caller cancellation
                # or TaskGroup cancellation caused by a sibling's failure.
                cancellation = asyncio.CancelledError("adapter request cancelled")
                cleanups.append(CLEANUP)
                attach_cancellation_artifacts(cancellation, [CLEANUP])
                raise cancellation

        class Inspect(Tool):
            spec = ToolSpec(name="inspect", effect=effect)

            async def run(self, ctx, args):
                await ctx.runner.exec(ExecCommand.process("inspect"))
                return ToolResult(content="unreachable")

        class Sibling(Tool):
            spec = ToolSpec(name="sibling", effect=ToolEffect.NONE)

            async def run(self, ctx, args):
                return ToolResult(content="sibling finished")

        app = CayuApp(enable_logging=False)
        app.register_provider(
            ScriptedModelProvider(
                [
                    [
                        ModelStreamEvent.tool_call(id="cancelled", name="inspect", arguments={}),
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
        app.register_environment(
            Environment(
                EnvironmentSpec(name="local"),
                runner=CancelledRunner(),
                vault=StaticVault({}) if deferred else None,
            ),
            default=True,
        )
        app.register_agent(
            AgentSpec(name="assistant", model="scripted-model"),
            tools=[Inspect(), Sibling()],
        )
        session_id = f"abnormal-cleanup-{effect.value}-{deferred}"
        try:
            events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id=session_id,
                        messages=[Message.text("user", "inspect and run the sibling")],
                    )
                )
            ]
            assert cleanups == [CLEANUP]
            assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload
            results = {
                part.tool_call_id: part
                for message in await app.session_store.load_transcript(session_id)
                for part in message.content
                if isinstance(part, ToolResultPart)
            }
            assert set(results) == {"cancelled", "succeeded"}
            assert results["cancelled"].is_error is True
            assert results["succeeded"].artifacts == []
            assert results["cancelled"].artifacts == [CLEANUP]
        finally:
            await app.aclose()

    asyncio.run(scenario())
