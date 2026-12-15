"""Completed results remain authoritative when the tool handles cancellation."""

import asyncio

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, Tool, ToolResult, ToolSpec
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.sessions import InMemorySessionStore
from cayu.sessions.requests import InterruptSessionRequest
from cayu.tools.base import ToolEffect


@pytest.mark.parametrize("effect", [ToolEffect.NONE, ToolEffect.EXTERNAL])
def test_completed_result_is_retained_after_tool_handles_operator_cancellation(effect):
    async def scenario():
        started = asyncio.Event()
        completed = []

        class Send(Tool):
            spec = ToolSpec(
                name="send", effect=effect, parallel_safe=False, max_terminal_payload_bytes=65536
            )

            async def run(self, ctx, args):
                completed.append("receipt-123")
                started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    # Return the definite result of the operation that already finished.
                    return ToolResult(content="sent", structured={"receipt_id": "receipt-123"})

        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(
            ScriptedModelProvider(
                [
                    [
                        ModelStreamEvent.tool_call(id="send-1", name="send", arguments={}),
                        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                    ]
                ]
            ),
            default=True,
        )
        app.register_agent(AgentSpec(name="worker", model="scripted-model"), tools=[Send()])

        async def collect(stream):
            return [event async for event in stream]

        consumer = asyncio.create_task(
            collect(
                app.run(
                    RunRequest(
                        session_id="completed-on-stop",
                        agent_name="worker",
                        messages=[Message.text("user", "send")],
                    )
                )
            )
        )
        try:
            await asyncio.wait_for(started.wait(), 10)
            interruptions = await asyncio.wait_for(
                collect(
                    app.interrupt_session(InterruptSessionRequest(session_id="completed-on-stop"))
                ),
                10,
            )
            await asyncio.wait_for(consumer, 10)
            assert completed == ["receipt-123"]
            assert interruptions[-1].type is EventType.SESSION_INTERRUPTED
            durable = await store.load_events("completed-on-stop")
            terminals = [event for event in durable if event.type is EventType.TOOL_CALL_COMPLETED]
            assert len(terminals) == 1, [
                (event.type.value, event.payload)
                for event in durable
                if event.type in {EventType.TOOL_CALL_FAILED, EventType.TOOL_EFFECT_OUTCOME_UNKNOWN}
            ]
            assert terminals[0].payload["result"]["structured"] == {"receipt_id": "receipt-123"}
        finally:
            if not consumer.done():
                consumer.cancel()
            await asyncio.gather(consumer, return_exceptions=True)
            await app.aclose()

    asyncio.run(scenario())
