"""Knowledge usage telemetry shares the active invocation's secret boundary."""

import asyncio

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, Tool, ToolSpec
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.knowledge.records import KnowledgeEntry
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.providers import ModelStreamEvent
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
from cayu.tools.base import ToolEffect
from cayu.tools.knowledge import SearchKnowledgeTool
from cayu.vaults import SecretRef, StaticVault
from cayu.vaults.redaction import REDACTED_SECRET


def test_lookup_event_uses_resolved_invocation_redactor() -> None:
    async def scenario():
        secret = "fake-value-for-lookup"
        entry_id = f"invoice-{secret}"
        scope = KnowledgeAccessScope.privileged()
        knowledge = InMemoryKnowledgeStore(access_scope=scope)
        await knowledge.create_entry(KnowledgeEntry(id=entry_id, text="invoice guidance"))

        class Lookup(Tool):
            spec = ToolSpec(name="lookup", effect=ToolEffect.NONE)

            async def run(self, ctx, args):
                await ctx.vault.resolve(SecretRef(name="tenant"))
                return await SearchKnowledgeTool().run(ctx, {"query": "invoice"})

        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(
            ScriptedModelProvider(
                [
                    [
                        ModelStreamEvent.tool_call(id="lookup-1", name="lookup", arguments={}),
                        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                    ],
                    [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed({})],
                ]
            ),
            default=True,
        )
        app.register_environment(
            Environment(
                EnvironmentSpec(name="private"),
                knowledge_store=knowledge,
                knowledge_access_scope=scope,
                vault=StaticVault({"tenant": secret}),
            ),
            default=True,
        )
        app.register_agent(AgentSpec(name="worker", model="scripted-model"), tools=[Lookup()])
        events = [
            event
            async for event in app.run(
                RunRequest(
                    session_id="lookup-secret",
                    agent_name="worker",
                    messages=[Message.text("user", "look up invoice guidance")],
                )
            )
        ]
        assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload
        durable = await store.load_events("lookup-secret")
        terminal = next(event for event in durable if event.type is EventType.TOOL_CALL_COMPLETED)
        assert secret not in repr(terminal.payload)
        assert f"invoice-{REDACTED_SECRET}" in repr(terminal.payload)
        lookups = [event for event in durable if event.type is EventType.KNOWLEDGE_LOOKUP]
        assert len(lookups) == 1
        assert lookups[0].payload == {
            "entry_ids": [],
            "unreported": True,
            "store_id": await knowledge.read_store_identity(),
        }
        streamed = [e.payload for e in events if e.type is EventType.KNOWLEDGE_LOOKUP]
        assert len(streamed) == 1
        assert streamed[0]["unreported"] is True
        assert streamed[0]["entry_ids"] == []
        assert secret not in repr(streamed)

    asyncio.run(scenario())
