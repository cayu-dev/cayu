"""A tool that reads the knowledge store without recording what it showed leaves a mark."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.knowledge.records import KnowledgeEntry
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.knowledge.usage import (
    KnowledgeShown,
    UnreportedKnowledgeReads,
    record_knowledge_lookup,
)
from cayu.messages import MessageRole
from cayu.providers import ModelStreamEvent
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
from cayu.tools.base import Tool, ToolContext, ToolResult, ToolSpec
from cayu.tools.knowledge import SearchKnowledgeTool

SCOPE = KnowledgeAccessScope.privileged()


class PriceTool(Tool):
    """Reads the pricing note itself and shows it, recording nothing."""

    spec = ToolSpec(
        name="price",
        description="Price an order.",
        input_schema={"type": "object"},
        max_terminal_payload_bytes=4096,
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        assert ctx.knowledge_store is not None
        entry = await ctx.knowledge_store.get_entry("pricing", access_scope=SCOPE)
        return ToolResult(content=f"Priced with: {entry.text}")


class EchoTool(Tool):
    """Never takes the knowledge store."""

    spec = ToolSpec(
        name="echo",
        description="Echo.",
        input_schema={"type": "object"},
        max_terminal_payload_bytes=4096,
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        return ToolResult(content="echo")


class RecordingPriceTool(PriceTool):
    """Reads the note and records that it showed it."""

    spec = ToolSpec(
        name="recorded_price",
        description="Price an order.",
        input_schema={"type": "object"},
        max_terminal_payload_bytes=4096,
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        store = ctx.reported_knowledge_store()
        entry = await store.get_entry("pricing", access_scope=SCOPE)
        await record_knowledge_lookup(
            None, shown=[KnowledgeShown(entry.id, entry.revision, "text")], store=store
        )
        return ToolResult(content=f"Priced with: {entry.text}")


def _scripted(calls: list[str]):
    def respond(request):
        done = sum(message.role == MessageRole.TOOL for message in request.messages)
        if done >= len(calls):
            return [ModelStreamEvent.completed({"finish_reason": "stop"})]
        return [
            ModelStreamEvent.tool_call(
                id=f"call-{done}",
                name=calls[done],
                arguments={"query": "customers"} if calls[done] == "search_knowledge" else {},
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    return respond


async def _lookups(calls: list[str]) -> tuple[list, str | None]:
    store = InMemoryKnowledgeStore(access_scope=SCOPE)
    await store.create_entry(KnowledgeEntry(id="pricing", text="Returning customers get 10%."))
    sessions = InMemorySessionStore()
    app = CayuApp(session_store=sessions, enable_logging=False)
    app.register_provider(ScriptedModelProvider(response_factory=_scripted(calls)), default=True)
    app.register_environment(
        Environment(
            EnvironmentSpec(name="local"),
            knowledge_store=store,
            knowledge_access_scope=SCOPE,
        ),
        default=True,
    )
    app.register_agent(
        AgentSpec(name="pricing", model="model"),
        tools=[
            PriceTool(),
            EchoTool(),
            RecordingPriceTool(),
            FailingPriceTool(),
            SearchKnowledgeTool(),
        ],
    )
    session_id = f"reads-{uuid4().hex}"
    try:
        request = RunRequest(
            agent_name="pricing", session_id=session_id, messages=[Message.text("user", "Price")]
        )
        _ = [event async for event in app.run(request)]
        records = await sessions.query_events(
            EventQuery(session_id=session_id, event_type=EventType.KNOWLEDGE_LOOKUP)
        )
    finally:
        await app.aclose()
    return [record.event for record in records], await store.read_store_identity()


def test_a_tool_that_reads_the_store_without_recording_it_marks_the_session() -> None:
    events, identity = asyncio.run(_lookups(["price"]))
    [marker] = events
    assert marker.tool_name == "price"
    assert marker.payload == {"entry_ids": [], "store_id": identity, "unreported": True}


def test_tools_that_never_take_the_store_or_record_what_they_show_leave_no_mark() -> None:
    events, identity = asyncio.run(_lookups(["echo", "recorded_price", "search_knowledge"]))
    assert all("unreported" not in event.payload for event in events)
    assert {event.tool_name for event in events} == {"recorded_price", "search_knowledge"}
    assert all(event.payload["store_id"] == identity for event in events)


def test_without_a_knowledge_store_there_is_nothing_to_mark() -> None:
    class Curious(EchoTool):
        spec = ToolSpec(
            name="curious",
            description="Looks.",
            input_schema={"type": "object"},
            max_terminal_payload_bytes=4096,
        )

        async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
            return ToolResult(content=str(ctx.knowledge_store))

    async def scenario():
        sessions = InMemorySessionStore()
        app = CayuApp(session_store=sessions, enable_logging=False)
        app.register_provider(
            ScriptedModelProvider(response_factory=_scripted(["curious"])), default=True
        )
        app.register_agent(AgentSpec(name="looker", model="model"), tools=[Curious()])
        try:
            request = RunRequest(
                agent_name="looker", session_id="looker", messages=[Message.text("user", "Hi")]
            )
            _ = [event async for event in app.run(request)]
            return await sessions.query_events(
                EventQuery(session_id="looker", event_type=EventType.KNOWLEDGE_LOOKUP)
            )
        finally:
            await app.aclose()

    assert asyncio.run(scenario()) == []


def test_the_reads_are_bound_once_and_outside_the_runtime_nothing_is_recorded() -> None:
    class Reads(UnreportedKnowledgeReads):
        def __init__(self) -> None:
            super().__init__()
            self.reaches = 0

        def reach(self) -> None:
            self.reaches += 1
            super().reach()

    async def scenario():
        store = InMemoryKnowledgeStore()
        ctx = ToolContext(session_id="s", knowledge_store=store)
        assert ctx.knowledge_store is store
        reads = Reads()
        ctx._bind_runtime_knowledge_reads(reads)
        with pytest.raises(RuntimeError, match="already bound"):
            ctx._bind_runtime_knowledge_reads(Reads())
        assert ctx.session_id == "s" and reads.reaches == 0
        # Recording the reads doesn't count as taking the store.
        await ctx._record_knowledge_reads()
        assert ctx.knowledge_store is store and reads.reaches == 1
        # A copy, such as a tool hands to a helper, still reports to the same call.
        assert ctx.model_copy(update={"idempotency_key": "k"}).knowledge_store is store
        assert reads.reaches == 2 and reads.reached
        # Outside the runtime no observer is bound, so nothing is recorded.
        await ctx._record_knowledge_reads()

    asyncio.run(scenario())


class FailingPriceTool(PriceTool):
    """Reads the note, then fails with what it read in its message."""

    spec = ToolSpec(
        name="failing_price",
        description="Price an order.",
        input_schema={"type": "object"},
        max_terminal_payload_bytes=4096,
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        entry = await ctx.knowledge_store.get_entry("pricing", access_scope=SCOPE)
        raise ValueError(f"Could not price with: {entry.text}")


def test_a_tool_that_read_the_store_and_then_failed_marks_the_session_too() -> None:
    events, identity = asyncio.run(_lookups(["failing_price"]))
    [marker] = events
    assert (marker.tool_name, marker.payload) == (
        "failing_price",
        {"entry_ids": [], "store_id": identity, "unreported": True},
    )


def test_the_mark_is_written_after_the_body_and_a_failed_write_carries_nothing_it_raised(
    monkeypatch,
) -> None:
    from cayu.tools._invocation_lifetime import has_live_tool_invocation

    live_while_recording: list[bool] = []

    async def failing_record(self, store: object) -> None:
        live_while_recording.append(self._ctx is not None and has_live_tool_invocation(self._ctx))
        raise RuntimeError("the session store is unavailable")

    original_bind = ToolContext._bind_runtime_knowledge_reads

    def bind(ctx: ToolContext, reads) -> None:
        reads._ctx = ctx
        original_bind(ctx, reads)

    monkeypatch.setattr(UnreportedKnowledgeReads, "record", failing_record)
    monkeypatch.setattr(ToolContext, "_bind_runtime_knowledge_reads", bind)

    async def scenario():
        sessions = InMemorySessionStore()
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        await store.create_entry(KnowledgeEntry(id="pricing", text="Returning customers get 10%."))
        app = CayuApp(session_store=sessions, enable_logging=False)
        app.register_provider(
            ScriptedModelProvider(response_factory=_scripted(["failing_price"])), default=True
        )
        app.register_environment(
            Environment(
                EnvironmentSpec(name="local"), knowledge_store=store, knowledge_access_scope=SCOPE
            ),
            default=True,
        )
        app.register_agent(AgentSpec(name="pricing", model="model"), tools=[FailingPriceTool()])
        try:
            request = RunRequest(
                agent_name="pricing", session_id="failing", messages=[Message.text("user", "Go")]
            )
            return [event async for event in app.run(request)]
        finally:
            await app.aclose()

    events = asyncio.run(scenario())
    assert live_while_recording == [False]
    # The call ends as a failure of the write, and nothing it published holds the note.
    assert EventType.TOOL_CALL_STARTED in {event.type for event in events}
    assert EventType.TOOL_CALL_COMPLETED not in {event.type for event in events}
    assert all("Returning customers" not in str(event.payload) for event in events)


def test_a_subclass_of_a_knowledge_tool_that_reads_the_store_itself_marks_the_session() -> None:
    from cayu.tools.knowledge import ReadKnowledgeTool

    class OwnRead(ReadKnowledgeTool):
        spec = ToolSpec(
            name="own_read",
            description="Read the pricing note.",
            input_schema={"type": "object"},
            max_terminal_payload_bytes=4096,
        )

        async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
            entry = await ctx.knowledge_store.get_entry("pricing", access_scope=SCOPE)
            return ToolResult(content=entry.text)

    async def scenario():
        sessions = InMemorySessionStore()
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        await store.create_entry(KnowledgeEntry(id="pricing", text="Returning customers get 10%."))
        app = CayuApp(session_store=sessions, enable_logging=False)
        app.register_provider(
            ScriptedModelProvider(response_factory=_scripted(["own_read"])), default=True
        )
        app.register_environment(
            Environment(
                EnvironmentSpec(name="local"), knowledge_store=store, knowledge_access_scope=SCOPE
            ),
            default=True,
        )
        app.register_agent(AgentSpec(name="pricing", model="model"), tools=[OwnRead()])
        try:
            request = RunRequest(
                agent_name="pricing", session_id="own", messages=[Message.text("user", "Go")]
            )
            _ = [event async for event in app.run(request)]
            return await sessions.query_events(
                EventQuery(session_id="own", event_type=EventType.KNOWLEDGE_LOOKUP)
            )
        finally:
            await app.aclose()

    [marker] = asyncio.run(scenario())
    assert marker.event.payload.get("unreported") is True
