"""A knowledge store keeps an identity, and every lookup names the store it read."""

from __future__ import annotations

import asyncio
import re
from uuid import uuid4

import pytest
from tests.core.test_knowledge_outcomes import _recall_policy, _scripted

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.context.footprints import RequestFootprintConfig
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.knowledge.records import KnowledgeEntry
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.knowledge.usage import (
    knowledge_lookup_payload,
    knowledge_lookup_scope,
    knowledge_store_identity,
    record_knowledge_lookup,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore
from cayu.storage.migrations import SchemaMode
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.knowledge import ListKnowledgeTool, ReadKnowledgeTool, SearchKnowledgeTool
from cayu.tools.knowledge_lookup import FindKnowledgeTool

SCOPE = KnowledgeAccessScope.privileged()
_HEX32 = re.compile(r"[0-9a-f]{32}")


def test_each_in_memory_store_is_a_store_of_its_own() -> None:
    async def scenario():
        one, two = InMemoryKnowledgeStore(), InMemoryKnowledgeStore()
        identity = await one.read_store_identity()
        assert _HEX32.fullmatch(identity)
        assert await one.read_store_identity() == identity
        assert await two.read_store_identity() != identity

    asyncio.run(scenario())


def test_a_sqlite_database_keeps_one_identity_for_every_store_over_it(tmp_path) -> None:
    async def scenario():
        path = tmp_path / "cayu.sqlite"
        sessions = SQLiteSessionStore(path)
        knowledge = SQLiteKnowledgeStore(path)
        identity = await knowledge.read_store_identity()
        assert _HEX32.fullmatch(identity)
        # The knowledge and the sessions of one database are one store.
        assert await sessions.read_store_identity() == identity
        knowledge._connection.close()
        # Opened again, by this process or another, it is the same store.
        reopened = SQLiteKnowledgeStore(path, schema_mode=SchemaMode.VALIDATE, read_only=True)
        assert await reopened.read_store_identity() == identity
        other = SQLiteKnowledgeStore(tmp_path / "other.sqlite")
        assert await other.read_store_identity() != identity
        await sessions.close()

    asyncio.run(scenario())


@pytest.mark.usefixtures("postgres_dsn")
def test_a_postgres_database_keeps_one_identity_for_every_store_over_it(postgres_dsn) -> None:
    from cayu.storage.knowledge_postgres import PostgresKnowledgeStore
    from cayu.storage.postgres import PostgresSessionStore

    async def scenario():
        sessions = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        await sessions.ensure_schema()
        knowledge = PostgresKnowledgeStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            identity = await knowledge.read_store_identity()
            assert _HEX32.fullmatch(identity)
            assert await sessions.read_store_identity() == identity
            again = PostgresKnowledgeStore(postgres_dsn, schema_mode=SchemaMode.VALIDATE)
            try:
                assert await again.read_store_identity() == identity
            finally:
                await again.close()
        finally:
            await knowledge.close()
            await sessions.close()

    asyncio.run(scenario())


def test_a_lookup_names_the_store_it_read_and_none_for_a_store_without_identity() -> None:
    class Unnamed:
        async def search(self, query):
            return None

    class Broken(Unnamed):
        async def read_store_identity(self):
            return "not-an-identity"

    async def scenario():
        store = InMemoryKnowledgeStore()
        recorded: list[dict[str, object]] = []

        async def observe(payload: dict[str, object]) -> None:
            recorded.append(payload)

        with knowledge_lookup_scope(observe):
            await record_knowledge_lookup("default", ("a",), revisions=(1,), store=store)
            await record_knowledge_lookup("default", ("a",), revisions=(1,), store=Unnamed())
            await record_knowledge_lookup("default", ("a",), revisions=(1,))
            # Nothing returned or shown records nothing, so the store isn't read.
            await record_knowledge_lookup("default", (), store=Broken())
            with pytest.raises(ValueError, match="32 lowercase hex"):
                await record_knowledge_lookup("default", ("a",), store=Broken())
        identity = await store.read_store_identity()
        assert [payload.get("store_id") for payload in recorded] == [identity, None, None]
        assert await knowledge_store_identity(Unnamed()) is None
        with pytest.raises(ValueError, match="store_id"):
            knowledge_lookup_payload("default", ("a",), None, store_id="ABC")

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_every_knowledge_tool_and_recall_names_the_store_it_read(backend, tmp_path) -> None:
    async def scenario():
        if backend == "memory":
            sessions = InMemorySessionStore()
            store = InMemoryKnowledgeStore(access_scope=SCOPE)
        else:
            path = tmp_path / "cayu.sqlite"
            sessions = SQLiteSessionStore(path)
            store = SQLiteKnowledgeStore(path, access_scope=SCOPE)
        # The tools read the default namespace and recall reads "catalog".
        for namespace in ("default", "catalog"):
            await store.create_entry(
                KnowledgeEntry(
                    id=f"returns-window-{namespace}",
                    namespace=namespace,
                    title="Returns window",
                    text="Returns ship back within 30 days.",
                )
            )
        calls = [
            ("search_knowledge", {"query": "returns"}),
            ("read_knowledge", {"entry_id": "returns-window-default"}),
            ("list_knowledge", {}),
            ("find_knowledge", {"text": "Returns ship back within 30 days."}),
        ]
        app = CayuApp(
            session_store=sessions,
            request_footprint=RequestFootprintConfig(
                fingerprint_key_id="test-memory-key",
                fingerprint_key="knowledge-identity-test-key-material",
            ),
            enable_logging=False,
        )
        app.register_provider(
            ScriptedModelProvider(response_factory=_scripted(calls)), default=True
        )
        app.register_environment(
            Environment(
                EnvironmentSpec(name="local"), knowledge_store=store, knowledge_access_scope=SCOPE
            ),
            default=True,
        )
        app.register_agent(
            AgentSpec(name="support", model="model"),
            tools=[
                SearchKnowledgeTool(),
                ReadKnowledgeTool(),
                ListKnowledgeTool(),
                FindKnowledgeTool(),
            ],
            context_policy=_recall_policy(max_injected_items=1, max_offered_items=1),
        )
        session_id = f"identity-{uuid4().hex}"
        try:
            request = RunRequest(
                agent_name="support",
                session_id=session_id,
                messages=[Message.text("user", "How do returns ship back?")],
            )
            _ = [event async for event in app.run(request)]
            lookups = await sessions.query_events(
                EventQuery(session_id=session_id, event_type=EventType.KNOWLEDGE_LOOKUP)
            )
            identity = await store.read_store_identity()
            by_tool = {record.event.tool_name for record in lookups}
            assert {"search_knowledge", "read_knowledge", "list_knowledge", "find_knowledge"} <= (
                by_tool
            )
            # Recall's own searches and its admission carry no tool name.
            assert None in by_tool
            recalled = [
                record.event.payload for record in lookups if record.event.tool_name is None
            ]
            assert any(payload.get("shown_ids") for payload in recalled)
            assert [record.event.payload.get("store_id") for record in lookups] == [
                identity for _ in lookups
            ]
        finally:
            await app.aclose()
            if backend == "sqlite":
                await sessions.close()

    asyncio.run(scenario())


def test_a_knowledge_store_reads_the_identity_its_database_has_now(tmp_path) -> None:
    async def scenario():
        store = SQLiteKnowledgeStore(tmp_path / "cayu.sqlite")
        assert _HEX32.fullmatch(await store.read_store_identity())
        # Nothing is kept from an earlier read: a database put in its place is told apart.
        with store._connection:
            store._connection.execute(
                "UPDATE cayu_store_identity SET store_id = ? WHERE singleton = 1", ("a" * 32,)
            )
        assert await store.read_store_identity() == "a" * 32

    asyncio.run(scenario())


def test_recall_goes_on_when_the_store_cannot_give_its_identity() -> None:
    class Unnamed(InMemoryKnowledgeStore):
        async def read_store_identity(self) -> str:
            raise ConnectionError("the identity can't be read right now")

    async def scenario():
        store = Unnamed(access_scope=SCOPE)
        await store.create_entry(
            KnowledgeEntry(
                id="returns-window", namespace="catalog", text="Returns ship back within 30 days."
            )
        )
        sessions = InMemorySessionStore()
        app = CayuApp(
            session_store=sessions,
            request_footprint=RequestFootprintConfig(
                fingerprint_key_id="test-memory-key",
                fingerprint_key="knowledge-identity-test-key-material",
            ),
            enable_logging=False,
        )
        app.register_provider(ScriptedModelProvider(response_factory=_scripted([])), default=True)
        app.register_environment(
            Environment(EnvironmentSpec(name="local"), knowledge_store=store), default=True
        )
        app.register_agent(
            AgentSpec(name="support", model="model"),
            context_policy=_recall_policy(max_injected_items=1, max_offered_items=1),
        )
        try:
            request = RunRequest(
                agent_name="support",
                session_id="unnamed",
                messages=[Message.text("user", "How do returns ship back?")],
            )
            types = [event.type async for event in app.run(request)]
            lookups = await sessions.query_events(
                EventQuery(session_id="unnamed", event_type=EventType.KNOWLEDGE_LOOKUP)
            )
            return types, [record.event.payload for record in lookups]
        finally:
            await app.aclose()

    types, lookups = asyncio.run(scenario())
    # The turn answers, recall admitted what it found, and its lookups name no store.
    assert EventType.MODEL_COMPLETED in types
    assert any(payload.get("shown_ids") for payload in lookups)
    assert all("store_id" not in payload for payload in lookups)
