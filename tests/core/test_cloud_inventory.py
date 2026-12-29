"""The Cloud agent-registry boundary: public declarations and counted use only."""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr, ValidationError
from tests.core.test_cloud_reporting import PRICE, _app, _Provider, _respond, _start
from tests.core.test_mcp import FakeMcpSession, _fake_server_spec, _fake_tool_definitions

from cayu import AgentSpec, CayuApp, Event, EventType
from cayu.cloud_inventory import (
    CLOUD_REGISTRY_CONTRACT,
    MAX_BODY_BYTES,
    MAX_KNOWLEDGE_ENTRIES,
    CloudInventoryConfig,
    CloudInventoryPublisher,
    CloudKnowledge,
    CloudKnowledgeEntry,
    CloudRegistration,
    CloudTool,
    CloudToolSource,
    _build_registration,
    _cloud_usage_report,
    _encode,
    _fit_registration,
    cloud_registration,
)
from cayu.context.base import _context_recall_telemetry_publisher_scope
from cayu.knowledge.records import (
    KnowledgeActorType,
    KnowledgeEntry,
    KnowledgeStatus,
    KnowledgeVisibility,
)
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.knowledge.search import KnowledgeQuery
from cayu.knowledge.usage import knowledge_lookup_scope
from cayu.mcp import McpInitializeResult, McpToolset
from cayu.memory.recall import KnowledgeRecallSource
from cayu.releases import ReleaseIdentity
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
from cayu.tools import Tool, ToolContext, ToolResult, ToolSpec
from cayu.tools.knowledge import SearchKnowledgeTool
from cayu.vaults.redaction import SecretRedactor

SCOPE = KnowledgeAccessScope.privileged()
RELEASE = ReleaseIdentity(id="release-a")
SECRET = "private-credential-canary"
TOKEN = "cayu_reg_scoped-registry-token-canary"
# The fields agent-registry-v1 accepts; Cloud refuses a body with any other.
REGISTRATION_KEYS = {
    "contract",
    "runtime",
    "agents",
    "tools",
    "knowledge",
    "store_id",
    "start_cursor",
    "replaces_cursor",
    # Optional in v1: the Release's managed settings schema (docs/managed-settings.md).
    "settings_schema",
    # Optional in v1: the Release's model slots (connections.md#models in Cayu Cloud).
    "model_slots",
    # Optional in v1: the Release's connection slots, declared with require_connection.
    "connection_slots",
}
# Only the publisher knows the store and the cursor Cloud answered.
_PUBLISHER_KEYS = {"store_id", "replaces_cursor"}
TOOL_KEYS = {"name", "description", "agents", "source", "effect", "approval"}
ENTRY_KEYS = {"id", "title", "kind", "status", "created_by", "updated_at"}
USAGE_KEYS = {"contract", "store_id", "after", "through", "tools", "knowledge"}


class _Tool(Tool):
    def __init__(self, name: str = "lookup"):
        super().__init__(
            ToolSpec(
                name=name,
                description=f"Find invoices {SECRET}",
                input_schema={"type": "object", "properties": {"secret-schema-canary": {}}},
            )
        )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        return ToolResult(content="done")


def _config(release_id: str = RELEASE.id) -> CloudInventoryConfig:
    return CloudInventoryConfig(
        api_url="https://cloud.example",
        application_id="app-1",
        release_id=release_id,
        token=SecretStr(TOKEN),
    )


async def _knowledge_app() -> tuple[CayuApp, InMemoryKnowledgeStore]:
    store = InMemoryKnowledgeStore(access_scope=SCOPE)
    past = datetime.now(UTC) - timedelta(days=1)
    entries = [
        KnowledgeEntry(
            id="seed",
            text="document-body-canary",
            title=f"Month-end checklist {SECRET}",
            kind="procedure",
            metadata={"summary": "metadata-canary"},
        ),
        # The reviewer's case: a memory the model wrote from a user's chat.
        KnowledgeEntry(
            id="memory",
            text="Alice told me about her diagnosis.",
            title="Alice's HIV diagnosis from chat",
            created_by_type=KnowledgeActorType.MODEL,
            status=KnowledgeStatus.PENDING,
        ),
        KnowledgeEntry(
            id="kept-memory",
            text="kept",
            title="kept-memory-canary",
            created_by_type=KnowledgeActorType.MODEL,
        ),
        KnowledgeEntry(
            id="person", text="p", title="person-canary", created_by_type=KnowledgeActorType.USER
        ),
        KnowledgeEntry(id="deleted", text="d", title="user-deleted-title"),
        KnowledgeEntry(id="expired", text="e", title="expired-canary", expires_at=past),
        KnowledgeEntry(
            id="archived", text="a", title="archived-canary", status=KnowledgeStatus.ARCHIVED
        ),
        KnowledgeEntry(
            id="personal",
            text="u",
            title="personal-canary",
            visibility=KnowledgeVisibility.USER,
        ),
        KnowledgeEntry(
            id="session",
            text="s",
            title="session-canary",
            visibility=KnowledgeVisibility.SESSION,
        ),
        KnowledgeEntry(
            id="curated",
            text="c",
            title="curated-canary",
            metadata={"cayu_curator": {"evaluator_verdict": "accept"}},
        ),
    ]
    for entry in entries:
        await store.create_entry(entry)
    await store.delete_entry("deleted", expected_revision=1)
    app = CayuApp(
        knowledge_store=store,
        knowledge_access_scope=SCOPE,
        release_identity=RELEASE,
        secret_redactor=SecretRedactor(SECRET),
        enable_logging=False,
    )
    app.register_agent(
        AgentSpec(
            name="billing",
            model="model",
            system_prompt="prompt-canary",
            metadata={"private": "agent-metadata-canary"},
            provider_options={"private": "provider-option-canary"},
        ),
        tools=[_Tool()],
    )
    app.register_agent(AgentSpec(name="audit", model="model"), tools=[_Tool()])
    return app, store


def test_registration_reports_active_shared_knowledge_whoever_created_it():
    async def scenario():
        app, _ = await _knowledge_app()
        registration = await cloud_registration(app, project_root=Path.cwd(), start_cursor=7)
        encoded = _encode(registration).decode()
        for forbidden in (
            SECRET,
            "Alice",
            "kept-memory-canary",
            "user-deleted-title",
            "expired-canary",
            "archived-canary",
            "personal-canary",
            "session-canary",
            "curated-canary",
            "prompt-canary",
            "agent-metadata-canary",
            "provider-option-canary",
            "document-body-canary",
            "metadata-canary",
            "secret-schema-canary",
        ):
            assert forbidden not in encoded
        body = json.loads(encoded)
        # A Release that declares no model or connection slots leaves them out.
        assert set(body) == REGISTRATION_KEYS - _PUBLISHER_KEYS - {
            "model_slots",
            "connection_slots",
        }
        assert body["contract"] == CLOUD_REGISTRY_CONTRACT == "cayu.agent-registry/v1"
        assert body["start_cursor"] == 7
        assert body["agents"] == ["audit", "billing"]
        # One tool name is one Cloud tool, listing every specialist that has it.
        (tool,) = body["tools"]
        assert set(tool) == TOOL_KEYS
        assert tool["agents"] == ["audit", "billing"]
        assert tool["source"] == {"kind": "agent"}
        assert tool["approval"] == "never"
        assert tool["effect"] == "external"
        assert body["knowledge"]["available"] is True
        assert body["knowledge"]["truncated"] is False
        entries = {entry["id"]: entry for entry in body["knowledge"]["entries"]}
        # A person's entry is reported with its author's kind. Neither model note is: one
        # is pending, and no review approved the other.
        assert {key: entries[key]["created_by"] for key in entries} == {
            "seed": "app",
            "person": "user",
        }
        entry = entries["seed"]
        assert set(entry) == ENTRY_KEYS
        assert entry["title"].startswith("Month-end checklist ")
        assert entry["status"] == "active"
        assert entry["created_by"] == "app"
        assert datetime.fromisoformat(entry["updated_at"]).tzinfo is not None
        await app.aclose()

    asyncio.run(scenario())


def test_registration_without_a_knowledge_store_is_unavailable():
    async def scenario():
        app = CayuApp(release_identity=RELEASE, enable_logging=False)
        registration = await cloud_registration(app)
        assert registration.knowledge == CloudKnowledge(available=False, truncated=False)
        assert json.loads(_encode(registration))["knowledge"]["entries"] == []
        await app.aclose()

    asyncio.run(scenario())


def test_registration_caps_knowledge_at_cloud_limit_without_losing_equal_timestamps():
    async def scenario():
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        timestamp = datetime(2026, 10, 21, tzinfo=UTC)
        for number in range(503):
            await store.create_entry(
                KnowledgeEntry(
                    id=f"entry-{number:03}",
                    text="private body",
                    created_at=timestamp,
                    updated_at=timestamp,
                )
            )
        app = CayuApp(
            knowledge_store=store,
            knowledge_access_scope=SCOPE,
            release_identity=RELEASE,
            enable_logging=False,
        )
        registration = await cloud_registration(app)
        ids = [entry.id for entry in registration.knowledge.entries]
        assert len(ids) == len(set(ids)) == 500
        assert registration.knowledge.truncated is True
        await app.aclose()

    asyncio.run(scenario())


def test_an_oversized_registration_is_fit_under_cloud_body_limit():
    # JSON escapes each of these characters to six bytes, so this is several MiB.
    description = "é" * 2_000
    registration = CloudRegistration(
        agents=("billing",),
        tools=tuple(
            CloudTool(
                name=f"tool_{number}",
                description=description,
                agents=("billing",),
                source=CloudToolSource(kind="agent"),
                effect="none",
                approval="never",
            )
            for number in range(500)
        ),
        knowledge=CloudKnowledge(
            available=True,
            truncated=False,
            entries=tuple(
                CloudKnowledgeEntry(
                    id=f"entry-{number}",
                    title="t" * 300,
                    kind="fact",
                    created_by="app",
                    updated_at=datetime.now(UTC),
                )
                for number in range(500)
            ),
        ),
    )
    assert len(_encode(registration)) > MAX_BODY_BYTES
    fitted = _fit_registration(registration)
    assert len(_encode(fitted)) <= MAX_BODY_BYTES
    assert len(fitted.tools) == 500
    assert fitted.knowledge.truncated is True


def test_external_package_and_mcp_server_provenance(monkeypatch):
    monkeypatch.setattr(_Tool, "__module__", "invoice_tools.lookup")
    monkeypatch.setattr(
        "cayu.tool_inventory.metadata.packages_distributions",
        lambda: {"invoice_tools": ["invoice-tools"]},
    )
    monkeypatch.setattr("cayu.tool_inventory.metadata.version", lambda name: "1.2.3")

    async def scenario():
        definitions = _fake_tool_definitions("echo")
        session = FakeMcpSession(
            definitions=definitions,
            initialize_result=McpInitializeResult(
                protocol_version="2025-06-18",
                capabilities={"tools": {}},
                instructions="mcp-server-prompt-canary",
            ),
        )
        toolset = McpToolset(
            server=_fake_server_spec().model_copy(update={"connection_id": "inventory-test"}),
            session=session,
            definitions=definitions,
        )
        app = CayuApp(release_identity=RELEASE, enable_logging=False)
        app.register_agent(
            AgentSpec(name="billing", model="model"), tools=[_Tool()], mcp_toolsets=(toolset,)
        )
        registration = await cloud_registration(app)
        tools = {tool.name: tool for tool in registration.tools}
        assert tools["lookup"].source == CloudToolSource(
            kind="package", package="invoice-tools", version="1.2.3"
        )
        mcp = [tool for tool in tools.values() if tool.source.kind == "mcp"]
        assert len(mcp) == 1
        assert json.loads(_encode(mcp[0].source)) == {
            "kind": "mcp",
            "server": toolset.server.name,
        }
        assert "mcp-server-prompt-canary" not in _encode(registration).decode()
        await app.aclose()

    asyncio.run(scenario())


async def _usage_app(store=None, *, knowledge_store=None, scope=SCOPE):
    if knowledge_store is None:
        app = _app(store=store, release=RELEASE)
    else:
        app = CayuApp(
            session_store=store,
            knowledge_store=knowledge_store,
            knowledge_access_scope=scope,
            release_identity=RELEASE,
            enable_logging=False,
        )
        app.register_provider(
            _Provider(name=PRICE.provider_name, response_factory=_respond), default=True
        )
        app.register_agent(AgentSpec(name="writer", model=PRICE.model))
        app.register_agent(AgentSpec(name="keeper", model=PRICE.model), tools=[_Tool("record")])
    await _start(app, "session", "writer")
    for kind, tool in (
        (EventType.TOOL_CALL_STARTED, "record"),
        (EventType.TOOL_CALL_COMPLETED, "record"),
        (EventType.TOOL_CALL_FAILED, "record"),
        (EventType.TOOL_CALL_APPROVED, "record"),
        (EventType.TOOL_CALL_APPROVAL_DENIED, "record"),
        (EventType.TOOL_CALL_COMPLETED, "unregistered_tool"),
    ):
        await app.session_store.append_event(
            "session",
            Event(
                type=kind,
                session_id="session",
                agent_name="writer",
                tool_name=tool,
                payload={"arguments": "argument-canary", "result": "result-canary"},
            ),
        )
    await app.session_store.append_event(
        "session",
        Event(
            type=EventType.KNOWLEDGE_LOOKUP,
            session_id="session",
            agent_name="writer",
            payload={"namespace": "default", "entry_ids": ["seed", "seed", "memory"]},
        ),
    )
    return app


async def _seeded_store() -> InMemoryKnowledgeStore:
    store = InMemoryKnowledgeStore(access_scope=SCOPE)
    await store.create_entry(KnowledgeEntry(id="seed", text="t", title="Seed"))
    await store.create_entry(
        KnowledgeEntry(
            id="memory",
            text="m",
            title="memory-title-canary",
            created_by_type=KnowledgeActorType.MODEL,
            status=KnowledgeStatus.PENDING,
        )
    )
    return store


def test_usage_counts_registered_tools_and_entries_over_a_window():
    async def scenario():
        app = await _usage_app(knowledge_store=await _seeded_store())
        _, registered = await _build_registration(app, project_root=None, start_cursor=None)
        assert registered.knowledge == frozenset({("default", "seed")})
        report, more = await _cloud_usage_report(app, registered, after=None)
        assert report is not None and more is False
        body = json.loads(_encode(report))
        assert set(body) == USAGE_KEYS - {"after", "store_id"}
        (tool,) = body["tools"]
        assert {
            key: tool[key] for key in ("name", "calls", "failures", "approved", "rejected")
        } == {
            "name": "record",
            "calls": 2,
            "failures": 1,
            "approved": 1,
            "rejected": 1,
        }
        # The model's pending note isn't registered, so its id never leaves through usage either.
        assert [(entry["id"], entry["lookups"]) for entry in body["knowledge"]] == [("seed", 1)]
        text = _encode(report).decode()
        for forbidden in ("argument-canary", "result-canary", "memory", "unregistered_tool"):
            assert forbidden not in text
        again, _ = await _cloud_usage_report(app, registered, after=report.through)
        assert again is None
        await app.aclose()

    asyncio.run(scenario())


def test_usage_report_is_bounded_by_what_was_registered_not_by_events():
    async def scenario():
        app = _app(release=RELEASE)
        await _start(app, "session", "writer")
        ids = [f"{number:032x}" for number in range(100)]
        for _ in range(100):
            await app.session_store.append_event(
                "session",
                Event(
                    type=EventType.KNOWLEDGE_LOOKUP,
                    session_id="session",
                    payload={"namespace": "default", "entry_ids": ids},
                ),
            )
        _, registered = await _build_registration(app, project_root=None, start_cursor=None)
        registered = type(registered)(
            tools=registered.tools, knowledge=frozenset(("default", value) for value in ids)
        )
        report, _ = await _cloud_usage_report(app, registered, after=None)
        assert report is not None
        assert len(report.knowledge) == 100
        assert {entry.lookups for entry in report.knowledge} == {100}
        assert len(_encode(report)) < MAX_BODY_BYTES // 20
        await app.aclose()

    asyncio.run(scenario())


class _Cloud:
    """agent-registry-v1's write routes, enough to drive the reporter."""

    def __init__(self) -> None:
        # Each session store's cursor, and the cursor its last replacement replaced.
        self.cursors: dict[str | None, int | None] = {}
        self.replaced: dict[str | None, int] = {}
        # The store that registered last; ``cursor`` is its cursor.
        self.store_id: str | None = None
        self.lose_next_answer = False
        self.current: str | None = None
        self.registered: dict[str, dict] = {}
        self.applied: list[dict] = []
        self.requests: list[httpx.Request] = []
        self.next_errors: list[httpx.Response] = []

    @property
    def cursor(self) -> int | None:
        return self.cursors.get(self.store_id)

    @cursor.setter
    def cursor(self, value: int | None) -> None:
        self.cursors[self.store_id] = value

    @staticmethod
    def _error(status: int, code: str, **detail) -> httpx.Response:
        return httpx.Response(
            status, json={"error": {"code": code, "message": "refused", "detail": detail}}
        )

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert request.headers["Authorization"] == f"Bearer {TOKEN}"
        assert TOKEN.encode() not in request.content
        if self.next_errors:
            return self.next_errors.pop(0)
        prefix = "/v1/applications/app-1/agent-registry/releases/"
        assert request.url.path.startswith(prefix)
        release, _, route = request.url.path.removeprefix(prefix).partition("/")
        body = json.loads(request.content)
        assert body["contract"] == CLOUD_REGISTRY_CONTRACT
        if request.method == "PUT":
            assert route == ""
            assert set(body) <= REGISTRATION_KEYS
            self.registered[release] = body
            self.current = release
            store, replaces = body.get("store_id"), body.get("replaces_cursor")
            if self.cursors.get(store) is None:
                self.cursors[store] = body.get("start_cursor")
            elif replaces == self.cursors[store] and replaces != self.replaced.get(store):
                self.cursors[store] = body.get("start_cursor")
                self.replaced[store] = replaces
            self.store_id = store
            return httpx.Response(200, json={"release_id": release, "usage_cursor": self.cursor})
        assert request.method == "POST" and route == "usage"
        assert set(body) <= USAGE_KEYS
        if release not in self.registered:
            return self._error(409, "not_registered")
        if release != self.current:
            return self._error(409, "release_not_current", release_id=self.current)
        store = body.get("store_id")
        if store not in self.cursors:
            return self._error(409, "store_not_registered")
        cursor = self.cursors[store]
        if cursor is not None and body.get("after") != cursor:
            return self._error(409, "usage_cursor", cursor=cursor)
        self.applied.append(body)
        self.cursors[store] = body["through"]
        if self.lose_next_answer:
            self.lose_next_answer = False
            return httpx.Response(503)
        return httpx.Response(200, json={"usage_cursor": body["through"]})


def test_registration_carries_the_settings_schema_and_drops_it_when_cloud_refuses_it(caplog):
    async def scenario():
        app = await _usage_app()
        cloud = _Cloud()
        cloud.next_errors.append(
            httpx.Response(422, json={"error": {"code": "invalid_settings_schema", "detail": {}}})
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            with caplog.at_level(logging.WARNING, logger="cayu.cloud_inventory"):
                await publisher.publish_once()
            first, second = (json.loads(request.content) for request in cloud.requests)
            assert first["settings_schema"] == app.managed_settings_schema()
            assert first["settings_schema"]["contract"] == "cayu.managed-settings-schema/v1"
            # Cloud kept the rest of the registration; the reporter keeps working without it.
            assert "settings_schema" not in second
            assert cloud.current == RELEASE.id
            assert "settings schema" in caplog.text
            await publisher.register()
            assert "settings_schema" not in json.loads(cloud.requests[-1].content)
        await app.aclose()

    asyncio.run(scenario())


def _calls(cloud: _Cloud) -> int:
    return sum(tool["calls"] for body in cloud.applied for tool in body.get("tools", []))


def test_reporter_starts_counting_at_its_start_and_follows_cloud_cursor():
    async def scenario():
        app = await _usage_app()
        cloud = _Cloud()
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            # Events before the process started are not counted: Cloud starts there.
            assert await publisher.publish_once() is False
            assert cloud.applied == []
            await app.session_store.append_event(
                "session",
                Event(type=EventType.TOOL_CALL_COMPLETED, session_id="session", tool_name="record"),
            )
            await publisher.publish_once()
            assert _calls(cloud) == 1
            # Another process reported the same window: Cloud names its cursor and the
            # reporter counts again from there, so nothing is counted twice.
            await app.session_store.append_event(
                "session",
                Event(type=EventType.TOOL_CALL_COMPLETED, session_id="session", tool_name="record"),
            )
            newest = (await app.session_store.query_events())[-1].sequence
            cloud.cursor = newest
            assert await publisher.publish_once() is True
            assert await publisher.publish_once() is False
            assert _calls(cloud) == 1
            registrations = sum(request.method == "PUT" for request in cloud.requests)
            assert registrations == 1
        await app.aclose()

    asyncio.run(scenario())


def test_reporter_registers_again_when_cloud_forgot_and_backs_off_when_not_current():
    async def scenario():
        app = await _usage_app()
        cloud = _Cloud()
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            await publisher.publish_once()
            await app.session_store.append_event(
                "session",
                Event(type=EventType.TOOL_CALL_COMPLETED, session_id="session", tool_name="record"),
            )
            # A newer Release registered: back off, without registering again.
            cloud.current = "release-b"
            assert await publisher.publish_once() is False
            assert sum(request.method == "PUT" for request in cloud.requests) == 1
            assert cloud.applied == []
            # Cloud lost this Release's registration: register again and report.
            cloud.registered.clear()
            assert await publisher.publish_once() is True
            await publisher.publish_once()
            assert sum(request.method == "PUT" for request in cloud.requests) == 2
            assert _calls(cloud) == 1
        await app.aclose()

    asyncio.run(scenario())


def test_reporter_retries_server_errors_and_stops_on_a_refused_credential(caplog):
    async def scenario():
        app = await _usage_app()
        cloud = _Cloud()
        cloud.next_errors.append(httpx.Response(503, text="response-secret-canary"))
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            with pytest.raises(Exception, match="refused") as raised:
                await publisher.publish_once()
            assert "response-secret-canary" not in str(raised.value)
            await publisher.publish_once()
            assert cloud.current == RELEASE.id
            cloud.next_errors.append(
                httpx.Response(401, json={"error": {"code": "unauthenticated", "detail": {}}})
            )
            await app.session_store.append_event(
                "session",
                Event(type=EventType.TOOL_CALL_COMPLETED, session_id="session", tool_name="record"),
            )
            with caplog.at_level(logging.WARNING, logger="cayu.cloud_inventory"):
                await asyncio.wait_for(publisher.run(), timeout=10)
            assert "reporting stopped" in caplog.text
            assert TOKEN not in caplog.text
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "updates",
    [
        {"api_url": "http://cloud.example"},
        {"api_url": "https://user:secret@cloud.example"},
        {"api_url": "https://cloud.example/?token=secret"},
        {"application_id": "../other"},
        {"application_id": ".."},
        {"release_id": ""},
        {"token": SecretStr("token\r\nheader")},
    ],
)
def test_registry_credential_is_destination_bound(updates):
    values = _config().model_dump()
    values.update(updates)
    with pytest.raises(ValidationError):
        CloudInventoryConfig(**values)
    assert TOKEN not in repr(_config())
    assert CloudInventoryConfig.from_environment(release_id="r", environ={}) is None


def test_search_and_automatic_recall_record_ids_only():
    async def scenario():
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        await store.create_entry(KnowledgeEntry(id="entry", text="private invoice document"))
        observed = []

        async def observe(payload):
            observed.append(payload)

        ctx = ToolContext(session_id="session", knowledge_store=store, knowledge_access_scope=SCOPE)
        with knowledge_lookup_scope(observe):
            result = await SearchKnowledgeTool().run(ctx, {"query": "invoice"})
        assert not result.is_error
        assert observed == [
            {
                "namespace": "default",
                "entry_ids": ["entry"],
                "revisions": [1],
                "shown_ids": ["entry"],
                "shown_revisions": [1],
                "shown_as": ["preview"],
                "store_id": await store.read_store_identity(),
            }
        ]
        telemetry = []

        async def publish(value):
            telemetry.append(value)

        source = KnowledgeRecallSource(store)
        with _context_recall_telemetry_publisher_scope(publish):
            await source._observed_search(KnowledgeQuery(text="invoice"), access_scope=SCOPE)
        assert len(telemetry) == 1
        assert telemetry[0].event_type == EventType.KNOWLEDGE_LOOKUP
        # A recall search shows nothing itself; the admission records what it showed.
        assert telemetry[0].payload == {
            "namespace": "default",
            "entry_ids": ["entry"],
            "revisions": [1],
            "shown_ids": [],
            "shown_revisions": [],
            "shown_as": [],
            "store_id": await store.read_store_identity(),
        }
        assert "invoice" not in json.dumps(telemetry[0].payload)

    asyncio.run(scenario())


def test_runtime_search_is_counted_for_a_registered_environment_entry():
    from cayu import Message, RunRequest
    from cayu.environments import Environment, EnvironmentSpec
    from cayu.messages import MessageRole
    from cayu.providers import ModelStreamEvent

    def respond(request):
        if any(message.role == MessageRole.TOOL for message in request.messages):
            return [ModelStreamEvent.completed({"finish_reason": "stop"})]
        return [
            ModelStreamEvent.tool_call(
                id="search", name="search_knowledge", arguments={"query": "invoice"}
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    async def scenario():
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        await store.create_entry(KnowledgeEntry(id="entry", text="private invoice document"))
        app = CayuApp(release_identity=RELEASE, enable_logging=False)
        app.register_provider(_Provider(name="test", response_factory=respond), default=True)
        app.register_environment(
            Environment(
                EnvironmentSpec(name="local"), knowledge_store=store, knowledge_access_scope=SCOPE
            ),
            default=True,
        )
        app.register_agent(AgentSpec(name="billing", model="model"), tools=[SearchKnowledgeTool()])
        _, registered = await _build_registration(app, project_root=None, start_cursor=None)
        events = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="billing",
                    session_id="lookup-session",
                    messages=[Message.text("user", "Find invoice")],
                )
            )
        ]
        assert any(event.type == EventType.KNOWLEDGE_LOOKUP for event in events)
        report, _ = await _cloud_usage_report(app, registered, after=None)
        assert report is not None
        assert [(entry.id, entry.lookups) for entry in report.knowledge] == [("entry", 1)]
        assert [(tool.name, tool.calls) for tool in report.tools] == [("search_knowledge", 1)]
        assert "private invoice document" not in _encode(report).decode()
        await app.aclose()

    asyncio.run(scenario())


def test_publisher_does_not_follow_redirects_or_log_private_failure_details(caplog):
    async def scenario():
        app = CayuApp(release_identity=RELEASE, enable_logging=False)
        attempted = asyncio.Event()
        requests = []

        async def redirect(request):
            requests.append(request)
            attempted.set()
            return httpx.Response(307, headers={"Location": "https://other.example/private-canary"})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(redirect), follow_redirects=True
        ) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            task = asyncio.create_task(publisher.run())
            try:
                await asyncio.wait_for(attempted.wait(), timeout=10)
                await asyncio.sleep(0)
                assert len(requests) == 1
                assert "retrying in 30 seconds" in caplog.text
                assert "private-canary" not in caplog.text
                assert TOKEN not in caplog.text
                assert "other.example" not in caplog.text
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        await app.aclose()

    asyncio.run(scenario())


def test_a_restarted_process_continues_from_cloud_cursor(sqlite_resources):
    from cayu.storage.sqlite import SQLiteSessionStore

    async def scenario():
        async with sqlite_resources as resources:
            path = resources.path("cloud-usage.sqlite")
            store = resources.own(SQLiteSessionStore(path))
            cloud = _Cloud()
            first_app = await _usage_app(store)
            async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
                await CloudInventoryPublisher(first_app, _config(), client=client).publish_once()
                await first_app.session_store.append_event(
                    "session",
                    Event(
                        type=EventType.TOOL_CALL_COMPLETED, session_id="session", tool_name="record"
                    ),
                )
                await first_app.aclose()
                await store.close()
                reopened = resources.own(SQLiteSessionStore(path))
                restarted = _app(store=reopened, release=RELEASE)
                publisher = CloudInventoryPublisher(restarted, _config(), client=client)
                await publisher.publish_once()
                assert _calls(cloud) == 1
                await publisher.publish_once()
                assert _calls(cloud) == 1
                await restarted.aclose()

    asyncio.run(scenario())


def _record_call() -> Event:
    return Event(type=EventType.TOOL_CALL_COMPLETED, session_id="session", tool_name="record")


def test_a_store_that_starts_over_lower_is_counted_from_its_own_start():
    # The reviewer's scenario: the Agent restarts on a new in-memory store whose sequence is
    # below the cursor Cloud reached on the old one.
    async def scenario():
        cloud = _Cloud()
        first = await _usage_app()
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            old = CloudInventoryPublisher(first, _config(), client=client)
            await old.publish_once()
            for _ in range(15):
                await first.session_store.append_event("session", _record_call())
            assert await old.publish_once() is False
            assert _calls(cloud) == 15
            first_store = await first.session_store.read_store_identity()
            reached = cloud.cursors[first_store]
            restarted = await _usage_app()
            started = (await restarted.session_store.query_events())[-1].sequence
            assert reached is not None and started < reached
            new = CloudInventoryPublisher(restarted, _config(), client=client)
            await new.publish_once()
            assert cloud.cursor == started
            for _ in range(3):
                await restarted.session_store.append_event("session", _record_call())
            await new.publish_once()
            assert _calls(cloud) == 18
            # The old process, still serving its own store, keeps counting it; a report whose
            # answer was lost is not counted again.
            await first.session_store.append_event("session", _record_call())
            cloud.lose_next_answer = True
            with pytest.raises(Exception, match="refused"):
                await old.publish_once()
            assert await old.publish_once() is True
            assert await old.publish_once() is False
            assert _calls(cloud) == 19
            await restarted.session_store.append_event("session", _record_call())
            for _ in range(2):
                await new.publish_once()
                await old.publish_once()
            assert _calls(cloud) == 20
            # Cloud dropped the old store's cursor: it registers again from where it counted.
            del cloud.cursors[first_store]
            await first.session_store.append_event("session", _record_call())
            assert await old.publish_once() is True
            await old.publish_once()
            assert _calls(cloud) == 21
            assert sum(request.method == "PUT" for request in cloud.requests) == 3
        await first.aclose()
        await restarted.aclose()

    asyncio.run(scenario())


def test_a_stale_publisher_on_a_shared_store_does_not_recount_after_another_store():
    async def scenario():
        cloud = _Cloud()
        app = await _usage_app()
        other = await _usage_app()
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            ahead = CloudInventoryPublisher(app, _config(), client=client)
            behind = CloudInventoryPublisher(app, _config(), client=client)
            await ahead.publish_once()
            await behind.publish_once()
            await app.session_store.append_event("session", _record_call())
            await ahead.publish_once()
            assert _calls(cloud) == 1
            # Another store registers; the publisher still at the older cursor reports next.
            await CloudInventoryPublisher(other, _config(), client=client).publish_once()
            for _ in range(3):
                await behind.publish_once()
            assert _calls(cloud) == 1
        await app.aclose()
        await other.aclose()

    asyncio.run(scenario())


def test_a_database_replaced_under_the_process_is_counted_as_a_new_store():
    async def scenario():
        app = await _usage_app()
        cloud = _Cloud()
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            await publisher.publish_once()
            replaced = "c" * 32

            async def new_identity() -> str:
                return replaced

            app.session_store.read_store_identity = new_identity  # type: ignore[method-assign]
            newest = (await app.session_store.query_events())[-1].sequence
            # The first registration of the new store fails; calls arrive before the retry.
            cloud.next_errors.append(httpx.Response(503))
            with pytest.raises(Exception, match="refused"):
                await publisher.publish_once()
            await app.session_store.append_event("session", _record_call())
            await publisher.publish_once()
            registration = json.loads(cloud.requests[-2].content)
            assert (registration["store_id"], registration["start_cursor"]) == (replaced, newest)
            assert _calls(cloud) == 1
            await app.session_store.append_event("session", _record_call())
            await publisher.publish_once()
            assert _calls(cloud) == 2
            assert json.loads(cloud.requests[-1].content)["store_id"] == replaced
        await app.aclose()

    asyncio.run(scenario())


def test_a_restored_store_hands_back_a_cursor_it_cannot_reach():
    async def scenario():
        app = await _usage_app()
        cloud = _Cloud()
        newest = (await app.session_store.query_events())[-1].sequence
        # Restored from a backup: the same store, which Cloud had counted further.
        cloud.store_id = await app.session_store.read_store_identity()
        cloud.cursor = newest + 50
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            # The first replacement fails; a call arrives before the retry, which keeps the start.
            await publisher.register()
            cloud.next_errors.append(httpx.Response(503))
            with pytest.raises(Exception, match="refused"):
                await publisher.publish_once()
            await app.session_store.append_event("session", _record_call())
            assert await publisher.publish_once() is True
            assert cloud.cursor == newest
            replaced = json.loads(cloud.requests[-1].content)
            assert (replaced["start_cursor"], replaced["replaces_cursor"]) == (newest, newest + 50)
            await publisher.publish_once()
            assert _calls(cloud) == 1
            for _ in range(2):
                await app.session_store.append_event("session", _record_call())
            await publisher.publish_once()
            assert _calls(cloud) == 3
            assert await publisher.publish_once() is False
            # The first registration, the failed replacement and its retry.
            assert sum(request.method == "PUT" for request in cloud.requests) == 3
        await app.aclose()

    asyncio.run(scenario())


def test_pending_cursor_replacement_does_not_rewind_another_store():
    async def scenario():
        app = await _usage_app()
        cloud = _Cloud()
        newest = (await app.session_store.query_events())[-1].sequence
        cloud.store_id = await app.session_store.read_store_identity()
        cloud.cursor = newest + 50
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            await publisher.register()
            cloud.next_errors.append(httpx.Response(503))
            with pytest.raises(Exception, match="refused"):
                await publisher.publish_once()
            # Replace restored A with B, whose events Cloud already counted through the
            # same cursor. A's failed rewind must never be retried against B.
            replaced = "b" * 32

            async def new_identity() -> str:
                return replaced

            app.session_store.read_store_identity = new_identity  # type: ignore[method-assign]
            for _ in range(50):
                await app.session_store.append_event("session", _record_call())
            cloud.cursors[replaced] = newest + 50
            await publisher.publish_once()
            await publisher.publish_once()
            assert cloud.cursors[replaced] == newest + 50
            assert _calls(cloud) == 0
            registrations = [
                json.loads(request.content) for request in cloud.requests if request.method == "PUT"
            ]
            assert all(
                "replaces_cursor" not in body
                for body in registrations
                if body.get("store_id") == replaced
            )
            await app.session_store.append_event("session", _record_call())
            await publisher.publish_once()
            assert _calls(cloud) == 1
        await app.aclose()

    asyncio.run(scenario())


def test_a_store_without_an_identity_registers_without_one():
    async def scenario():
        app = await _usage_app()

        async def no_identity() -> str:
            raise NotImplementedError

        app.session_store.read_store_identity = no_identity  # type: ignore[method-assign]
        cloud = _Cloud()
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            await publisher.publish_once()
            await app.session_store.append_event("session", _record_call())
            await publisher.publish_once()
            assert _calls(cloud) == 1
            assert all("store_id" not in json.loads(r.content) for r in cloud.requests)
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("secret", [SECRET, TOKEN])
@pytest.mark.parametrize("control", ["", "\x01"])
def test_registration_redacts_complete_titles_before_normalizing_and_truncating(secret, control):
    async def scenario():
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        value = secret + control
        await store.create_entry(
            KnowledgeEntry(id="boundary", text="safe", title="x" * (301 - len(value)) + value)
        )
        app = CayuApp(
            knowledge_store=store,
            knowledge_access_scope=SCOPE,
            release_identity=RELEASE,
            secret_redactor=SecretRedactor(value) if secret == SECRET else None,
            enable_logging=False,
        )
        config = _config().model_copy(update={"token": SecretStr(value)})
        # Inspect the registration before transmission so a control character in
        # the synthetic credential never needs to enter an HTTP header.
        registration, _ = await _build_registration(
            app,
            project_root=None,
            start_cursor=None,
            transport_redactor=SecretRedactor(config.token),
        )
        title = registration.knowledge.entries[0].title
        assert title is not None
        assert secret[:-1] not in title
        assert "[REDACTED_SECRET]" in title
        assert len(title) <= 300
        await app.aclose()

    asyncio.run(scenario())


def test_same_name_tools_do_not_claim_one_specialists_policy_for_everyone():
    from cayu.tools import AlwaysRequireApprovalToolPolicy

    async def scenario():
        app = CayuApp(enable_logging=False)
        app.register_agent(AgentSpec(name="a", model="model"), tools=[_Tool()])
        app.register_agent(
            AgentSpec(name="b", model="model"),
            tools=[_Tool()],
            tool_policy=AlwaysRequireApprovalToolPolicy(),
        )
        registration = await cloud_registration(app)
        (tool,) = registration.tools
        assert tool.agents == ("a", "b")
        assert tool.approval == "unknown"
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("secret", [SECRET, TOKEN])
def test_publisher_redacts_mcp_descriptions_before_the_length_limit(secret):
    async def scenario():
        definitions = _fake_tool_definitions("echo")
        definitions = tuple(
            item.model_copy(update={"description": "x" * (2001 - len(secret)) + secret})
            for item in definitions
        )
        toolset = McpToolset(
            server=_fake_server_spec().model_copy(update={"connection_id": "boundary-test"}),
            session=FakeMcpSession(definitions=definitions),
            definitions=definitions,
        )
        app = CayuApp(
            release_identity=RELEASE, secret_redactor=SecretRedactor(SECRET), enable_logging=False
        )
        app.register_agent(AgentSpec(name="billing", model="model"), mcp_toolsets=(toolset,))
        cloud = _Cloud()
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            await CloudInventoryPublisher(app, _config(), client=client).register()
        description = cloud.registered[RELEASE.id]["tools"][0]["description"]
        assert secret[:-1] not in description
        assert "[REDACTED_SECRET]" in description
        assert len(description) <= 2000
        await app.aclose()

    asyncio.run(scenario())


def test_registration_keeps_event_identifiers_instead_of_manifest_display_names():
    async def scenario():
        app = CayuApp(enable_logging=False)
        app.register_agent(
            AgentSpec(name="billing-0xdeadbeef", model="model"),
            tools=[_Tool("lookup-0xdeadbeef")],
        )
        registration, registered = await _build_registration(
            app, project_root=None, start_cursor=None
        )
        assert registration.agents == ("billing-0xdeadbeef",)
        assert registration.tools[0].name == "lookup-0xdeadbeef"
        assert registered.tools == frozenset({"lookup-0xdeadbeef"})
        await app.aclose()

    asyncio.run(scenario())


def test_registration_fits_when_specialist_associations_dominate_the_body():
    agents = tuple(f"agent_{i:03}_" + "a" * 118 for i in range(100))
    registration = CloudRegistration(
        agents=agents,
        tools=tuple(
            CloudTool(
                name=f"tool_{i}",
                agents=agents,
                source=CloudToolSource(kind="agent"),
                effect="none",
                approval="never",
            )
            for i in range(500)
        ),
        knowledge=CloudKnowledge(available=False, truncated=False),
    )
    fitted = _fit_registration(registration)
    assert len(_encode(fitted)) <= MAX_BODY_BYTES
    assert 0 < len(fitted.tools) < 500
    assert fitted.tools == registration.tools[: len(fitted.tools)]
    assert all(set(tool.agents) <= set(fitted.agents) for tool in fitted.tools)
    assert (
        len(
            _encode(
                fitted.model_copy(update={"tools": registration.tools[: len(fitted.tools) + 1]})
            )
        )
        > MAX_BODY_BYTES
    )


def test_registration_usage_allowlist_matches_the_fitted_tool_inventory(monkeypatch):
    monkeypatch.setattr("cayu.cloud_inventory.MAX_BODY_BYTES", 1000)

    async def scenario():
        app = CayuApp(enable_logging=False)
        for i in range(8):
            app.register_agent(
                AgentSpec(name=f"specialist_{i}_" + "a" * 20, model="model"),
                tools=[_Tool(f"tool_{j}") for j in range(8)],
            )
        registration, registered = await _build_registration(
            app, project_root=None, start_cursor=None, settings_schema=False
        )
        assert 0 < len(registration.tools) < 8
        assert len(_encode(registration)) <= 1000
        assert registered.tools == frozenset(tool.name for tool in registration.tools)
        await app.aclose()

    asyncio.run(scenario())


_APP_SCOPE = KnowledgeAccessScope.for_namespace("project:app")
# Admits pending proposals too, so registration's own filter is what leaves them out.
_POLICY_SCOPE = KnowledgeAccessScope.for_namespace(
    "project:policies", allowed_statuses=list(KnowledgeStatus)
)


async def _scoped_app(tmp_path: Path, *, handed_over: bool = True):
    from cayu.storage.application import open_application_stores

    stores = open_application_stores(
        None, sqlite_path=tmp_path / "cayu.db", knowledge_scope=_APP_SCOPE
    )
    assert stores.knowledge_store is not None
    await stores.knowledge_store.create_entry(
        KnowledgeEntry(id="app-entry", namespace="project:app", text="a", title="App entry")
    )
    policies = stores.knowledge_store_for(_POLICY_SCOPE)
    await policies.create_entry(
        KnowledgeEntry(
            id="refund-policy",
            namespace="project:policies",
            text="r",
            title="Refund policy",
            created_by_type=KnowledgeActorType.USER,
        )
    )
    await policies.create_entry(
        KnowledgeEntry(
            id="pending-policy",
            namespace="project:policies",
            text="p",
            title="pending-policy-canary",
            created_by_type=KnowledgeActorType.MODEL,
            status=KnowledgeStatus.PENDING,
        )
    )
    app = CayuApp(
        session_store=stores.session_store,
        knowledge_store=stores.knowledge_store,
        release_identity=RELEASE,
        enable_logging=False,
        owned_resources=(stores,) if handed_over else (),
    )
    app.register_provider(
        _Provider(name=PRICE.provider_name, response_factory=_respond), default=True
    )
    app.register_agent(AgentSpec(name="writer", model=PRICE.model))
    return app, stores, policies


def test_registration_lists_the_scoped_knowledge_stores_the_app_built(tmp_path):
    async def scenario():
        app, stores, _ = await _scoped_app(tmp_path)
        await _start(app, "session", "writer")
        for namespace, ids in (
            ("project:policies", ["refund-policy", "pending-policy"]),
            ("project:app", ["app-entry"]),
        ):
            await app.session_store.append_event(
                "session",
                Event(
                    type=EventType.KNOWLEDGE_LOOKUP,
                    session_id="session",
                    agent_name="writer",
                    payload={"namespace": namespace, "entry_ids": ids},
                ),
            )
        registration, registered = await _build_registration(
            app, project_root=None, start_cursor=None
        )
        assert [(entry.id, entry.created_by) for entry in registration.knowledge.entries] == [
            ("app-entry", "app"),
            ("refund-policy", "user"),
        ]
        assert "pending-policy-canary" not in _encode(registration).decode()
        assert registered.knowledge == frozenset(
            {("project:app", "app-entry"), ("project:policies", "refund-policy")}
        )
        report, _ = await _cloud_usage_report(app, registered, after=None)
        assert report is not None
        assert {entry.id: entry.lookups for entry in report.knowledge} == {
            "app-entry": 1,
            "refund-policy": 1,
        }
        await app.aclose()
        await stores.close()

    asyncio.run(scenario())


def test_scoped_stores_are_not_listed_without_the_stores_handed_over(tmp_path):
    async def scenario():
        app, stores, _ = await _scoped_app(tmp_path, handed_over=False)
        assert app.application_stores is None
        registration = await cloud_registration(app)
        assert [entry.id for entry in registration.knowledge.entries] == ["app-entry"]
        await app.aclose()
        await stores.close()

    asyncio.run(scenario())


def test_a_store_sharing_a_namespace_reports_each_entry_once(tmp_path):
    async def scenario():
        first, stores, _ = await _scoped_app(tmp_path, handed_over=False)
        await first.aclose()
        # A second store over the app's namespace sees the same entries; the app's own
        # store, built by knowledge_store_for, is read once.
        stores.knowledge_store_for(_APP_SCOPE)
        own = stores.knowledge_store_for(_POLICY_SCOPE)
        shared = CayuApp(
            session_store=stores.session_store,
            knowledge_store=own,
            release_identity=RELEASE,
            enable_logging=False,
            owned_resources=(stores,),
        )
        reads: list[object] = []
        for store in stores.scoped_knowledge_stores:
            original = store.list_entries

            async def counted(*args, _store=store, _original=original, **kwargs):
                reads.append(_store)
                return await _original(*args, **kwargs)

            store.list_entries = counted  # type: ignore[method-assign]
        registration = await cloud_registration(shared)
        ids = [entry.id for entry in registration.knowledge.entries]
        assert sorted(ids) == ["app-entry", "refund-policy"]
        assert sum(store is own for store in reads) == 1
        await shared.aclose()
        await stores.close()

    asyncio.run(scenario())


def test_the_same_entry_id_in_two_stores_is_reported_and_counted_once(tmp_path):
    async def scenario():
        first, stores, _ = await _scoped_app(tmp_path, handed_over=False)
        await first.aclose()
        # Another database holds an entry with an id the scoped store also holds.
        other = InMemoryKnowledgeStore(access_scope=SCOPE)
        await other.create_entry(KnowledgeEntry(id="refund-policy", text="o", title="Other"))
        app = CayuApp(
            session_store=stores.session_store,
            knowledge_store=other,
            knowledge_access_scope=SCOPE,
            release_identity=RELEASE,
            enable_logging=False,
            owned_resources=(stores,),
        )
        app.register_provider(
            _Provider(name=PRICE.provider_name, response_factory=_respond), default=True
        )
        app.register_agent(AgentSpec(name="writer", model=PRICE.model))
        await _start(app, "session", "writer")
        for namespace in ("default", "project:policies"):
            await app.session_store.append_event(
                "session",
                Event(
                    type=EventType.KNOWLEDGE_LOOKUP,
                    session_id="session",
                    agent_name="writer",
                    payload={"namespace": namespace, "entry_ids": ["refund-policy"]},
                ),
            )
        registration, registered = await _build_registration(
            app, project_root=None, start_cursor=None
        )
        # Cloud refuses a repeated id: the first store that holds it reports it.
        (entry,) = [e for e in registration.knowledge.entries if e.id == "refund-policy"]
        assert entry.title == "Other"
        assert ("default", "refund-policy") in registered.knowledge
        assert ("project:policies", "refund-policy") not in registered.knowledge
        report, _ = await _cloud_usage_report(app, registered, after=None)
        assert report is not None
        assert {e.id: e.lookups for e in report.knowledge} == {"refund-policy": 1}
        await app.aclose()
        await stores.close()

    asyncio.run(scenario())


def test_the_entry_limit_spans_every_store(tmp_path):
    async def scenario():
        app, stores, policies = await _scoped_app(tmp_path)
        for number in range(MAX_KNOWLEDGE_ENTRIES):
            await policies.create_entry(
                KnowledgeEntry(id=f"policy-{number:03}", namespace="project:policies", text="t")
            )
        registration = await cloud_registration(app)
        ids = [entry.id for entry in registration.knowledge.entries]
        assert len(ids) == len(set(ids)) == MAX_KNOWLEDGE_ENTRIES
        assert ids[0] == "app-entry"
        assert registration.knowledge.truncated is True
        await app.aclose()
        await stores.close()

    asyncio.run(scenario())


def test_a_scoped_store_that_cannot_be_read_fails_the_registration(tmp_path):
    async def scenario():
        app, stores, policies = await _scoped_app(tmp_path)

        async def unavailable(*args, **kwargs):
            raise OSError("knowledge database unavailable")

        policies.list_entries = unavailable  # type: ignore[method-assign]
        # Never a partial inventory: the reporter retries the whole registration.
        with pytest.raises(OSError, match="unavailable"):
            await cloud_registration(app)
        await app.aclose()
        await stores.close()

    asyncio.run(scenario())


def _model_note(entry_id: str):
    from cayu.storage import KnowledgeChunk

    note = KnowledgeEntry(
        id=entry_id,
        text=f"{entry_id} text",
        title=f"{entry_id}-canary",
        created_by_type=KnowledgeActorType.MODEL,
        created_by="writer",
        status=KnowledgeStatus.PENDING,
    )
    chunks = [
        KnowledgeChunk(id=f"{entry_id}:r1:0", entry_id=entry_id, text=note.text, chunk_index=0)
    ]
    return note, chunks


class _ActivateEverything:
    async def decide_activation(self, request):
        from cayu.storage import KnowledgeActivationDecision, KnowledgeActivationDisposition

        return KnowledgeActivationDecision(
            request_sha256=request.fingerprint,
            disposition=KnowledgeActivationDisposition.ACTIVATE,
            policy_identity="example.activation-policy",
            policy_version="1",
            code="activated",
        )


def test_a_model_note_is_reported_only_once_a_person_approved_it():
    from cayu.knowledge.governance import decide_knowledge_activation
    from cayu.storage import (
        KnowledgeActivationSource,
        KnowledgeGovernanceConfig,
        KnowledgeGovernanceMode,
        KnowledgeReviewWorkflow,
        prepare_knowledge_activation_request,
    )

    async def scenario():
        store = await _seeded_store()
        # Automatic governance makes a model's note active with no one approving it.
        auto, chunks = _model_note("auto-note")
        config = KnowledgeGovernanceConfig(
            mode=KnowledgeGovernanceMode.POLICY_AUTOMATIC,
            policy_identity="example.activation-policy",
            policy_version="1",
        )
        request = prepare_knowledge_activation_request(
            auto,
            chunks,
            access_scope=SCOPE,
            operation_id="auto-note-publication",
            governance_mode=config.mode,
            source=KnowledgeActivationSource.MODEL_TOOL,
        )
        authority = await decide_knowledge_activation(
            request, config=config, policy=_ActivateEverything()
        )
        await store.publish_entry_revision(
            auto.model_copy(update={"status": KnowledgeStatus.ACTIVE}),
            chunks,
            operation_id="auto-note-publication",
            activation_authority=authority,
        )
        # A model's proposal a person's review approved.
        proposed, chunks = _model_note("reviewed-note")
        await store.create_entry(proposed, chunks)
        await KnowledgeReviewWorkflow(store).approve(
            "reviewed-note",
            operation_id="reviewed-note-approval",
            reviewer_identity="person@example.test",
            reviewer_version="1",
        )
        assert (await store.get_entry("auto-note")).status is KnowledgeStatus.ACTIVE
        app = await _usage_app(knowledge_store=store)
        await app.session_store.append_event(
            "session",
            Event(
                type=EventType.KNOWLEDGE_LOOKUP,
                session_id="session",
                agent_name="writer",
                payload={"namespace": "default", "entry_ids": ["auto-note", "reviewed-note"]},
            ),
        )
        registration, registered = await _build_registration(
            app, project_root=None, start_cursor=None
        )
        reported = {entry.id: entry.created_by for entry in registration.knowledge.entries}
        assert reported == {"seed": "app", "reviewed-note": "model"}
        assert "auto-note-canary" not in _encode(registration).decode()
        report, _ = await _cloud_usage_report(app, registered, after=None)
        assert report is not None
        lookups = {entry.id: entry.lookups for entry in report.knowledge}
        assert lookups == {"seed": 1, "reviewed-note": 1}
        assert "auto-note" not in _encode(report).decode()

        # A store that keeps no activation receipts proves no review: model notes stay out.
        async def unsupported(*args, **kwargs):
            raise NotImplementedError

        store.load_entry_activation_receipts = unsupported  # type: ignore[method-assign]
        registration = await cloud_registration(app)
        assert [entry.id for entry in registration.knowledge.entries] == ["seed"]
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_a_reviewed_model_note_stays_reported_across_reviewed_corrections(
    backend, tmp_path, request
):
    from cayu.knowledge._flag_settlement import revise_knowledge_entry
    from cayu.knowledge.checks import KnowledgeCorrection, scoped_knowledge_reader
    from cayu.knowledge.corrections import knowledge_correction_id, propose_knowledge_correction
    from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
    from cayu.knowledge.records import KnowledgeRevisionRef
    from cayu.storage import KnowledgeReviewWorkflow

    # Registration reads only active entries, so an applied (archived) correction is out
    # of its scope; reviews and edits go through a store that sees everything.
    active_only = KnowledgeAccessScope(allow_all_namespaces=True)

    def open_stores():
        if backend == "memory":
            store = InMemoryKnowledgeStore()
            return store, store
        if backend == "sqlite":
            from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore

            path = tmp_path / "knowledge.db"
            return (
                SQLiteKnowledgeStore(path),
                SQLiteKnowledgeStore(path, access_scope=active_only),
            )
        from cayu.storage.knowledge_postgres import PostgresKnowledgeStore
        from cayu.storage.migrations import SchemaMode

        dsn = request.getfixturevalue("postgres_dsn")
        return (
            PostgresKnowledgeStore(dsn, schema_mode=SchemaMode.CREATE),
            PostgresKnowledgeStore(dsn, schema_mode=SchemaMode.CREATE, access_scope=active_only),
        )

    async def scenario():
        writer, reader = open_stores()
        note_id = f"note-{backend}-{tmp_path.name[-12:]}"
        workflow = KnowledgeReviewWorkflow(writer, access_scope=SCOPE)
        proposed, chunks = _model_note(note_id)
        await writer.create_entry(proposed, chunks, access_scope=SCOPE)
        await workflow.approve(
            note_id,
            operation_id=f"{note_id}-approval",
            reviewer_identity="person@example.test",
            reviewer_version="1",
        )

        async def correct(revision: int, text: str, title: str) -> None:
            entry = await writer.get_entry(note_id, access_scope=SCOPE)
            assert entry.revision == revision
            reason = f"outdated-{revision}"
            assert await propose_knowledge_correction(
                scoped_knowledge_reader(writer, SCOPE),
                entry,
                KnowledgeCorrection(text=text, title=title),
                reason=reason,
                check_id="example-check",
                evidence=KnowledgeContradictionEvidence(source="example", summary="Changed."),
                at=datetime.now(UTC),
            )
            await workflow.keep(
                knowledge_correction_id(
                    KnowledgeRevisionRef(entry_id=note_id, revision=revision), reason
                ),
                operation_id=f"{note_id}-keep-{revision}",
                reviewer_identity="reviewer@example.test",
                reviewer_version="1",
            )

        app = await _usage_app(knowledge_store=reader, scope=active_only)
        await app.session_store.append_event(
            "session",
            Event(
                type=EventType.KNOWLEDGE_LOOKUP,
                session_id="session",
                agent_name="writer",
                payload={"namespace": "default", "entry_ids": [note_id]},
            ),
        )

        async def reported() -> tuple[dict[str, str], dict[str, int], str]:
            registration, registered = await _build_registration(
                app, project_root=None, start_cursor=None
            )
            report, _ = await _cloud_usage_report(app, registered, after=None)
            lookups = {} if report is None else {u.id: u.lookups for u in report.knowledge}
            entries = {entry.id: entry.created_by for entry in registration.knowledge.entries}
            return entries, lookups, _encode(registration).decode()

        try:
            assert (await reported())[:2] == ({note_id: "model"}, {note_id: 1})
            # A person's keep of a correction publishes the next revision: still reported,
            # and again after a second reviewed correction.
            await correct(2, "Corrected text.", "corrected-title")
            assert (await reported())[:2] == ({note_id: "model"}, {note_id: 1})
            await correct(3, "Corrected again.", "corrected-again-title")
            entries, lookups, body = await reported()
            assert (entries, lookups) == ({note_id: "model"}, {note_id: 1})
            assert "corrected-again-title" in body

            # Application code that copies the keep's record onto other text proves nothing.
            current = await writer.get_entry(note_id, access_scope=SCOPE)
            await writer.append_entry_revision(
                current.model_copy(
                    update={
                        "revision": 5,
                        "title": "unreviewed-title-canary",
                        "updated_at": datetime.now(UTC),
                        "metadata": {
                            **current.metadata,
                            "cayu:revision_edit": {
                                **current.metadata["cayu:revision_edit"],
                                "previous_revision": 4,
                            },
                        },
                    }
                ),
                expected_revision=4,
                access_scope=SCOPE,
            )
            entries, lookups, body = await reported()
            assert (entries, lookups) == ({}, {})
            assert "unreviewed-title-canary" not in body

            # Neither does an edit no review approved, nor an archive and restore.
            current = await writer.get_entry(note_id, access_scope=SCOPE)
            await revise_knowledge_entry(
                writer,
                current,
                expected_revision=5,
                by="someone@example.test",
                text="Edited text.",
                title="edited-title-canary",
                access_scope=SCOPE,
            )
            assert (await reported())[:2] == ({}, {})
            for revision, before, after in (
                (6, KnowledgeStatus.ACTIVE, KnowledgeStatus.ARCHIVED),
                (7, KnowledgeStatus.ARCHIVED, KnowledgeStatus.ACTIVE),
            ):
                await writer.transition_entry_status(
                    note_id,
                    expected_revision=revision,
                    from_status=before,
                    to_status=after,
                    access_scope=SCOPE,
                )
            assert (await writer.get_entry(note_id, access_scope=SCOPE)).revision == 8
            assert (await reported())[:2] == ({}, {})
        finally:
            await app.aclose()
            for store in {id(writer): writer, id(reader): reader}.values():
                close = getattr(store, "close", None)
                if close is not None:
                    await close()

    asyncio.run(scenario())


def test_a_correction_kept_without_a_person_is_not_a_review():
    from cayu.knowledge.checks import KnowledgeCorrection
    from cayu.knowledge.corrections import apply_knowledge_correction
    from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
    from cayu.storage import KnowledgeReviewWorkflow

    async def scenario():
        store = await _seeded_store()
        proposed, chunks = _model_note("note")
        await store.create_entry(proposed, chunks)
        await KnowledgeReviewWorkflow(store).approve(
            "note",
            operation_id="note-approval",
            reviewer_identity="person@example.test",
            reviewer_version="1",
        )
        app = await _usage_app(knowledge_store=store)
        registration = await cloud_registration(app)
        assert {entry.id for entry in registration.knowledge.entries} == {"seed", "note"}
        # A check publishes its correction at once, with no one reviewing it.
        assert await apply_knowledge_correction(
            store,
            await store.get_entry("note"),
            KnowledgeCorrection(text="Checked text.", title="checked-title-canary"),
            reason="outdated",
            check_id="example-check",
            evidence=KnowledgeContradictionEvidence(source="example", summary="Changed."),
            at=datetime.now(UTC),
        )
        assert (await store.get_entry("note")).revision == 3
        registration = await cloud_registration(app)
        assert [entry.id for entry in registration.knowledge.entries] == ["seed"]
        assert "checked-title-canary" not in _encode(registration).decode()
        await app.aclose()

    asyncio.run(scenario())


def test_one_store_under_two_scopes_is_read_under_both():
    from cayu.environments import Environment, EnvironmentSpec

    async def scenario():
        # One unbound store: the app reads it under one namespace, an environment under
        # another.
        store = InMemoryKnowledgeStore()
        await store.create_entry(
            KnowledgeEntry(id="app-entry", namespace="project:app", text="a"), access_scope=SCOPE
        )
        await store.create_entry(
            KnowledgeEntry(id="policy-entry", namespace="project:policies", text="p"),
            access_scope=SCOPE,
        )
        app = CayuApp(
            knowledge_store=store,
            knowledge_access_scope=_APP_SCOPE,
            release_identity=RELEASE,
            enable_logging=False,
        )
        app.register_environment(
            Environment(
                EnvironmentSpec(name="local"),
                knowledge_store=store,
                knowledge_access_scope=KnowledgeAccessScope.for_namespace("project:policies"),
            ),
            default=True,
        )
        registration = await cloud_registration(app)
        assert [entry.id for entry in registration.knowledge.entries] == [
            "app-entry",
            "policy-entry",
        ]
        await app.aclose()

    asyncio.run(scenario())


def _registrations(cloud: _Cloud) -> list[dict]:
    return [json.loads(request.content) for request in cloud.requests if request.method == "PUT"]


def _registered_ids(cloud: _Cloud) -> list[str]:
    return [entry["id"] for entry in cloud.registered[RELEASE.id]["knowledge"]["entries"]]


def test_a_scoped_store_built_after_registering_is_registered_on_a_later_pass(tmp_path):
    from cayu.storage.application import open_application_stores

    async def scenario():
        app, stores, _ = await _scoped_app(tmp_path)
        later_scope = KnowledgeAccessScope.for_namespace("project:faq")
        # Another process wrote the entry; this one builds its store on first use.
        writer = open_application_stores(None, sqlite_path=tmp_path / "cayu.db")
        await writer.knowledge_store_for(later_scope).create_entry(
            KnowledgeEntry(id="faq", namespace="project:faq", text="f", title="FAQ")
        )
        await writer.close()
        await _start(app, "session", "writer")
        cloud = _Cloud()
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            await publisher.publish_once()
            assert _registered_ids(cloud) == ["app-entry", "refund-policy"]
            stores.knowledge_store_for(later_scope)
            # Built on first use and read at once: the lookup is counted.
            await app.session_store.append_event(
                "session",
                Event(
                    type=EventType.KNOWLEDGE_LOOKUP,
                    session_id="session",
                    agent_name="writer",
                    payload={"namespace": "project:faq", "entry_ids": ["faq"]},
                ),
            )
            await publisher.publish_once()
            assert len(_registrations(cloud)) == 2
            assert _registered_ids(cloud) == ["app-entry", "refund-policy", "faq"]
            assert _lookups(cloud) == {"faq": 1}
        await app.aclose()
        await stores.close()

    asyncio.run(scenario())


def test_an_unchanged_app_registers_once_and_a_changed_entry_registers_again():
    async def scenario():
        store = await _seeded_store()
        app = await _usage_app(knowledge_store=store)
        cloud = _Cloud()
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            for _ in range(3):
                await publisher.publish_once()
            assert len(_registrations(cloud)) == 1
            assert _registered_ids(cloud) == ["seed"]
            await store.create_entry(KnowledgeEntry(id="added", text="a", title="Added"))
            await publisher.publish_once()
            assert set(_registered_ids(cloud)) == {"seed", "added"}
            seed = await store.get_entry("seed")
            await store.transition_entry_status(
                "seed",
                expected_revision=seed.revision,
                from_status=KnowledgeStatus.ACTIVE,
                to_status=KnowledgeStatus.ARCHIVED,
            )
            await publisher.publish_once()
            assert _registered_ids(cloud) == ["added"]
            await publisher.publish_once()
            assert len(_registrations(cloud)) == 3
        await app.aclose()

    asyncio.run(scenario())


def test_a_model_note_is_registered_again_once_a_person_approves_it():
    from cayu.storage import KnowledgeReviewWorkflow

    async def scenario():
        store = await _seeded_store()
        app = await _usage_app(knowledge_store=store)
        cloud = _Cloud()
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            await publisher.publish_once()
            proposed, chunks = _model_note("reviewed-note")
            await store.create_entry(proposed, chunks)
            # A proposal waiting for review changes nothing Cloud is told.
            await publisher.publish_once()
            assert len(_registrations(cloud)) == 1
            assert _registered_ids(cloud) == ["seed"]
            await KnowledgeReviewWorkflow(store).approve(
                "reviewed-note",
                operation_id="reviewed-note-approval",
                reviewer_identity="person@example.test",
                reviewer_version="1",
            )
            await publisher.publish_once()
            assert len(_registrations(cloud)) == 2
            assert set(_registered_ids(cloud)) == {"seed", "reviewed-note"}
        await app.aclose()

    asyncio.run(scenario())


def test_registering_again_keeps_cloud_cursor_and_counts_each_event_once():
    async def scenario():
        store = await _seeded_store()
        app = await _usage_app(knowledge_store=store)
        cloud = _Cloud()
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            await publisher.publish_once()
            await app.session_store.append_event("session", _record_call())
            await publisher.publish_once()
            assert _calls(cloud) == 1
            # Another process of the Agent reported the next event before this one noticed
            # the change.
            await app.session_store.append_event("session", _record_call())
            newest = (await app.session_store.query_events())[-1].sequence
            cloud.cursor = newest
            await store.create_entry(KnowledgeEntry(id="added", text="a", title="Added"))
            # As the reporter's loop runs: drain without waiting, then one pass after a sleep.
            while await publisher.publish_once():
                pass
            await publisher.publish_once()
            again = _registrations(cloud)[-1]
            assert "added" in _registered_ids(cloud)
            assert "replaces_cursor" not in again
            # Sent from where this process's reports reached; Cloud keeps its own cursor.
            assert again["start_cursor"] == newest - 1
            assert cloud.cursor == newest
            await app.session_store.append_event("session", _record_call())
            await publisher.publish_once()
            await publisher.publish_once()
            assert _calls(cloud) == 2
            assert cloud.cursor == newest + 1
        await app.aclose()

    asyncio.run(scenario())


def test_a_failed_registration_of_a_change_is_retried():
    async def scenario():
        store = await _seeded_store()
        app = await _usage_app(knowledge_store=store)
        cloud = _Cloud()
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            await publisher.publish_once()
            await store.create_entry(KnowledgeEntry(id="added", text="a", title="Added"))
            cloud.next_errors.append(httpx.Response(503, text="response-secret-canary"))
            with pytest.raises(Exception, match="refused") as raised:
                await publisher.publish_once()
            assert "response-secret-canary" not in str(raised.value)
            assert _registered_ids(cloud) == ["seed"]
            await publisher.publish_once()
            assert set(_registered_ids(cloud)) == {"seed", "added"}
        await app.aclose()

    asyncio.run(scenario())


def test_a_release_that_is_not_current_registers_a_change_only_once_it_counts_again():
    async def scenario():
        store = await _seeded_store()
        app = await _usage_app(knowledge_store=store)
        cloud = _Cloud()
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            await publisher.publish_once()
            # A newer Release registered; this older one is still running in the rollout.
            cloud.current = "release-b"
            await app.session_store.append_event("session", _record_call())
            assert await publisher.publish_once() is False
            await store.create_entry(KnowledgeEntry(id="added", text="a", title="Added"))
            await publisher.publish_once()
            assert len(_registrations(cloud)) == 1
            assert cloud.current == "release-b"
            # The newer Release went silent and this one's reports count again.
            cloud.current = RELEASE.id
            await publisher.publish_once()
            assert _calls(cloud) == 1
            await publisher.publish_once()
            assert len(_registrations(cloud)) == 2
            assert set(_registered_ids(cloud)) == {"seed", "added"}
            assert _calls(cloud) == 1
        await app.aclose()

    asyncio.run(scenario())


def test_an_unchanged_app_lists_no_knowledge_on_its_idle_passes():
    async def scenario():
        store = await _seeded_store()
        app = await _usage_app(knowledge_store=store)
        cloud = _Cloud()
        listings = 0
        list_entries = store.list_entries

        async def counted(*args, **kwargs):
            nonlocal listings
            listings += 1
            return await list_entries(*args, **kwargs)

        store.list_entries = counted  # type: ignore[method-assign]
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            await publisher.publish_once()
            assert listings == 1
            await app.session_store.append_event("session", _record_call())
            for _ in range(3):
                await publisher.publish_once()
            assert listings == 1
            assert len(_registrations(cloud)) == 1
            assert _calls(cloud) == 1
            # Another scope's write moves the store's change sequence: one listing, nothing sent.
            await store.create_entry(
                KnowledgeEntry(
                    id="personal", text="p", title="P", visibility=KnowledgeVisibility.USER
                )
            )
            await publisher.publish_once()
            await publisher.publish_once()
            assert listings == 2
            assert len(_registrations(cloud)) == 1
        await app.aclose()

    asyncio.run(scenario())


def test_an_entry_that_expires_is_registered_again_without_it():
    async def scenario():
        store = await _seeded_store()
        app = await _usage_app(knowledge_store=store)
        soon = datetime.now(UTC) + timedelta(seconds=1)
        await store.create_entry(
            KnowledgeEntry(id="brief", text="b", title="Brief", expires_at=soon)
        )
        cloud = _Cloud()
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            await publisher.publish_once()
            assert set(_registered_ids(cloud)) == {"seed", "brief"}
            await asyncio.sleep(max(0.0, (soon - datetime.now(UTC)).total_seconds()) + 0.05)
            await publisher.publish_once()
            assert _registered_ids(cloud) == ["seed"]
            assert len(_registrations(cloud)) == 2
        await app.aclose()

    asyncio.run(scenario())


def _lookup(entry_id: str) -> Event:
    return Event(
        type=EventType.KNOWLEDGE_LOOKUP,
        session_id="session",
        agent_name="writer",
        payload={"namespace": "default", "entry_ids": [entry_id]},
    )


def _lookups(cloud: _Cloud) -> dict[str, int]:
    counted: dict[str, int] = {}
    for body in cloud.applied:
        for entry in body.get("knowledge", []):
            counted[entry["id"]] = counted.get(entry["id"], 0) + entry["lookups"]
    return counted


def test_the_first_lookup_of_a_new_entry_is_counted():
    async def scenario():
        store = await _seeded_store()
        app = await _usage_app(knowledge_store=store)
        cloud = _Cloud()
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            await publisher.publish_once()
            await store.create_entry(KnowledgeEntry(id="added", text="a", title="Added"))
            await app.session_store.append_event("session", _lookup("added"))
            for _ in range(3):
                await publisher.publish_once()
            assert "added" in _registered_ids(cloud)
            assert _lookups(cloud) == {"added": 1}
        await app.aclose()

    asyncio.run(scenario())


def test_a_lookup_made_while_the_knowledge_is_listed_waits_for_the_next_check():
    async def scenario():
        store = await _seeded_store()
        app = await _usage_app(knowledge_store=store)
        cloud = _Cloud()
        list_entries = store.list_entries
        late = True

        async def listed_then_written(*args, **kwargs):
            nonlocal late
            result = await list_entries(*args, **kwargs)
            if late:
                # Written and looked up after this listing read the store, before the report.
                late = False
                await store.create_entry(KnowledgeEntry(id="late", text="l", title="Late"))
                await app.session_store.append_event("session", _lookup("late"))
            return result

        store.list_entries = listed_then_written  # type: ignore[method-assign]
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            await publisher.publish_once()
            assert _registered_ids(cloud) == ["seed"]
            assert cloud.applied == []
            await publisher.publish_once()
            assert set(_registered_ids(cloud)) == {"seed", "late"}
            assert _lookups(cloud) == {"late": 1}
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_a_store_change_sequence_moves_with_every_write_any_scope_makes(backend, tmp_path, request):
    from cayu.storage import KnowledgeReviewWorkflow

    narrow = KnowledgeAccessScope.for_namespace("project:faq")

    def open_stores():
        if backend == "memory":
            store = InMemoryKnowledgeStore()
            return store, store
        if backend == "sqlite":
            from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore

            path = tmp_path / "knowledge.db"
            return SQLiteKnowledgeStore(path), SQLiteKnowledgeStore(path, access_scope=narrow)
        from cayu.storage.knowledge_postgres import PostgresKnowledgeStore
        from cayu.storage.migrations import SchemaMode

        dsn = request.getfixturevalue("postgres_dsn")
        return (
            PostgresKnowledgeStore(dsn, schema_mode=SchemaMode.CREATE),
            PostgresKnowledgeStore(dsn, schema_mode=SchemaMode.CREATE, access_scope=narrow),
        )

    async def scenario():
        writer, reader = open_stores()
        note_id = f"note-{backend}-{tmp_path.name[-12:]}"
        seen = [await reader.newest_change_sequence()]

        async def moved() -> None:
            seen.append(await reader.newest_change_sequence())
            assert seen[-1] > seen[-2]

        proposed, chunks = _model_note(note_id)
        await writer.create_entry(proposed, chunks, access_scope=SCOPE)
        await moved()
        # A person's review approval makes a model's note reportable; it writes a change.
        await KnowledgeReviewWorkflow(writer, access_scope=SCOPE).approve(
            note_id,
            operation_id=f"{note_id}-approval",
            reviewer_identity="person@example.test",
            reviewer_version="1",
        )
        await moved()
        entry = await writer.get_entry(note_id, access_scope=SCOPE)
        await writer.transition_entry_status(
            note_id,
            expected_revision=entry.revision,
            from_status=KnowledgeStatus.ACTIVE,
            to_status=KnowledgeStatus.ARCHIVED,
            access_scope=SCOPE,
        )
        await moved()
        for store in [writer] if reader is writer else [writer, reader]:
            if hasattr(store, "close"):
                await store.close()

    asyncio.run(scenario())


def test_importing_cloud_inventory_does_not_load_evals() -> None:
    src = Path(__file__).resolve().parents[2] / "src"
    program = f"""
import sys
sys.path.insert(0, {str(src)!r})
import cayu.cloud_inventory
eval_modules = sorted(
    name for name in sys.modules if name == "cayu.evals" or name.startswith("cayu.evals.")
)
assert not eval_modules, eval_modules
assert "cayu.cloud_reporting" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", program],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_store_identity_helper_is_shared_and_validates_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu import _store_identity as identity_module
    from cayu import cloud_inventory, cloud_reporting

    assert cloud_inventory._store_identity is identity_module._store_identity
    assert cloud_reporting._store_identity is identity_module._store_identity
    assert cloud_reporting._STORE_IDENTITY is identity_module._STORE_IDENTITY

    async def scenario() -> None:
        app = _app()
        try:
            valid = await identity_module._store_identity(app)
            assert identity_module._STORE_IDENTITY.fullmatch(valid) is not None
            for bad in ("not-hex", "A" * 32, "a" * 31, "a" * 33, "", None, 123):

                async def bad_identity(value=bad):
                    return value

                monkeypatch.setattr(app.session_store, "read_store_identity", bad_identity)
                with pytest.raises(ValueError, match="invalid store identity"):
                    await identity_module._store_identity(app)
        finally:
            await app.aclose()

    asyncio.run(scenario())
