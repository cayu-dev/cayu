"""`cayu knowledge list/show`: one reader seam over a local store and an Agent's API."""

from __future__ import annotations

import asyncio
import json
import re
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from cayu.cli import main
from cayu.knowledge.records import KnowledgeEntry, KnowledgeEvidence, KnowledgeStatus
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.storage import SQLiteKnowledgeStore
from cayu.storage import migrations as schema

SCOPE = KnowledgeAccessScope.privileged()


def _seed(path: Path) -> None:
    async def seed() -> None:
        store = SQLiteKnowledgeStore(path, access_scope=SCOPE)
        try:
            for entry in (
                KnowledgeEntry(
                    id="denial",
                    namespace="reviews",
                    kind="denial",
                    labels={"agent": "hunter"},
                    title="Denied rm -rf",
                    text="The reviewer denied deleting the workspace.",
                    status=KnowledgeStatus.ACTIVE,
                ),
                KnowledgeEntry(
                    id="fact",
                    namespace="reviews",
                    kind="fact",
                    labels={"agent": "hunter"},
                    text="The repository uses uv.",
                    status=KnowledgeStatus.ACTIVE,
                ),
                KnowledgeEntry(
                    id="other",
                    namespace="ops",
                    kind="denial",
                    labels={"agent": "researcher"},
                    text="Another namespace.",
                    status=KnowledgeStatus.ACTIVE,
                ),
                KnowledgeEntry(
                    id="proposal",
                    namespace="reviews",
                    kind="denial",
                    text="Not kept yet.",
                    status=KnowledgeStatus.PENDING,
                ),
            ):
                await store.create_entry(entry, access_scope=SCOPE)
        finally:
            await store.close()

    asyncio.run(seed())


@pytest.fixture
def database(tmp_path: Path) -> Path:
    path = tmp_path / "cayu.db"
    _seed(path)
    return path


def _run(capsys: pytest.CaptureFixture[str], *arguments: str) -> tuple[int, Any]:
    code = main(["knowledge", *arguments])
    out = capsys.readouterr().out
    return code, json.loads(out) if out.startswith("{") else out


def _ids(listed: dict[str, Any]) -> list[str]:
    return sorted(entry["entry_id"] for entry in listed["entries"])


def test_list_filters_by_status_namespace_kind_and_label(
    database: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = ("--sqlite", str(database), "--json")

    code, listed = _run(capsys, "list", *target)
    assert code == 0
    assert listed["source"] == {"kind": "sqlite", "path": str(database)}
    assert listed["status"] == "active"
    assert _ids(listed) == ["denial", "fact", "other"]
    assert _run(capsys, "list", "--namespace", "reviews", *target)[1]["entries"][0][
        "namespace"
    ] == ("reviews")
    assert _ids(_run(capsys, "list", "--kind", "denial", *target)[1]) == ["denial", "other"]
    assert _ids(
        _run(capsys, "list", "--kind", "denial", "--label", "agent=hunter", *target)[1]
    ) == ["denial"]
    assert _ids(_run(capsys, "list", "--status", "pending", *target)[1]) == ["proposal"]

    code, page = _run(capsys, "list", "--limit", "1", *target)
    assert code == 0 and len(page["entries"]) == 1 and page["has_more"] is True
    code, rest = _run(capsys, "list", "--cursor", page["next_cursor"], *target)
    assert code == 0
    assert _ids(rest) == sorted({"denial", "fact", "other"} - set(_ids(page)))


def test_show_prints_text_for_any_status(
    database: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, shown = _run(capsys, "show", "proposal", "--sqlite", str(database), "--json")
    assert code == 0
    assert shown["entry"]["status"] == "pending"
    assert shown["entry"]["text"] == "Not kept yet."
    assert shown["entry"]["chunks"][0]["text"] == "Not kept yet."

    code, out = _run(capsys, "show", "denial", "--sqlite", str(database))
    assert code == 0
    assert "The reviewer denied deleting the workspace." in out
    assert "agent=hunter" in out

    code, out = _run(capsys, "show", "absent", "--sqlite", str(database), "--json")
    assert code == 1
    assert out["error"] == {
        "code": "KNOWLEDGE_INSPECTION_FAILED",
        "message": "Knowledge entry not found: absent",
    }


def test_table_output(database: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out = _run(capsys, "list", "--sqlite", str(database), "--kind", "denial")

    assert code == 0
    lines = out.splitlines()
    assert lines[0].split() == ["entry_id", "kind", "namespace", "labels", "updated_at", "preview"]
    assert sorted(line.split()[0] for line in lines[1:]) == ["denial", "other"]
    assert "Denied rm -rf" in out


def test_read_only_sqlite_knowledge_store_cannot_write(database: Path) -> None:
    with pytest.raises(ValueError, match="schema_mode=validate"):
        SQLiteKnowledgeStore(database, read_only=True)

    async def write() -> None:
        store = SQLiteKnowledgeStore(
            database, schema_mode=schema.SchemaMode.VALIDATE, access_scope=SCOPE, read_only=True
        )
        try:
            assert await store.get_entry("denial") is not None
            await store.create_entry(KnowledgeEntry(id="new", text="New."))
        finally:
            await store.close()

    with pytest.raises(Exception, match="readonly|read-only|read only"):
        asyncio.run(write())


def test_store_and_server_readers_return_the_same_entries(database: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cayu.applications import CayuApp
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.cli._knowledge_readers import (
        ApiKnowledgeReader,
        KnowledgeListRequest,
        StoreKnowledgeReader,
    )
    from cayu.server import ServerConfig, create_server

    async def read() -> tuple[Any, ...]:
        local = StoreKnowledgeReader(
            SQLiteKnowledgeStore(
                database,
                schema_mode=schema.SchemaMode.VALIDATE,
                access_scope=SCOPE,
                read_only=True,
            ),
            access_scope=SCOPE,
            source={},
        )
        store = SQLiteKnowledgeStore(
            database, schema_mode=schema.SchemaMode.VALIDATE, access_scope=SCOPE
        )
        app = CayuApp(knowledge_store=store, knowledge_access_scope=SCOPE, enable_logging=False)
        try:
            with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
                served = ApiKnowledgeReader(CayuApi("http://testserver/", http=client), source={})
                request = KnowledgeListRequest(kinds=("denial",))
                return (
                    await local.list_entries(request),
                    await served.list_entries(request),
                    await local.load_entry("denial"),
                    await served.load_entry("denial"),
                    await served.load_entry("proposal"),
                    await served.load_entry("absent"),
                )
        finally:
            await local.close()
            await store.close()

    local_page, served_page, local_entry, served_entry, pending, absent = asyncio.run(read())

    def common(row: dict[str, Any], keys: Any) -> dict[str, Any]:
        return {key: row[key] for key in keys}

    keys = local_page.entries[0].keys()
    assert [common(row, keys) for row in served_page.entries] == local_page.entries
    assert common(served_entry, local_entry.keys()) == local_entry
    assert pending["status"] == "pending"
    assert absent is None


_PAGED_STATUSES = (KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING, KnowledgeStatus.ARCHIVED)


def _paged_entries() -> list[KnowledgeEntry]:
    """Five entries per status, sharing a timestamp so pages split on importance and id."""

    updated = datetime(2026, 11, 1, tzinfo=UTC)
    return [
        KnowledgeEntry(
            id=f"{status.value}-{index}",
            namespace="reviews",
            kind="fact",
            text=f"Entry {index}.",
            status=status,
            importance=0.5 if index == 3 else None,
            created_at=updated,
            updated_at=updated,
        )
        for status in _PAGED_STATUSES
        for index in range(5)
    ]


def _page_through(
    capsys: pytest.CaptureFixture[str], status: KnowledgeStatus, *target: str
) -> list[str]:
    ids: list[str] = []
    cursor: tuple[str, ...] = ()
    for _ in range(10):
        code, page = _run(
            capsys, "list", "--status", status.value, "--limit", "2", *cursor, *target, "--json"
        )
        assert code == 0, page
        ids.extend(entry["entry_id"] for entry in page["entries"])
        assert page["has_more"] is (page["next_cursor"] is not None)
        if page["next_cursor"] is None:
            return ids
        cursor = ("--cursor", page["next_cursor"])
    raise AssertionError("The listing didn't end.")


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_store_listing_pages_through_every_status(
    backend: str,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if backend == "postgres":
        pytest.importorskip("psycopg_pool")
        from cayu.storage import PostgresKnowledgeStore

        dsn = request.getfixturevalue("postgres_dsn")
        store: Any = PostgresKnowledgeStore(
            dsn, schema_mode=schema.SchemaMode.CREATE, access_scope=SCOPE
        )
        target: tuple[str, ...] = ("--postgres", request.getfixturevalue("postgres_url"))
    else:
        path = tmp_path / "cayu.db"
        store = SQLiteKnowledgeStore(path, access_scope=SCOPE)
        target = ("--sqlite", str(path))

    async def seed() -> None:
        try:
            for entry in _paged_entries():
                await store.create_entry(entry, access_scope=SCOPE)
        finally:
            await store.close()

    asyncio.run(seed())
    for status in _PAGED_STATUSES:
        ids = _page_through(capsys, status, *target)
        assert len(ids) == len(set(ids))
        assert sorted(ids) == [f"{status.value}-{index}" for index in range(5)]


def test_server_listing_pages_through_kept_and_pending_knowledge() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cayu.applications import CayuApp
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.cli._knowledge_readers import ApiKnowledgeReader, KnowledgeListRequest
    from cayu.server import ServerConfig, create_server
    from cayu.storage.memory import InMemoryKnowledgeStore

    store = InMemoryKnowledgeStore(_paged_entries(), access_scope=SCOPE)
    app = CayuApp(knowledge_store=store, knowledge_access_scope=SCOPE, enable_logging=False)

    async def page_through(reader: ApiKnowledgeReader, status: KnowledgeStatus) -> list[str]:
        ids: list[str] = []
        cursor = None
        for _ in range(10):
            page = await reader.list_entries(
                KnowledgeListRequest(status=status, limit=2, cursor=cursor)
            )
            assert page.truncated is False
            ids.extend(entry["entry_id"] for entry in page.entries)
            if page.next_cursor is None:
                return ids
            cursor = page.next_cursor
        raise AssertionError("The listing didn't end.")

    async def read() -> dict[KnowledgeStatus, list[str]]:
        with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
            reader = ApiKnowledgeReader(CayuApi("http://testserver/", http=client), source={})
            return {
                status: await page_through(reader, status)
                for status in (KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING)
            }

    for status, ids in asyncio.run(read()).items():
        assert len(ids) == len(set(ids))
        assert sorted(ids) == [f"{status.value}-{index}" for index in range(5)]


@pytest.fixture
def agent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[dict[str, Any]]:
    """A fake Cayu Cloud and Agent; ``routes`` maps Agent API paths to (status, body)."""

    state: dict[str, Any] = {"routes": {}, "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parts = urlsplit(self.path)
            state["requests"].append((parts.path, parse_qs(parts.query)))
            origin = f"http://127.0.0.1:{self.server.server_port}"
            fixed: dict[str, tuple[int, Any]] = {
                "/v1/applications": (200, {"items": [{"id": "bug-hunter", "name": "Bug Hunter"}]}),
                "/v1/applications/bug-hunter/service": (
                    200,
                    {"status": "running", "cayu_url": f"{origin}/cayu/"},
                ),
                "/v1/applications/bug-hunter/operator-credentials": (
                    200,
                    {
                        "username": "operator",
                        "password": "pw",
                        "env": {"username": "U", "password": "P"},
                    },
                ),
            }
            answer: Callable[[], tuple[int, Any]] | tuple[int, Any] | None = fixed.get(
                parts.path
            ) or state["routes"].get(parts.path)
            if callable(answer):
                answer = answer()
            status, body = answer if answer is not None else (404, {"detail": "Not Found"})
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    origin = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "missing.json"))
    monkeypatch.setenv("CAYU_CLOUD_API_KEY", "customer-secret-material")
    monkeypatch.setenv("CAYU_CLOUD_API_URL", origin)
    try:
        yield state
    finally:
        server.shutdown()
        thread.join()


def _api_entry(entry_id: str, **extra: Any) -> dict[str, Any]:
    return {
        "entry_id": entry_id,
        "namespace": "reviews",
        "kind": "denial",
        "labels": {"agent": "hunter"},
        "status": "active",
        "updated_at": "2026-10-28T16:19:00+00:00",
        "text_preview": "Denied.",
        **extra,
    }


def test_application_sends_filters_and_still_filters_an_older_servers_rows(
    agent: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    # An older Cayu ignores the filters and returns every kept entry.
    agent["routes"]["/cayu/api/knowledge"] = (
        200,
        {
            "entries": [_api_entry("denial"), _api_entry("fact", kind="fact")],
            "next_cursor": None,
        },
    )

    code, listed = _run(capsys, "list", "--application", "bug-hunter", "--kind", "denial", "--json")

    assert code == 0
    assert _ids(listed) == ["denial"]
    path, query = agent["requests"][-1]
    assert path == "/cayu/api/knowledge" and query["kind"] == ["denial"]


def test_application_pending_listing_forwards_the_cursor(
    agent: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    agent["routes"]["/cayu/api/knowledge/pending"] = (
        200,
        {
            "entries": [_api_entry("proposal", status="pending")],
            "next_cursor": "sealed-next",
            "truncated": True,
        },
    )
    target = ("--application", "bug-hunter", "--status", "pending", "--json")

    # A sealed cursor is base64url text, so it can start with a dash.
    for cursor in ("sealed-first", "-Jx4_sealed"):
        code, listed = _run(capsys, "list", "--cursor", cursor, *target)

        assert code == 0
        assert listed["next_cursor"] == "sealed-next" and listed["has_more"] is True
        path, query = agent["requests"][-1]
        assert path == "/cayu/api/knowledge/pending" and query["cursor"] == [cursor]


def test_application_pending_listing_on_an_older_server_without_a_cursor(
    agent: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    # An older Cayu's pending list has no `next_cursor` and ignores a `cursor`.
    agent["routes"]["/cayu/api/knowledge/pending"] = (
        200,
        {"entries": [_api_entry("proposal", status="pending")], "truncated": True},
    )
    target = ("--application", "bug-hunter", "--status", "pending", "--json")

    code, listed = _run(capsys, "list", *target)
    assert code == 0
    assert listed["next_cursor"] is None and listed["has_more"] is True

    code, out = _run(capsys, "list", "--cursor", "from-a-newer-cayu", *target)
    assert code == 1
    assert out["error"]["category"] == "unsupported"
    assert "deploy it with a newer Cayu" in out["error"]["message"]


def test_show_lists_evidence_by_role(database: Path, capsys: pytest.CaptureFixture[str]) -> None:
    async def seed() -> None:
        store = SQLiteKnowledgeStore(database, access_scope=SCOPE)
        try:
            await store.create_entry(
                KnowledgeEntry(id="rule", text="Orders close at noon."),
                evidence=[
                    KnowledgeEvidence(
                        id=f"rule-{role}",
                        entry_id="rule",
                        role=role,
                        source_type="tool",
                        source_id=f"session-{role}",
                        source_revision="1",
                    )
                    for role in ("origin", "contradicting")
                ],
            )
        finally:
            await store.close()

    asyncio.run(seed())
    target = ("--sqlite", str(database))
    code, shown = _run(capsys, "show", "rule", *target, "--json")
    assert code == 0
    assert [(item["role"], item["source_id"]) for item in shown["entry"]["evidence"]] == [
        ("contradicting", "session-contradicting"),
        ("origin", "session-origin"),
    ]
    code, out = _run(capsys, "show", "rule", *target)
    assert code == 0
    assert "contradicting_evidence" in out and "tool session-contradicting 1" in out
    code, out = _run(capsys, "show", "fact", *target)
    assert code == 0
    assert re.search(r"evidence\s+none", out)


@pytest.mark.parametrize(
    ("reported", "said"),
    [
        ({}, "unknown (the agent runs a Cayu that doesn't report it)"),
        ({"evidence": None}, "unknown (its store can't say)"),
        ({"evidence": []}, "none"),
    ],
)
def test_application_show_tells_no_evidence_from_not_knowing(
    agent: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    reported: dict[str, Any],
    said: str,
) -> None:
    entry = _api_entry("denial", status="active", text="Denied.", chunks=[])
    entry.pop("evidence", None)
    agent["routes"]["/cayu/api/knowledge/kept/denial"] = (200, {**entry, **reported})
    code, out = _run(capsys, "show", "denial", "--application", "bug-hunter")
    assert code == 0
    assert re.search(rf"evidence\s+{re.escape(said)}", out)


def test_application_show_falls_back_to_pending_on_an_older_server(
    agent: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    agent["routes"]["/cayu/api/knowledge/pending/proposal"] = (
        200,
        _api_entry("proposal", status="pending", text="Not kept yet.", chunks=[]),
    )
    agent["routes"]["/cayu/api/knowledge/pending/denial"] = (
        404,
        {"detail": "Knowledge entry not found."},
    )

    code, shown = _run(capsys, "show", "proposal", "--application", "bug-hunter", "--json")
    assert code == 0
    assert shown["entry"]["text"] == "Not kept yet."

    code, out = _run(capsys, "show", "denial", "--application", "bug-hunter", "--json")
    assert code == 1
    assert out["error"]["category"] == "unsupported"
    assert "shows only pending knowledge entries" in out["error"]["message"]


def test_application_lists_and_shows_archived_entries(
    agent: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    decision = {"decision": "archive", "decided_by": "operator", "reason": "Stale."}
    agent["routes"]["/cayu/api/knowledge/archived"] = (
        200,
        {"entries": [_api_entry("old", status="archived", **decision)], "next_cursor": None},
    )
    recorded = {"reviewer_identity": "operator", "reviewer_version": "1", "reason": "Stale."}
    agent["routes"]["/cayu/api/knowledge/archived/old"] = (
        200,
        _api_entry(
            "old",
            status="archived",
            text="No longer true.",
            metadata={"cayu:review_archive": recorded},
            chunks=[],
        ),
    )
    agent["routes"]["/cayu/api/knowledge/kept/old"] = (
        404,
        {"detail": "Knowledge entry not found."},
    )
    agent["routes"]["/cayu/api/knowledge/pending/old"] = (
        409,
        {"detail": "Knowledge entry 'old' is 'archived', not 'pending'."},
    )
    target = ("--application", "bug-hunter")

    code, listed = _run(capsys, "list", "--status", "archived", *target, "--json")
    assert code == 0
    assert _ids(listed) == ["old"]
    assert listed["entries"][0]["reason"] == "Stale."
    path, _ = agent["requests"][-1]
    assert path == "/cayu/api/knowledge/archived"

    # Neither kept nor pending, so `show` finds it archived.
    code, shown = _run(capsys, "show", "old", *target, "--json")
    assert code == 0
    assert shown["entry"]["text"] == "No longer true."
    assert [path for path, _ in agent["requests"][-4:]] == [
        "/cayu/api/knowledge/kept/old",
        "/cayu/api/knowledge/pending/old",
        "/cayu/api/knowledge/archived/old",
        # Its open flags; this agent keeps none, so none are shown.
        "/cayu/api/knowledge/old/flags",
    ]
    assert shown["open_flags"] is None
    assert main(["knowledge", "show", "old", *target]) == 0
    table = capsys.readouterr().out
    assert "archived_reason" in table and "Stale." in table


def test_application_on_an_older_cayu_says_it_lists_no_archived_entries(
    agent: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    # A Cayu older than the archived routes serves the kept list only.
    agent["routes"]["/cayu/api/knowledge"] = (200, {"entries": [], "next_cursor": None})
    for status in ("kept", "pending"):
        agent["routes"][f"/cayu/api/knowledge/{status}/old"] = (
            404,
            {"detail": "Knowledge entry not found."},
        )

    code, out = _run(
        capsys, "list", "--application", "bug-hunter", "--status", "archived", "--json"
    )
    assert code == 1
    assert out["error"]["category"] == "unsupported"
    assert "deploy it with a newer Cayu" in out["error"]["message"]

    code, out = _run(capsys, "show", "old", "--application", "bug-hunter", "--json")
    assert code == 1
    assert "not found" in out["error"]["message"]


def test_show_escapes_terminal_control_sequences(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "cayu.db"

    async def seed() -> None:
        store = SQLiteKnowledgeStore(path, access_scope=SCOPE)
        try:
            await store.create_entry(
                KnowledgeEntry(
                    id="forged",
                    title="Kept \x1b[2J",
                    text="line one\nline two \x1b]52;c;Zm9v\x07",
                    status=KnowledgeStatus.ACTIVE,
                ),
                access_scope=SCOPE,
            )
        finally:
            await store.close()

    asyncio.run(seed())

    code, out = _run(capsys, "show", "forged", "--sqlite", str(path))

    assert code == 0
    assert "\x1b" not in out and "\x07" not in out
    assert "line one\nline two \\x1b]52;c;Zm9v\\x07" in out


def test_show_reads_out_of_scope_entries_as_absent_and_shows_archived_ones(
    tmp_path: Path,
) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cayu.applications import CayuApp
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.cli._knowledge_readers import ApiKnowledgeReader
    from cayu.server import ServerConfig, create_server
    from cayu.storage.memory import InMemoryKnowledgeStore

    store = InMemoryKnowledgeStore(
        [
            KnowledgeEntry(
                id="other", namespace="ops", text="Elsewhere.", status=KnowledgeStatus.ACTIVE
            ),
            KnowledgeEntry(
                id="arch", namespace="reviews", text="Old.", status=KnowledgeStatus.ARCHIVED
            ),
        ],
        access_scope=SCOPE,
    )
    app = CayuApp(
        knowledge_store=store,
        knowledge_access_scope=SCOPE,
        knowledge_review_namespace="reviews",
        enable_logging=False,
    )

    async def read() -> tuple[Any, Any]:
        with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
            reader = ApiKnowledgeReader(CayuApi("http://testserver/", http=client), source={})
            return await reader.load_entry("other"), await reader.load_entry("arch")

    other, archived = asyncio.run(read())
    assert other is None
    assert (archived["entry_id"], archived["status"]) == ("arch", "archived")


def test_postgres_knowledge_store_can_be_opened_read_only_for_inspection() -> None:
    pytest.importorskip("psycopg_pool")
    from cayu.storage.knowledge_postgres import PostgresKnowledgeStore

    # Construction doesn't connect; it used to refuse read_only outright.
    store = PostgresKnowledgeStore("postgresql://inspector@localhost/cayu", read_only=True)
    assert store._read_only is True


def test_application_shows_an_entry_named_pending(
    agent: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    # `/knowledge/pending` is the pending list, so the kept entry route has its own prefix.
    agent["routes"]["/cayu/api/knowledge/kept/pending"] = (
        404,
        {"detail": "Knowledge entry not found."},
    )
    agent["routes"]["/cayu/api/knowledge/pending/pending"] = (
        200,
        _api_entry("pending", status="pending", text="Named like the list.", chunks=[]),
    )

    code, shown = _run(capsys, "show", "pending", "--application", "bug-hunter", "--json")

    assert code == 0
    assert shown["entry"]["text"] == "Named like the list."


def test_show_redacts_a_private_key_that_crosses_the_chunk_byte_bound(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "cayu.db"
    key = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        + "MIIEsecretkeymaterialXYZ" * 20
        + "\n-----END RSA PRIVATE KEY-----"
    )

    async def seed() -> None:
        store = SQLiteKnowledgeStore(path, access_scope=SCOPE)
        try:
            await store.create_entry(
                KnowledgeEntry(id="k", text="a" * 127_900 + key, status=KnowledgeStatus.ACTIVE),
                access_scope=SCOPE,
            )
        finally:
            await store.close()

    asyncio.run(seed())

    code, shown = _run(capsys, "show", "k", "--sqlite", str(path), "--json")

    assert code == 0
    chunks = shown["entry"]["chunks"]
    assert chunks
    assert all("BEGIN RSA PRIVATE KEY" not in chunk["text"] for chunk in chunks)
    assert all("secretkeymaterial" not in chunk["text"] for chunk in chunks)
    assert sum(len(chunk["text"].encode()) for chunk in chunks) <= 128_000


def _seed_entries(path: Path, *entries: KnowledgeEntry) -> None:
    async def seed() -> None:
        store = SQLiteKnowledgeStore(path, access_scope=SCOPE)
        try:
            for entry in entries:
                await store.create_entry(entry, access_scope=SCOPE)
        finally:
            await store.close()

    asyncio.run(seed())


def test_list_previews_each_entrys_text_beside_its_title(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "cayu.db"
    invoice = (
        "Retry failed invoice exports three times with a five minute backoff, then page the "
        "billing on-call. Exports that fail on a closed accounting period must not be "
        "retried at all: they need the controller to reopen the period first."
    )
    _seed_entries(
        path,
        KnowledgeEntry(id="invoice", title="Retry policy", text=invoice, importance=0.9),
        KnowledgeEntry(
            id="payroll", title="Retry policy", text="Retry payroll exports once.", importance=0.5
        ),
    )

    code, listed = _run(capsys, "list", "--sqlite", str(path), "--json")

    assert code == 0
    rows = {row["entry_id"]: row for row in listed["entries"]}
    assert rows["invoice"]["title"] == rows["payroll"]["title"] == "Retry policy"
    assert rows["invoice"]["text_preview"].startswith("Retry failed invoice exports")
    assert rows["invoice"]["text_preview"].endswith("…")
    assert len(rows["invoice"]["text_preview"]) <= 200
    assert invoice.startswith(rows["invoice"]["text_preview"].removesuffix("…"))
    assert rows["payroll"]["text_preview"] == "Retry payroll exports once."

    # The table has one preview column: the title, or the text when there is none.
    code, out = _run(capsys, "list", "--sqlite", str(path))
    assert code == 0
    assert "Retry policy" in out
    assert "Retry failed invoice" not in out


def test_list_preview_redacts_a_private_key_before_cutting_the_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "cayu.db"
    key = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        + "MIIEsecretkeymaterialXYZ" * 20
        + "\n-----END RSA PRIVATE KEY-----"
    )
    # Cut first, the excerpt would keep the key's start without the END marker the
    # redactor needs to recognize it.
    _seed_entries(path, KnowledgeEntry(id="k", title="Deploy key", text="Rotate: " + key))

    code, listed = _run(capsys, "list", "--sqlite", str(path), "--json")
    assert code == 0
    [row] = listed["entries"]
    assert "BEGIN RSA PRIVATE KEY" not in row["text_preview"]
    assert "secretkeymaterial" not in row["text_preview"]

    code, shown = _run(capsys, "show", "k", "--sqlite", str(path), "--json")
    assert code == 0
    assert row["text_preview"] == shown["entry"]["text"]


# An obviously fake password; the redactor masks any `password: VALUE` assignment.
_FAKE_PASSWORD = "example-not-a-real-password"


def _full_entries() -> list[KnowledgeEntry]:
    from cayu.knowledge.records import KnowledgeBasisItem

    observed = datetime(2026, 11, 1, tzinfo=UTC)
    return [
        KnowledgeEntry(
            id=f"kept-{index}",
            namespace="reviews",
            kind="fact",
            title=f"Fact {index}",
            text=f"Fact {index}: " + "the export retries three times. " * 12,
            importance=1 - index / 10,
            basis=[KnowledgeBasisItem(kind="file", reference="src/app.py", observed_at=observed)],
            valid_until=datetime(2027, 1, 1, tzinfo=UTC),
        )
        for index in range(5)
    ] + [
        KnowledgeEntry(
            id="deploy-key",
            namespace="reviews",
            text=f"Deploy with password: {_FAKE_PASSWORD} and rotate it.",
        ),
        KnowledgeEntry(
            id="proposal", namespace="reviews", text="Not kept yet.", status=KnowledgeStatus.PENDING
        ),
    ]


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_list_full_and_export_give_every_entrys_whole_text(
    backend: str,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if backend == "postgres":
        pytest.importorskip("psycopg_pool")
        from uuid import uuid4

        from cayu.storage import PostgresKnowledgeStore

        store: Any = PostgresKnowledgeStore(
            request.getfixturevalue("postgres_dsn"),
            schema_mode=schema.SchemaMode.CREATE,
            access_scope=SCOPE,
        )
        target: tuple[str, ...] = ("--postgres", request.getfixturevalue("postgres_url"))
        # The module's database is shared, so this test's entries get a namespace of their own.
        namespace = f"full-{uuid4().hex}"
    else:
        path = tmp_path / "cayu.db"
        store = SQLiteKnowledgeStore(path, access_scope=SCOPE)
        target = ("--sqlite", str(path))
        namespace = "reviews"
    entries = [entry.model_copy(update={"namespace": namespace}) for entry in _full_entries()]

    async def seed() -> None:
        try:
            for entry in entries:
                await store.create_entry(entry, access_scope=SCOPE)
        finally:
            await store.close()

    asyncio.run(seed())
    texts = {entry.id: entry.text for entry in entries}
    target = (*target, "--namespace", namespace)

    code, listed = _run(capsys, "list", "--full", "--limit", "3", *target, "--json")
    assert code == 0, listed
    assert len(listed["entries"]) == 3 and listed["has_more"] is True
    first = listed["entries"][0]
    assert first["entry_id"] == "kept-0" and first["text"] == texts["kept-0"]
    assert first["valid_until"] == "2027-01-01T00:00:00+00:00"
    assert first["basis"][0]["reference"] == "src/app.py"
    assert first["lookups"] == "0" and first["text_omitted"] is False

    # Two entries a page, so the export follows the cursor across pages.
    monkeypatch.setattr("cayu.cli.knowledge.MAX_KNOWLEDGE_PAGE", 2)
    assert main(["knowledge", "export", *target]) == 0
    captured = capsys.readouterr()
    lines = [json.loads(line) for line in captured.out.splitlines()]
    assert [line["entry_id"] for line in lines] == [
        *(f"kept-{index}" for index in range(5)),
        "deploy-key",
    ]
    assert "Exported 6 knowledge entries." in captured.err
    for line in lines[:5]:
        assert line["text"] == texts[line["entry_id"]]
        assert "text_preview" not in line
        assert {"revision", "kind", "title", "labels", "created_at", "updated_at"} <= set(line)
    # Redacted whole, as `show` redacts it.
    assert _FAKE_PASSWORD not in captured.out
    assert lines[5]["text"] == "Deploy with password: [REDACTED] and rotate it."
    code, shown = _run(capsys, "show", "deploy-key", *target[:2], "--json")
    assert code == 0 and lines[5]["text"] == shown["entry"]["text"]
    code, listed = _run(capsys, "list", "--full", *target, "--json")
    assert code == 0
    [row] = [row for row in listed["entries"] if row["entry_id"] == "deploy-key"]
    assert row["text"] == lines[5]["text"]

    assert main(["knowledge", "export", "--status", "pending", *target]) == 0
    [pending] = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert pending["entry_id"] == "proposal" and pending["text"] == "Not kept yet."


def test_list_full_table_prints_each_entrys_text(
    database: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _run(capsys, "list", "--full", "--sqlite", str(database), "--kind", "denial")

    assert code == 0
    assert "== denial denial reviews agent=hunter | Denied rm -rf" in out
    assert "The reviewer denied deleting the workspace." in out
    assert "Another namespace." in out

    code, out = _run(
        capsys, "list", "--full", "--group", "--status", "pending", "--sqlite", str(database)
    )
    assert code == 1


def test_list_full_through_the_server_matches_the_local_store(database: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cayu.applications import CayuApp
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.cli._knowledge_readers import (
        ApiKnowledgeReader,
        KnowledgeListRequest,
        StoreKnowledgeReader,
    )
    from cayu.server import ServerConfig, create_server

    async def read() -> tuple[Any, Any]:
        local = StoreKnowledgeReader(
            SQLiteKnowledgeStore(
                database, schema_mode=schema.SchemaMode.VALIDATE, access_scope=SCOPE, read_only=True
            ),
            access_scope=SCOPE,
            source={},
        )
        store = SQLiteKnowledgeStore(
            database, schema_mode=schema.SchemaMode.VALIDATE, access_scope=SCOPE
        )
        app = CayuApp(knowledge_store=store, knowledge_access_scope=SCOPE, enable_logging=False)
        try:
            with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
                served = ApiKnowledgeReader(CayuApi("http://testserver/", http=client), source={})
                request = KnowledgeListRequest(namespace="reviews", text=True)
                return await local.list_entries(request), await served.list_entries(request)
        finally:
            await local.close()
            await store.close()

    local_page, served_page = asyncio.run(read())
    keys = ("entry_id", "text", "basis", "valid_until", "last_confirmed_at", "expires_at")
    assert [{key: row[key] for key in keys} for row in served_page.entries] == [
        {key: row[key] for key in keys} for row in local_page.entries
    ]
    assert {row["text"] for row in served_page.entries} == {
        "The reviewer denied deleting the workspace.",
        "The repository uses uv.",
    }


def test_application_full_listing_reads_text_from_details_on_an_older_cayu(
    agent: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    # An older Cayu ignores `text=true` and lists previews only.
    agent["routes"]["/cayu/api/knowledge"] = (
        200,
        {"entries": [_api_entry("denial"), _api_entry("gone")], "next_cursor": None},
    )
    agent["routes"]["/cayu/api/knowledge/kept/denial"] = (
        200,
        _api_entry("denial", text="Denied deleting the workspace.", basis=[], chunks=[]),
    )
    # Archived since it was listed.
    agent["routes"]["/cayu/api/knowledge/kept/gone"] = (
        404,
        {"detail": "Knowledge entry not found."},
    )

    code, listed = _run(capsys, "list", "--full", "--application", "bug-hunter", "--json")

    assert code == 0, listed
    rows = {row["entry_id"]: row for row in listed["entries"]}
    assert rows["denial"]["text"] == "Denied deleting the workspace."
    assert rows["denial"]["text_omitted"] is False
    assert rows["gone"]["text"] is None and rows["gone"]["text_omitted"] is True
    listing = next(query for path, query in agent["requests"] if path == "/cayu/api/knowledge")
    assert listing["text"] == ["true"] and listing["max_bytes"] == ["1048576"]
    assert ("/cayu/api/knowledge/kept/denial", {"max_chunks": ["1"], "max_bytes": ["1"]}) in (
        agent["requests"]
    )


def test_application_full_listing_reads_only_omitted_text_from_details(
    agent: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    agent["routes"]["/cayu/api/knowledge/pending"] = (
        200,
        {
            "entries": [
                _api_entry("listed", status="pending", text="Listed whole.", text_omitted=False),
                _api_entry("large", status="pending", text=None, text_omitted=True),
                _api_entry("kept-since", status="pending", text=None, text_omitted=True),
            ],
            "text_included": True,
            "next_cursor": None,
            "truncated": False,
        },
    )
    agent["routes"]["/cayu/api/knowledge/pending/large"] = (
        200,
        _api_entry("large", status="pending", text="A large proposal.", chunks=[]),
    )
    agent["routes"]["/cayu/api/knowledge/pending/kept-since"] = (
        409,
        {"detail": "Knowledge entry 'kept-since' is 'active', not 'pending'."},
    )

    target = ("--status", "pending", "--application", "bug-hunter")
    code, listed = _run(capsys, "list", "--full", *target, "--json")

    assert code == 0, listed
    rows = {row["entry_id"]: row for row in listed["entries"]}
    assert rows["listed"]["text"] == "Listed whole."
    assert rows["large"]["text"] == "A large proposal."
    # Kept since it was listed, so the pending route no longer shows it.
    assert rows["kept-since"]["text"] is None and rows["kept-since"]["text_omitted"] is True
    detail_paths = [
        path for path, _ in agent["requests"] if path.startswith("/cayu/api/knowledge/pending/")
    ]
    assert detail_paths == [
        "/cayu/api/knowledge/pending/large",
        "/cayu/api/knowledge/pending/kept-since",
    ]

    # An export never leaves text out: it stops at the entry it couldn't read.
    assert main(["knowledge", "export", *target]) == 1
    captured = capsys.readouterr()
    assert [json.loads(line)["entry_id"] for line in captured.out.splitlines()] == [
        "listed",
        "large",
    ]
    error = json.loads(captured.err.strip().splitlines()[-1])["error"]
    assert "kept-since" in error["message"] and "Run the export again" in error["message"]


@pytest.mark.parametrize(
    ("answer", "category"),
    [
        # A Cayu that lists kept knowledge but has no kept detail route.
        ((404, {"detail": "Not Found"}), "unsupported"),
        # Cayu Cloud couldn't start the Agent for the read.
        (
            (409, {"detail": {"code": "agent_start_failed", "message": "Couldn't start."}}),
            "not_serving",
        ),
    ],
)
def test_application_export_fails_when_a_detail_read_fails_rather_than_dropping_text(
    agent: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    answer: tuple[int, Any],
    category: str,
) -> None:
    agent["routes"]["/cayu/api/knowledge"] = (
        200,
        {"entries": [_api_entry("denial")], "next_cursor": None},
    )
    agent["routes"]["/cayu/api/knowledge/kept/denial"] = answer

    code = main(["knowledge", "export", "--application", "bug-hunter"])

    assert code == 1
    captured = capsys.readouterr()
    # The output holds entries only; the error goes to stderr.
    assert captured.out == ""
    error = json.loads(captured.err.strip().splitlines()[-1])["error"]
    assert error["category"] == category
    if category == "unsupported":
        assert "deploy it with a newer Cayu" in error["message"]


def test_export_writes_an_entry_seen_on_two_pages_once(
    agent: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    pages = iter(
        [
            ([_api_entry("a", text="A."), _api_entry("b", text="B.")], "next"),
            # "b" was edited between the pages, so the second page lists it again.
            ([_api_entry("b", text="B."), _api_entry("c", text="C.")], None),
        ]
    )

    def page() -> tuple[int, Any]:
        entries, cursor = next(pages)
        return 200, {"entries": entries, "text_included": True, "next_cursor": cursor}

    agent["routes"]["/cayu/api/knowledge"] = page

    assert main(["knowledge", "export", "--application", "bug-hunter"]) == 0
    captured = capsys.readouterr()
    assert [json.loads(line)["entry_id"] for line in captured.out.splitlines()] == ["a", "b", "c"]
    assert "Exported 3 knowledge entries." in captured.err


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_local_full_listing_and_export_carry_text_over_the_page_bound(
    backend: str,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    document = "Ordinary document text. " * 50_000  # 1.2 MB, over a page's text bound
    if backend == "postgres":
        pytest.importorskip("psycopg_pool")
        from uuid import uuid4

        from cayu.storage import PostgresKnowledgeStore

        store: Any = PostgresKnowledgeStore(
            request.getfixturevalue("postgres_dsn"),
            schema_mode=schema.SchemaMode.CREATE,
            access_scope=SCOPE,
        )
        target: tuple[str, ...] = ("--postgres", request.getfixturevalue("postgres_url"))
        namespace = f"large-{uuid4().hex}"
    else:
        path = tmp_path / "cayu.db"
        store = SQLiteKnowledgeStore(path, access_scope=SCOPE)
        target = ("--sqlite", str(path))
        namespace = "reviews"

    async def seed() -> None:
        try:
            for entry in (
                KnowledgeEntry(
                    id="document",
                    namespace=namespace,
                    text=document,
                    importance=0.9,
                    status=KnowledgeStatus.PENDING,
                ),
                KnowledgeEntry(
                    id="note", namespace=namespace, text="A note.", status=KnowledgeStatus.PENDING
                ),
            ):
                await store.create_entry(entry, access_scope=SCOPE)
        finally:
            await store.close()

    asyncio.run(seed())
    target = (*target, "--namespace", namespace, "--status", "pending")

    code, listed = _run(capsys, "list", "--full", *target, "--json")
    assert code == 0, listed
    rows = {row["entry_id"]: row for row in listed["entries"]}
    assert rows["document"]["text"] == document
    assert rows["document"]["text_omitted"] is False

    assert main(["knowledge", "export", *target]) == 0
    captured = capsys.readouterr()
    lines = {line["entry_id"]: line for line in map(json.loads, captured.out.splitlines())}
    assert sorted(lines) == ["document", "note"]
    assert lines["document"]["text"] == document
    assert lines["note"]["text"] == "A note."
    assert "Exported 2 knowledge entries." in captured.err


def test_list_dropped_shows_only_proposals_a_reviewer_dropped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

    path = tmp_path / "cayu.db"

    async def seed() -> None:
        store = SQLiteKnowledgeStore(path, access_scope=SCOPE)
        workflow = KnowledgeReviewWorkflow(store, access_scope=SCOPE)
        reviewer = {"reviewer_identity": "ada", "reviewer_version": "1"}
        try:
            for entry_id, status in (("no", "pending"), ("again", "pending"), ("old", "active")):
                await store.create_entry(
                    KnowledgeEntry(id=entry_id, text=entry_id, status=KnowledgeStatus(status)),
                    access_scope=SCOPE,
                )
            for entry_id in ("no", "again"):
                await workflow.reject(
                    entry_id,
                    expected_revision=1,
                    operation_id=f"drop-{entry_id}",
                    reason="Not ours.",
                    **reviewer,
                )
            await workflow.archive_reviewed(
                "old", expected_revision=1, operation_id="archive-old", **reviewer
            )
            before = await store.get_entry("again", access_scope=SCOPE)
            await store.append_entry_revision(
                before.model_copy(
                    update={"revision": 3, "status": KnowledgeStatus.PENDING, "metadata": {}}
                ),
                None,
                expected_revision=2,
                access_scope=SCOPE,
            )
        finally:
            await store.close()

    asyncio.run(seed())
    target = ("--sqlite", str(path), "--json")
    assert _ids(_run(capsys, "list", "--status", "archived", *target)[1]) == ["no", "old"]
    code, dropped = _run(capsys, "list", "--status", "archived", "--dropped", *target)
    assert code == 0 and _ids(dropped) == ["no"]
    assert _run(capsys, "list", "--dropped", *target)[0] == 1

    # A proposal made again after a drop says who dropped it.
    before = _run(capsys, "show", "again", *target)[1]["entry"]["dropped_before"]
    assert (before["decided_by"], before["reason"]) == ("ada", "Not ours.")
    assert main(["knowledge", "show", "again", "--sqlite", str(path)]) == 0
    assert "dropped_before_reason" in capsys.readouterr().out

    dropped = _run(capsys, "show", "no", *target)[1]["entry"]["metadata"]
    assert dropped["cayu:review_rejection"]["reason"] == "Not ours."

    # Brought back and archived by revision alone, an entry isn't shown as dropped by the
    # copy of the decision its metadata still holds; the one that was dropped is.
    async def restore() -> None:
        store = SQLiteKnowledgeStore(path, access_scope=SCOPE)
        try:
            for revision, status in enumerate(("active", "archived"), start=2):
                entry = await store.get_entry("no", access_scope=SCOPE)
                await store.transition_entry_status(
                    "no",
                    expected_revision=revision,
                    from_status=entry.status,
                    to_status=KnowledgeStatus(status),
                    access_scope=SCOPE,
                )
        finally:
            await store.close()

    asyncio.run(restore())
    assert _run(capsys, "list", "--status", "archived", "--dropped", *target)[1]["entries"] == []
    assert _run(capsys, "show", "no", *target)[1]["entry"]["metadata"] == {}
    assert main(["knowledge", "show", "no", "--sqlite", str(path)]) == 0
    assert "Not ours." not in capsys.readouterr().out


def test_application_dropped_listing_filters_an_older_servers_rows(
    agent: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        _api_entry(name, status="archived", decision=decision, decided_by="ada", reason=None)
        for name, decision in (("no", "drop"), ("old", "archive"), ("unsaid", None))
    ]
    agent["routes"]["/cayu/api/knowledge/archived"] = (200, {"entries": rows, "next_cursor": None})
    code, listed = _run(
        capsys,
        *("list", "--status", "archived", "--dropped"),
        *("--application", "bug-hunter", "--json"),
    )
    assert code == 0 and _ids(listed) == ["no"]
    _, query = agent["requests"][-1]
    assert query["decision"] == ["drop"]
