"""Knowledge lists with `text=true`: each row's whole text within the page's byte bound."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")
from fastapi.testclient import TestClient

from cayu import CayuApp
from cayu.knowledge.records import KnowledgeBasisItem
from cayu.server import AuthContext, ServerConfig, create_server
from cayu.storage.memory import (
    InMemoryKnowledgeStore,
    KnowledgeAccessScope,
    KnowledgeEntry,
    KnowledgeStatus,
)
from cayu.vaults.redaction import SecretRedactor

SCOPE = KnowledgeAccessScope.privileged()
_SECRET = "canary phrase alpha bravo charlie delta"
_OBSERVED = datetime(2026, 11, 1, tzinfo=UTC)
_UPDATED = datetime(2026, 11, 2, tzinfo=UTC)
_LISTS = {
    KnowledgeStatus.ACTIVE: "/api/knowledge",
    KnowledgeStatus.PENDING: "/api/knowledge/pending",
    KnowledgeStatus.ARCHIVED: "/api/knowledge/archived",
}


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def open_store(request: pytest.FixtureRequest, tmp_path) -> Callable[[], Any]:
    """Opens the store under test; each opening is closed on the event loop that used it."""

    if request.param == "memory":
        memory = InMemoryKnowledgeStore(access_scope=SCOPE)
        return lambda: memory
    if request.param == "sqlite":
        from cayu.storage import SQLiteKnowledgeStore

        return lambda: SQLiteKnowledgeStore(tmp_path / "knowledge.sqlite", access_scope=SCOPE)
    pytest.importorskip("psycopg")
    from cayu.storage import PostgresKnowledgeStore
    from cayu.storage.migrations import SchemaMode

    dsn = request.getfixturevalue("fresh_knowledge_dsn")
    return lambda: PostgresKnowledgeStore(dsn, schema_mode=SchemaMode.CREATE, access_scope=SCOPE)


async def _close(store: Any) -> None:
    close = getattr(store, "close", None)
    if close is not None:
        await close()


@pytest.fixture
def fresh_knowledge_dsn(postgres_dsn: str) -> Iterator[str]:
    """A database of its own for each test, since every scenario seeds the same IDs."""

    from uuid import uuid4

    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    database = f"cayu_list_text_{uuid4().hex}"
    with psycopg.connect(postgres_dsn, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))
    try:
        yield make_conninfo(postgres_dsn, dbname=database)
    finally:
        with psycopg.connect(postgres_dsn, autocommit=True) as connection:
            connection.execute(
                sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(database))
            )


def _entries(status: KnowledgeStatus) -> list[KnowledgeEntry]:
    """Three entries; the first longer than any preview, the last carrying a secret."""

    return [
        KnowledgeEntry(
            id="invoice",
            title="Retry policy",
            text="Retry failed invoice exports three times. " * 20,
            importance=0.9,
            status=status,
            basis=[
                KnowledgeBasisItem(
                    kind="file", reference="src/billing.py", fingerprint="a1", observed_at=_OBSERVED
                )
            ],
            valid_until=datetime(2027, 1, 1, tzinfo=UTC),
            updated_at=_UPDATED,
            created_at=_UPDATED,
        ),
        KnowledgeEntry(
            id="payroll",
            text="Retry payroll exports once.",
            importance=0.8,
            status=status,
            updated_at=_UPDATED,
            created_at=_UPDATED,
        ),
        KnowledgeEntry(
            id="secret",
            text=f"The deploy phrase is {_SECRET}; rotate it monthly.",
            importance=0.1,
            status=status,
            updated_at=_UPDATED,
            created_at=_UPDATED,
        ),
    ]


def _seed(open_store: Callable[[], Any], status: KnowledgeStatus) -> None:
    async def seed() -> None:
        store = open_store()
        try:
            await _fill(store, status)
        finally:
            await _close(store)

    asyncio.run(seed())


async def _fill(store: Any, status: KnowledgeStatus) -> None:
    for entry in _entries(status):
        await store.create_entry(entry, access_scope=SCOPE)
    if status is not KnowledgeStatus.ARCHIVED:
        # A later confirmation refreshes the basis fingerprint the revision wrote.
        await store.confirm_entry(
            "invoice",
            expected_revision=1,
            confirmed_at=_OBSERVED + timedelta(days=3),
            basis=[
                KnowledgeBasisItem(
                    kind="file",
                    reference="src/billing.py",
                    fingerprint="b2",
                    observed_at=_OBSERVED + timedelta(days=3),
                )
            ],
            access_scope=SCOPE,
        )


@contextmanager
def _serving(store: Any, **server: Any) -> Iterator[TestClient]:
    app = CayuApp(
        knowledge_store=store,
        knowledge_access_scope=SCOPE,
        enable_logging=False,
        secret_redactor=SecretRedactor(_SECRET),
    )
    config = ServerConfig.protected(
        lambda request: AuthContext(subject=request.headers.get("X-Person", "reviewer"))
    )
    with TestClient(create_server(app, config=config, **server)) as client:
        try:
            yield client
        finally:
            client.portal.call(_close, store)


def _page_through(client: TestClient, path: str, **params: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cursor = None
    for _ in range(10):
        query = {"text": "true", **params, **({"cursor": cursor} if cursor else {})}
        response = client.get(path, params=query)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["text_included"] is True
        rows.extend(body["entries"])
        cursor = body["next_cursor"]
        if cursor is None:
            return rows
    raise AssertionError("The listing didn't end.")


@pytest.mark.parametrize("status", list(_LISTS))
def test_each_list_gives_whole_redacted_text_as_the_detail_route_does(
    open_store: Callable[[], Any], status: KnowledgeStatus
) -> None:
    _seed(open_store, status)
    detail = {
        KnowledgeStatus.ACTIVE: "/api/knowledge/kept",
        KnowledgeStatus.PENDING: "/api/knowledge/pending",
        KnowledgeStatus.ARCHIVED: "/api/knowledge/archived",
    }[status]
    with _serving(open_store()) as client:
        plain = client.get(_LISTS[status])
        assert plain.status_code == 200, plain.text
        assert plain.json()["text_included"] is False
        assert all(row["text"] is None for row in plain.json()["entries"])

        rows = {row["entry_id"]: row for row in _page_through(client, _LISTS[status])}
        assert sorted(rows) == ["invoice", "payroll", "secret"]
        for entry_id, row in rows.items():
            shown = client.get(f"{detail}/{entry_id}").json()
            assert row["text"] == shown["text"]
            assert row["text_omitted"] is False
            for field in ("basis", "valid_until", "last_confirmed_at", "expires_at"):
                assert row[field] == shown[field], field
        assert rows["invoice"]["text"] == "Retry failed invoice exports three times. " * 20
        assert len(rows["invoice"]["text_preview"]) <= 200
        assert _SECRET not in str(rows) and _SECRET[:9] not in rows["secret"]["text"]
        assert rows["invoice"]["valid_until"] == "2027-01-01T00:00:00+00:00"
        if status is not KnowledgeStatus.ARCHIVED:
            # The confirmation's refreshed fingerprint, not the one written.
            assert rows["invoice"]["basis"][0]["fingerprint"] == "b2"
            assert rows["invoice"]["last_confirmed_at"] is not None


@pytest.mark.parametrize("status", list(_LISTS))
def test_pages_end_before_the_entry_whose_text_would_pass_the_byte_bound(
    open_store: Callable[[], Any], status: KnowledgeStatus
) -> None:
    _seed(open_store, status)
    with _serving(open_store()) as client:
        whole = _page_through(client, _LISTS[status])
        invoice = next(row for row in whole if row["entry_id"] == "invoice")
        bound = len(invoice["text"].encode())

        first = client.get(_LISTS[status], params={"text": "true", "max_bytes": bound}).json()
        # The invoice fills the bound, so the page ends after it and continues from there.
        assert [row["entry_id"] for row in first["entries"]] == ["invoice"]
        assert first["next_cursor"] is not None

        paged = _page_through(client, _LISTS[status], max_bytes=bound)
        assert [row["entry_id"] for row in paged] == [row["entry_id"] for row in whole]
        assert [row["text"] for row in paged] == [row["text"] for row in whole]

        # An entry whose text alone exceeds the bound is listed without it, and the
        # listing still advances to the rest.
        small = _page_through(client, _LISTS[status], max_bytes=30)
        assert [row["entry_id"] for row in small] == [row["entry_id"] for row in whole]
        omitted = {row["entry_id"]: row for row in small if row["text_omitted"]}
        assert sorted(omitted) == ["invoice", "secret"]
        assert all(row["text"] is None for row in omitted.values())
        assert next(row for row in small if row["entry_id"] == "payroll")["text"] == (
            "Retry payroll exports once."
        )


def test_text_follows_the_inbox_access_rule_as_the_detail_route_does() -> None:
    store = InMemoryKnowledgeStore(
        _entries(KnowledgeStatus.ACTIVE),
        access_scope=SCOPE,
    )
    asyncio.run(
        store.create_entry(
            KnowledgeEntry(id="proposal", text="Hidden proposal.", status=KnowledgeStatus.PENDING),
            access_scope=SCOPE,
        )
    )

    async def access(person: Any, item: Any) -> bool:
        return item.knowledge.entry_id == "payroll"

    with _serving(store, inbox_access=access) as client:
        kept = _page_through(client, "/api/knowledge")
        assert [row["entry_id"] for row in kept] == ["payroll"]
        assert client.get("/api/knowledge/kept/invoice").status_code == 404
        assert "Retry failed invoice" not in str(kept)
        assert _page_through(client, "/api/knowledge/pending") == []
        assert client.get("/api/knowledge/pending/proposal").status_code == 404


def test_a_pending_page_with_text_takes_at_most_100_rows() -> None:
    store = InMemoryKnowledgeStore(_entries(KnowledgeStatus.PENDING), access_scope=SCOPE)
    with _serving(store) as client:
        refused = client.get("/api/knowledge/pending", params={"text": "true", "limit": 101})
        assert refused.status_code == 422
        assert "limit is at most 100" in refused.text
        assert client.get("/api/knowledge/pending", params={"limit": 101}).status_code == 200
        allowed = client.get("/api/knowledge/pending", params={"text": "true", "limit": 100})
        assert allowed.status_code == 200 and len(allowed.json()["entries"]) == 3


def test_the_byte_bound_counts_text_as_json_encodes_it() -> None:
    # Quotes and newlines take two bytes each once escaped.
    escaped = KnowledgeEntry(id="escaped", text='"\n' * 10, importance=0.9)
    plain = KnowledgeEntry(id="plain", text="x", importance=0.1)
    store = InMemoryKnowledgeStore([escaped, plain], access_scope=SCOPE)
    with _serving(store) as client:
        page = client.get("/api/knowledge", params={"text": "true", "max_bytes": 40}).json()
        assert [row["entry_id"] for row in page["entries"]] == ["escaped"]
        assert page["next_cursor"] is not None
