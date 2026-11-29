"""Notices: one contract suite for memory, SQLite and PostgreSQL, and the handoff."""

from __future__ import annotations

import asyncio
import json
from uuid import uuid4

import httpx
import pytest

from cayu import CayuApp
from cayu.human_attention_handoff import HumanAttentionHandoff, HumanAttentionReceiver
from cayu.notices import InMemoryNoticeStore, NoticeConflict, NoticeStore
from cayu.sessions._inbox_item_ids import inbox_notice_item_id
from cayu.storage import migrations as schema
from cayu.storage.notices_sqlite import SQLiteNoticeStore

pytestmark = pytest.mark.anyio


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def open_store(request, tmp_path):
    """Return a factory; each call opens a new store instance on one database."""

    backend = request.param
    address = (
        request.getfixturevalue("postgres_dsn")
        if backend == "postgres"
        else str(tmp_path / "notices.sqlite")
    )
    memory = InMemoryNoticeStore()
    opened: list[NoticeStore] = []

    def factory() -> NoticeStore:
        if backend == "memory":
            return memory
        if backend == "sqlite":
            store: NoticeStore = SQLiteNoticeStore(address)
        else:
            from cayu.storage.notices_postgres import PostgresNoticeStore

            store = PostgresNoticeStore(address, schema_mode=schema.SchemaMode.CREATE)
        opened.append(store)
        return store

    yield factory
    for store in opened:
        await store.close()


async def test_a_notice_is_raised_updated_acknowledged_resolved_and_raised_again(
    open_store,
) -> None:
    store = open_store()
    key = f"scan-{uuid4().hex}"
    assert await store.get_notice(key) is None
    assert await store.resolve_notice(key) is None

    raised = await store.raise_notice(key, "Scans are failing", text="disk full")
    assert (raised.occurrence, raised.status, raised.severity) == (1, "open", "warning")
    # Raising it again while it is open is the same occurrence, updated.
    again = await store.raise_notice(key, "Scans are failing", text="disk full")
    assert again == raised
    updated = await store.raise_notice(key, "Scans keep failing", severity="error")
    assert (updated.occurrence, updated.title, updated.text) == (1, "Scans keep failing", None)
    assert updated.raised_at == raised.raised_at
    # Another instance on the same database reads what this one wrote.
    assert await open_store().get_notice(key) == updated

    acknowledged = await store.acknowledge_notice(key, 1, by="priya", reason="on it")
    assert (acknowledged.status, acknowledged.acknowledged_by) == ("acknowledged", "priya")
    assert await store.acknowledge_notice(key, 1, by="sam") == acknowledged
    # An acknowledged notice raised again stays acknowledged: the condition hasn't cleared.
    assert (await store.raise_notice(key, "Scans keep failing", severity="error")).status == (
        "acknowledged"
    )

    resolved = await store.resolve_notice(key)
    assert resolved is not None and resolved.status == "resolved"
    assert await store.resolve_notice(key) == resolved
    with pytest.raises(NoticeConflict):
        await store.acknowledge_notice(key, 1)

    reopened = await store.raise_notice(key, "Scans are failing again", severity="info")
    assert (reopened.occurrence, reopened.status, reopened.acknowledged_by) == (2, "open", None)
    with pytest.raises(NoticeConflict):
        await store.acknowledge_notice(key, 1)


async def test_open_notices_are_listed_by_key_and_counted(open_store) -> None:
    store = open_store()
    prefix = uuid4().hex
    keys = [f"{prefix}-{name}" for name in ("c", "a", "b", "d")]
    for key in keys:
        await store.raise_notice(key, f"Notice {key}")
    await store.resolve_notice(keys[3])
    await store.acknowledge_notice(keys[2], 1)
    mine = [n.key for n in await store.list_notices(limit=200) if n.key.startswith(prefix)]
    assert mine == [f"{prefix}-a", f"{prefix}-c"]
    first = await store.list_notices(after=f"{prefix}-", limit=1)
    assert [n.key for n in first] == [f"{prefix}-a"]
    rest = await store.list_notices(after=first[0].key, limit=1)
    assert [n.key for n in rest] == [f"{prefix}-c"]
    every = await store.list_notices(statuses=("open", "acknowledged", "resolved"), limit=200)
    assert sum(n.key.startswith(prefix) for n in every) == 4
    assert await store.count_notices() >= 2
    assert await store.count_notices(statuses=("resolved",)) >= 1


async def test_concurrent_raises_open_one_occurrence(open_store) -> None:
    key = f"quota-{uuid4().hex}"
    stores = [open_store() for _ in range(4)]
    raised = await asyncio.gather(*(s.raise_notice(key, "Quota nearly used") for s in stores))
    assert {notice.occurrence for notice in raised} == {1}


async def test_invalid_notices_are_refused() -> None:
    store = InMemoryNoticeStore()
    with pytest.raises(ValueError):
        await store.raise_notice(" padded ", "Title")
    with pytest.raises(ValueError):
        await store.raise_notice("k", "Title", severity="fatal")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await store.raise_notice("k", "x" * 513)
    with pytest.raises(ValueError):
        await store.list_notices(limit=0)


async def test_an_app_without_a_notice_store_says_so() -> None:
    app = CayuApp(enable_logging=False)
    with pytest.raises(RuntimeError, match="notice_store"):
        await app.raise_notice("k", "Title")
    await app.aclose()


async def test_the_handoff_hands_open_notices_to_a_receiver_that_takes_them() -> None:
    posted: list[dict] = []
    takes_notices = {"value": False}

    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path.rsplit("/", 1)[-1]
        if path == "state":
            return httpx.Response(
                200, json={"scan_cursor": None, "notices": takes_notices["value"]}
            )
        if path == "references":
            return httpx.Response(200, json={"items": [], "next_after": None})
        if path == "notices":
            posted.append(json.loads(request.content))
        return httpx.Response(200, json={"verify": []})

    handoff = HumanAttentionHandoff(
        HumanAttentionReceiver(
            url="http://receiver.test/attention",
            token="receiver-token",
            transport=httpx.MockTransport(handle),
        )
    )
    app = CayuApp(
        enable_logging=False, notice_store=InMemoryNoticeStore(), human_attention_handoff=handoff
    )
    try:
        await app.raise_notice("scan", "Scans are failing", severity="error")
        await app.raise_notice("quota", "Quota nearly used")
        await app.resolve_notice("quota")
        # A receiver that doesn't say it takes notices is never sent them.
        await handoff.reconcile_once()
        assert posted == []
        takes_notices["value"] = True
        await handoff.reconcile_once()
        [body] = posted
        assert body["complete"] is True
        [notice] = body["notices"]
        assert notice["item_id"] == inbox_notice_item_id("scan", 1)
        assert (notice["key"], notice["occurrence"], notice["severity"]) == ("scan", 1, "error")
        # Only identities leave the process, never the notice's own text.
        assert "Scans are failing" not in json.dumps(body)
    finally:
        await app.aclose()
