"""Notices: one contract suite for memory, SQLite and PostgreSQL, and the handoff."""

from __future__ import annotations

import asyncio
import json
from uuid import uuid4

import httpx
import pytest

from cayu import CayuApp
from cayu.human_attention_handoff import (
    MAX_OBSERVATIONS,
    HumanAttentionHandoff,
    HumanAttentionReceiver,
)
from cayu.notices import (
    NOTICE_KEY_MAX_BYTES,
    NOTICE_RECORD_MAX_BYTES,
    InMemoryNoticeStore,
    NoticeConflict,
    NoticeStore,
)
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

    acknowledged = await store.acknowledge_notice(key, 1, by="operator-a", reason="on it")
    assert (acknowledged.status, acknowledged.acknowledged_by) == ("acknowledged", "operator-a")
    assert await store.acknowledge_notice(key, 1, by="operator-b") == acknowledged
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
    with pytest.raises(ValueError, match="2048 UTF-8 bytes"):
        await store.raise_notice("k" * (NOTICE_KEY_MAX_BYTES + 1), "Title")
    with pytest.raises(ValueError):
        await store.list_notices(limit=0)


async def test_a_notice_too_long_to_store_is_raised_with_its_text_cut(open_store, caplog) -> None:
    store = open_store()
    key = f"scan-{uuid4().hex}"
    traceback = "Traceback line\n" * (NOTICE_RECORD_MAX_BYTES // 15 + 10)
    raised = await store.raise_notice(key, "Scans are failing", text=traceback)
    assert raised.status == "open" and raised.title == "Scans are failing"
    assert raised.text is not None and traceback.startswith(
        raised.text.rsplit("\n[Cut to fit", 1)[0]
    )
    assert raised.text.endswith(
        f"within Runtime's {NOTICE_RECORD_MAX_BYTES}-byte durable record limit.]"
    )
    assert len(raised.model_dump_json().encode()) <= NOTICE_RECORD_MAX_BYTES
    assert "was cut to fit" in caplog.text
    # Raising the same failure again changes nothing: it is the same cut notice.
    assert await store.raise_notice(key, "Scans are failing", text=traceback) == raised
    assert await open_store().get_notice(key) == raised

    # A short reason on a cut notice stays whole; the text makes room and keeps one marker.
    acknowledged = await store.acknowledge_notice(key, 1, by="operator-a", reason="Disk freed")
    assert (acknowledged.acknowledged_by, acknowledged.acknowledged_reason) == (
        "operator-a",
        "Disk freed",
    )
    assert acknowledged.text is not None and acknowledged.text.count("\n[Cut to fit") == 1
    assert len(acknowledged.model_dump_json().encode()) <= NOTICE_RECORD_MAX_BYTES


async def test_a_reason_too_long_to_store_is_cut(open_store) -> None:
    store = open_store()
    key = f"scan-{uuid4().hex}"
    await store.raise_notice(key, "Scans are failing", text="disk full")
    reason = "x" * (NOTICE_RECORD_MAX_BYTES + 1)
    acknowledged = await store.acknowledge_notice(key, 1, by="operator-a", reason=reason)
    assert acknowledged.text == "disk full"
    assert acknowledged.acknowledged_reason is not None
    assert acknowledged.acknowledged_reason.endswith("durable record limit.]")
    assert len(acknowledged.model_dump_json().encode()) <= NOTICE_RECORD_MAX_BYTES


async def test_a_cut_never_keeps_part_of_a_configured_secret() -> None:
    from cayu.vaults.redaction import SecretRedactor

    secret = "fake-test-secret-" + "0" * 30
    app = CayuApp(
        enable_logging=False,
        notice_store=InMemoryNoticeStore(),
        secret_redactor=SecretRedactor(secret),
    )
    try:
        # Secrets packed so densely that any cut position falls inside one.
        dense = (secret + " ") * (NOTICE_RECORD_MAX_BYTES // len(secret) + 10)
        raised = await app.raise_notice("dense", f"Failed with {secret}", text=dense)
        assert raised.text is not None and secret[:8] not in raised.text
        assert secret[:8] not in raised.title
        # A secret placed to end exactly where the plain text would be cut.
        plain = "a" * (NOTICE_RECORD_MAX_BYTES + 100)
        probe = await InMemoryNoticeStore().raise_notice("probe", "Failed", text=plain)
        assert probe.text is not None
        cut_at = len(probe.text.split("\n[Cut", 1)[0])
        placed = "a" * (cut_at - len(secret)) + secret + "a" * 200
        raised = await app.raise_notice("placed", "Failed", text=placed)
        assert raised.text is not None and secret[:8] not in raised.text
        acknowledged = await app.acknowledge_notice("placed", 1, reason=f"rotated {secret}")
        assert secret not in (acknowledged.acknowledged_reason or "")
    finally:
        await app.aclose()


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


def _receiver(posted: list[dict], reports: list[dict], state: dict) -> HumanAttentionReceiver:
    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path.rsplit("/", 1)[-1]
        if path == "state":
            return httpx.Response(200, json={"scan_cursor": None, **state})
        if path == "references":
            return httpx.Response(200, json={"items": [], "next_after": None})
        if path == "notices":
            posted.append(json.loads(request.content))
        if path == "reconciliations":
            reports.append(json.loads(request.content))
        return httpx.Response(200, json={"verify": []})

    return HumanAttentionReceiver(
        url="http://receiver.test/attention",
        token="receiver-token",
        transport=httpx.MockTransport(handle),
    )


@pytest.mark.parametrize("count", [2 * MAX_OBSERVATIONS, 2 * MAX_OBSERVATIONS + 1])
async def test_a_receiver_that_takes_pages_gets_every_open_notice(count: int) -> None:
    posted: list[dict] = []
    reports: list[dict] = []
    receiver = _receiver(posted, reports, {"notices": True, "notice_pages": True})
    handoff = HumanAttentionHandoff(receiver)
    store = InMemoryNoticeStore()
    app = CayuApp(enable_logging=False, notice_store=store, human_attention_handoff=handoff)
    try:
        keys = sorted(f"job-{n:04d}" for n in range(count))
        for key in keys:
            await store.raise_notice(key, "Failing")
        await handoff.reconcile_once()
        sizes = [len(body["notices"]) for body in posted]
        # The last non-empty page says it is the last; no empty call follows it.
        assert sizes == [MAX_OBSERVATIONS] * 2 + ([1] if count % MAX_OBSERVATIONS else [])
        assert [body["complete"] for body in posted] == [False] * (len(sizes) - 1) + [True]
        assert [body["after"] for body in posted] == [None] + [
            keys[MAX_OBSERVATIONS * n - 1] for n in range(1, len(sizes))
        ]
        assert [n["key"] for body in posted for n in body["notices"]] == keys
        assert "notices_unpaged" not in reports[-1]["issues"]
    finally:
        await app.aclose()


@pytest.mark.parametrize("count", [MAX_OBSERVATIONS, MAX_OBSERVATIONS + 1])
async def test_a_receiver_that_does_not_page_gets_one_honest_call(count: int) -> None:
    posted: list[dict] = []
    reports: list[dict] = []
    handoff = HumanAttentionHandoff(_receiver(posted, reports, {"notices": True}))
    store = InMemoryNoticeStore()
    app = CayuApp(enable_logging=False, notice_store=store, human_attention_handoff=handoff)
    try:
        for n in range(count):
            await store.raise_notice(f"job-{n:04d}", "Failing")
        await handoff.reconcile_once()
        [body] = posted
        assert "after" not in body and len(body["notices"]) == MAX_OBSERVATIONS
        everything = count == MAX_OBSERVATIONS
        assert body["complete"] is everything
        assert ("notices_unpaged" in reports[-1]["issues"]) is not everything
    finally:
        await app.aclose()


async def test_only_a_receiver_that_takes_details_is_sent_them() -> None:
    posted: list[dict] = []
    state: dict = {"notices": True, "notice_pages": True}
    handoff = HumanAttentionHandoff(_receiver(posted, [], state))
    app = CayuApp(
        enable_logging=False, notice_store=InMemoryNoticeStore(), human_attention_handoff=handoff
    )
    try:
        await app.raise_notice(
            "claim", "Ready", role="analyst", agent="claims", link="/claims/1", fields={"days": 3}
        )
        await handoff.reconcile_once()
        # One that refuses names it doesn't know still gets every notice.
        known = {"item_id", "key", "occurrence", "raised_at", "severity"}
        assert set(posted[-1]["notices"][0]) == known
        state["notice_details"] = True
        await handoff.reconcile_once()
        [notice] = posted[-1]["notices"]
        assert {name: notice[name] for name in set(notice) - known} == {
            "role": "analyst",
            "agent": "claims",
            "link": "/claims/1",
            "fields": [{"name": "days", "type": "number", "value": "3", "currency": None}],
        }
        assert "Ready" not in json.dumps(posted)
    finally:
        await app.aclose()


async def test_reopen_if_changed_keeps_same_text_and_reopens_different_text(open_store) -> None:
    store = open_store()
    key = f"finding-{uuid4().hex}"
    raised = await store.raise_notice(
        key, "Version changed", text="Contradicted by VERSION: It says 2.5.0."
    )
    acknowledged = await store.acknowledge_notice(
        key, raised.occurrence, by="operator-a", reason="still holds"
    )

    # Raising with the same text leaves title, text, severity, times and acknowledgement intact.
    same = await store.raise_notice(
        key,
        "Different title",
        text="Contradicted by VERSION: It says 2.5.0.",
        severity="error",
        reopen_if_changed=True,
    )
    assert same == acknowledged
    assert await store.list_earlier_notices(key, limit=10) == []

    # Raising with different text opens the next occurrence and preserves the acknowledged one.
    reopened = await store.raise_notice(
        key,
        "Version changed",
        text="Contradicted by VERSION: It says 3.0.0.",
        reopen_if_changed=True,
    )
    assert (reopened.occurrence, reopened.status, reopened.acknowledged_by) == (2, "open", None)
    assert reopened.text == "Contradicted by VERSION: It says 3.0.0."
    earlier = await store.get_notice_occurrence(key, 1)
    assert earlier is not None
    assert (earlier.occurrence, earlier.status, earlier.text) == (
        1,
        "acknowledged",
        "Contradicted by VERSION: It says 2.5.0.",
    )
    assert (earlier.acknowledged_by, earlier.acknowledged_reason) == ("operator-a", "still holds")
    assert earlier.replaced_at == reopened.raised_at

    # On an open occurrence, reopen_if_changed updates it in place.
    updated = await store.raise_notice(
        key,
        "Version changed",
        text="Contradicted by VERSION: It says 3.1.0.",
        reopen_if_changed=True,
    )
    assert (updated.occurrence, updated.status, updated.text) == (
        2,
        "open",
        "Contradicted by VERSION: It says 3.1.0.",
    )

    with pytest.raises(TypeError, match="reopen_if_changed"):
        await store.raise_notice(key, "Title", reopen_if_changed=1)  # type: ignore[arg-type]


async def test_reopen_if_changed_concurrent_raises_open_one_occurrence(open_store) -> None:
    key = f"finding-{uuid4().hex}"
    store = open_store()
    await store.raise_notice(key, "Version changed", text="It says 2.5.0.")
    await store.acknowledge_notice(key, 1, by="operator-a")

    stores = [open_store() for _ in range(4)]
    raised = await asyncio.gather(
        *(
            s.raise_notice(key, "Version changed", text="It says 3.0.0.", reopen_if_changed=True)
            for s in stores
        )
    )
    assert {notice.occurrence for notice in raised} == {2}
    assert {notice.status for notice in raised} == {"open"}
    assert {notice.text for notice in raised} == {"It says 3.0.0."}
    earlier = await store.get_notice_occurrence(key, 1)
    assert earlier is not None
    assert (earlier.status, earlier.text) == ("acknowledged", "It says 2.5.0.")


async def test_reopen_if_changed_compares_after_redaction_and_cutting() -> None:
    from cayu.vaults.redaction import SecretRedactor

    secret = "fake-test-secret-" + "0" * 30
    notices = InMemoryNoticeStore()
    app = CayuApp(
        enable_logging=False,
        notice_store=notices,
        secret_redactor=SecretRedactor(secret),
    )
    try:
        first = await app.raise_notice(
            "secret-finding", "Changed", text=f"Source has {secret}", reopen_if_changed=True
        )
        assert first.text is not None and secret not in first.text
        acked = await app.acknowledge_notice(first.key, first.occurrence, by="operator-a")

        # Same text containing the secret redacts identically and does not reopen.
        same = await app.raise_notice(
            "secret-finding",
            "Retitled",
            text=f"Source has {secret}",
            severity="error",
            reopen_if_changed=True,
        )
        assert same == acked

        # Different text containing the secret reopens cleanly without leaking the secret.
        reopened = await app.raise_notice(
            "secret-finding",
            "Changed",
            text=f"Source now says 3.0 with {secret}",
            reopen_if_changed=True,
        )
        assert (reopened.occurrence, reopened.status) == (2, "open")
        assert reopened.text is not None and secret not in reopened.text
        earlier = await notices.get_notice_occurrence("secret-finding", 1)
        assert earlier is not None and earlier.text == acked.text

        # A cut text re-raised verbatim does not spuriously reopen after acknowledgement.
        huge = "Evidence line\n" * (NOTICE_RECORD_MAX_BYTES // 14 + 20)
        long_first = await app.raise_notice("long-finding", "Long", text=huge)
        long_acked = await app.acknowledge_notice(
            long_first.key, long_first.occurrence, by="operator-a", reason="checked"
        )
        assert (
            await app.raise_notice("long-finding", "Long", text=huge, reopen_if_changed=True)
            == long_acked
        )
        different_huge = "Different line\n" * (NOTICE_RECORD_MAX_BYTES // 15 + 20)
        long_reopened = await app.raise_notice(
            "long-finding", "Long", text=different_huge, reopen_if_changed=True
        )
        assert (long_reopened.occurrence, long_reopened.status) == (2, "open")
    finally:
        await app.aclose()


async def test_noop_reopen_if_changed_does_not_wake_handoff() -> None:
    wakes = 0

    class CountingHandoff(HumanAttentionHandoff):
        def notices_changed(self) -> None:
            nonlocal wakes
            wakes += 1
            super().notices_changed()

    handoff = CountingHandoff(_receiver([], [], {"notices": True}))
    app = CayuApp(
        enable_logging=False,
        notice_store=InMemoryNoticeStore(),
        human_attention_handoff=handoff,
    )
    try:
        raised = await app.raise_notice("k", "T", text="v1", reopen_if_changed=True)
        assert wakes == 1
        await app.acknowledge_notice(raised.key, raised.occurrence, by="operator-a")
        assert wakes == 2
        # Same text over acknowledged occurrence is a no-op and does not wake the handoff.
        same = await app.raise_notice("k", "T", text="v1", reopen_if_changed=True)
        assert same.status == "acknowledged" and wakes == 2
        # Different text opens occurrence 2 and wakes the handoff.
        reopened = await app.raise_notice("k", "T", text="v2", reopen_if_changed=True)
        assert (reopened.occurrence, reopened.status) == (2, "open") and wakes == 3
    finally:
        await app.aclose()
