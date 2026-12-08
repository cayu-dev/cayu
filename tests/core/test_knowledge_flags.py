"""Knowledge flags are notices keyed by revision and reason, on every notice store."""

from __future__ import annotations

from uuid import uuid4

import pytest

from cayu import CayuApp
from cayu.knowledge.flags import (
    KNOWLEDGE_FLAG_KEY_PREFIX,
    current_knowledge_flags,
    knowledge_flag,
    knowledge_flag_key,
    list_knowledge_flags,
    parse_knowledge_flag_key,
    raise_knowledge_flag,
    resolve_knowledge_flag,
)
from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.notices import InMemoryNoticeStore, NoticeStore
from cayu.storage import migrations as schema
from cayu.storage.notices_sqlite import SQLiteNoticeStore

pytestmark = pytest.mark.anyio


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def store(request, tmp_path):
    backend = request.param
    if backend == "memory":
        opened: NoticeStore = InMemoryNoticeStore()
    elif backend == "sqlite":
        opened = SQLiteNoticeStore(str(tmp_path / "notices.sqlite"))
    else:
        from cayu.storage.notices_postgres import PostgresNoticeStore

        opened = PostgresNoticeStore(
            request.getfixturevalue("postgres_dsn"), schema_mode=schema.SchemaMode.CREATE
        )
    yield opened
    await opened.close()


def ref(entry_id: str = "returns-policy", revision: int = 3) -> KnowledgeRevisionRef:
    return KnowledgeRevisionRef(entry_id=entry_id, revision=revision)


@pytest.mark.parametrize(
    "entry_id",
    [
        "returns-policy",
        "a@b:c/d",
        "100%",
        "naïve entry",
        "=leading",
        "分" * 85,
        "/" * 256,
        "a" * 256,
    ],
)
def test_a_key_names_the_revision_and_reason_one_way(entry_id: str) -> None:
    key = knowledge_flag_key(ref(entry_id, 12), "sku_discontinued")
    assert key.startswith(KNOWLEDGE_FLAG_KEY_PREFIX)
    assert parse_knowledge_flag_key(key) == (ref(entry_id, 12), "sku_discontinued")


@pytest.mark.parametrize(
    "key",
    ["nightly-scan", "knowledge-flag:x@0:r", "knowledge-flag:x@1:R", "knowledge-flag:=%%%@1:r"],
)
def test_other_notice_keys_are_not_flags(key: str) -> None:
    assert parse_knowledge_flag_key(key) is None


@pytest.mark.parametrize("reason", ["", "Upper", "has space", "-leading", "x" * 65])
async def test_a_reason_is_a_short_lowercase_code(reason: str) -> None:
    with pytest.raises(ValueError, match="reason"):
        await raise_knowledge_flag(InMemoryNoticeStore(), ref(), reason, "Title")


async def test_a_flag_is_raised_confirmed_kept_confirmed_and_resolved(store: NoticeStore) -> None:
    # Postgres databases are shared by a test module, so each test uses its own entries.
    entry = ref(f"returns-{uuid4().hex}")
    flag = await raise_knowledge_flag(
        store,
        entry,
        "sku_discontinued",
        "Returns policy names a discontinued product",
        text="SKU 4411 left the catalog.",
    )
    assert (flag.status, flag.title, flag.text) == (
        "open",
        "Returns policy names a discontinued product",
        "SKU 4411 left the catalog.",
    )
    # A person keeps the entry as it is.
    await store.acknowledge_notice(
        flag.notice.key, flag.notice.occurrence, by="ada", reason="Still sold"
    )
    again = await raise_knowledge_flag(
        store, entry, "sku_discontinued", "Returns policy names a discontinued product"
    )
    assert again.status == "acknowledged" and again.notice.occurrence == 1
    assert await list_knowledge_flags(store, entry_ids=[entry.entry_id]) == []
    [confirmed] = await list_knowledge_flags(
        store, entry_ids=[entry.entry_id], statuses=("acknowledged",)
    )
    assert confirmed.notice.acknowledged_by == "ada"

    resolved = await resolve_knowledge_flag(store, entry, "sku_discontinued")
    assert resolved is not None and resolved.status == "resolved"
    assert await resolve_knowledge_flag(store, entry, "never_raised") is None


async def test_flags_are_listed_by_entry_and_read_for_exact_revisions(store: NoticeStore) -> None:
    tag = uuid4().hex
    a, ab, a_at_b = f"{tag}-a", f"{tag}-ab", f"{tag}-a@b"
    await store.raise_notice(f"nightly-scan-{tag}", "Scans are failing")
    await raise_knowledge_flag(store, ref(a, 1), "old", "A1 old")
    await raise_knowledge_flag(store, ref(a, 2), "old", "A2 old")
    await raise_knowledge_flag(store, ref(a, 2), "unused", "A2 unused")
    await raise_knowledge_flag(store, ref(ab, 1), "old", "AB1 old")
    await raise_knowledge_flag(store, ref(a_at_b, 1), "old", "A@B1 old")

    everything = [f for f in await list_knowledge_flags(store) if f.ref.entry_id.startswith(tag)]
    assert sorted(f.title for f in everything) == [
        "A1 old",
        "A2 old",
        "A2 unused",
        "A@B1 old",
        "AB1 old",
    ]
    # An entry's flags don't pick up entries whose ids start the same way.
    assert sorted(f.title for f in await list_knowledge_flags(store, entry_ids=[a])) == [
        "A1 old",
        "A2 old",
        "A2 unused",
    ]
    current = await current_knowledge_flags(
        store, [ref(a, 2), ref(ab, 1), ref(f"{tag}-missing", 1)]
    )
    assert {r: sorted(f.reason for f in flags) for r, flags in current.items()} == {
        ref(a, 2): ["old", "unused"],
        ref(ab, 1): ["old"],
    }
    notice = await store.get_notice(f"nightly-scan-{tag}")
    assert notice is not None and knowledge_flag(notice) is None


async def test_more_flags_than_a_page_are_all_listed(store: NoticeStore) -> None:
    tag = uuid4().hex
    for revision in range(1, 206):
        await raise_knowledge_flag(store, ref(f"{tag}-big", revision), "old", f"Big {revision}")
    await raise_knowledge_flag(store, ref(f"{tag}-bigger", 1), "old", "Bigger")
    assert len(await list_knowledge_flags(store, entry_ids=[f"{tag}-big"])) == 205
    assert (
        len([f for f in await list_knowledge_flags(store) if f.ref.entry_id.startswith(tag)]) == 206
    )


async def test_an_app_raises_and_resolves_flags_through_its_notice_store() -> None:
    notices = InMemoryNoticeStore()
    app = CayuApp(enable_logging=False, notice_store=notices)
    try:
        flag = await raise_knowledge_flag(app, ref(), "sku_discontinued", "Discontinued product")
        assert (await notices.get_notice(flag.notice.key)) == flag.notice
        await resolve_knowledge_flag(app, ref(), "sku_discontinued")
        assert await list_knowledge_flags(notices) == []
    finally:
        await app.aclose()


async def test_the_longest_entry_ids_revisions_and_reasons_fit_a_notice_key() -> None:
    from cayu.knowledge.records import MAX_KNOWLEDGE_REVISION
    from cayu.notices import NOTICE_KEY_MAX_BYTES

    store = InMemoryNoticeStore()
    for entry_id in ("分" * 85, "/" * 256, "é" * 128):
        longest = KnowledgeRevisionRef(entry_id=entry_id, revision=MAX_KNOWLEDGE_REVISION)
        flag = await raise_knowledge_flag(store, longest, "r" * 64, "Long id")
        assert len(flag.notice.key.encode()) <= NOTICE_KEY_MAX_BYTES
        [listed] = await list_knowledge_flags(store, entry_ids=[entry_id])
        assert listed.ref == longest


async def test_notices_are_listed_by_several_prefixes_in_one_page(store: NoticeStore) -> None:
    tag = uuid4().hex
    for key in (f"{tag}-a:1", f"{tag}-a:2", f"{tag}-ab:1", f"{tag}-b:1", f"{tag}-c:1"):
        await store.raise_notice(key, key)
    await store.resolve_notice(f"{tag}-a:2")
    listed = await store.list_notices_with_prefixes([f"{tag}-a:", f"{tag}-b:"], limit=10)
    assert [n.key for n in listed] == [f"{tag}-a:1", f"{tag}-b:1"]
    both = await store.list_notices_with_prefixes(
        [f"{tag}-b:", f"{tag}-a:"], statuses=("open", "resolved"), limit=2
    )
    assert [n.key for n in both] == [f"{tag}-a:1", f"{tag}-a:2"]
    rest = await store.list_notices_with_prefixes(
        [f"{tag}-b:", f"{tag}-a:"], statuses=("open", "resolved"), limit=2, after=both[-1].key
    )
    assert [n.key for n in rest] == [f"{tag}-b:1"]
    with pytest.raises(ValueError, match="prefixes"):
        await store.list_notices_with_prefixes([], limit=1)


async def test_current_flags_on_many_revisions_are_read_exactly(store: NoticeStore) -> None:
    tag = uuid4().hex
    refs = [ref(f"{tag}-{index}", 1) for index in range(250)]
    for item in refs[::50]:
        await raise_knowledge_flag(store, item, "old", f"Old {item.entry_id}")
    await raise_knowledge_flag(store, ref(f"{tag}-0", 2), "old", "Newer revision")
    found = await current_knowledge_flags(store, refs)
    assert set(found) == set(refs[::50])
    assert all(len(flags) == 1 for flags in found.values())


async def test_overlapping_prefixes_list_each_notice_once_in_the_default_store() -> None:
    store = InMemoryNoticeStore()
    for key in ("group:a:1", "group:a:2", "group:b:1"):
        await store.raise_notice(key, key)
    page = await store.list_notices_with_prefixes(["group:", "group:a:"], limit=3)
    assert [n.key for n in page] == ["group:a:1", "group:a:2", "group:b:1"]
    # Paging with one read per range still walks every key once, in order.
    seen: list[str] = []
    after = None
    while True:
        page = await store.list_notices_with_prefixes(
            ["group:b:", "group:", "group:a:"], limit=1, after=after
        )
        seen.extend(n.key for n in page)
        if len(page) < 1:
            break
        after = page[-1].key
    assert seen == ["group:a:1", "group:a:2", "group:b:1"]
