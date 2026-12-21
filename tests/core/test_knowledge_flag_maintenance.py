"""The flag maintenance pass raises confirmed findings and resolves what producers no longer find."""

from __future__ import annotations

from collections.abc import Collection
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from cayu.knowledge.flag_maintenance import (
    KnowledgeFlagFinding,
    KnowledgeFlagMaintenance,
    KnowledgeFlagProducer,
    KnowledgeFlagScan,
    unused_knowledge,
)
from cayu.knowledge.flags import list_knowledge_flags, raise_knowledge_flag
from cayu.notices import InMemoryNoticeStore
from cayu.storage import (
    InMemoryKnowledgeStore,
    KnowledgeAccessScope,
    KnowledgeActorType,
    KnowledgeEntry,
    KnowledgeRevisionRef,
    KnowledgeStatus,
    KnowledgeVisibility,
)

pytestmark = pytest.mark.anyio

NOW = datetime(2026, 8, 25, 12, 0, tzinfo=UTC)
OLD = NOW - timedelta(days=200)
SCOPE = KnowledgeAccessScope.privileged()
NAMESPACE = "catalog"


def entry(
    entry_id: str,
    *,
    revision: int = 1,
    namespace: str = NAMESPACE,
    at: datetime = OLD,
    status: KnowledgeStatus = KnowledgeStatus.ACTIVE,
) -> KnowledgeEntry:
    return KnowledgeEntry(
        id=entry_id,
        revision=revision,
        text=f"Knowledge for {entry_id}",
        namespace=namespace,
        visibility=KnowledgeVisibility.PROJECT,
        status=status,
        created_by_type=KnowledgeActorType.APP,
        created_by="test",
        created_at=OLD,
        updated_at=at,
    )


def ref(entry_id: str, revision: int = 1) -> KnowledgeRevisionRef:
    return KnowledgeRevisionRef(entry_id=entry_id, revision=revision)


async def seeded(*entries: KnowledgeEntry) -> InMemoryKnowledgeStore:
    store = InMemoryKnowledgeStore()
    for item in entries:
        await store.create_entry(item, access_scope=SCOPE)
    return store


class Catalog:
    """A producer that flags entries naming a product the catalog no longer sells."""

    def __init__(self, gone: list[str], *, complete: bool = True) -> None:
        self.gone = gone
        self.complete = complete

    async def scan(self) -> KnowledgeFlagScan:
        return KnowledgeFlagScan(
            findings=tuple(
                KnowledgeFlagFinding(
                    ref=ref(entry_id),
                    reason="sku_discontinued",
                    title="Names a discontinued product",
                )
                for entry_id in self.gone
            ),
            complete=self.complete,
        )

    def producer(self) -> KnowledgeFlagProducer:
        return KnowledgeFlagProducer(
            id="catalog-check", version="1", reasons=frozenset({"sku_discontinued"}), scan=self.scan
        )


def maintenance(store, notices, *producers: KnowledgeFlagProducer) -> KnowledgeFlagMaintenance:
    return KnowledgeFlagMaintenance(
        store, notices, namespace=NAMESPACE, access_scope=SCOPE, producers=list(producers)
    )


async def test_confirmed_findings_are_flagged_and_cleared_ones_resolved() -> None:
    store = await seeded(entry("returns"), entry("shipping"), entry("elsewhere", namespace="other"))
    notices = InMemoryNoticeStore()
    catalog = Catalog(["returns", "shipping", "elsewhere", "missing"])
    first = await maintenance(store, notices, catalog.producer()).run(now=NOW)
    assert sorted(f.ref.entry_id for f in first.raised) == ["returns", "shipping"]
    # Another namespace's entry and a missing one are rejected, never flagged.
    assert sorted(f.ref.entry_id for f in first.rejected) == ["elsewhere", "missing"]

    # Running again changes nothing; then shipping is fixed and returns is edited.
    again = await maintenance(store, notices, catalog.producer()).run(now=NOW)
    assert len(again.raised) == 2 and again.resolved == ()
    await store.append_entry_revision(
        entry("returns", revision=2, at=NOW), expected_revision=1, access_scope=SCOPE
    )
    catalog.gone = ["returns"]
    third = await maintenance(store, notices, catalog.producer()).run(now=NOW)
    # The old revision's finding no longer holds, so both earlier flags resolve.
    assert third.raised == () and [f.ref.entry_id for f in third.rejected] == ["returns"]
    assert sorted((f.ref.entry_id, f.ref.revision) for f in third.resolved) == [
        ("returns", 1),
        ("shipping", 1),
    ]
    assert await list_knowledge_flags(notices) == []


async def test_a_confirmed_entry_stays_confirmed_and_an_incomplete_scan_resolves_nothing() -> None:
    store = await seeded(entry("returns"))
    notices = InMemoryNoticeStore()
    catalog = Catalog(["returns"])
    [flag] = (await maintenance(store, notices, catalog.producer()).run(now=NOW)).raised
    await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="ada")
    [again] = (await maintenance(store, notices, catalog.producer()).run(now=NOW)).raised
    assert again.status == "acknowledged"

    catalog.gone, catalog.complete = [], False
    partial = await maintenance(store, notices, catalog.producer()).run(now=NOW)
    assert partial.incomplete == ("catalog-check",) and partial.resolved == ()
    assert len(await list_knowledge_flags(notices, statuses=("acknowledged",))) == 1


async def test_a_pass_resolves_only_flags_for_reasons_its_producers_own() -> None:
    store = await seeded(entry("returns"))
    notices = InMemoryNoticeStore()
    await raise_knowledge_flag(notices, ref("returns"), "someone_else", "Another check's flag")
    await notices.raise_notice("nightly-scan", "Scans are failing")
    result = await maintenance(store, notices, Catalog([]).producer()).run(now=NOW)
    assert result.resolved == ()
    assert [f.reason for f in await list_knowledge_flags(notices)] == ["someone_else"]


async def test_producers_must_own_distinct_reasons_and_only_find_their_own() -> None:
    store = await seeded(entry("returns"))
    notices = InMemoryNoticeStore()
    with pytest.raises(ValueError, match="belongs to both"):
        maintenance(
            store,
            notices,
            Catalog([]).producer(),
            KnowledgeFlagProducer(
                id="other",
                version="1",
                reasons=frozenset({"sku_discontinued"}),
                scan=Catalog([]).scan,
            ),
        )
    stray = KnowledgeFlagProducer(
        id="stray", version="1", reasons=frozenset({"other_reason"}), scan=Catalog(["returns"]).scan
    )
    with pytest.raises(ValueError, match="doesn't own"):
        await maintenance(store, notices, stray).run(now=NOW)
    with pytest.raises(ValueError, match="threshold_at"):
        KnowledgeFlagFinding(ref=ref("returns"), reason="unused", title="t", kind="low_usage")


class Lookups:
    def __init__(self, last: dict[str, datetime]) -> None:
        self.last = last
        self.asked: list[tuple[str, str]] = []

    async def knowledge_lookup_totals(
        self, identities: Collection[tuple[str, str]]
    ) -> tuple[dict[tuple[str, str], tuple[int, datetime | None]], int]:
        self.asked.extend(identities)
        return {(ns, e): (1, self.last[e]) for ns, e in identities if e in self.last}, 0


async def test_unused_knowledge_flags_entries_no_search_returned_for_the_window() -> None:
    store = await seeded(
        entry("stale"),
        entry("searched"),
        entry("recent", at=NOW - timedelta(days=5)),
        entry("archived", status=KnowledgeStatus.ARCHIVED),
    )
    notices = InMemoryNoticeStore()
    lookups = Lookups({"searched": NOW - timedelta(days=3), "stale": NOW - timedelta(days=120)})
    producer = unused_knowledge(
        store,
        lookups,
        namespace=NAMESPACE,
        access_scope=SCOPE,
        unused_for=timedelta(days=90),
        clock=lambda: NOW,
    )
    result = await maintenance(store, notices, producer).run(now=NOW)
    [flag] = result.raised
    assert (flag.ref.entry_id, flag.reason, flag.notice.severity) == ("stale", "unused", "info")
    assert flag.title == "Knowledge not used for 90 days"
    assert "Knowledge for stale" not in (flag.text or "")
    assert sorted(e for _, e in lookups.asked) == ["recent", "searched", "stale"]

    # Once something searches for it, the next run resolves the flag.
    lookups.last["stale"] = NOW - timedelta(days=1)
    again = await maintenance(store, notices, producer).run(now=NOW)
    assert [f.ref.entry_id for f in again.resolved] == ["stale"]


async def test_unused_knowledge_says_when_it_could_not_check_every_entry() -> None:
    store = await seeded(*(entry(f"entry-{i:03}") for i in range(5)))
    producer = unused_knowledge(
        store,
        Lookups({}),
        namespace=NAMESPACE,
        access_scope=SCOPE,
        unused_for=timedelta(days=90),
        max_entries=3,
        clock=lambda: NOW,
    )
    scan = await producer.scan()
    assert len(scan.findings) == 3 and scan.complete is False
    everything = unused_knowledge(
        store,
        Lookups({}),
        namespace=NAMESPACE,
        access_scope=SCOPE,
        unused_for=timedelta(days=90),
        max_entries=5,
        clock=lambda: NOW,
    )
    scan = await everything.scan()
    assert len(scan.findings) == 5 and scan.complete is True


async def test_a_session_store_reads_lookups_for_unused_knowledge() -> None:
    from cayu.sessions import InMemorySessionStore

    store = await seeded(entry("stale"))
    producer = unused_knowledge(
        store,
        InMemorySessionStore(),
        namespace=NAMESPACE,
        access_scope=SCOPE,
        unused_for=timedelta(days=90),
        clock=lambda: NOW,
    )
    [finding] = (await producer.scan()).findings
    assert finding.ref == ref("stale")


async def test_findings_on_two_revisions_of_one_entry_route_separately() -> None:
    store = await seeded(entry("returns"))
    await store.append_entry_revision(
        entry("returns", revision=2, at=NOW), expected_revision=1, access_scope=SCOPE
    )

    async def scan() -> KnowledgeFlagScan:
        return KnowledgeFlagScan(
            findings=tuple(
                KnowledgeFlagFinding(
                    ref=ref("returns", revision),
                    reason="sku_discontinued",
                    title="Names a discontinued product",
                )
                for revision in (1, 2)
            )
        )

    producer = KnowledgeFlagProducer(
        id="by-answer", version="1", reasons=frozenset({"sku_discontinued"}), scan=scan
    )
    result = await maintenance(store, InMemoryNoticeStore(), producer).run(now=NOW)
    assert [f.ref.revision for f in result.raised] == [2]
    assert [f.ref.revision for f in result.rejected] == [1]


async def test_many_large_entries_are_all_confirmed() -> None:
    store = InMemoryKnowledgeStore()
    for i in range(50):
        big = entry(f"big-{i:02}").model_copy(update={"text": "x" * 8000})
        await store.create_entry(big, access_scope=SCOPE)
    notices = InMemoryNoticeStore()
    catalog = Catalog([f"big-{i:02}" for i in range(50)])
    for _ in range(2):
        result = await maintenance(store, notices, catalog.producer()).run(now=NOW)
        assert len(result.raised) == 50 and result.unchecked == ()


class SlowStore(InMemoryKnowledgeStore):
    def __init__(self, delay: float) -> None:
        super().__init__()
        self.delay = delay
        self.reading = 0
        self.peak = 0

    async def get_entry(self, *args, **kwargs):
        import asyncio

        self.reading += 1
        self.peak = max(self.peak, self.reading)
        try:
            await asyncio.sleep(self.delay)
            return await super().get_entry(*args, **kwargs)
        finally:
            self.reading -= 1


async def test_entries_load_concurrently_and_a_routing_timeout_leaves_flags_alone() -> None:
    from cayu.knowledge.maintenance import KnowledgeMaintenanceRouterConfig

    store = SlowStore(0.02)
    for i in range(20):
        await store.create_entry(entry(f"slow-{i:02}"), access_scope=SCOPE)
    notices = InMemoryNoticeStore()
    catalog = Catalog([f"slow-{i:02}" for i in range(20)])
    result = await maintenance(store, notices, catalog.producer()).run(now=NOW)
    assert len(result.raised) == 20 and store.peak > 1

    store.delay = 0.5
    impatient = KnowledgeFlagMaintenance(
        store,
        notices,
        namespace=NAMESPACE,
        access_scope=SCOPE,
        producers=[catalog.producer()],
        router_config=KnowledgeMaintenanceRouterConfig(
            max_candidate_reads=50, max_candidates=50, timeout_seconds=0.05
        ),
    )
    timed_out = await impatient.run(now=NOW)
    assert timed_out.raised == () and timed_out.resolved == () and len(timed_out.unchecked) == 20
    assert len(await list_knowledge_flags(notices)) == 20


async def test_requests_stay_within_a_small_router_config_and_the_signal_limit() -> None:
    from cayu.knowledge.maintenance import KnowledgeMaintenanceRouterConfig

    store = InMemoryKnowledgeStore()
    for i in range(50):
        await store.create_entry(entry(f"many-{i:02}"), access_scope=SCOPE)
    reasons = [f"reason-{n}" for n in range(6)]

    async def scan() -> KnowledgeFlagScan:
        return KnowledgeFlagScan(
            findings=tuple(
                KnowledgeFlagFinding(ref=ref(f"many-{i:02}"), reason=reason, title="Check it")
                for i in range(50)
                for reason in reasons
            )
        )

    producer = KnowledgeFlagProducer(id="many", version="1", reasons=frozenset(reasons), scan=scan)
    # 300 signals on 50 entries exceed one request's 256-signal limit.
    result = await maintenance(store, InMemoryNoticeStore(), producer).run(now=NOW)
    assert len(result.raised) == 300 and result.unchecked == ()

    small = KnowledgeFlagMaintenance(
        store,
        InMemoryNoticeStore(),
        namespace=NAMESPACE,
        access_scope=SCOPE,
        producers=[Catalog([f"many-{i:02}" for i in range(21)]).producer()],
        router_config=KnowledgeMaintenanceRouterConfig(max_candidate_reads=20, max_candidates=20),
    )
    result = await small.run(now=NOW)
    assert len(result.raised) == 21 and result.unchecked == ()


def _based(entry_id: str, *, text: str = "Knowledge", items: int = 1) -> KnowledgeEntry:
    from cayu.knowledge.records import KnowledgeBasisItem

    return entry(entry_id).model_copy(
        update={
            "text": text,
            "basis": [
                KnowledgeBasisItem(
                    kind="catalog_row",
                    reference=f"products/{index:04d}/" + "x" * 180,
                    fingerprint="v1",
                    observed_at=OLD,
                )
                for index in range(items)
            ],
        }
    )


async def test_a_finding_on_an_entry_with_a_basis_is_routed_and_flagged() -> None:
    # The router once counted such an entry without its basis and failed the whole pass.
    store = await seeded(_based("returns"), entry("shipping"))
    notices = InMemoryNoticeStore()
    result = await maintenance(store, notices, Catalog(["returns", "shipping"]).producer()).run(
        now=NOW
    )
    assert sorted(flag.ref.entry_id for flag in result.raised) == ["returns", "shipping"]


async def test_a_large_entry_with_a_large_basis_is_routed_alone() -> None:
    # Within the shared request's byte budget without its basis, beyond it with it.
    big = _based("returns", text="Knowledge. " * 22_900, items=50)
    store = await seeded(big, entry("shipping"))
    notices = InMemoryNoticeStore()
    result = await maintenance(store, notices, Catalog(["returns", "shipping"]).producer()).run(
        now=NOW
    )
    assert result.unchecked == ()
    assert sorted(flag.ref.entry_id for flag in result.raised) == ["returns", "shipping"]


async def test_a_pass_resolves_nothing_outside_its_namespace() -> None:
    store = await seeded(entry("returns"), entry("elsewhere", namespace="other"))
    notices = InMemoryNoticeStore()
    await raise_knowledge_flag(notices, ref("elsewhere"), "sku_discontinued", "Raised elsewhere")
    result = await maintenance(store, notices, Catalog([]).producer()).run(now=NOW)
    assert result.resolved == ()
    assert [flag.ref.entry_id for flag in await list_knowledge_flags(notices)] == ["elsewhere"]


async def test_an_incomplete_scan_settles_only_what_doesnt_depend_on_its_reach() -> None:
    store = await seeded(entry("returns"), entry("shipping"), entry("gone"), entry("old"))
    notices = InMemoryNoticeStore()
    for name in ("returns", "shipping", "gone", "old"):
        await raise_knowledge_flag(notices, ref(name), "sku_discontinued", "Earlier")
    await store.append_entry_revision(
        entry("old", revision=2, at=NOW), expected_revision=1, access_scope=SCOPE
    )
    await store.delete_entry("gone", expected_revision=1, access_scope=SCOPE, hard=True)

    async def scan() -> KnowledgeFlagScan:
        # It read returns and found nothing, but didn't finish.
        return KnowledgeFlagScan(complete=False, covered=frozenset({"returns"}))

    producer = KnowledgeFlagProducer(
        id="catalog-check", version="1", reasons=frozenset({"sku_discontinued"}), scan=scan
    )
    result = await maintenance(store, notices, producer).run(now=NOW)
    assert result.incomplete == ("catalog-check",)
    assert sorted(flag.ref.entry_id for flag in result.resolved) == ["gone", "old"]
    left = await list_knowledge_flags(notices)
    assert sorted(flag.ref.entry_id for flag in left) == ["returns", "shipping"]


async def test_an_incomplete_scan_keeps_a_flag_when_the_store_cant_say_it_is_gone(
    monkeypatch,
) -> None:
    store = await seeded(entry("returns"))
    notices = InMemoryNoticeStore()
    await raise_knowledge_flag(notices, ref("returns"), "sku_discontinued", "Earlier")
    await store.delete_entry("returns", expected_revision=1, access_scope=SCOPE, hard=True)

    async def cant_say(_entry_id: str) -> None:
        return None

    monkeypatch.setattr(store, "_entry_exists_for_maintenance", cant_say)
    result = await maintenance(store, notices, Catalog([], complete=False).producer()).run(now=NOW)
    assert result.resolved == ()
    assert [flag.ref.entry_id for flag in await list_knowledge_flags(notices)] == ["returns"]


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def knowledge_store(request, tmp_path):
    from cayu.storage import PostgresKnowledgeStore, SQLiteKnowledgeStore
    from cayu.storage import migrations as schema

    if request.param == "memory":
        store: Any = InMemoryKnowledgeStore()
    elif request.param == "sqlite":
        store = SQLiteKnowledgeStore(tmp_path / "cayu.sqlite")
    else:
        store = PostgresKnowledgeStore(
            request.getfixturevalue("postgres_test_dsn"),
            min_size=1,
            max_size=4,
            schema_mode=schema.SchemaMode.CREATE,
        )
    yield store
    close = getattr(store, "close", None)
    if close is not None:
        await close()


async def test_unused_knowledge_reads_every_entry_a_page_at_a_time(
    knowledge_store, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cayu.knowledge.flag_maintenance as flag_maintenance_module

    for i in range(5):
        await knowledge_store.create_entry(entry(f"entry-{i:03}"), access_scope=SCOPE)
    # Two entries a page, so five take three pages.
    monkeypatch.setattr(flag_maintenance_module, "MAX_TEXT_PAGE_ROWS", 2)
    lookups = Lookups({})
    asked: list[int] = []
    totals = lookups.knowledge_lookup_totals

    async def counted(identities):
        asked.append(len(identities))
        return await totals(identities)

    monkeypatch.setattr(lookups, "knowledge_lookup_totals", counted)
    producer = unused_knowledge(
        knowledge_store,
        lookups,
        namespace=NAMESPACE,
        access_scope=SCOPE,
        unused_for=timedelta(days=90),
        clock=lambda: NOW,
    )
    scan = await producer.scan()
    assert asked == [2, 2, 1]
    assert scan.complete is True
    assert scan.covered == frozenset(f"entry-{i:03}" for i in range(5))
    assert sorted(finding.ref.entry_id for finding in scan.findings) == [
        f"entry-{i:03}" for i in range(5)
    ]
    # A cap still stops it there.
    capped = unused_knowledge(
        knowledge_store,
        Lookups({}),
        namespace=NAMESPACE,
        access_scope=SCOPE,
        unused_for=timedelta(days=90),
        max_entries=3,
        clock=lambda: NOW,
    )
    scan = await capped.scan()
    assert len(scan.findings) == 3 and scan.complete is False
    for refused in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="max_entries must be a positive int or None"):
            unused_knowledge(
                knowledge_store,
                Lookups({}),
                namespace=NAMESPACE,
                access_scope=SCOPE,
                unused_for=timedelta(days=90),
                max_entries=refused,
            )
