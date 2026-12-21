"""The registered checks run on a schedule through the flag maintenance pass, on every store."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

import cayu.knowledge.checks as knowledge_checks_module
import cayu.knowledge.flag_maintenance as flag_maintenance_module
from cayu.knowledge.at_use import knowledge_use_notes
from cayu.knowledge.checks import (
    KnowledgeBasisRefresh,
    KnowledgeCheck,
    KnowledgeCheckBinding,
    KnowledgeChecks,
    KnowledgeCheckSubject,
    KnowledgeCheckVerdict,
    knowledge_check_producer,
    scoped_knowledge_reader,
    valid_until_check,
)
from cayu.knowledge.flag_maintenance import KnowledgeFlagMaintenance
from cayu.knowledge.flags import list_knowledge_flags, raise_knowledge_flag
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.records import (
    KNOWLEDGE_CHECKS_CONFIRMER,
    KnowledgeActorType,
    KnowledgeBasisItem,
    KnowledgeConfirmer,
    KnowledgeEntry,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.notices import InMemoryNoticeStore, NoticeStore
from cayu.storage import (
    InMemoryKnowledgeStore,
    KnowledgeAccessScope,
    PostgresKnowledgeStore,
    SQLiteKnowledgeStore,
)
from cayu.storage import migrations as schema
from cayu.storage.notices_sqlite import SQLiteNoticeStore

pytestmark = pytest.mark.anyio

SCOPE = KnowledgeAccessScope.privileged()
NAMESPACE = "catalog"
_OBSERVED = datetime.now(UTC) - timedelta(days=30)


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def stores(request, tmp_path):
    backend = request.param
    if backend == "memory":
        knowledge: Any = InMemoryKnowledgeStore()
        notices: NoticeStore = InMemoryNoticeStore()
    elif backend == "sqlite":
        path = tmp_path / "cayu.sqlite"
        knowledge = SQLiteKnowledgeStore(path)
        notices = SQLiteNoticeStore(str(path))
    else:
        dsn = request.getfixturevalue("postgres_test_dsn")
        knowledge = PostgresKnowledgeStore(
            dsn, min_size=1, max_size=4, schema_mode=schema.SchemaMode.CREATE
        )
        from cayu.storage.notices_postgres import PostgresNoticeStore

        notices = PostgresNoticeStore(dsn, schema_mode=schema.SchemaMode.CREATE)
    yield knowledge, notices
    await notices.close()
    close = getattr(knowledge, "close", None)
    if close is not None:
        await close()


def _entry(entry_id: str, sku: str | None) -> KnowledgeEntry:
    now = datetime.now(UTC)
    return KnowledgeEntry(
        id=entry_id,
        text=f"Knowledge about {entry_id}",
        namespace=NAMESPACE,
        created_at=now,
        updated_at=now,
        basis=(
            []
            if sku is None
            else [
                KnowledgeBasisItem(
                    kind="catalog_row",
                    reference=f"products/{sku}",
                    fingerprint="v1",
                    observed_at=_OBSERVED,
                )
            ]
        ),
    )


class Catalog:
    """Rows the application's catalog still lists; ``None`` means it can't be reached."""

    def __init__(self, listed: set[str] | None) -> None:
        self.listed = listed
        self.calls = 0

    async def __call__(self, subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        self.calls += 1
        if self.listed is None:
            return KnowledgeCheckVerdict.cannot_tell()
        refreshed = []
        for item in subject.validity.basis:
            if item.reference not in self.listed:
                return KnowledgeCheckVerdict.wrong(
                    "catalog_row_removed",
                    KnowledgeContradictionEvidence(
                        source="product-catalog", summary=f"{item.reference} is no longer listed."
                    ),
                    title="Names a product the catalog no longer lists",
                )
            refreshed.append(
                KnowledgeBasisRefresh(kind=item.kind, reference=item.reference, fingerprint="v2")
            )
        return KnowledgeCheckVerdict.still_correct(refreshed)

    def checks(self, **options) -> KnowledgeChecks:
        return KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="catalog-rows",
                    reasons=frozenset({"catalog_row_removed"}),
                    run=self,
                    basis_kinds=frozenset({"catalog_row"}),
                )
            ],
            **options,
        )


def _pass(knowledge, notices, checks: KnowledgeChecks, **options) -> KnowledgeFlagMaintenance:
    return KnowledgeFlagMaintenance(
        knowledge,
        notices,
        namespace=NAMESPACE,
        access_scope=SCOPE,
        producers=[
            knowledge_check_producer(
                checks, knowledge, notices, namespace=NAMESPACE, access_scope=SCOPE, **options
            )
        ],
    )


async def _seed(knowledge) -> None:
    for entry_id, sku in (("returns", "4411"), ("warranty", "5000"), ("tone", None)):
        await knowledge.create_entry(_entry(entry_id, sku), access_scope=SCOPE)


async def test_a_pass_takes_any_positive_number_of_entries() -> None:
    knowledge, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    await _seed(knowledge)
    catalog = Catalog({"products/4411", "products/5000"})
    # As an application derives it: a large budget divided by a small cost per check.
    result = await _pass(knowledge, notices, catalog.checks(), max_entries=25_000_000).run()
    assert catalog.calls == 2
    assert result.incomplete == ()
    for refused in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="max_entries must be a positive int"):
            _pass(knowledge, notices, catalog.checks(), max_entries=refused)


async def test_the_pass_flags_what_is_wrong_and_confirms_what_still_holds(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    catalog = Catalog({"products/5000"})
    result = await _pass(knowledge, notices, catalog.checks()).run()
    # The entry with no basis isn't this check's to judge.
    assert catalog.calls == 2
    [flag] = await list_knowledge_flags(notices)
    assert [raised.ref for raised in result.raised] == [flag.ref]
    assert flag.ref == KnowledgeRevisionRef(entry_id="returns", revision=1)
    assert flag.title == "Names a product the catalog no longer lists"
    assert flag.text == "Contradicted by product-catalog: products/4411 is no longer listed."
    confirmation = await knowledge.read_confirmation("warranty", access_scope=SCOPE)
    assert confirmation is not None
    assert [item.fingerprint for item in confirmation.basis] == ["v2"]
    # The scheduled pass records the checks that found it still correct.
    assert confirmation.confirmed_by == KnowledgeConfirmer(
        type=KnowledgeActorType.SYSTEM,
        identity=KNOWLEDGE_CHECKS_CONFIRMER,
        checks=["catalog-rows"],
    )
    assert await knowledge.read_confirmation("returns", access_scope=SCOPE) is None

    # The next pass skips what was just confirmed (within the scheduled plain floor by
    # default, or a window) and rechecks what it flagged.
    await _pass(knowledge, notices, catalog.checks()).run()
    assert catalog.calls == 3
    await _pass(knowledge, notices, catalog.checks(fresh_for=timedelta(hours=1))).run()
    assert catalog.calls == 4

    # The catalog can't be reached: the flag stays as it is.
    unreachable = Catalog(None)
    result = await _pass(knowledge, notices, unreachable.checks()).run()
    assert result.resolved == () and len(await list_knowledge_flags(notices)) == 1

    # The product is back: the check finds it correct and the pass resolves its flag.
    restored = Catalog({"products/4411", "products/5000"})
    result = await _pass(knowledge, notices, restored.checks()).run()
    assert [flag.ref.entry_id for flag in result.resolved] == ["returns"]
    assert await list_knowledge_flags(notices, statuses=("open", "acknowledged")) == []
    assert await knowledge.read_confirmation("returns", access_scope=SCOPE) is not None


async def test_a_persons_answer_stands_when_the_pass_finds_the_same_again(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    catalog = Catalog({"products/5000"})
    await _pass(knowledge, notices, catalog.checks()).run()
    [flag] = await list_knowledge_flags(notices)
    await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="reviewer")
    await _pass(knowledge, notices, catalog.checks()).run()
    [kept] = await list_knowledge_flags(notices, statuses=("open", "acknowledged"))
    assert kept.status == "acknowledged" and kept.notice.occurrence == 1


async def test_an_exempt_entry_keeps_its_flags_and_is_not_checked(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    await _pass(knowledge, notices, Catalog({"products/5000"}).checks()).run()
    exempt = Catalog(set())
    result = await _pass(
        knowledge,
        notices,
        exempt.checks(exempt=lambda entry: entry.id == "returns", fresh_for=timedelta(hours=1)),
    ).run()
    assert result.resolved == ()
    assert [flag.ref.entry_id for flag in await list_knowledge_flags(notices)] == ["returns"]


async def test_the_shipped_check_runs_on_a_schedule(stores) -> None:
    knowledge, notices = stores
    now = datetime.now(UTC)
    for entry_id, until in (("old-promo", now - timedelta(days=1)), ("promo", now + timedelta(1))):
        entry = _entry(entry_id, None).model_copy(update={"valid_until": until})
        await knowledge.create_entry(entry, access_scope=SCOPE)
    await _pass(knowledge, notices, KnowledgeChecks([valid_until_check()])).run()
    assert [(flag.ref.entry_id, flag.reason) for flag in await list_knowledge_flags(notices)] == [
        ("old-promo", "valid_until_passed")
    ]


async def test_concurrent_checks_on_one_revision_are_safe(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    reader = scoped_knowledge_reader(knowledge, SCOPE)
    refs = [KnowledgeRevisionRef(entry_id=name, revision=1) for name in ("returns", "warranty")]
    catalog = Catalog({"products/5000"})
    binding = KnowledgeCheckBinding(catalog.checks(), notices=notices)
    results = await asyncio.gather(
        *(
            knowledge_use_notes(
                refs, flags=notices, knowledge=reader, session_id=f"s{index}", checks=binding
            )
            for index in range(6)
        )
    )
    assert all(notes.flagged and not notes.unchecked for notes in results)
    [flag] = await list_knowledge_flags(notices, statuses=("open", "acknowledged"))
    assert flag.ref.entry_id == "returns" and flag.notice.occurrence == 1
    confirmation = await knowledge.read_confirmation("warranty", access_scope=SCOPE)
    assert confirmation is not None and confirmation.basis[0].fingerprint == "v2"


async def test_the_producer_needs_registered_checks() -> None:
    with pytest.raises(ValueError, match="at least one check"):
        knowledge_check_producer(
            KnowledgeChecks(),
            InMemoryKnowledgeStore(),
            InMemoryNoticeStore(),
            namespace=NAMESPACE,
            access_scope=SCOPE,
        )


def _scoped_entry(entry_id: str, namespace: str, labels: dict[str, str] | None = None):
    return _entry(entry_id, "9999").model_copy(
        update={"namespace": namespace, "labels": labels or {}}
    )


def _flagging(reason: str = "catalog_row_removed") -> KnowledgeChecks:
    async def wrong(_subject):
        return KnowledgeCheckVerdict.wrong(
            reason, KnowledgeContradictionEvidence(source="catalog", summary="Gone.")
        )

    return KnowledgeChecks(
        [KnowledgeCheck(id="catalog-rows", reasons=frozenset({reason}), run=wrong)]
    )


def _pass_for(knowledge, notices, checks, namespace, *, labels=None, scope=SCOPE):
    return KnowledgeFlagMaintenance(
        knowledge,
        notices,
        namespace=namespace,
        labels=labels,
        access_scope=scope,
        producers=[
            knowledge_check_producer(
                checks, knowledge, notices, namespace=namespace, labels=labels, access_scope=scope
            )
        ],
    )


async def test_a_pass_never_resolves_flags_outside_what_it_scanned(stores) -> None:
    knowledge, notices = stores
    await knowledge.create_entry(_scoped_entry("a", "alpha"), access_scope=SCOPE)
    await knowledge.create_entry(_scoped_entry("b", "beta"), access_scope=SCOPE)
    await knowledge.create_entry(_scoped_entry("c", "alpha", {"team": "other"}), access_scope=SCOPE)
    checks = _flagging()
    # At use, a reader of beta and one of the other team see their entries flagged.
    reader = scoped_knowledge_reader(knowledge, SCOPE)
    refs = [KnowledgeRevisionRef(entry_id=name, revision=1) for name in ("b", "c")]
    await knowledge_use_notes(
        refs,
        flags=notices,
        knowledge=reader,
        session_id="s",
        checks=KnowledgeCheckBinding(checks, notices=notices),
    )
    for flag in await list_knowledge_flags(notices):
        await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="person")

    # The checks now find everything correct, but these passes don't cover b or c.
    async def correct(_subject):
        return KnowledgeCheckVerdict.still_correct()

    passing = KnowledgeChecks(
        [KnowledgeCheck(id="catalog-rows", reasons=frozenset({"catalog_row_removed"}), run=correct)]
    )
    team = KnowledgeAccessScope.for_namespace("alpha", required_labels={"team": "mine"})
    for maintenance in (
        _pass_for(knowledge, notices, passing, "alpha", labels={"team": "mine"}),
        _pass_for(knowledge, notices, passing, "alpha", scope=team),
        _pass_for(knowledge, notices, passing, "gamma"),
    ):
        result = await maintenance.run()
        assert result.resolved == ()
    kept = await list_knowledge_flags(notices, statuses=("open", "acknowledged"))
    assert sorted((flag.ref.entry_id, flag.status) for flag in kept) == [
        ("b", "acknowledged"),
        ("c", "acknowledged"),
    ]
    # The pass that covers b resolves its flag once the check finds it correct.
    result = await _pass_for(knowledge, notices, passing, "beta").run()
    assert [flag.ref.entry_id for flag in result.resolved] == ["b"]


async def test_two_passes_sharing_one_registry_leave_each_others_flags(stores) -> None:
    knowledge, notices = stores
    await knowledge.create_entry(_scoped_entry("a", "alpha"), access_scope=SCOPE)
    await knowledge.create_entry(_scoped_entry("b", "beta"), access_scope=SCOPE)
    checks = _flagging()
    alpha = _pass_for(knowledge, notices, checks, "alpha")
    beta = _pass_for(knowledge, notices, checks, "beta")
    for _ in range(2):
        assert (await alpha.run()).resolved == ()
        assert (await beta.run()).resolved == ()
    flags = await list_knowledge_flags(notices)
    assert sorted(flag.ref.entry_id for flag in flags) == ["a", "b"]
    assert all(flag.notice.occurrence == 1 for flag in flags)


async def test_a_pass_resolves_a_flag_on_an_edited_entry_in_its_scope(stores) -> None:
    knowledge, notices = stores
    await knowledge.create_entry(_scoped_entry("a", "alpha"), access_scope=SCOPE)
    await _pass_for(knowledge, notices, _flagging(), "alpha").run()
    stored = await knowledge.get_entry("a", access_scope=SCOPE)
    edited = stored.model_copy(update={"revision": 2, "text": "New text"})
    await knowledge.append_entry_revision(edited, expected_revision=1, access_scope=SCOPE)

    async def correct(_subject):
        return KnowledgeCheckVerdict.still_correct()

    passing = KnowledgeChecks(
        [KnowledgeCheck(id="catalog-rows", reasons=frozenset({"catalog_row_removed"}), run=correct)]
    )
    result = await _pass_for(knowledge, notices, passing, "alpha").run()
    assert [(flag.ref.entry_id, flag.ref.revision) for flag in result.resolved] == [("a", 1)]


async def test_a_failing_applies_predicate_keeps_the_flags_on_a_schedule(stores) -> None:
    knowledge, notices = stores
    await knowledge.create_entry(_scoped_entry("a", "alpha"), access_scope=SCOPE)
    await _pass_for(knowledge, notices, _flagging(), "alpha").run()

    async def correct(_subject):
        return KnowledgeCheckVerdict.still_correct()

    def broken(_subject):
        raise RuntimeError("predicate failed")

    failing = KnowledgeChecks(
        [
            KnowledgeCheck(
                id="catalog-rows",
                reasons=frozenset({"catalog_row_removed"}),
                run=correct,
                applies=broken,
            )
        ]
    )
    result = await _pass_for(knowledge, notices, failing, "alpha").run()
    assert result.resolved == ()
    assert [flag.ref.entry_id for flag in await list_knowledge_flags(notices)] == ["a"]


async def test_concurrent_passes_settle_on_the_same_flags(stores) -> None:
    knowledge, notices = stores
    await _seed(knowledge)
    catalog = Catalog({"products/5000"})
    results = await asyncio.gather(
        *(_pass(knowledge, notices, catalog.checks()).run() for _ in range(3))
    )
    assert all(result.resolved == () for result in results)
    flags = await list_knowledge_flags(notices, statuses=("open", "acknowledged"))
    assert [(flag.ref.entry_id, flag.notice.occurrence) for flag in flags] == [("returns", 1)]
    assert await knowledge.read_confirmation("warranty", access_scope=SCOPE) is not None


async def test_checks_at_use_withhold_through_tools_on_every_store(stores) -> None:
    from cayu.knowledge.at_use import KNOWLEDGE_WITHHELD_LINE
    from cayu.knowledge.checks import knowledge_checks_scope
    from cayu.tools.base import ToolContext
    from cayu.tools.knowledge import ReadKnowledgeTool

    knowledge, notices = stores
    await _seed(knowledge)
    stored = await knowledge.get_entry("returns", access_scope=SCOPE)
    edited = stored.model_copy(update={"revision": 2, "text": "Revised"})
    await knowledge.append_entry_revision(edited, expected_revision=1, access_scope=SCOPE)
    ctx = ToolContext(session_id="s", knowledge_store=knowledge, knowledge_access_scope=SCOPE)
    checks = Catalog(None).checks(unchecked="withhold")
    with knowledge_checks_scope(checks, notices=notices):
        current = await ReadKnowledgeTool().run(ctx, {"entry_id": "returns"})
        older = await ReadKnowledgeTool().run(ctx, {"entry_id": "returns", "revision": 1})
        plain = await ReadKnowledgeTool().run(ctx, {"entry_id": "tone"})
    for result in (current, older):
        assert KNOWLEDGE_WITHHELD_LINE in result.content
        assert "Knowledge about returns" not in result.content and "Revised" not in result.content
    assert "Knowledge about tone" in plain.content


async def test_flags_on_entries_that_are_gone_are_resolved(stores) -> None:
    knowledge, notices = stores
    now = datetime.now(UTC)
    await knowledge.create_entry(_scoped_entry("hard", "alpha"), access_scope=SCOPE)
    await knowledge.create_entry(_scoped_entry("soft", "alpha"), access_scope=SCOPE)
    await knowledge.create_entry(
        _scoped_entry("pruned", "alpha").model_copy(
            update={"expires_at": now + timedelta(minutes=1)}
        ),
        access_scope=SCOPE,
    )
    # Flagged by the scheduled pass, and one more raised at use on an entry of another
    # namespace that stays.
    await knowledge.create_entry(_scoped_entry("kept", "beta"), access_scope=SCOPE)
    await _pass_for(knowledge, notices, _flagging(), "alpha").run()
    await knowledge_use_notes(
        [KnowledgeRevisionRef(entry_id="kept", revision=1)],
        flags=notices,
        knowledge=scoped_knowledge_reader(knowledge, SCOPE),
        session_id="s",
        checks=KnowledgeCheckBinding(_flagging(), notices=notices),
    )
    await knowledge.delete_entry("hard", expected_revision=1, access_scope=SCOPE, hard=True)
    await knowledge.delete_entry("soft", expected_revision=1, access_scope=SCOPE)
    assert await knowledge.prune_expired(access_scope=SCOPE, now=now + timedelta(minutes=2)) == 1
    # A pass for another namespace can tell they're gone too, but leaves what still exists.
    result = await _pass_for(knowledge, notices, _flagging(), "gamma").run()
    assert sorted(flag.ref.entry_id for flag in result.resolved) == ["hard", "pruned"]
    result = await _pass_for(knowledge, notices, _flagging(), "alpha").run()
    assert [flag.ref.entry_id for flag in result.resolved] == ["soft"]
    left = await list_knowledge_flags(notices, statuses=("open", "acknowledged"))
    assert [flag.ref.entry_id for flag in left] == ["kept"]
    assert await knowledge._entry_exists_for_maintenance("kept") is True
    assert await knowledge._entry_exists_for_maintenance("soft") is True  # a tombstone
    assert await knowledge._entry_exists_for_maintenance("hard") is False
    assert await knowledge._entry_exists_for_maintenance("pruned") is False


async def test_a_pass_bounds_the_entries_it_reads_to_settle_flags(stores, monkeypatch) -> None:
    import cayu.knowledge.flag_maintenance as flag_maintenance

    knowledge, notices = stores
    for index in range(3):
        await knowledge.create_entry(_scoped_entry(f"b{index}", "beta"), access_scope=SCOPE)
    await _pass_for(knowledge, notices, _flagging(), "beta").run()
    monkeypatch.setattr(flag_maintenance, "MAX_KNOWLEDGE_FLAG_SETTLE_READS", 2)
    result = await _pass_for(knowledge, notices, _flagging(), "alpha").run()
    assert result.settling_truncated and result.resolved == ()


async def test_entries_a_pass_cant_settle_never_starve_one_it_can(stores, monkeypatch) -> None:
    import cayu.knowledge.flag_maintenance as flag_maintenance

    knowledge, notices = stores
    for index in range(30):
        name = f"b{index:04d}"
        await knowledge.create_entry(_scoped_entry(name, "beta"), access_scope=SCOPE)
        await raise_knowledge_flag(
            notices, KnowledgeRevisionRef(entry_id=name, revision=1), "catalog_row_removed", "t"
        )
    await knowledge.create_entry(_scoped_entry("zzz", "alpha"), access_scope=SCOPE)
    await raise_knowledge_flag(
        notices, KnowledgeRevisionRef(entry_id="zzz", revision=1), "catalog_row_removed", "t"
    )
    await knowledge.delete_entry("zzz", expected_revision=1, access_scope=SCOPE, hard=True)

    async def correct(_subject):
        return KnowledgeCheckVerdict.still_correct()

    passing = KnowledgeChecks(
        [KnowledgeCheck(id="catalog-rows", reasons=frozenset({"catalog_row_removed"}), run=correct)]
    )
    # Tiny budgets, and a start that moves through the list pass by pass.
    monkeypatch.setattr(flag_maintenance, "MAX_KNOWLEDGE_FLAG_EXISTENCE_CHECKS", 8)
    monkeypatch.setattr(flag_maintenance, "MAX_KNOWLEDGE_FLAG_SETTLE_READS", 8)
    starts = iter(range(0, 1000, 8))
    monkeypatch.setattr(flag_maintenance.random, "randrange", lambda n: next(starts) % n)
    passes = 0
    while passes < 5:
        passes += 1
        result = await _pass_for(knowledge, notices, passing, "alpha").run()
        if [flag.ref.entry_id for flag in result.resolved] == ["zzz"]:
            break
    assert passes < 5
    left = await list_knowledge_flags(notices)
    assert len(left) == 30 and "zzz" not in {flag.ref.entry_id for flag in left}


async def test_a_pass_confirms_nothing_when_an_applies_predicate_fails(stores) -> None:
    knowledge, notices = stores
    await knowledge.create_entry(_scoped_entry("a", "alpha"), access_scope=SCOPE)

    async def correct(_subject):
        return KnowledgeCheckVerdict.still_correct()

    def broken(_subject):
        raise RuntimeError("predicate failed")

    checks = KnowledgeChecks(
        [
            KnowledgeCheck(id="ok", reasons=frozenset({"ok_bad"}), run=correct),
            KnowledgeCheck(
                id="flaky", reasons=frozenset({"flaky_bad"}), run=correct, applies=broken
            ),
        ]
    )
    await _pass_for(knowledge, notices, checks, "alpha").run()
    assert await knowledge.read_confirmation("a", access_scope=SCOPE) is None


async def test_a_pass_with_more_checks_than_slots_settles_every_entry(stores) -> None:
    knowledge, notices = stores
    for index in range(8):
        await knowledge.create_entry(_entry(f"e{index}", f"{index:04d}"), access_scope=SCOPE)
    calls = {"a": 0, "b": 0}

    async def slow_a(_subject):
        calls["a"] += 1
        await asyncio.sleep(0.6)
        return KnowledgeCheckVerdict.still_correct()

    async def slow_b(_subject):
        calls["b"] += 1
        await asyncio.sleep(0.6)
        return KnowledgeCheckVerdict.still_correct()

    # Default registry: 8 slots, 1 s check timeout; 16 checks of 0.6 s each.
    checks = KnowledgeChecks(
        [
            KnowledgeCheck(id="a", reasons=frozenset({"a_bad"}), run=slow_a),
            KnowledgeCheck(id="b", reasons=frozenset({"b_bad"}), run=slow_b),
        ]
    )
    await _pass(knowledge, notices, checks).run()
    assert calls == {"a": 8, "b": 8}
    for index in range(8):
        assert await knowledge.read_confirmation(f"e{index}", access_scope=SCOPE) is not None


async def test_a_pass_whose_checks_outnumber_the_slots_many_times_settles_too(stores) -> None:
    knowledge, notices = stores
    for index in range(6):
        await knowledge.create_entry(_entry(f"e{index}", f"{index:04d}"), access_scope=SCOPE)

    def make(name: str):
        async def run(_subject):
            await asyncio.sleep(0.05)
            return KnowledgeCheckVerdict.still_correct()

        return KnowledgeCheck(id=name, reasons=frozenset({f"{name}_bad"}), run=run)

    checks = KnowledgeChecks([make(name) for name in ("a", "b", "c")], max_concurrency=2)
    await _pass(knowledge, notices, checks).run()
    for index in range(6):
        assert await knowledge.read_confirmation(f"e{index}", access_scope=SCOPE) is not None
    assert checks.health().running == 0 and checks.health().waiting == 0


async def test_a_pass_stops_at_its_deadline_and_later_passes_reach_the_rest(
    stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    knowledge, notices = stores
    for index in range(12):
        await knowledge.create_entry(_entry(f"e{index}", f"{index:04d}"), access_scope=SCOPE)

    clock = [0.0]
    clocked = _ClockedAsyncio(lambda: clock[0])
    monkeypatch.setattr(knowledge_checks_module, "asyncio", clocked)
    monkeypatch.setattr(flag_maintenance_module, "asyncio", clocked)
    ran: list[str] = []

    async def slow(subject):
        ran.append(subject.entry.id)
        clock[0] += 0.1  # only a check takes time, however slow the store or the machine
        return KnowledgeCheckVerdict.still_correct()

    checks = KnowledgeChecks(
        [KnowledgeCheck(id="slow", reasons=frozenset({"slow_bad"}), run=slow)],
        max_concurrency=2,
    )

    def maintenance() -> KnowledgeFlagMaintenance:
        return KnowledgeFlagMaintenance(
            knowledge,
            notices,
            namespace=NAMESPACE,
            access_scope=SCOPE,
            producers=[
                knowledge_check_producer(
                    checks,
                    knowledge,
                    notices,
                    namespace=NAMESPACE,
                    access_scope=SCOPE,
                    pass_deadline_seconds=0.3,
                )
            ],
        )

    # Flags the check would now clear, on every entry, so some sit on entries the cut-short
    # pass never reaches.
    for index in range(12):
        await raise_knowledge_flag(
            notices,
            KnowledgeRevisionRef(entry_id=f"e{index}", revision=1),
            "slow_bad",
            "Found out of date before",
        )
    # One producer for every pass, as a worker keeps it: each goes on where the last
    # stopped.
    passes = maintenance()
    first = await passes.run()
    # Cut short: incomplete, so nothing is resolved on its strength, reached or not.
    assert first.incomplete == ("cayu.knowledge-checks",) and first.resolved == ()
    assert len(await list_knowledge_flags(notices)) == 12
    assert 0 < len(ran) < 12
    for _ in range(60):
        confirmed = [
            await knowledge.read_confirmation(f"e{index}", access_scope=SCOPE)
            for index in range(12)
        ]
        if all(confirmed):
            break
        await passes.run()
    assert all(confirmed)
    assert set(ran) == {f"e{index}" for index in range(12)}
    with pytest.raises(ValueError, match="pass_deadline_seconds"):
        knowledge_check_producer(
            checks,
            knowledge,
            notices,
            namespace=NAMESPACE,
            access_scope=SCOPE,
            pass_deadline_seconds=0.01,
        )


@pytest.mark.parametrize("case", ["all_every_use", "mixed_cannot_tell", "acknowledged"])
async def test_when_a_revision_is_confirmed_on_a_schedule(stores, case: str) -> None:
    from tests.core.test_knowledge_checks import _case_checks

    knowledge, notices = stores
    # The same basis item the table's refresh names.
    entry = _entry("returns", "4411")
    await knowledge.create_entry(entry, access_scope=SCOPE)
    if case == "acknowledged":
        flag = await raise_knowledge_flag(
            notices, KnowledgeRevisionRef(entry_id="returns", revision=1), "e_bad", "Earlier"
        )
        await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="p")
    calls, seen = {"W": 0, "E": 0}, []
    checks = KnowledgeChecks(_case_checks(case, calls, seen))
    await _pass(knowledge, notices, checks).run()
    confirmation = await knowledge.read_confirmation("returns", access_scope=SCOPE)
    if case == "mixed_cannot_tell":
        assert confirmation is None
    else:
        assert confirmation is not None
    if case == "all_every_use":
        assert confirmation.basis[0].fingerprint == "v2"


async def test_a_pass_doesnt_confirm_what_two_checks_refresh_differently(stores) -> None:
    knowledge, notices = stores
    await knowledge.create_entry(_entry("returns", "4411"), access_scope=SCOPE)

    def refreshing(name: str, value: str) -> KnowledgeCheck:
        async def run(_subject):
            return KnowledgeCheckVerdict.still_correct(
                [
                    KnowledgeBasisRefresh(
                        kind="catalog_row", reference="products/4411", fingerprint=value
                    )
                ]
            )

        return KnowledgeCheck(id=name, reasons=frozenset({f"{name}_bad"}), run=run)

    checks = KnowledgeChecks([refreshing("first", "v2"), refreshing("second", "v3")])
    await _pass(knowledge, notices, checks).run()
    assert await knowledge.read_confirmation("returns", access_scope=SCOPE) is None


class _ClockedLoop:
    def __init__(self, loop: asyncio.AbstractEventLoop, now: Callable[[], float]) -> None:
        self._loop = loop
        self._now = now

    def time(self) -> float:
        return self._now()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loop, name)


class _ClockedAsyncio:
    def __init__(self, now: Callable[[], float]) -> None:
        self._now = now

    def get_running_loop(self) -> Any:
        return _ClockedLoop(asyncio.get_running_loop(), self._now)

    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)


@pytest.mark.parametrize("cut", ["max_entries", "deadline"])
async def test_an_incomplete_pass_still_settles_flags_that_dont_depend_on_its_reach(
    stores, cut: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    knowledge, notices = stores
    now = datetime.now(UTC)
    names = ("hard", "soft", "edited", "archived", "current", "acked")
    for name in names:
        await knowledge.create_entry(_scoped_entry(name, "alpha"), access_scope=SCOPE)
    await knowledge.create_entry(
        _scoped_entry("pruned", "alpha").model_copy(
            update={"expires_at": now + timedelta(minutes=1)}
        ),
        access_scope=SCOPE,
    )
    for name in ("kept", "moved"):
        await knowledge.create_entry(_scoped_entry(name, "beta"), access_scope=SCOPE)
    # Unflagged entries, so a pass cut short leaves most active entries unreached.
    for index in range(9):
        await knowledge.create_entry(_scoped_entry(f"other{index}", "alpha"), access_scope=SCOPE)
    for name in (*names, "pruned", "kept", "moved"):
        flag = await raise_knowledge_flag(
            notices, KnowledgeRevisionRef(entry_id=name, revision=1), "catalog_row_removed", "t"
        )
        if name == "acked":
            await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="p")

    async def revise(name: str, **update) -> None:
        stored = await knowledge.get_entry(name, access_scope=SCOPE)
        await knowledge.append_entry_revision(
            stored.model_copy(update={"revision": 2, **update}),
            expected_revision=1,
            access_scope=SCOPE,
        )

    await revise("edited", text="New text")
    await revise("archived", status=KnowledgeStatus.ARCHIVED)
    await revise("moved", text="New text")  # replaced, but in another namespace
    # A flag on the archived revision itself: current, but no longer active.
    await raise_knowledge_flag(
        notices, KnowledgeRevisionRef(entry_id="archived", revision=2), "catalog_row_removed", "t"
    )
    await knowledge.delete_entry("hard", expected_revision=1, access_scope=SCOPE, hard=True)
    await knowledge.delete_entry("soft", expected_revision=1, access_scope=SCOPE)
    assert await knowledge.prune_expired(access_scope=SCOPE, now=now + timedelta(minutes=2)) == 1

    # The check now finds every entry it reaches correct, so a complete pass would resolve
    # every flag in alpha; this one stops after a few of the twelve active entries.
    ran = 0
    if cut == "max_entries":

        async def correct(_subject):
            return KnowledgeCheckVerdict.still_correct()

        checks = KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="catalog-rows", reasons=frozenset({"catalog_row_removed"}), run=correct
                )
            ]
        )
        options: dict[str, Any] = {"max_entries": 1}
    else:
        clock = [0.0]
        clocked = _ClockedAsyncio(lambda: clock[0])
        monkeypatch.setattr(knowledge_checks_module, "asyncio", clocked)
        monkeypatch.setattr(flag_maintenance_module, "asyncio", clocked)

        async def slow(_subject):
            nonlocal ran
            ran += 1
            if ran % 2 == 0:
                clock[0] += 0.25
            return KnowledgeCheckVerdict.still_correct()

        checks = KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="catalog-rows", reasons=frozenset({"catalog_row_removed"}), run=slow
                )
            ],
            max_concurrency=2,  # one scheduled slot, so one entry at a time
        )
        options = {"pass_deadline_seconds": 0.2}
    incomplete = KnowledgeFlagMaintenance(
        knowledge,
        notices,
        namespace="alpha",
        access_scope=SCOPE,
        producers=[
            knowledge_check_producer(
                checks, knowledge, notices, namespace="alpha", access_scope=SCOPE, **options
            )
        ],
    )
    result = await incomplete.run()
    if cut == "deadline":
        assert ran == 2
    assert result.incomplete == ("cayu.knowledge-checks",)
    assert sorted((flag.ref.entry_id, flag.ref.revision) for flag in result.resolved) == [
        ("archived", 1),
        ("archived", 2),
        ("edited", 1),
        ("hard", 1),
        ("pruned", 1),
        ("soft", 1),
    ]
    # Current, active revisions keep their flags, reached or not, and so do flags on
    # entries of another namespace that still exist, edited or not.
    left = await list_knowledge_flags(notices, statuses=("open", "acknowledged"))
    assert sorted((flag.ref.entry_id, flag.ref.revision, flag.status) for flag in left) == [
        ("acked", 1, "acknowledged"),
        ("current", 1, "open"),
        ("kept", 1, "open"),
        ("moved", 1, "open"),
    ]
    # Repeating it settles nothing more.
    assert (await incomplete.run()).resolved == ()

    # A complete pass, as before, resolves the flags on what it covered, and only those.
    async def correct_now(_subject):
        return KnowledgeCheckVerdict.still_correct()

    passing = KnowledgeChecks(
        [
            KnowledgeCheck(
                id="catalog-rows", reasons=frozenset({"catalog_row_removed"}), run=correct_now
            )
        ]
    )
    result = await _pass_for(knowledge, notices, passing, "alpha").run()
    assert result.incomplete == ()
    assert sorted(flag.ref.entry_id for flag in result.resolved) == ["acked", "current"]
    left = await list_knowledge_flags(notices, statuses=("open", "acknowledged"))
    assert sorted(flag.ref.entry_id for flag in left) == ["kept", "moved"]


async def _flagged(knowledge, notices, count: int) -> None:
    """``count`` entries, each with a flag a passing check would now clear."""

    for index in range(count):
        await knowledge.create_entry(_entry(f"e{index}", f"{index:04d}"), access_scope=SCOPE)
        await raise_knowledge_flag(
            notices,
            KnowledgeRevisionRef(entry_id=f"e{index}", revision=1),
            "catalog_row_removed",
            "Found out of date before",
        )


async def test_with_no_cap_a_pass_checks_every_entry_a_page_at_a_time(
    stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    knowledge, notices = stores
    await _flagged(knowledge, notices, 7)
    # Two entries a page, so seven take four pages.
    monkeypatch.setattr(flag_maintenance_module, "MAX_TEXT_PAGE_ROWS", 2)
    pages: list[int] = []
    list_entries = knowledge.list_entries

    async def listing(query, **options):
        listed = await list_entries(query, **options)
        pages.append(len(listed.entries))
        return listed

    monkeypatch.setattr(knowledge, "list_entries", listing)
    catalog = Catalog({f"products/{index:04d}" for index in range(7)})
    pages_read_at_first_check: list[int] = []
    run = catalog.__call__

    async def check(subject):
        pages_read_at_first_check.append(len(pages))
        return await run(subject)

    checks = KnowledgeChecks(
        [
            KnowledgeCheck(
                id="catalog-rows",
                reasons=frozenset({"catalog_row_removed"}),
                run=check,
                basis_kinds=frozenset({"catalog_row"}),
            )
        ]
    )
    result = await _pass(knowledge, notices, checks).run()
    assert catalog.calls == 7
    assert pages == [2, 2, 2, 1]
    # Checks start as pages are read, not once the whole list is held.
    assert pages_read_at_first_check[0] < len(pages)
    # Every entry was read, so the scan is complete and resolves what it no longer finds.
    assert result.incomplete == ()
    assert sorted(flag.ref.entry_id for flag in result.resolved) == [
        f"e{index}" for index in range(7)
    ]
    assert await list_knowledge_flags(notices) == []


async def test_a_capped_pass_still_stops_at_its_cap(stores) -> None:
    knowledge, notices = stores
    await _flagged(knowledge, notices, 7)
    catalog = Catalog({f"products/{index:04d}" for index in range(7)})
    result = await _pass(knowledge, notices, catalog.checks(), max_entries=3).run()
    assert catalog.calls == 3
    assert result.incomplete == ("cayu.knowledge-checks",) and result.resolved == ()
    assert len(await list_knowledge_flags(notices)) == 7


async def _list_order(knowledge) -> list[str]:
    listed = await knowledge.list_entries(
        flag_maintenance_module._active_entries_query(NAMESPACE, {}), access_scope=SCOPE
    )
    return [item.entry.id for item in listed.entries]


def _clocked(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    clock = [0.0]
    monkeypatch.setattr(knowledge_checks_module, "asyncio", _ClockedAsyncio(lambda: clock[0]))
    return clock


async def test_a_pass_with_no_cap_cut_short_goes_on_from_where_it_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    knowledge, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    for index in range(6):
        await knowledge.create_entry(_entry(f"e{index}", f"{index:04d}"), access_scope=SCOPE)
    order = await _list_order(knowledge)
    assert sorted(order) == [f"e{index}" for index in range(6)]
    monkeypatch.setattr(flag_maintenance_module, "MAX_TEXT_PAGE_ROWS", 2)
    clock = _clocked(monkeypatch)
    ran: list[str] = []

    async def unsure(subject):
        ran.append(subject.entry.id)
        clock[0] += 0.1
        # Can't tell records nothing, so every pass runs it again wherever it starts.
        return KnowledgeCheckVerdict.cannot_tell()

    checks = KnowledgeChecks(
        [KnowledgeCheck(id="unsure", reasons=frozenset({"unsure_bad"}), run=unsure)],
        max_concurrency=2,  # one scheduled slot, so one entry at a time
    )
    # One producer for every pass, as a worker keeps it.
    maintenance = _pass(knowledge, notices, checks, pass_deadline_seconds=0.3)
    first = await maintenance.run()
    assert first.incomplete == ("cayu.knowledge-checks",)
    assert ran == order[:3]
    ran.clear()
    # It goes on to the end; having skipped the top, it is incomplete too.
    second = await maintenance.run()
    assert ran == order[3:] and second.incomplete == ("cayu.knowledge-checks",)
    ran.clear()
    await maintenance.run()
    assert ran == order[:3]


async def test_a_check_with_no_time_left_to_start_leaves_the_pass_incomplete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    knowledge, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    for index in range(2):
        await knowledge.create_entry(_entry(f"e{index}", f"{index:04d}"), access_scope=SCOPE)
    order = await _list_order(knowledge)
    clock = _clocked(monkeypatch)
    ran: list[str] = []

    async def slow_first(subject):
        ran.append(subject.entry.id)
        if subject.entry.id == order[0]:
            clock[0] += 0.17  # too little left to start the next check
        return KnowledgeCheckVerdict.cannot_tell()

    checks = KnowledgeChecks(
        [KnowledgeCheck(id="unsure", reasons=frozenset({"unsure_bad"}), run=slow_first)],
        max_concurrency=2,
    )
    maintenance = _pass(knowledge, notices, checks, pass_deadline_seconds=0.2)
    first = await maintenance.run()
    assert ran == order[:1] and first.incomplete == ("cayu.knowledge-checks",)
    ran.clear()
    # The next pass starts with the entry that had no time, not the slow one again.
    await maintenance.run()
    assert ran == order[1:]


async def test_a_check_that_ends_near_the_deadline_still_completes_the_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    knowledge, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    await knowledge.create_entry(_entry("e0", "0000"), access_scope=SCOPE)
    await raise_knowledge_flag(
        notices, KnowledgeRevisionRef(entry_id="e0", revision=1), "slow_bad", "Earlier"
    )
    clock = _clocked(monkeypatch)

    async def slow(_subject):
        clock[0] += 0.98  # started at once, ends with less than the floor left
        return KnowledgeCheckVerdict.still_correct()

    checks = KnowledgeChecks([KnowledgeCheck(id="slow", reasons=frozenset({"slow_bad"}), run=slow)])
    result = await _pass(knowledge, notices, checks, pass_deadline_seconds=1.0).run()
    # The deadline bounds when checks start, so a check that ran to the end counts.
    assert result.incomplete == ()
    assert [flag.ref.entry_id for flag in result.resolved] == ["e0"]


async def test_a_check_at_use_inside_a_pass_doesnt_count_against_it() -> None:
    from dataclasses import replace

    knowledge, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    await knowledge.create_entry(_entry("e0", "0000"), access_scope=SCOPE)
    await raise_knowledge_flag(
        notices, KnowledgeRevisionRef(entry_id="e0", revision=1), "pass_bad", "Earlier"
    )

    async def correct(_subject):
        return KnowledgeCheckVerdict.still_correct()

    other = KnowledgeChecks(
        [KnowledgeCheck(id="at-use", reasons=frozenset({"use_bad"}), run=correct)]
    )

    async def recheck(subject):
        # As an agent recheck's own search would: a check at use, on an entry the pass
        # never started, that gets no slot before its deadline.
        shown = replace(
            subject,
            entry=subject.entry.model_copy(update={"id": "shown-to-the-agent"}),
            trigger="at_use",
        )
        loop = asyncio.get_running_loop()
        [verdict] = await knowledge_checks_module._run_group(
            other, other.checks, shown, reader=None, deadline=loop.time() - 100
        )
        assert verdict.outcome == "cannot_tell"
        return KnowledgeCheckVerdict.still_correct()

    checks = KnowledgeChecks(
        [KnowledgeCheck(id="pass", reasons=frozenset({"pass_bad"}), run=recheck)]
    )
    result = await _pass(knowledge, notices, checks).run()
    assert result.incomplete == ()
    assert [flag.ref.entry_id for flag in result.resolved] == ["e0"]


async def test_an_entry_whose_checks_cant_all_get_a_slot_doesnt_hold_the_rest_back() -> None:
    knowledge, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    for index in range(3):
        await knowledge.create_entry(_entry(f"e{index}", f"{index:04d}"), access_scope=SCOPE)
    order = await _list_order(knowledge)
    slow_on: list[str] = []

    async def slow(subject):
        slow_on.append(subject.entry.id)
        await asyncio.sleep(0.25)
        return KnowledgeCheckVerdict.cannot_tell()

    async def fast(_subject):
        return KnowledgeCheckVerdict.cannot_tell()

    checks = KnowledgeChecks(
        [
            KnowledgeCheck(id=run.__name__, reasons=frozenset({f"{run.__name__}_bad"}), run=run)
            for run in (slow, fast)
        ],
        max_concurrency=2,
    )
    maintenance = _pass(knowledge, notices, checks, pass_deadline_seconds=0.2)
    for _ in range(3):
        assert (await maintenance.run()).incomplete == ("cayu.knowledge-checks",)
    # Each pass goes on past the entry whose second check got no slot.
    assert set(slow_on) == set(order)


async def test_a_pass_cut_short_in_exempt_rows_goes_on_past_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    knowledge, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    # Created last, so listed first: four exempt rows ahead of two the check judges.
    for name in ("n0", "n1", "x0", "x1", "x2", "x3"):
        await knowledge.create_entry(_entry(name, "0001"), access_scope=SCOPE)
    monkeypatch.setattr(flag_maintenance_module, "MAX_TEXT_PAGE_ROWS", 2)
    clock = _clocked(monkeypatch)
    list_entries = knowledge.list_entries

    async def slow_listing(query, **options):
        clock[0] += 0.2  # only reading the list takes time
        return await list_entries(query, **options)

    monkeypatch.setattr(knowledge, "list_entries", slow_listing)
    ran: list[str] = []

    async def correct(subject):
        ran.append(subject.entry.id)
        return KnowledgeCheckVerdict.still_correct()

    checks = KnowledgeChecks(
        [KnowledgeCheck(id="rows", reasons=frozenset({"rows_bad"}), run=correct)],
        exempt=lambda entry: entry.id.startswith("x"),
    )
    maintenance = _pass(knowledge, notices, checks, pass_deadline_seconds=0.3)
    first = await maintenance.run()
    assert ran == [] and first.incomplete == ("cayu.knowledge-checks",)
    await maintenance.run()
    assert sorted(ran) == ["n0", "n1"]


async def test_max_entries_may_be_left_out_or_none() -> None:
    knowledge, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    await _seed(knowledge)
    catalog = Catalog({"products/4411", "products/5000"})
    result = await _pass(knowledge, notices, catalog.checks(), max_entries=None).run()
    assert catalog.calls == 2 and result.incomplete == ()
