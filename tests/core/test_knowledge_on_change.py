"""The application says a source changed, and only the entries resting on it are rechecked."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from cayu.knowledge.checks import (
    KnowledgeCheck,
    KnowledgeChecks,
    KnowledgeCheckSubject,
    KnowledgeCheckVerdict,
)
from cayu.knowledge.flags import list_knowledge_flags
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.on_change import recheck_knowledge_on_change
from cayu.knowledge.records import (
    KNOWLEDGE_CHECKS_CONFIRMER,
    KnowledgeActorType,
    KnowledgeBasisItem,
    KnowledgeConfirmer,
    KnowledgeEntry,
    KnowledgeStatus,
)
from cayu.knowledge.search import KnowledgeListQuery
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
NAMESPACE = "pricing"
PRICES = "prices/2026-12"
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


def _entry(entry_id: str, *basis: tuple[str, str], namespace: str = NAMESPACE) -> KnowledgeEntry:
    now = datetime.now(UTC)
    return KnowledgeEntry(
        id=entry_id,
        text=f"Knowledge about {entry_id}",
        namespace=namespace,
        created_at=now,
        updated_at=now,
        basis=[
            KnowledgeBasisItem(
                kind=kind, reference=reference, fingerprint="v1", observed_at=_OBSERVED
            )
            for kind, reference in basis
        ],
    )


class PriceList:
    """The application's check: an entry still holds while every price row it names is
    in the current list."""

    def __init__(self, rows: set[str]) -> None:
        self.rows = rows
        self.seen: list[str] = []

    async def __call__(self, subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        assert subject.trigger == "on_change"
        self.seen.append(subject.entry.id)
        missing = [
            item.reference
            for item in subject.validity.basis
            if item.kind == "price_row" and item.reference not in self.rows
        ]
        if missing:
            return KnowledgeCheckVerdict.wrong(
                "price_row_removed",
                KnowledgeContradictionEvidence(
                    source="price-list", summary=f"{missing[0]} is no longer listed."
                ),
            )
        return KnowledgeCheckVerdict.still_correct()

    def checks(self, **options: Any) -> KnowledgeChecks:
        return KnowledgeChecks(
            [KnowledgeCheck(id="price-rows", reasons=frozenset({"price_row_removed"}), run=self)],
            **options,
        )


async def _recheck(knowledge, notices, checks, **options: Any):
    options.setdefault("kind", "price_list")
    options.setdefault("reference", PRICES)
    options.setdefault("deadline_seconds", 30)
    return await recheck_knowledge_on_change(
        checks,
        knowledge,
        notices,
        access_scope=SCOPE,
        namespace=NAMESPACE,
        **options,
    )


async def test_only_the_entries_resting_on_the_changed_source_are_rechecked(stores) -> None:
    knowledge, notices = stores
    for entry in (
        _entry("tea-price", ("price_list", PRICES), ("price_row", "tea")),
        _entry("coffee-price", ("price_list", PRICES), ("price_row", "coffee")),
        _entry("last-month", ("price_list", "prices/2026-11"), ("price_row", "tea")),
        _entry("same-name-other-kind", ("file", PRICES)),
        _entry("no-basis"),
        _entry("elsewhere", ("price_list", PRICES), namespace="other"),
    ):
        await knowledge.create_entry(entry, access_scope=SCOPE)
    # Confirmed just now: a change is rechecked whatever the freshness window says.
    await knowledge.confirm_entry("tea-price", expected_revision=1, access_scope=SCOPE)
    prices = PriceList({"tea"})

    report = await _recheck(knowledge, notices, prices.checks(), fingerprint="etag-2")

    assert sorted(prices.seen) == ["coffee-price", "tea-price"]
    assert (report.resting, report.checked, report.confirmed, report.flagged) == (2, 2, 1, 1)
    assert report.complete and report.not_reached == 0 and report.resume_after is None
    [flag] = await list_knowledge_flags(notices)
    assert (flag.ref.entry_id, flag.reason) == ("coffee-price", "price_row_removed")
    confirmation = await knowledge.read_confirmation("tea-price", access_scope=SCOPE)
    fingerprints = {item.reference: item.fingerprint for item in confirmation.basis}
    # The reported fingerprint is recorded for the item that changed, and only that one.
    assert fingerprints == {PRICES: "etag-2", "tea": "v1"}
    # The checks that ran on the change confirmed it, not whoever confirmed it before.
    assert confirmation.confirmed_by == KnowledgeConfirmer(
        type=KnowledgeActorType.SYSTEM, identity=KNOWLEDGE_CHECKS_CONFIRMER, checks=["price-rows"]
    )
    for untouched in ("last-month", "same-name-other-kind", "no-basis", "elsewhere"):
        assert await knowledge.read_confirmation(untouched, access_scope=SCOPE) is None

    # The same change reported again: the confirmed entry is already current.
    again = await _recheck(knowledge, notices, prices.checks(), fingerprint="etag-2")
    assert (again.already_current, again.flagged, again.checked) == (1, 1, 1)
    assert sorted(prices.seen) == ["coffee-price", "coffee-price", "tea-price"]
    [same] = await list_knowledge_flags(notices)
    assert same.notice.occurrence == 1


async def test_a_persons_still_correct_counts_as_the_check_saying_so(stores) -> None:
    knowledge, notices = stores
    await knowledge.create_entry(
        _entry("coffee-price", ("price_list", PRICES), ("price_row", "coffee")),
        access_scope=SCOPE,
    )
    prices = PriceList(set())
    await _recheck(knowledge, notices, prices.checks())
    [flag] = await list_knowledge_flags(notices)
    await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="reviewer")
    report = await _recheck(knowledge, notices, prices.checks())
    assert (report.confirmed, report.flagged) == (1, 0)


async def test_with_no_check_registered_nothing_is_read() -> None:
    class Unreadable(InMemoryKnowledgeStore):
        async def list_entries(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("read without a check")

    report = await _recheck(Unreadable(), InMemoryNoticeStore(), KnowledgeChecks())
    assert report.checks_registered is False and report.resting is None
    assert report.as_dict()["checked"] == 0


async def test_cannot_tell_exempt_and_unknown_sources_are_reported() -> None:
    knowledge, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    for entry_id in ("a", "b", "skip-me"):
        await knowledge.create_entry(_entry(entry_id, ("price_list", PRICES)), access_scope=SCOPE)

    async def unsure(subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        return KnowledgeCheckVerdict.cannot_tell()

    checks = KnowledgeChecks(
        [KnowledgeCheck(id="unsure", reasons=frozenset({"unsure"}), run=unsure)],
        exempt=lambda entry: entry.id == "skip-me",
    )
    report = await _recheck(knowledge, notices, checks)
    assert (report.resting, report.cannot_tell, report.skipped, report.confirmed) == (3, 2, 1, 0)
    nothing = await _recheck(knowledge, notices, checks, reference="prices/1999-01")
    assert (nothing.resting, nothing.checked, nothing.complete) == (0, 0, True)


async def test_an_entry_archived_before_its_verdict_is_not_flagged() -> None:
    knowledge, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    entry = _entry("coffee-price", ("price_list", PRICES), ("price_row", "coffee"))
    await knowledge.create_entry(entry, access_scope=SCOPE)
    prices = PriceList(set())

    async def archived_meanwhile(subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        await knowledge.transition_entry_status(
            "coffee-price",
            expected_revision=1,
            access_scope=SCOPE,
            from_status=KnowledgeStatus.ACTIVE,
            to_status=KnowledgeStatus.ARCHIVED,
        )
        return await prices(subject)

    checks = KnowledgeChecks(
        [
            KnowledgeCheck(
                id="price-rows", reasons=frozenset({"price_row_removed"}), run=archived_meanwhile
            )
        ]
    )
    report = await _recheck(knowledge, notices, checks)
    assert (report.replaced, report.flagged) == (1, 0)
    assert await list_knowledge_flags(notices) == []


async def test_a_run_past_its_deadline_says_what_it_did_not_reach_and_resumes() -> None:
    knowledge, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    for index in range(5):
        await knowledge.create_entry(
            _entry(f"row-{index}", ("price_list", PRICES)), access_scope=SCOPE
        )
    started, release = asyncio.Event(), asyncio.Event()
    running: list[int] = []

    async def slow(subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        running.append(checks.health().scheduled_running)
        started.set()
        await release.wait()
        return KnowledgeCheckVerdict.still_correct()

    # Two slots: one is the scheduled share, the other stays free for checks at use.
    checks = KnowledgeChecks(
        [KnowledgeCheck(id="slow", reasons=frozenset({"slow"}), run=slow)], max_concurrency=2
    )
    run = asyncio.create_task(_recheck(knowledge, notices, checks, deadline_seconds=0.1))
    await started.wait()
    # The next entry waits for the first one's turn until the deadline has passed.
    await asyncio.sleep(0.2)
    assert checks.health().running == 1 and running == [1]
    release.set()
    first = await run
    assert (first.resting, first.confirmed, first.not_reached) == (5, 1, 4)
    assert not first.complete and first.resume_after is not None

    rest = await _recheck(knowledge, notices, checks, after=first.resume_after)
    assert (rest.resting, rest.confirmed, rest.complete) == (4, 4, True)


async def test_the_basis_filter_and_the_arguments_are_validated() -> None:
    with pytest.raises(ValueError, match="go together"):
        KnowledgeListQuery(basis_kind="price_list")
    with pytest.raises(ValueError):
        await _recheck(
            InMemoryKnowledgeStore(), InMemoryNoticeStore(), PriceList(set()).checks(), kind=" "
        )
    with pytest.raises(TypeError):
        await recheck_knowledge_on_change(  # type: ignore[call-arg]
            PriceList(set()).checks(),
            InMemoryKnowledgeStore(),
            InMemoryNoticeStore(),
            kind="price_list",
            reference=PRICES,
            access_scope=SCOPE,
        )


async def test_a_resumed_run_that_starts_nothing_keeps_its_position() -> None:
    knowledge, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    for index in range(3):
        await knowledge.create_entry(
            _entry(f"row-{index}", ("price_list", PRICES)), access_scope=SCOPE
        )
    checks = PriceList(set()).checks()
    first = await _recheck(knowledge, notices, checks)
    assert first.complete

    class SlowList(InMemoryKnowledgeStore):
        async def list_entries(self, *args: Any, **kwargs: Any) -> Any:
            await asyncio.sleep(0.2)
            return await knowledge.list_entries(*args, **kwargs)

        async def get_entry(self, *args: Any, **kwargs: Any) -> Any:
            return await knowledge.get_entry(*args, **kwargs)

    from cayu.knowledge.search import encode_knowledge_list_cursor

    listed = await knowledge.list_entries(
        KnowledgeListQuery(namespace=NAMESPACE, limit=1), access_scope=SCOPE
    )
    cursor = encode_knowledge_list_cursor(listed.entries[0].entry)
    # The page arrives after the deadline, so nothing is started.
    report = await _recheck(SlowList(), notices, checks, deadline_seconds=0.1, after=cursor)
    assert (report.checked, report.not_reached, report.complete) == (0, 2, False)
    assert report.resume_after == cursor
