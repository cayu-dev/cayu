"""A knowledge flag names the store its entry is in."""

from __future__ import annotations

import asyncio

import pytest

from cayu.knowledge.flag_maintenance import (
    KnowledgeFlagFinding,
    KnowledgeFlagMaintenance,
    KnowledgeFlagProducer,
    KnowledgeFlagScan,
)
from cayu.knowledge.flags import (
    current_knowledge_flags,
    knowledge_flag,
    knowledge_flag_key,
    knowledge_flag_store_id,
    list_knowledge_flags,
    parse_knowledge_flag_key,
    raise_knowledge_flag,
    resolve_knowledge_flag,
)
from cayu.knowledge.records import KnowledgeEntry, KnowledgeRevisionRef
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.notices import InMemoryNoticeStore
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore

REF = KnowledgeRevisionRef(entry_id="returns-policy", revision=3)
A = "a" * 32
B = "b" * 32
SCOPE = KnowledgeAccessScope.privileged()


def test_a_flag_key_names_its_store_and_an_older_key_names_none() -> None:
    named = knowledge_flag_key(REF, "sku_discontinued", A)
    assert named == "knowledge-flag:returns-policy@3:sku_discontinued/" + A
    assert parse_knowledge_flag_key(named) == (REF, "sku_discontinued")
    assert knowledge_flag_store_id(named) == A
    unnamed = knowledge_flag_key(REF, "sku_discontinued")
    assert parse_knowledge_flag_key(unnamed) == (REF, "sku_discontinued")
    assert knowledge_flag_store_id(unnamed) is None
    with pytest.raises(ValueError, match="store_id"):
        knowledge_flag_key(REF, "sku_discontinued", "not-a-store")


def test_readers_asked_about_a_store_get_its_flags_and_the_unnamed_ones() -> None:
    async def scenario():
        notices = InMemoryNoticeStore()
        await raise_knowledge_flag(notices, REF, "in_a", "In A", store_id=A)
        await raise_knowledge_flag(notices, REF, "in_b", "In B", store_id=B)
        await raise_knowledge_flag(notices, REF, "unnamed", "Before stores were named")
        from cayu.knowledge.flags import StoreFlags

        for_a = await StoreFlags(notices, A).current([REF])
        everywhere = await current_knowledge_flags(notices, [REF])
        listed = await StoreFlags(notices, B).listed(entry_ids=[REF.entry_id])
        return for_a, everywhere, listed

    for_a, everywhere, listed = asyncio.run(scenario())
    assert {(f.reason, f.store_id) for f in for_a[REF]} == {("in_a", A), ("unnamed", None)}
    assert {f.reason for f in everywhere[REF]} == {"in_a", "in_b", "unnamed"}
    assert {(f.reason, f.store_id) for f in listed} == {("in_b", B), ("unnamed", None)}


def test_an_unnamed_flag_a_person_answered_keeps_its_key_when_raised_again() -> None:
    async def scenario():
        notices = InMemoryNoticeStore()
        old = await raise_knowledge_flag(notices, REF, "sku_discontinued", "Discontinued")
        await notices.acknowledge_notice(old.notice.key, old.notice.occurrence, by="person")
        again = await raise_knowledge_flag(
            notices, REF, "sku_discontinued", "Discontinued", store_id=A
        )
        from cayu.knowledge.flags import StoreFlags

        flags = await StoreFlags(notices, A).current([REF], statuses=("open", "acknowledged"))
        resolved = await resolve_knowledge_flag(notices, REF, "sku_discontinued", store_id=A)
        return again, flags, resolved

    again, flags, resolved = asyncio.run(scenario())
    assert again.store_id is None and again.status == "acknowledged"
    assert [f.notice.key for f in flags[REF]] == [knowledge_flag_key(REF, "sku_discontinued")]
    assert resolved is not None and resolved.status == "resolved"


def test_a_flag_pass_raises_flags_naming_its_store_and_leaves_another_stores_alone() -> None:
    async def scenario():
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        await store.create_entry(KnowledgeEntry(id="mine", text="Returns ship within 30 days."))
        store_id = await store.read_store_identity()
        notices = InMemoryNoticeStore()
        # A flag on an entry of another store, which this store doesn't have.
        theirs = KnowledgeRevisionRef(entry_id="theirs", revision=1)
        await raise_knowledge_flag(notices, theirs, "stale", "Stale", store_id=B)
        mine = KnowledgeRevisionRef(entry_id="mine", revision=1)

        async def scan() -> KnowledgeFlagScan:
            return KnowledgeFlagScan(
                findings=(KnowledgeFlagFinding(ref=mine, reason="stale", title="Stale"),),
                complete=True,
            )

        producer = KnowledgeFlagProducer(
            id="stale", version="1", reasons=frozenset({"stale"}), scan=scan
        )
        result = await KnowledgeFlagMaintenance(
            store, notices, namespace="default", access_scope=SCOPE, producers=[producer]
        ).run()
        flags = await list_knowledge_flags(notices, statuses=("open", "resolved"))
        return store_id, result, flags

    store_id, result, flags = asyncio.run(scenario())
    [raised] = result.raised
    assert (raised.ref.entry_id, raised.store_id) == ("mine", store_id)
    assert result.resolved == ()
    other = next(flag for flag in flags if flag.ref.entry_id == "theirs")
    assert other.status == "open" and other.store_id == B


def test_a_notice_without_a_store_suffix_is_read_as_unnamed() -> None:
    async def scenario():
        notices = InMemoryNoticeStore()
        notice = await notices.raise_notice(knowledge_flag_key(REF, "stale"), "Stale")
        return knowledge_flag(notice)

    flag = asyncio.run(scenario())
    assert flag is not None and flag.store_id is None


# Two stores, A and B, sharing one notice store: each case a review found.


def test_a_flag_pass_that_cant_tell_its_store_refuses_rather_than_settling_another_stores() -> None:
    class Unreachable(InMemoryKnowledgeStore):
        async def read_store_identity(self) -> str:
            raise ConnectionError("the identity can't be read right now")

    async def scenario():
        notices = InMemoryNoticeStore()
        theirs = KnowledgeRevisionRef(entry_id="theirs", revision=1)
        await raise_knowledge_flag(notices, theirs, "stale", "Stale", store_id=B)

        async def scan() -> KnowledgeFlagScan:
            return KnowledgeFlagScan(findings=(), complete=True)

        producer = KnowledgeFlagProducer(
            id="stale", version="1", reasons=frozenset({"stale"}), scan=scan
        )
        maintenance = KnowledgeFlagMaintenance(
            Unreachable(access_scope=SCOPE),
            notices,
            namespace="default",
            access_scope=SCOPE,
            producers=[producer],
        )
        with pytest.raises(ConnectionError):
            await maintenance.run()
        [flag] = await list_knowledge_flags(notices)
        return flag

    assert asyncio.run(scenario()).status == "open"


def test_another_stores_answered_question_doesnt_stop_this_store_asking() -> None:
    from cayu.knowledge._cannot_tell_flags import RECHECK_CANNOT_TELL_REASON, may_ask
    from cayu.knowledge.flags import StoreFlags

    async def scenario():
        notices = InMemoryNoticeStore()
        asked = await raise_knowledge_flag(
            notices, REF, RECHECK_CANNOT_TELL_REASON, "Asked", store_id=B
        )
        await notices.acknowledge_notice(asked.notice.key, 1, by="person")
        theirs = await current_knowledge_flags(notices, [REF], statuses=("open", "acknowledged"))
        mine = StoreFlags(notices, A)
        return await may_ask(mine, REF, theirs[REF]), await may_ask(
            StoreFlags(notices, B), REF, None
        )

    assert asyncio.run(scenario()) == (True, False)


def test_a_question_settles_when_its_entry_changes_through_a_scoped_reader() -> None:
    from cayu.knowledge._cannot_tell_flags import (
        RECHECK_CANNOT_TELL_REASON,
        cannot_tell_settlement,
    )
    from cayu.knowledge.checks import scoped_knowledge_reader
    from cayu.knowledge.flags import StoreFlags

    async def scenario():
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        notices = InMemoryNoticeStore()
        reader = scoped_knowledge_reader(store, SCOPE)
        flags = await StoreFlags.of(notices, reader)
        await flags.raise_flag(REF, RECHECK_CANNOT_TELL_REASON, "Asked")
        settle = cannot_tell_settlement(notices)
        assert settle is not None
        await settle(REF, reader)
        [flag] = await list_knowledge_flags(notices, statuses=("open", "resolved"))
        return flag, await store.read_store_identity()

    flag, identity = asyncio.run(scenario())
    assert (flag.status, flag.store_id) == ("resolved", identity)


def test_another_stores_open_flag_doesnt_block_this_stores_edit() -> None:
    from cayu.knowledge._flag_settlement import revise_knowledge_entry

    async def scenario():
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        entry = await store.create_entry(KnowledgeEntry(id="returns-policy", text="30 days."))
        notices = InMemoryNoticeStore()
        on = KnowledgeRevisionRef(entry_id="returns-policy", revision=1)
        await raise_knowledge_flag(notices, on, "stale", "Stale", store_id=B)
        return await revise_knowledge_entry(
            store,
            entry,
            expected_revision=1,
            by="person",
            title="Returns window",
            notices=notices,
        )

    assert asyncio.run(scenario())["revision"] == 2


def test_the_latest_of_several_questions_holds_the_revision() -> None:
    from datetime import UTC, datetime, timedelta

    from cayu.knowledge._cannot_tell_flags import RECHECK_CANNOT_TELL_REASON
    from cayu.knowledge._review_wait import awaiting_review
    from cayu.knowledge.flags import KnowledgeFlag
    from cayu.notices import Notice

    now = datetime(2026, 1, 1, 12, tzinfo=UTC)

    def question(store_id, ago):
        at = now - ago
        notice = Notice(
            key=knowledge_flag_key(REF, RECHECK_CANNOT_TELL_REASON, store_id),
            occurrence=1,
            status="open",
            severity="warning",
            title="Asked",
            raised_at=at,
            updated_at=at,
        )
        return KnowledgeFlag(
            ref=REF, reason=RECHECK_CANNOT_TELL_REASON, notice=notice, store_id=store_id
        )

    class Checks:
        ask_wait = timedelta(hours=1)
        _review_key = b"k" * 32

        def now(self):
            return now

    # A asked five minutes ago, B two hours ago; key order puts B's last.
    flags = {REF: [question(A, timedelta(minutes=5)), question(B, timedelta(hours=2))]}
    assert REF in awaiting_review(Checks(), [flags])


def test_a_writer_that_only_writes_still_keeps_an_answered_unnamed_flag() -> None:
    from cayu.knowledge.flags import StoreFlags

    class Writer:
        def __init__(self, notices):
            self._notices = notices

        async def raise_notice(self, key, title, **options):
            return await self._notices.raise_notice(key, title, **options)

        async def resolve_notice(self, key, *, seen=None):
            return await self._notices.resolve_notice(key, seen=seen)

    async def scenario():
        notices = InMemoryNoticeStore()
        old = await raise_knowledge_flag(notices, REF, "stale", "Stale")
        await notices.acknowledge_notice(old.notice.key, 1, by="person")
        flags = StoreFlags(notices, A, writer=Writer(notices))
        return await flags.raise_flag(REF, "stale", "Stale")

    again = asyncio.run(scenario())
    assert (again.store_id, again.status) == (None, "acknowledged")


def test_resolving_by_store_reaches_a_live_unnamed_flag_past_a_resolved_named_one() -> None:
    from cayu.knowledge.flags import StoreFlags

    async def scenario():
        notices = InMemoryNoticeStore()
        flags = StoreFlags(notices, A)
        await flags.raise_flag(REF, "stale", "Stale")
        await flags.resolve(REF, "stale")
        # An older worker raises it again without a store.
        await raise_knowledge_flag(notices, REF, "stale", "Stale")
        resolved = await flags.resolve(REF, "stale")
        unnamed = await notices.get_notice(knowledge_flag_key(REF, "stale"))
        return resolved, unnamed

    resolved, unnamed = asyncio.run(scenario())
    assert resolved is not None and resolved.store_id is None
    assert unnamed is not None and unnamed.status == "resolved"


def test_a_store_without_an_identity_sees_only_flags_that_name_none() -> None:
    from cayu.knowledge.flags import StoreFlags

    async def scenario():
        notices = InMemoryNoticeStore()
        await raise_knowledge_flag(notices, REF, "theirs", "Theirs", store_id=B)
        await raise_knowledge_flag(notices, REF, "unnamed", "Unnamed")
        return await StoreFlags(notices, None).current([REF])

    found = asyncio.run(scenario())
    assert [flag.reason for flag in found[REF]] == ["unnamed"]


def test_a_store_that_cant_give_its_identity_at_use_reads_no_flags_rather_than_none() -> None:
    from cayu.knowledge.checks import (
        KnowledgeCheckBinding,
        KnowledgeChecks,
        check_knowledge_at_use,
    )

    class Unreachable:
        async def read_store_identity(self) -> str:
            raise ConnectionError("down for a moment")

    async def run() -> None:
        notices = InMemoryNoticeStore()
        await raise_knowledge_flag(notices, REF, "stale", "Stale", store_id=A)
        binding = KnowledgeCheckBinding(checks=KnowledgeChecks(), notices=notices)
        result = await check_knowledge_at_use(
            binding, [REF], knowledge=Unreachable(), session_id=None
        )
        # The flags couldn't be read: the use says so rather than reporting this store
        # as having none.
        assert result.flags_unread and not result.flags

    asyncio.run(run())
