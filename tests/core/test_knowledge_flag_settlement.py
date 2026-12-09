"""Confirming a flagged revision while others act on it: the rules routes and CLI share."""

from __future__ import annotations

import asyncio

import pytest

from cayu.knowledge._flag_settlement import (
    KnowledgeSettlementRefused,
    confirm_knowledge_entry,
    revise_knowledge_entry,
)
from cayu.knowledge.flags import current_knowledge_flags, knowledge_flag_key, raise_knowledge_flag
from cayu.knowledge.records import KnowledgeEntry, KnowledgeRevisionRef
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.notices import InMemoryNoticeStore
from cayu.storage.memory import InMemoryKnowledgeStore

SCOPE = KnowledgeAccessScope.privileged()
REF = KnowledgeRevisionRef(entry_id="returns", revision=1)


async def _seeded() -> tuple[InMemoryKnowledgeStore, InMemoryNoticeStore, KnowledgeEntry]:
    store = InMemoryKnowledgeStore(access_scope=SCOPE)
    notices = InMemoryNoticeStore()
    entry = await store.create_entry(KnowledgeEntry(id="returns", text="Returns within 30 days."))
    await raise_knowledge_flag(notices, REF, "sku_discontinued", "Names a retired product")
    return store, notices, entry


def _confirm(store, notices, entry, acknowledger=None, **kwargs):
    return confirm_knowledge_entry(
        store,
        notices,
        acknowledger or notices,
        entry,
        by="local:ada",
        expected_revision=entry.revision,
        access_scope=SCOPE,
        **kwargs,
    )


def test_a_flag_confirmed_by_someone_else_first_reads_as_theirs():
    async def scenario() -> None:
        store, notices, entry = await _seeded()
        (flag,) = (await current_knowledge_flags(notices, [REF]))[REF]
        await notices.acknowledge_notice(flag.notice.key, 1, by="local:grace")

        result = await _confirm(store, notices, entry)
        (row,) = result["flags"]
        assert (row["state"], row["confirmed_by"]) == ("confirmed", "local:grace")
        assert result["replayed"] is True
        # The confirmation of the revision is still recorded, in this person's call.
        assert (await store.read_confirmation("returns")) is not None

    asyncio.run(scenario())


def test_a_revision_replaced_after_it_was_read_is_refused_and_touches_no_flag():
    async def scenario() -> None:
        store, notices, seen = await _seeded()
        await revise_knowledge_entry(
            store,
            seen,
            text="Returns within 60 days.",
            expected_revision=1,
            by="local:grace",
            access_scope=SCOPE,
        )

        with pytest.raises(KnowledgeSettlementRefused) as refused:
            await _confirm(store, notices, seen)
        assert refused.value.kind == "conflict"
        assert (await store.read_confirmation("returns", revision=1)) is None
        assert (await current_knowledge_flags(notices, [REF]))[REF][0].status == "open"

    asyncio.run(scenario())


def test_a_flag_resolved_by_the_pass_while_confirming_reads_as_resolved():
    async def scenario() -> None:
        store, notices, entry = await _seeded()

        class PassResolvesFirst:
            async def acknowledge_notice(self, key, occurrence, *, by=None, reason=None):
                await notices.resolve_notice(key)
                return await notices.acknowledge_notice(key, occurrence, by=by, reason=reason)

        result = await _confirm(store, notices, entry, PassResolvesFirst())
        (row,) = result["flags"]
        assert row["state"] == "resolved"
        assert result["last_confirmed_at"] is not None

    asyncio.run(scenario())


def test_an_unflagged_entry_is_confirmed_and_a_named_missing_flag_is_refused():
    async def scenario() -> None:
        store, notices, entry = await _seeded()
        await notices.resolve_notice(knowledge_flag_key(REF, "sku_discontinued"))

        with pytest.raises(KnowledgeSettlementRefused) as refused:
            await _confirm(store, notices, entry, reasons=["unused"])
        assert refused.value.kind == "not_found"
        assert (await store.read_confirmation("returns")) is None

        result = await _confirm(store, notices, entry)
        assert (result["flags"], result["replayed"]) == ([], False)
        confirmation = await store.read_confirmation("returns")
        assert confirmation is not None
        assert result["last_confirmed_at"] == confirmation.confirmed_at.isoformat()

    asyncio.run(scenario())
