"""search_knowledge and read_knowledge tell the model when a revision carries an open flag."""

from __future__ import annotations

import asyncio

from cayu.knowledge.flags import list_knowledge_flags, raise_knowledge_flag
from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.notices import InMemoryNoticeStore
from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest
from cayu.storage.memory import InMemoryKnowledgeStore, KnowledgeAccessScope
from cayu.tools.base import ToolContext
from cayu.tools.knowledge import KNOWLEDGE_FLAG_NOTE, ReadKnowledgeTool, SearchKnowledgeTool

_SCOPE = KnowledgeAccessScope.privileged()


async def _store() -> InMemoryKnowledgeStore:
    store = InMemoryKnowledgeStore(access_scope=_SCOPE)
    indexer = KnowledgeIndexer(store)
    await indexer.index_text(
        KnowledgeIndexRequest(entry_id="returns", text="Returns of SKU 4411 take 30 days.")
    )
    await indexer.index_text(
        KnowledgeIndexRequest(entry_id="shipping", text="Returns ship back free.")
    )
    return store


async def _flagged(revision: int = 1) -> InMemoryNoticeStore:
    notices = InMemoryNoticeStore()
    await raise_knowledge_flag(
        notices,
        KnowledgeRevisionRef(entry_id="returns", revision=revision),
        "sku_discontinued",
        "Names a discontinued product",
        text="SKU 4411 is no longer sold.",
    )
    return notices


def test_search_marks_flagged_hits_and_tells_the_model_to_check_them() -> None:
    async def run():
        store, notices = await _store(), await _flagged()
        ctx = ToolContext(session_id="session_1", knowledge_store=store)
        flagged = await SearchKnowledgeTool(flags=notices).run(ctx, {"query": "returns"})
        plain = await SearchKnowledgeTool().run(ctx, {"query": "returns"})
        return flagged, plain

    flagged, plain = asyncio.run(run())
    assert (
        "May be out of date: Names a discontinued product SKU 4411 is no longer sold."
        in flagged.content
    )
    assert flagged.content.endswith(KNOWLEDGE_FLAG_NOTE)
    hits = {hit["entry_id"]: hit["flags"] for hit in flagged.structured["hits"]}
    assert hits == {
        "returns": [
            {
                "reason": "sku_discontinued",
                "title": "Names a discontinued product",
                "text": "SKU 4411 is no longer sold.",
            }
        ],
        "shipping": [],
    }
    # Without a notice store nothing changes.
    assert "May be out of date" not in plain.content
    assert all("flags" not in hit for hit in plain.structured["hits"])


def test_a_confirmed_or_older_revision_flag_does_not_mark_a_hit() -> None:
    async def run():
        store, notices = await _store(), await _flagged(revision=7)
        confirmed = await _flagged()
        [flag] = await list_knowledge_flags(confirmed)
        await confirmed.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="ada")
        ctx = ToolContext(session_id="session_1", knowledge_store=store)
        return (
            await SearchKnowledgeTool(flags=notices).run(ctx, {"query": "returns"}),
            await SearchKnowledgeTool(flags=confirmed).run(ctx, {"query": "returns"}),
        )

    for result in asyncio.run(run()):
        assert "May be out of date" not in result.content
        assert all(hit["flags"] == [] for hit in result.structured["hits"])


def test_read_says_the_revision_may_be_out_of_date() -> None:
    async def run():
        store, notices = await _store(), await _flagged()
        ctx = ToolContext(session_id="session_1", knowledge_store=store)
        return (
            await ReadKnowledgeTool(flags=notices).run(ctx, {"entry_id": "returns"}),
            await ReadKnowledgeTool(flags=notices).run(ctx, {"entry_id": "shipping"}),
        )

    flagged, clean = asyncio.run(run())
    assert flagged.content.startswith("May be out of date: Names a discontinued product")
    assert KNOWLEDGE_FLAG_NOTE in flagged.content and "30 days" in flagged.content
    assert [f["reason"] for f in flagged.structured["flags"]] == ["sku_discontinued"]
    assert clean.structured["flags"] == [] and "May be out of date" not in clean.content


def test_flags_change_the_tools_execution_identity_only_when_configured() -> None:
    notices = InMemoryNoticeStore()
    assert "knowledge_flags" not in SearchKnowledgeTool()._execution_profile_material()
    assert (
        SearchKnowledgeTool(flags=notices)._execution_profile_material()["knowledge_flags"] is True
    )
    assert ReadKnowledgeTool()._execution_profile_material() == {}
    assert ReadKnowledgeTool(flags=notices)._execution_profile_material() == {
        "knowledge_flags": True
    }


def test_a_long_non_ascii_entry_id_reads_and_searches_with_flags() -> None:
    entry_id = "退货政策" * 15  # 180 UTF-8 bytes, a valid entry id

    async def run():
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        await KnowledgeIndexer(store).index_text(
            KnowledgeIndexRequest(entry_id=entry_id, text="Returns take 30 days.")
        )
        notices = InMemoryNoticeStore()
        await raise_knowledge_flag(
            notices, KnowledgeRevisionRef(entry_id=entry_id, revision=1), "old", "Old policy"
        )
        ctx = ToolContext(session_id="session_1", knowledge_store=store)
        return (
            await SearchKnowledgeTool(flags=notices).run(ctx, {"query": "returns"}),
            await ReadKnowledgeTool(flags=notices).run(ctx, {"entry_id": entry_id}),
        )

    search, read = asyncio.run(run())
    assert [f["title"] for f in search.structured["hits"][0]["flags"]] == ["Old policy"]
    assert [f["title"] for f in read.structured["flags"]] == ["Old policy"]
