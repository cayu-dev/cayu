"""An application's rule that knowledge says what it rests on, on every write path, and the
"Not recheckable" mark on every read path."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest

from cayu.knowledge.at_use import (
    KNOWLEDGE_UNCHECKED_LINE,
    KNOWLEDGE_UNRECHECKABLE_NOTE,
    KNOWLEDGE_WITHHELD_LINE,
    KnowledgeUseNotes,
)
from cayu.knowledge.publication_contracts import prepare_knowledge_publication
from cayu.knowledge.records import (
    KNOWLEDGE_BASIS_REQUIRED_NOTE,
    KnowledgeBasisItem,
    KnowledgeBasisRequired,
    KnowledgeBasisRequirement,
    KnowledgeChunk,
    KnowledgeEntry,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest
from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore
from cayu.storage.memory import InMemoryKnowledgeStore
from cayu.tools.base import ToolContext
from cayu.tools.knowledge import (
    ListKnowledgeTool,
    ReadKnowledgeTool,
    RememberKnowledgeTool,
    SearchKnowledgeTool,
)
from cayu.tools.knowledge_lookup import FindKnowledgeTool

_SCOPE = KnowledgeAccessScope.privileged()
_AT = datetime(2026, 3, 1, tzinfo=UTC)
_REQUIRED = KnowledgeBasisRequirement(exempt_kinds=("preference",))
_BASIS = [KnowledgeBasisItem(kind="reference_row", reference="prices/standard", observed_at=_AT)]


def _entry(entry_id: str, text: str, **fields) -> KnowledgeEntry:
    return KnowledgeEntry(id=entry_id, text=text, created_at=_AT, updated_at=_AT, **fields)


def _open(backend: str, tmp_path, request, requirement: KnowledgeBasisRequirement | None):
    if backend == "memory":
        raise AssertionError("memory stores share nothing; seed them instead")
    if backend == "sqlite":
        return SQLiteKnowledgeStore(
            tmp_path / "knowledge.db", access_scope=_SCOPE, basis_requirement=requirement
        )
    from cayu.storage.knowledge_postgres import PostgresKnowledgeStore
    from cayu.storage.migrations import SchemaMode

    return PostgresKnowledgeStore(
        request.getfixturevalue("postgres_dsn"),
        schema_mode=SchemaMode.CREATE,
        access_scope=_SCOPE,
        basis_requirement=requirement,
    )


async def _close(*stores) -> None:
    for store in stores:
        close = getattr(store, "close", None)
        if close is not None:
            await close()


async def _exercise(store) -> None:
    """Every store write path under the rule, with one entry kept before it (``legacy``)."""

    # A new entry with nothing it rests on is refused, saying what a basis is.
    with pytest.raises(KnowledgeBasisRequired) as refused:
        await store.create_entry(_entry("bare", "The standard plan costs 20 a month."))
    assert KNOWLEDGE_BASIS_REQUIRED_NOTE in str(refused.value)
    assert "\n" not in str(refused.value)
    # So is a proposal: it is refused when proposed, not when someone keeps it.
    with pytest.raises(KnowledgeBasisRequired):
        await store.create_entry(_entry("proposal", "Maybe 25.", status=KnowledgeStatus.PENDING))
    # The owned publication path refuses the same way and writes nothing.
    bare = _entry("published", "The premium plan costs 50 a month.")
    chunk = KnowledgeChunk(
        id="published:r1:0", entry_id="published", entry_revision=1, chunk_index=0, text=bare.text
    )
    _, entry, chunks, _, _ = prepare_knowledge_publication(
        bare, [chunk], operation_id="op-bare", expected_revision=None
    )
    with pytest.raises(KnowledgeBasisRequired):
        await store.publish_entry_revision(
            entry, chunks, operation_id="op-bare", expected_revision=None
        )
    assert await store.get_entry("published") is None
    assert await store.load_entry_publication_receipt("op-bare") is None

    # With a basis, or of an exempt kind, it is written.
    kept = await store.create_entry(
        _entry("priced", "The standard plan costs 20 a month.", basis=_BASIS)
    )
    await store.create_entry(_entry("likes", "Prefers short answers.", kind="preference"))
    # An edit that keeps the basis is fine; one that drops it is refused.
    await store.append_entry_revision(
        kept.model_copy(update={"revision": 2, "text": "The standard plan costs 22 a month."}),
        expected_revision=1,
    )
    with pytest.raises(KnowledgeBasisRequired):
        await store.append_entry_revision(
            kept.model_copy(update={"revision": 3, "basis": []}), expected_revision=2
        )

    # The entry kept before the rule, with no basis, still reads, edits and archives.
    legacy = await store.get_entry("legacy")
    assert legacy is not None and not legacy.basis
    edited = await store.append_entry_revision(
        legacy.model_copy(update={"revision": 2, "text": "Old fact, reworded."}),
        expected_revision=1,
    )
    archived = await store.transition_entry_status(
        "legacy",
        expected_revision=edited.revision,
        from_status=KnowledgeStatus.ACTIVE,
        to_status=KnowledgeStatus.ARCHIVED,
    )
    assert archived.status is KnowledgeStatus.ARCHIVED


def test_memory_store_requires_a_basis_on_every_write_path() -> None:
    async def run() -> None:
        store = InMemoryKnowledgeStore(
            [_entry("legacy", "Old fact.")], access_scope=_SCOPE, basis_requirement=_REQUIRED
        )
        assert store.basis_requirement == _REQUIRED
        await _exercise(store)

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_durable_stores_require_a_basis_and_keep_older_entries_usable(
    backend, tmp_path, request
) -> None:
    async def run() -> None:
        before = _open(backend, tmp_path, request, None)
        try:
            await before.create_entry(_entry("legacy", "Old fact."))
        finally:
            await _close(before)
        store = _open(backend, tmp_path, request, _REQUIRED)
        try:
            await _exercise(store)
        finally:
            await _close(store)

    asyncio.run(run())


def test_without_a_requirement_nothing_changes() -> None:
    async def run() -> None:
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        assert store.basis_requirement is None
        await store.create_entry(_entry("bare", "A fact with nothing behind it."))
        result = await KnowledgeIndexer(store).index_text(
            KnowledgeIndexRequest(entry_id="indexed", text="Another one.")
        )
        assert result.written

    asyncio.run(run())


def test_the_indexer_honours_the_store_requirement() -> None:
    async def run() -> None:
        store = InMemoryKnowledgeStore(access_scope=_SCOPE, basis_requirement=_REQUIRED)
        indexer = KnowledgeIndexer(store)
        with pytest.raises(KnowledgeBasisRequired):
            await indexer.index_text(KnowledgeIndexRequest(entry_id="bare", text="No basis."))
        written = await indexer.index_text(
            KnowledgeIndexRequest(entry_id="based", text="Has one.", basis=_BASIS)
        )
        assert written.written

    asyncio.run(run())


def _context(store) -> ToolContext:
    return ToolContext(
        session_id="session_1",
        agent_name="assistant",
        environment_name="local",
        workspace_id="workspace_1",
        knowledge_store=store,
    )


def test_remember_knowledge_answers_to_the_store_requirement() -> None:
    async def run():
        store = InMemoryKnowledgeStore(
            [_entry("legacy", "Refunds settle in five business days.")],
            access_scope=_SCOPE,
            basis_requirement=_REQUIRED,
        )
        tool = RememberKnowledgeTool()
        refused = await tool.run(_context(store), {"text": "Shipping is free over 50."})
        accepted = await tool.run(
            _context(store),
            {
                "text": "Shipping is free over 50.",
                "basis": [{"kind": "document", "reference": "https://example.com/shipping"}],
            },
        )
        # Corroborating an entry kept before the rule writes no new note.
        corroborated = await RememberKnowledgeTool(policy={"corroborate_kept": True}).run(
            _context(store),
            {"text": "Refunds settle in five business days.", "same_as": "legacy"},
        )
        return refused, accepted, corroborated

    refused, accepted, corroborated = asyncio.run(run())
    assert refused.is_error
    assert refused.structured is not None
    assert refused.structured["outcome"] == "basis_required"
    assert KNOWLEDGE_BASIS_REQUIRED_NOTE in refused.content
    assert not accepted.is_error, accepted.content
    assert not corroborated.is_error, corroborated.content


def test_application_stores_carry_the_requirement_to_every_scoped_store(tmp_path) -> None:
    from cayu.storage.application import open_application_stores

    async def run() -> None:
        stores = open_application_stores(
            None,
            sqlite_path=tmp_path / "app.db",
            knowledge_scope=_SCOPE,
            knowledge_basis_requirement=_REQUIRED,
        )
        try:
            assert stores.knowledge_store is not None
            assert stores.knowledge_store.basis_requirement == _REQUIRED
            scoped = stores.knowledge_store_for(KnowledgeAccessScope.for_namespace("other"))
            assert scoped.basis_requirement == _REQUIRED
        finally:
            await stores.close()

    asyncio.run(run())


def test_requirement_validates_its_kinds() -> None:
    assert KnowledgeBasisRequirement(exempt_kinds=["a", "a"]).exempt_kinds == ("a",)
    with pytest.raises(ValueError):
        KnowledgeBasisRequirement(exempt_kinds="preference")
    with pytest.raises(TypeError):
        InMemoryKnowledgeStore(basis_requirement={"exempt_kinds": []})  # type: ignore[arg-type]


# --- "Not recheckable" on every read path -------------------------------------------------


async def _two_entries() -> InMemoryKnowledgeStore:
    store = InMemoryKnowledgeStore(access_scope=_SCOPE)
    await store.create_entry(_entry("checked", "Refunds settle in five days.", basis=_BASIS))
    await store.create_entry(_entry("unchecked", "Refunds need a receipt."))
    return store


def test_list_and_find_mark_unrecheckable_entries_only_when_asked() -> None:
    async def run():
        store = await _two_entries()
        listed = [
            await ListKnowledgeTool(mark_unrecheckable=marked).run(_context(store), {})
            for marked in (False, True)
        ]
        found = [
            await FindKnowledgeTool(mark_unrecheckable=marked).run(
                _context(store), {"text": "Refunds need a receipt."}
            )
            for marked in (False, True)
        ]
        return listed, found

    (plain_list, marked_list), (plain_find, marked_find) = asyncio.run(run())
    for plain in (plain_list, plain_find):
        assert KNOWLEDGE_UNRECHECKABLE_NOTE not in plain.content
    assert all("recheckable" not in row for row in plain_list.structured["entries"])
    assert all("recheckable" not in row for row in plain_find.structured["matches"])
    assert {row["entry_id"]: row["recheckable"] for row in marked_list.structured["entries"]} == {
        "checked": True,
        "unchecked": False,
    }
    assert marked_list.content.count(KNOWLEDGE_UNRECHECKABLE_NOTE) == 1
    marks = {row["entry_id"]: row.get("recheckable") for row in marked_find.structured["matches"]}
    assert marks["unchecked"] is False
    assert KNOWLEDGE_UNRECHECKABLE_NOTE in marked_find.content


def test_search_and_read_mark_each_entry_once_beside_it() -> None:
    async def run():
        store = await _two_entries()
        searched = await SearchKnowledgeTool(mark_unrecheckable=True).run(
            _context(store), {"query": "refunds"}
        )
        read = await ReadKnowledgeTool(mark_unrecheckable=True).run(
            _context(store), {"entry_id": "unchecked"}
        )
        return searched, read

    searched, read = asyncio.run(run())
    assert searched.content.count(KNOWLEDGE_UNRECHECKABLE_NOTE) == 1
    lines = searched.content.splitlines()
    marked_at = lines.index(KNOWLEDGE_UNRECHECKABLE_NOTE)
    assert "entry_id='unchecked'" in lines[marked_at - 1]
    assert read.content.count(KNOWLEDGE_UNRECHECKABLE_NOTE) == 1
    assert read.structured["validity"]["recheckable"] is False


def test_one_mark_per_revision_withheld_then_not_checked_then_not_recheckable() -> None:
    ref = KnowledgeRevisionRef(entry_id="unchecked", revision=1)
    bare = _entry("unchecked", "Refunds need a receipt.")
    marked = KnowledgeUseNotes().marking_unrecheckable([bare])
    assert marked.check_lines(ref) == [KNOWLEDGE_UNRECHECKABLE_NOTE]
    assert marked.note is None and marked.marked
    # A check that couldn't finish says so; "Not recheckable" would claim nothing can check it.
    unchecked = KnowledgeUseNotes(unchecked=frozenset({ref})).marking_unrecheckable([bare])
    assert unchecked.check_lines(ref) == [KNOWLEDGE_UNCHECKED_LINE]
    withheld = KnowledgeUseNotes(withheld=frozenset({ref})).marking_unrecheckable([bare])
    assert withheld.check_lines(ref) == [KNOWLEDGE_WITHHELD_LINE]
    assert not withheld.withheld_only().unrecheckable
    # An entry with a basis is never marked.
    based = _entry("unchecked", "Refunds need a receipt.", basis=_BASIS)
    assert KnowledgeUseNotes().marking_unrecheckable([based]) == KnowledgeUseNotes()
