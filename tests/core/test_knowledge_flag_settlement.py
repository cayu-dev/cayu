"""Confirming a flagged revision while others act on it: the rules routes and CLI share."""

from __future__ import annotations

import asyncio
from typing import Any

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
from cayu.storage import SQLiteKnowledgeStore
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


def test_an_edit_changes_the_kind_and_metadata_keys_and_carries_the_rest_over():
    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        entry = await store.create_entry(
            KnowledgeEntry(
                id="returns",
                text="Returns within 30 days.",
                metadata={"team": "support", "owner": "billing", "session_id": "s1"},
            )
        )

        def edit(seen, expected_revision=None, **kwargs):
            return revise_knowledge_entry(
                store,
                seen,
                expected_revision=expected_revision or seen.revision,
                by="local:ada",
                access_scope=SCOPE,
                **kwargs,
            )

        change = {"kind": "policy", "metadata": {"recheck": "never", "owner": None}}
        result = await edit(entry, **change)
        assert (result["revision"], result["kind"], result["replayed"]) == (2, "policy", False)
        assert result["metadata"] == {"recheck": "never"}
        assert result["removed_metadata"] == ["owner"]
        current = await store.get_entry("returns")
        assert current is not None
        assert (current.kind, current.text) == ("policy", entry.text)
        assert {key: current.metadata.get(key) for key in ("team", "owner", "recheck")} == {
            "team": "support",
            "owner": None,
            "recheck": "never",
        }
        assert current.metadata["cayu:revision_edit"]["previous_revision"] == 1
        # The same edit again replays; it publishes nothing.
        assert (await edit(current, 1, **change))["replayed"] is True
        assert (await store.get_entry("returns")).revision == 2  # type: ignore[union-attr]

        for kwargs, kind in (
            ({}, "invalid"),
            ({"metadata": {"cayu:revision_edit": None}}, "invalid"),
            ({"metadata": {"cayu_curator": "x"}}, "invalid"),
            ({"metadata": {"session_id": "s2"}}, "invalid"),
            ({"metadata": {"score": float("nan")}}, "invalid"),
            ({"kind": "   "}, "invalid"),
            ({"kind": "faq"}, "conflict"),  # Revision 1, read before the edit above.
        ):
            with pytest.raises(KnowledgeSettlementRefused) as refused:
                await edit(current if kind == "invalid" else entry, **kwargs)
            assert refused.value.kind == kind, kwargs
        assert (await store.get_entry("returns")).revision == 2  # type: ignore[union-attr]

    asyncio.run(scenario())


def test_a_metadata_value_replays_only_as_the_same_json():
    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        entry = await store.create_entry(KnowledgeEntry(id="x", text="Some text."))

        def edit(seen, value):
            return revise_knowledge_entry(
                store,
                seen,
                expected_revision=1,
                by="p",
                metadata={"flag": value},
                access_scope=SCOPE,
            )

        assert (await edit(entry, True))["replayed"] is False
        current = await store.get_entry("x", access_scope=SCOPE)
        assert (await edit(current, True))["replayed"] is True
        # `1` isn't `true`: not this edit again, and the entry moved past revision 1.
        with pytest.raises(KnowledgeSettlementRefused) as refused:
            await edit(current, 1)
        assert refused.value.kind == "conflict"
        assert (await store.get_entry("x", access_scope=SCOPE)).metadata["flag"] is True  # type: ignore[union-attr]

    asyncio.run(scenario())


def test_an_edit_that_changes_nothing_succeeds_unchanged_and_publishes_nothing():
    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        entry = await store.create_entry(
            KnowledgeEntry(id="x", text="Some text.", title="T", metadata={"tier": 1})
        )
        unchanged: tuple[dict[str, Any], ...] = (
            {"text": "Some text."},
            {"title": "T"},
            {"kind": entry.kind},
            {"metadata": {"tier": 1.0}},
            {"metadata": {"absent": None}},
        )
        for kwargs in unchanged:
            result = await revise_knowledge_entry(
                store, entry, expected_revision=1, by="p", access_scope=SCOPE, **kwargs
            )
            assert (result["changed"], result["replayed"]) == (False, False), kwargs
            assert (result["revision"], result["previous_revision"]) == (1, 1), kwargs
        assert await store.get_entry("x", access_scope=SCOPE) == entry
        # `true` isn't `1`: that is a change.
        changed = await revise_knowledge_entry(
            store, entry, expected_revision=1, by="p", metadata={"tier": True}, access_scope=SCOPE
        )
        assert (changed["changed"], changed["revision"]) == (True, 2)

    asyncio.run(scenario())


def test_show_leaves_at_use_out_when_the_registry_runs_no_checks_there():
    from cayu.knowledge._flag_views import knowledge_check_standing
    from cayu.knowledge.checks import KnowledgeCheck, KnowledgeChecks, KnowledgeCheckVerdict
    from cayu.knowledge.records import current_knowledge_validity

    async def still_correct(subject):
        return KnowledgeCheckVerdict.still_correct()

    check = KnowledgeCheck(id="c", reasons=frozenset({"r"}), run=still_correct, without_basis=True)
    entry = KnowledgeEntry(id="e", text="Some text.")
    validity = current_knowledge_validity(entry)
    for at_use, triggers in (
        (True, ["at_use", "scheduled", "on_change"]),
        (False, ["scheduled", "on_change"]),
    ):
        standing = knowledge_check_standing(
            KnowledgeChecks([check], at_use=at_use), entry, validity
        )
        assert [row["triggers"] for row in standing["applying"]] == [triggers]


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def any_store(request, tmp_path):
    if request.param == "memory":
        store: Any = InMemoryKnowledgeStore(access_scope=SCOPE)
    elif request.param == "sqlite":
        store = SQLiteKnowledgeStore(tmp_path / "knowledge.db", access_scope=SCOPE)
    else:
        from cayu.storage import PostgresKnowledgeStore
        from cayu.storage import migrations as schema

        store = PostgresKnowledgeStore(
            request.getfixturevalue("postgres_test_dsn"),
            min_size=1,
            max_size=2,
            schema_mode=schema.SchemaMode.CREATE,
            access_scope=SCOPE,
        )
    yield store
    close = getattr(store, "close", None)
    if close is not None:
        await close()


@pytest.mark.anyio
async def test_an_edit_without_text_keeps_every_chunk_of_a_document_longer_than_its_text(
    any_store,
):
    from cayu.knowledge.search import KnowledgeQuery
    from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest

    # Over the indexer's default entry text bound (1 MiB): the stored text is a prefix, the
    # chunks hold the whole document, and they add up to more than one edit could read.
    paragraphs = [
        f"Paragraph {index} describes shipping rule {index} in some detail here."
        for index in range(17_000)
    ]
    document = "\n\n".join([*paragraphs, "The closing paragraph names zanzibarquill."])
    indexed = await KnowledgeIndexer(any_store, access_scope=SCOPE).index_text(
        KnowledgeIndexRequest(text=document, entry_id="manual")
    )
    assert indexed.entry_text_truncated
    assert sum(len(chunk.text.encode("utf-8")) for chunk in indexed.chunks) > 2**20

    async def material(revision: int) -> tuple:
        entry = await any_store.get_entry("manual", revision=revision, access_scope=SCOPE)
        chunks = await any_store.read_chunks(
            "manual",
            revision=revision,
            access_scope=SCOPE,
            max_chunks=10_000,
            max_bytes=4 * 2**20,
        )
        return (
            entry.source_hash,
            entry.text,
            [(chunk.chunk_index, chunk.content_hash) for chunk in chunks],
        )

    before = await material(1)
    assert len(before[2]) == len(indexed.chunks)
    changes: tuple[tuple[int, dict[str, Any]], ...] = (
        (1, {"kind": "policy"}),
        (2, {"metadata": {"recheck": "never"}}),
    )
    for revision, change in changes:
        current = await any_store.get_entry("manual", access_scope=SCOPE)
        result = await revise_knowledge_entry(
            any_store,
            current,
            expected_revision=revision,
            by="local:ada",
            access_scope=SCOPE,
            **change,
        )
        assert result["revision"] == revision + 1
        assert await material(revision + 1) == before, change
    # Resending the kind it now has publishes nothing.
    current = await any_store.get_entry("manual", access_scope=SCOPE)
    unchanged = await revise_knowledge_entry(
        any_store,
        current,
        expected_revision=3,
        by="local:ada",
        kind="policy",
        access_scope=SCOPE,
    )
    assert (unchanged["changed"], unchanged["revision"]) == (False, 3)
    assert await any_store.get_entry("manual", revision=4, access_scope=SCOPE) is None

    # The last chunk still holds the closing paragraph, past the stored text.
    (last,) = await any_store.read_chunks(
        "manual", access_scope=SCOPE, chunk_index=len(before[2]) - 1
    )
    assert "zanzibarquill" in last.text and "zanzibarquill" not in before[1]
    if isinstance(any_store, SQLiteKnowledgeStore):
        # Search over a document this size is slow in the memory and Postgres stores
        # (minutes), whatever the edit did, so it is searched here only.
        found = await any_store.search(
            KnowledgeQuery(any_terms=["zanzibarquill"]), access_scope=SCOPE
        )
        assert {(hit.entry.id, hit.entry.revision) for hit in found.hits} == {("manual", 3)}


@pytest.mark.anyio
async def test_an_edit_the_entry_already_has_writes_nothing_and_settles_nothing(any_store):
    from cayu.knowledge.records import KnowledgeActorType, KnowledgeConfirmer
    from cayu.storage.knowledge_indexer import (
        MIN_KNOWLEDGE_TEXT_BYTES,
        KnowledgeIndexer,
        KnowledgeIndexRequest,
    )

    # Stored as a prefix: the source hash covers the whole text, which an edit compares.
    text = "Returns within 30 days of delivery, with the receipt."
    await KnowledgeIndexer(any_store, access_scope=SCOPE).index_text(
        KnowledgeIndexRequest(
            text=text,
            entry_id="returns",
            title="Returns",
            kind="policy",
            metadata={"team": "support", "strict": True},
            entry_text_max_bytes=MIN_KNOWLEDGE_TEXT_BYTES,
        )
    )
    await any_store.confirm_entry(
        "returns",
        expected_revision=1,
        access_scope=SCOPE,
        confirmed_by=KnowledgeConfirmer(type=KnowledgeActorType.USER, identity="local:grace"),
    )
    notices = InMemoryNoticeStore()
    await raise_knowledge_flag(notices, REF, "sku_discontinued", "Names a retired product")
    entry = await any_store.get_entry("returns", access_scope=SCOPE)
    confirmation = await any_store.read_confirmation("returns", access_scope=SCOPE)
    assert entry.text != text and confirmation is not None

    def edit(seen, expected_revision=None, **kwargs):
        return revise_knowledge_entry(
            any_store,
            seen,
            expected_revision=seen.revision if expected_revision is None else expected_revision,
            by="local:ada",
            access_scope=SCOPE,
            notices=notices,
            **kwargs,
        )

    unchanged: tuple[dict[str, Any], ...] = (
        {"text": text},
        {"kind": "policy"},
        {"metadata": {"team": "support"}},
        {"metadata": {"absent": None}},
        {"text": text, "title": "Returns", "kind": "policy", "metadata": {"strict": True}},
    )
    for kwargs in unchanged:
        result = await edit(entry, **kwargs)
        answer = (result["changed"], result["replayed"], result["revision"])
        assert answer == (False, False, 1), kwargs
        assert result["previous_revision"] == 1
        # No revision, no edit record, the same confirmation and validity, the flag open.
        assert await any_store.get_entry("returns", access_scope=SCOPE) == entry, kwargs
        assert await any_store.get_entry("returns", revision=2, access_scope=SCOPE) is None
        assert await any_store.read_confirmation("returns", access_scope=SCOPE) == confirmation
        flags = (await current_knowledge_flags(notices, [REF]))[REF]
        assert [flag.status for flag in flags] == ["open"], kwargs
    # Against a revision that isn't the current one it conflicts, as any edit does.
    with pytest.raises(KnowledgeSettlementRefused) as stale:
        await edit(entry, expected_revision=2, text=text)
    assert stale.value.kind == "conflict"

    # `1` isn't `true`: a change, which keeps the text, so it waits for the flag as before.
    with pytest.raises(KnowledgeSettlementRefused) as refused:
        await edit(entry, metadata={"strict": 1})
    assert refused.value.kind == "conflict"

    # A real edit reports a change, and so does sending it again, which replays.
    applied = await edit(entry, text="Returns within 60 days.")
    assert (applied["changed"], applied["replayed"], applied["revision"]) == (True, False, 2)
    current = await any_store.get_entry("returns", access_scope=SCOPE)
    again = await edit(current, 1, text="Returns within 60 days.")
    assert (again["changed"], again["replayed"], again["revision"]) == (True, True, 2)
    # The same text on revision 2 is no edit, and isn't taken for the one applied.
    same = await edit(current, text="Returns within 60 days.")
    assert (same["changed"], same["replayed"], same["revision"]) == (False, False, 2)
    assert await any_store.get_entry("returns", access_scope=SCOPE) == current
    assert await any_store.get_entry("returns", revision=3, access_scope=SCOPE) is None


def test_a_request_without_text_never_replays_an_edit_that_gave_text_or_back():
    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        cases: tuple[tuple[str, dict[str, Any], dict[str, Any]], ...] = (
            ("a", {"text": "Refunds take 30 days.", "kind": "policy"}, {"kind": "policy"}),
            ("b", {"kind": "policy"}, {"text": "Refunds take 5 days.", "kind": "policy"}),
        )
        for entry_id, first, then in cases:
            entry = await store.create_entry(
                KnowledgeEntry(id=entry_id, text="Refunds take 5 days.")
            )
            applied = await revise_knowledge_entry(
                store, entry, expected_revision=1, by="local:ada", access_scope=SCOPE, **first
            )
            assert applied["revision"] == 2
            current = await store.get_entry(entry_id, access_scope=SCOPE)
            # The same request replays; the other one is a conflict with revision 2.
            again = await revise_knowledge_entry(
                store, current, expected_revision=1, by="local:ada", access_scope=SCOPE, **first
            )
            assert again["replayed"] is True
            with pytest.raises(KnowledgeSettlementRefused) as refused:
                await revise_knowledge_entry(
                    store, current, expected_revision=1, by="local:ada", access_scope=SCOPE, **then
                )
            assert refused.value.kind == "conflict", entry_id

    asyncio.run(scenario())


def test_an_edit_without_text_waits_for_the_open_flag_to_be_settled():
    async def scenario() -> None:
        store, notices, entry = await _seeded()

        def edit(seen, **kwargs):
            return revise_knowledge_entry(
                store,
                seen,
                expected_revision=seen.revision,
                by="local:ada",
                access_scope=SCOPE,
                notices=notices,
                **kwargs,
            )

        for kwargs in ({"kind": "policy"}, {"metadata": {"recheck": "never"}}, {"title": "T"}):
            with pytest.raises(KnowledgeSettlementRefused) as refused:
                await edit(entry, **kwargs)
            assert refused.value.kind == "conflict"
            assert "has an open flag" in str(refused.value)
        # Without a notice store there is no flag to wait for.
        no_flags = await revise_knowledge_entry(
            store, entry, expected_revision=1, by="local:ada", kind="faq", access_scope=SCOPE
        )
        assert no_flags["revision"] == 2
        # New text goes ahead, flags or not, and settles the flag as edited.
        current = await store.get_entry("returns", access_scope=SCOPE)
        assert (await edit(current, text="Returns within 60 days."))["revision"] == 3

        # Once confirmed still correct, an edit that keeps the text goes ahead.
        other = await store.create_entry(KnowledgeEntry(id="other", text="Ships in blue."))
        ref = KnowledgeRevisionRef(entry_id="other", revision=1)
        await raise_knowledge_flag(notices, ref, "sku_discontinued", "Names a retired product")
        with pytest.raises(KnowledgeSettlementRefused):
            await edit(other, kind="policy")
        await _confirm(store, notices, other)
        assert (await edit(other, kind="policy"))["revision"] == 2

    asyncio.run(scenario())
