"""Confirming a flagged revision while others act on it: the rules routes and CLI share."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest

from cayu.knowledge._flag_settlement import (
    KnowledgeSettlementRefused,
    confirm_knowledge_entry,
    observed_basis,
    revise_knowledge_entry,
)
from cayu.knowledge.flags import current_knowledge_flags, knowledge_flag_key, raise_knowledge_flag
from cayu.knowledge.records import (
    KnowledgeBasisItem,
    KnowledgeBasisRequirement,
    KnowledgeEntry,
    KnowledgeRevisionRef,
)
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.notices import InMemoryNoticeStore, NoticeConflict
from cayu.storage import SQLiteKnowledgeStore
from cayu.storage.memory import InMemoryKnowledgeStore
from cayu.storage.notices_sqlite import SQLiteNoticeStore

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
    from cayu.storage.knowledge_indexer import (
        MIN_KNOWLEDGE_TEXT_BYTES,
        KnowledgeIndexer,
        KnowledgeIndexRequest,
    )

    # The chunks hold the whole document and add up to more than one edit could read. The
    # stored text is a short prefix: the search index repeats it beside every chunk, so the
    # default bound (1 MiB) would write gigabytes to the disk the live Docker tests use, and
    # Docker writes out everything unwritten there before it removes a container.
    paragraphs = [
        f"Paragraph {index} describes shipping rule {index} in some detail here."
        for index in range(17_000)
    ]
    document = "\n\n".join([*paragraphs, "The closing paragraph names zanzibarquill."])
    indexed = await KnowledgeIndexer(any_store, access_scope=SCOPE).index_text(
        KnowledgeIndexRequest(
            text=document, entry_id="manual", entry_text_max_bytes=MIN_KNOWLEDGE_TEXT_BYTES
        )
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


@pytest.mark.anyio
async def test_a_date_or_a_basis_alone_is_an_edit_on_every_store(any_store):
    now = datetime.now(UTC)
    old = [KnowledgeBasisItem(kind="file", reference="a.md", fingerprint="1", observed_at=now)]
    new = [KnowledgeBasisItem(kind="file", reference="b.md", fingerprint="2", observed_at=now)]
    await any_store.create_entry(
        KnowledgeEntry(
            id="returns",
            text="Returns within 30 days.",
            basis=old,
            valid_until=now - timedelta(days=1),
            last_confirmed_at=now,
        )
    )
    await any_store.confirm_entry(
        "returns", expected_revision=1, confirmed_at=now, access_scope=SCOPE
    )

    async def edit(**kwargs) -> KnowledgeEntry:
        seen = await any_store.get_entry("returns", access_scope=SCOPE)
        result = await revise_knowledge_entry(
            any_store,
            seen,
            expected_revision=seen.revision,
            by="local:ada",
            access_scope=SCOPE,
            **kwargs,
        )
        assert (result["revision"], result["changed"]) == (seen.revision + 1, True), kwargs
        return await any_store.get_entry("returns", access_scope=SCOPE)

    later = now + timedelta(days=30)
    dated = await edit(valid_until=later.astimezone(timezone(timedelta(hours=5))))
    # Nothing was refreshed since, and the new revision has no confirmation of its own.
    assert (dated.valid_until, dated.basis, dated.last_confirmed_at) == (later, old, now)
    assert await any_store.read_confirmation("returns", access_scope=SCOPE) is None
    sourced = await edit(basis=new)
    # Nobody has checked the entry against the new sources yet.
    assert (sourced.valid_until, sourced.basis, sourced.last_confirmed_at) == (later, new, None)
    both = await edit(text="Returns within 60 days.", valid_until=now)
    # New text keeps the sources without their fingerprints, whatever its date.
    assert (both.valid_until, [item.fingerprint for item in both.basis]) == (now, [None])
    cleared = await edit(remove_valid_until=True)
    assert (cleared.valid_until, cleared.basis) == (None, both.basis)

    history = [
        await any_store.get_entry("returns", revision=revision, access_scope=SCOPE)
        for revision in range(1, 6)
    ]
    assert [entry.valid_until for entry in history] == [
        now - timedelta(days=1),
        later,
        later,
        now,
        None,
    ]
    assert [entry.basis for entry in history[:3]] == [old, old, new]


def test_a_date_edit_that_says_two_things_or_no_timezone_is_refused():
    async def scenario() -> None:
        store, _, entry = await _seeded()
        now = datetime.now(UTC)
        naive = now.replace(tzinfo=None)
        for kwargs in (
            {"valid_until": now, "remove_valid_until": True},
            {"valid_until": naive},
            {"valid_until": datetime.max.replace(tzinfo=timezone(-timedelta(hours=5)))},
        ):
            with pytest.raises(KnowledgeSettlementRefused) as refused:
                await revise_knowledge_entry(
                    store, entry, expected_revision=1, by="p", access_scope=SCOPE, **kwargs
                )
            assert refused.value.kind == "invalid", kwargs

    asyncio.run(scenario())


def test_only_the_person_who_made_a_date_edit_replays_it_and_only_with_that_date():
    async def scenario() -> None:
        store, _, entry = await _seeded()
        until = datetime.now(UTC) + timedelta(days=30)

        def edit(seen, by="ada", **kwargs):
            return revise_knowledge_entry(
                store, seen, expected_revision=1, by=by, access_scope=SCOPE, **kwargs
            )

        assert (await edit(entry, valid_until=until))["replayed"] is False
        current = await store.get_entry("returns", access_scope=SCOPE)
        assert (await edit(current, valid_until=until))["replayed"] is True
        sources = [KnowledgeBasisItem(kind="file", reference="a.md", observed_at=entry.created_at)]
        for by, kwargs in (
            ("grace", {"valid_until": until}),
            ("ada", {"valid_until": until + timedelta(days=1)}),
            ("ada", {"remove_valid_until": True}),
            ("ada", {"valid_until": until, "basis": sources}),
        ):
            with pytest.raises(KnowledgeSettlementRefused) as refused:
                await edit(current, by, **kwargs)
            assert refused.value.kind == "conflict", (by, kwargs)

    asyncio.run(scenario())


def test_an_entry_moves_to_a_kind_that_needs_a_basis_when_the_edit_gives_one():
    async def scenario() -> None:
        rule = KnowledgeBasisRequirement(exempt_kinds=("preference",))
        store = InMemoryKnowledgeStore(access_scope=SCOPE, basis_requirement=rule)
        entry = await store.create_entry(
            KnowledgeEntry(id="returns", kind="preference", text="Returns within 30 days.")
        )

        def edit(**kwargs):
            return revise_knowledge_entry(
                store, entry, expected_revision=1, by="p", access_scope=SCOPE, **kwargs
            )

        with pytest.raises(KnowledgeSettlementRefused) as refused:
            await edit(kind="policy")
        assert refused.value.kind == "invalid"
        basis = observed_basis([{"kind": "file", "reference": "returns.md"}])
        assert (await edit(kind="policy", basis=basis))["revision"] == 2

    asyncio.run(scenario())


def _source(fingerprint: str, at: datetime) -> KnowledgeBasisItem:
    return KnowledgeBasisItem(
        kind="file", reference="a.md", fingerprint=fingerprint, observed_at=at
    )


async def _confirmed_at_other_versions(store) -> tuple[datetime, datetime]:
    """An entry written on version 1 of its source, then confirmed on version 2."""

    now = datetime.now(UTC)
    written = now - timedelta(days=9)
    await store.create_entry(
        KnowledgeEntry(
            id="returns",
            text="Returns within 30 days.",
            basis=[_source("1", written)],
            valid_until=now + timedelta(days=1),
            last_confirmed_at=written,
            created_at=written,
            updated_at=written,
        )
    )
    await store.confirm_entry(
        "returns",
        expected_revision=1,
        confirmed_at=now,
        basis=[_source("2", now)],
        access_scope=SCOPE,
    )
    return written, now


async def _revise(store, expected_revision: int = 1, **kwargs) -> dict[str, Any]:
    seen = await store.get_entry("returns", access_scope=SCOPE)
    return await revise_knowledge_entry(
        store,
        seen,
        expected_revision=expected_revision,
        by="local:ada",
        access_scope=SCOPE,
        **kwargs,
    )


@pytest.mark.anyio
async def test_a_basis_is_compared_with_the_one_in_force_on_every_store(any_store):
    await _confirmed_at_other_versions(any_store)
    later = datetime.now(UTC)
    # What `show` displays is version 2: giving it again is no change.
    same = await _revise(any_store, basis=[_source("2", later)])
    assert (same["changed"], same["revision"]) == (False, 1)
    assert [item["fingerprint"] for item in same["basis"]] == ["2"]
    # The version it was written on isn't what it rests on any more.
    back = await _revise(any_store, basis=[_source("1", later)])
    assert (back["changed"], back["revision"]) == (True, 2)
    current = await any_store.get_entry("returns", access_scope=SCOPE)
    assert ([item.fingerprint for item in current.basis], current.last_confirmed_at) == (
        ["1"],
        None,
    )

    # A check that confirms the new revision at other versions doesn't undo the replay.
    await any_store.confirm_entry(
        "returns", expected_revision=2, basis=[_source("3", later)], access_scope=SCOPE
    )
    again = await _revise(any_store, basis=[_source("1", later)])
    assert (again["replayed"], again["revision"]) == (True, 2)
    with pytest.raises(KnowledgeSettlementRefused):
        await _revise(any_store, basis=[_source("3", later)])


@pytest.mark.anyio
@pytest.mark.parametrize(
    "change",
    [
        {"valid_until": datetime(2099, 1, 1, tzinfo=UTC)},
        {"remove_valid_until": True},
        {"title": "Returns"},
        {"title": "Returns", "remove_valid_until": True},
    ],
    ids=["date", "no date", "title", "title and no date"],
)
async def test_an_edit_that_keeps_the_text_keeps_the_validity_as_written(any_store, change):
    written, _ = await _confirmed_at_other_versions(any_store)
    assert (await _revise(any_store, **change))["revision"] == 2
    current = await any_store.get_entry("returns", access_scope=SCOPE)
    # What the confirmation refreshed stays with the revision it was made on.
    assert (current.basis, current.last_confirmed_at) == ([_source("1", written)], written)
    assert await any_store.read_confirmation("returns", access_scope=SCOPE) is None


@pytest.mark.parametrize("error", [NotImplementedError, PermissionError])
def test_a_store_that_reads_no_confirmation_compares_the_basis_as_written(error):
    class Store(InMemoryKnowledgeStore):
        async def read_confirmation(self, *args, **kwargs):
            raise error("no confirmations")

    async def scenario() -> None:
        store = Store(access_scope=SCOPE)
        await _confirmed_at_other_versions(store)
        same = await _revise(store, basis=[_source("1", datetime.now(UTC))])
        assert (same["changed"], same["revision"]) == (False, 1)

    asyncio.run(scenario())


@pytest.mark.anyio
@pytest.mark.parametrize("stored", ["whole", "prefix"])
async def test_the_text_an_entry_already_has_settles_no_flag(any_store, stored):
    from cayu.storage.knowledge_indexer import (
        MIN_KNOWLEDGE_TEXT_BYTES,
        KnowledgeIndexer,
        KnowledgeIndexRequest,
    )

    text = "Returns within 30 days of delivery, with the receipt."
    if stored == "whole":
        # Written without a source hash: compared by its text.
        await any_store.create_entry(KnowledgeEntry(id="returns", text=text))
    else:
        await KnowledgeIndexer(any_store, access_scope=SCOPE).index_text(
            KnowledgeIndexRequest(
                text=text, entry_id="returns", entry_text_max_bytes=MIN_KNOWLEDGE_TEXT_BYTES
            )
        )
    notices = InMemoryNoticeStore()
    await raise_knowledge_flag(notices, REF, "user_report", "Someone says it is wrong")
    until = datetime.now(UTC) + timedelta(days=30)
    before = await any_store.get_entry("returns", access_scope=SCOPE)

    for change in (
        {"title": "Returns"},
        {"kind": "policy"},
        {"valid_until": until},
        {"basis": [_source("1", datetime.now(UTC))]},
    ):
        with pytest.raises(KnowledgeSettlementRefused) as refused:
            await _revise(any_store, text=text, **change, notices=notices)
        assert refused.value.kind == "conflict", change
        assert "has an open flag" in str(refused.value), change
    assert await any_store.get_entry("returns", access_scope=SCOPE) == before
    (flag,) = (await current_knowledge_flags(notices, [REF]))[REF]
    assert flag.status == "open"

    # A text that changes goes ahead, with a date or without.
    other = await _revise(any_store, text="Returns within 60 days.", title="T", notices=notices)
    assert (other["changed"], other["revision"]) == (True, 2)


@pytest.mark.parametrize("give_text", [False, True], ids=["no text", "the same text"])
def test_a_date_settles_only_the_flag_for_a_passed_date(give_text):
    async def scenario() -> None:
        store, notices = InMemoryKnowledgeStore(access_scope=SCOPE), InMemoryNoticeStore()
        text = "Returns within 30 days."
        await store.create_entry(KnowledgeEntry(id="returns", text=text))
        await raise_knowledge_flag(notices, REF, "valid_until_passed", "Its date has passed")
        change: dict[str, Any] = {"text": text} if give_text else {}
        with pytest.raises(KnowledgeSettlementRefused) as refused:
            await _revise(store, **change, title="Returns", notices=notices)
        assert "removing the date settles that" in str(refused.value)
        until = datetime.now(UTC) + timedelta(days=30)
        dated = await _revise(store, **change, valid_until=until, notices=notices)
        assert (dated["changed"], dated["revision"]) == (True, 2)

    asyncio.run(scenario())


def test_a_passed_date_alone_is_said_to_need_a_new_date():
    async def scenario() -> None:
        store, notices = InMemoryKnowledgeStore(access_scope=SCOPE), InMemoryNoticeStore()
        await store.create_entry(KnowledgeEntry(id="returns", text="Returns within 30 days."))
        ref = KnowledgeRevisionRef(entry_id="returns", revision=1)
        await raise_knowledge_flag(notices, ref, "valid_until_passed", "Its date has passed")
        source = [_source("1", datetime.now(UTC))]
        until = datetime.now(UTC) + timedelta(days=30)

        with pytest.raises(KnowledgeSettlementRefused) as refused:
            await _revise(store, basis=source, notices=notices)
        assert refused.value.kind == "conflict"
        for said in ("new date or removing the date settles that", "the same edit", "basis"):
            assert said in str(refused.value)

        # Another open question is not one a date settles, and the message doesn't say so.
        await raise_knowledge_flag(notices, ref, "rate_changed", "Wrong?")
        for change in ({"basis": source}, {"basis": source, "valid_until": until}):
            with pytest.raises(KnowledgeSettlementRefused) as refused:
                await _revise(store, **change, notices=notices)
            assert "has an open flag" in str(refused.value), change
        await confirm_knowledge_entry(
            store,
            notices,
            notices,
            await store.get_entry("returns", access_scope=SCOPE),
            by="local:ada",
            expected_revision=1,
            reason="rate_changed",
            access_scope=SCOPE,
        )
        both = await _revise(store, basis=source, valid_until=until, notices=notices)
        assert both["revision"] == 2

    asyncio.run(scenario())


@pytest.mark.anyio
@pytest.mark.parametrize("stored", ["without a hash", "whole", "prefix"])
async def test_giving_the_text_an_entry_has_is_the_edit_without_it(any_store, stored):
    from cayu.knowledge.records import KnowledgeChunk, KnowledgeEvidence
    from cayu.storage.knowledge_indexer import (
        MIN_KNOWLEDGE_TEXT_BYTES,
        KnowledgeIndexer,
        KnowledgeIndexRequest,
    )

    text = "Returns within 30 days of delivery, with the receipt."
    at = datetime.now(UTC) - timedelta(days=9)
    until = datetime.now(UTC) + timedelta(days=30)
    seen = []
    for entry_id, given in (("plain", {}), ("resent", {"text": text})):
        source = {"basis": [_source("1", at)], "last_confirmed_at": at}
        if stored == "without a hash":
            entry = KnowledgeEntry(id=entry_id, text=text, **source)
            chunk = KnowledgeChunk(
                id=f"{entry_id}:own", entry_id=entry_id, text=text, chunk_index=0
            )
        else:
            bound = {"entry_text_max_bytes": MIN_KNOWLEDGE_TEXT_BYTES} if stored == "prefix" else {}
            built = KnowledgeIndexer().build(
                KnowledgeIndexRequest(text=text, entry_id=entry_id, **source, **bound)
            )
            entry, (chunk,) = built.entry, built.chunks
            assert (entry.text != text) is (stored == "prefix")
        evidence = KnowledgeEvidence(
            id=f"{entry_id}:evidence",
            entry_id=entry_id,
            chunk_id=chunk.id,
            source_type="file",
            source_id="a.md",
            source_revision="1",
        )
        await any_store.create_entry(entry, [chunk], evidence=[evidence], access_scope=SCOPE)

        def edit(current, change):
            return revise_knowledge_entry(
                any_store,
                current,
                expected_revision=1,
                by="local:ada",
                valid_until=until,
                access_scope=SCOPE,
                **change,
            )

        first = await any_store.get_entry(entry_id, access_scope=SCOPE)
        assert (await edit(first, given))["revision"] == 2
        after = await any_store.get_entry(entry_id, access_scope=SCOPE)
        assert (after.basis, after.last_confirmed_at) == (source["basis"], at)
        chunks = await any_store.read_chunks(entry_id, revision=2, access_scope=SCOPE)
        found = await any_store.read_evidence(entry_id, revision=2, access_scope=SCOPE)
        kept = found.evidence
        assert len(kept) == 1
        seen.append(
            (
                after.text,
                after.source_hash,
                after.valid_until,
                [(item.chunk_index, item.text) for item in chunks],
                [item.source_type for item in kept],
            )
        )
        # Sent again it is a retry; with the text left out, or added, it is another request.
        assert (await edit(after, given))["replayed"] is True
        with pytest.raises(KnowledgeSettlementRefused) as refused:
            await edit(after, {} if given else {"text": text})
        assert refused.value.kind == "conflict"
    assert seen[0] == seen[1]


_BOTH_BASIS = [_source("2", datetime(2026, 1, 1, tzinfo=UTC))]
_BOTH_UNTIL = datetime(2099, 1, 1, tzinfo=UTC)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("made", "others"),
    [
        (
            {"basis": _BOTH_BASIS, "remove_valid_until": True},
            [{"basis": _BOTH_BASIS}, {"remove_valid_until": True}],
        ),
        (
            {"basis": _BOTH_BASIS, "valid_until": _BOTH_UNTIL},
            [
                {"basis": _BOTH_BASIS},
                {"valid_until": _BOTH_UNTIL},
                {"basis": _BOTH_BASIS, "remove_valid_until": True},
            ],
        ),
        ({"basis": _BOTH_BASIS}, [{"basis": _BOTH_BASIS, "valid_until": _BOTH_UNTIL}]),
        ({"valid_until": _BOTH_UNTIL}, [{"valid_until": _BOTH_UNTIL, "title": "T"}]),
        (
            {"basis": _BOTH_BASIS, "title": "T", "kind": "policy", "metadata": {"a": 1}},
            [
                {"basis": _BOTH_BASIS},
                {"basis": _BOTH_BASIS, "title": "T", "kind": "policy"},
                {"basis": _BOTH_BASIS, "title": "T", "metadata": {"a": 1}},
                {"basis": _BOTH_BASIS, "kind": "policy", "metadata": {"a": 1}},
            ],
        ),
        (
            {"text": "Returns within 60 days.", "valid_until": _BOTH_UNTIL},
            [
                {"text": "Returns within 90 days.", "valid_until": _BOTH_UNTIL},
                {"text": "Returns within 60 days."},
            ],
        ),
    ],
    ids=["basis and no date", "basis and date", "basis", "date", "basis and the rest", "text"],
)
async def test_only_a_request_that_gave_the_same_parts_replays_an_edit(any_store, made, others):
    # The date the entry has, so that leaving it out and giving it leave the same revision.
    await any_store.create_entry(
        KnowledgeEntry(
            id="returns",
            text="Returns within 30 days.",
            valid_until=_BOTH_UNTIL - timedelta(days=9),
        )
    )
    assert (await _revise(any_store, 1, **made))["replayed"] is False
    current = await any_store.get_entry("returns", access_scope=SCOPE)
    again = await _revise(any_store, 1, **made)
    assert (again["replayed"], again["revision"]) == (True, 2)
    for other in others:
        with pytest.raises(KnowledgeSettlementRefused) as refused:
            await _revise(any_store, 1, **other)
        assert refused.value.kind == "conflict", other
    assert await any_store.get_entry("returns", access_scope=SCOPE) == current


@pytest.mark.parametrize("text", [None, "Returns within 60 days."], ids=["title", "text"])
def test_an_edit_recorded_before_its_parts_were_listed_still_replays(text):
    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        await store.create_entry(KnowledgeEntry(id="returns", text="Returns within 30 days."))
        change = {"title": "Returns"} | ({} if text is None else {"text": text})
        await _revise(store, 1, **change)
        made = await store.get_entry("returns", access_scope=SCOPE)
        record = dict(made.metadata["cayu:revision_edit"])
        assert record.pop("given") == (["title"] if text is None else ["text", "title"])
        older = made.model_copy(
            update={"metadata": {**made.metadata, "cayu:revision_edit": record}}
        )

        def edit(**kwargs):
            return revise_knowledge_entry(
                store, older, expected_revision=1, by="local:ada", access_scope=SCOPE, **kwargs
            )

        assert (await edit(**change))["replayed"] is True
        others: list[dict[str, Any]] = [
            {**change, "basis": []},
            {**change, "remove_valid_until": True},
            {"title": "Returns"} if text else {**change, "text": made.text},
        ]
        for other in others:
            with pytest.raises(KnowledgeSettlementRefused) as refused:
                await edit(**other)
            assert refused.value.kind == "conflict", other

    asyncio.run(scenario())


@pytest.mark.parametrize("hashed", [True, False], ids=["with a hash", "without"])
def test_a_correction_that_keeps_the_text_keeps_the_validity(hashed):
    from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest

    async def scenario() -> None:
        at = datetime.now(UTC) - timedelta(days=9)
        text = "Returns within 30 days."
        fields: dict[str, Any] = {
            "text": text,
            "basis": [_source("1", at)],
            "last_confirmed_at": at,
        }
        entry = (
            KnowledgeIndexer().build(KnowledgeIndexRequest(entry_id="returns", **fields)).entry
            if hashed
            else KnowledgeEntry(id="returns", **fields)
        )
        assert (entry.source_hash is not None) is hashed
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        await store.create_entry(entry)
        await _revise(store, 1, text=text, title="Returns", correction={"entry_id": "proposal"})
        current = await store.get_entry("returns", access_scope=SCOPE)
        assert (current.title, current.basis, current.last_confirmed_at) == (
            "Returns",
            fields["basis"],
            at,
        )

    asyncio.run(scenario())


_LINES = "Returns:\n\n  - within 30 days"


@pytest.mark.parametrize("hashed", [True, False], ids=["with a hash", "without"])
@pytest.mark.parametrize(
    "sent",
    [
        "Returns:\r\n\r\n  - within 30 days",
        "Returns:\r\r  - within 30 days",
        "Returns: \t\n \n  - within 30 days  ",
        "Returns:\n\n  - within 30 days\n",
        "Returns:\n\n  - within 30 days\r\n \r\n\n",
    ],
    ids=["crlf", "cr", "line ends", "newline", "empty lines at the end"],
)
def test_line_endings_and_trailing_whitespace_are_no_new_text(hashed, sent):
    from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest

    async def scenario() -> None:
        at = datetime.now(UTC) - timedelta(days=9)
        fields: dict[str, Any] = {"basis": [_source("1", at)], "last_confirmed_at": at}
        entry = (
            KnowledgeIndexer()
            .build(KnowledgeIndexRequest(entry_id="returns", text=_LINES, **fields))
            .entry
            if hashed
            else KnowledgeEntry(id="returns", text=_LINES, **fields)
        )
        store, notices = InMemoryKnowledgeStore(access_scope=SCOPE), InMemoryNoticeStore()
        await store.create_entry(entry)
        await raise_knowledge_flag(notices, REF, "user_report", "Someone says it is wrong")

        # Alone it is no edit; with another field it waits for the flag, as without text.
        alone = await _revise(store, 1, text=sent, notices=notices)
        assert (alone["changed"], alone["revision"]) == (False, 1)
        with pytest.raises(KnowledgeSettlementRefused) as refused:
            await _revise(store, 1, text=sent, title="T", notices=notices)
        assert refused.value.kind == "conflict"

        # The flag settled, the entry keeps its text, hash and fingerprints as they were.
        await notices.resolve_notice(knowledge_flag_key(REF, "user_report"))
        titled = await _revise(store, 1, text=sent, title="T", notices=notices)
        assert (titled["changed"], titled["revision"]) == (True, 2)
        current = await store.get_entry("returns", access_scope=SCOPE)
        assert (current.text, current.source_hash) == (entry.text, entry.source_hash)
        assert (current.basis, current.last_confirmed_at) == (fields["basis"], at)
        # Sent again with other line endings it is still the same edit.
        again = await _revise(store, 1, text=_LINES, title="T", notices=notices)
        assert (again["replayed"], again["revision"]) == (True, 2)

    asyncio.run(scenario())


@pytest.mark.parametrize("hashed", [True, False], ids=["with a hash", "without"])
@pytest.mark.parametrize(
    "sent",
    [
        " Returns:\n\n  - within 30 days",
        "Returns:\n\n  - within  30 days",
        "Returns:\n  - within 30 days",
        "Returns:\n\n  - within 30 days\u00a0",
        "returns:\n\n  - within 30 days",
    ],
    ids=["leading space", "inner space", "inner empty line", "no-break space", "case"],
)
def test_any_other_difference_is_new_text(hashed, sent):
    from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest

    async def scenario() -> None:
        entry = (
            KnowledgeIndexer().build(KnowledgeIndexRequest(entry_id="returns", text=_LINES)).entry
            if hashed
            else KnowledgeEntry(id="returns", text=_LINES)
        )
        store, notices = InMemoryKnowledgeStore(access_scope=SCOPE), InMemoryNoticeStore()
        await store.create_entry(entry)
        await raise_knowledge_flag(notices, REF, "user_report", "Someone says it is wrong")
        edited = await _revise(store, 1, text=sent, title="T", notices=notices)
        assert (edited["changed"], edited["revision"]) == (True, 2)
        current = await store.get_entry("returns", access_scope=SCOPE)
        assert current.text == sent

    asyncio.run(scenario())


def test_an_entry_holding_part_of_its_document_compares_the_whole_exactly():
    from cayu.storage.knowledge_indexer import (
        MIN_KNOWLEDGE_TEXT_BYTES,
        KnowledgeIndexer,
        KnowledgeIndexRequest,
    )

    async def scenario() -> None:
        text = "Returns within 30 days of delivery, with the receipt."
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        await KnowledgeIndexer(store, access_scope=SCOPE).index_text(
            KnowledgeIndexRequest(
                text=text, entry_id="returns", entry_text_max_bytes=MIN_KNOWLEDGE_TEXT_BYTES
            )
        )
        held = (await store.get_entry("returns", access_scope=SCOPE)).text
        assert held != text
        assert (await _revise(store, 1, text=text))["changed"] is False
        # Its own start, whatever the whitespace, is another text than the document.
        assert (await _revise(store, 1, text=f"{held}\n"))["changed"] is True

    asyncio.run(scenario())


def test_a_correction_compares_the_text_exactly():
    async def scenario() -> None:
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        at = datetime.now(UTC)
        await store.create_entry(
            KnowledgeEntry(id="returns", text=_LINES, basis=[_source("1", at)])
        )
        await _revise(store, 1, text=f"{_LINES}\n", correction={"entry_id": "proposal"})
        current = await store.get_entry("returns", access_scope=SCOPE)
        assert current.text == f"{_LINES}\n"
        assert [item.fingerprint for item in current.basis] == [None]

    asyncio.run(scenario())


@pytest.mark.anyio
@pytest.mark.parametrize("text", ["Returns within 60 days.", "Returns within 30 days."])
async def test_a_repeated_correction_replays(any_store, text):
    entry = KnowledgeEntry(id="returns", text="Returns within 30 days.")
    await any_store.create_entry(entry)

    def correct(by="check", fingerprint="1", title="Returns", text=text):
        return revise_knowledge_entry(
            any_store,
            current,
            text=text,
            title=title,
            basis=[_source(fingerprint, datetime.now(UTC))],
            expected_revision=1,
            by=by,
            correction={"entry_id": "proposal"},
            access_scope=SCOPE,
        )

    current = await any_store.get_entry("returns", access_scope=SCOPE)
    first = await correct()
    assert (first["changed"], first["replayed"], first["revision"]) == (True, False, 2)
    current = await any_store.get_entry("returns", access_scope=SCOPE)
    for again in (await correct(), await correct(fingerprint="2")):
        assert (again["replayed"], again["revision"]) == (True, 2)
    for other in ({"by": "grace"}, {"title": "T"}, {"text": "Returns within 90 days."}):
        with pytest.raises(KnowledgeSettlementRefused) as refused:
            await correct(**other)
        assert refused.value.kind == "conflict", other
    assert await any_store.get_entry("returns", access_scope=SCOPE) == current


@pytest.mark.anyio
async def test_a_correction_that_keeps_the_text_is_rebuilt(any_store):
    from cayu.knowledge.records import KnowledgeChunk, KnowledgeEvidence

    text = "Returns within 30 days."
    await any_store.create_entry(
        KnowledgeEntry(id="returns", text=text),
        [KnowledgeChunk(id="own", entry_id="returns", text="An outdated chunk.", chunk_index=0)],
        evidence=[
            KnowledgeEvidence(
                id="evidence",
                entry_id="returns",
                chunk_id="own",
                source_type="file",
                source_id="a.md",
                source_revision="1",
            )
        ],
        access_scope=SCOPE,
    )

    async def material(revision: int) -> tuple:
        entry = await any_store.get_entry("returns", revision=revision, access_scope=SCOPE)
        chunks = await any_store.read_chunks("returns", revision=revision, access_scope=SCOPE)
        found = await any_store.read_evidence("returns", revision=revision, access_scope=SCOPE)
        return entry.source_hash is not None, [item.text for item in chunks], len(found.evidence)

    # A person's edit that gives the same text keeps what the entry has.
    await _revise(any_store, 1, text=text, title="Returns")
    assert await material(2) == (False, ["An outdated chunk."], 1)
    # A correction is published as the rule for corrections read it: rebuilt from its text.
    await _revise(any_store, 2, text=text, title="T", correction={"entry_id": "proposal"})
    assert await material(3) == (True, [text], 0)


NEXT = KnowledgeRevisionRef(entry_id="returns", revision=2)


async def _protected(store, notices, ref: KnowledgeRevisionRef = NEXT) -> bool:
    from cayu.knowledge.flags import StoreFlags
    from cayu.tools._knowledge_change import confirmed_by_person

    return await confirmed_by_person([await StoreFlags.of(notices, store)], store, ref)


async def _marks(notices, store) -> list:
    from cayu.knowledge.flags import StoreFlags

    flags = await StoreFlags.of(notices, store)
    return await flags.notices_for(NEXT, "person_confirmed")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "change",
    [
        {"valid_until": datetime(2099, 1, 1, tzinfo=UTC)},
        {"title": "Returns"},
        {"title": "Returns", "text": "Returns within 30 days.\r\n"},
    ],
    ids=["date", "title", "title and a final newline"],
)
async def test_an_edit_that_keeps_the_text_carries_only_that_a_person_confirmed_it(
    any_store, tmp_path, change
):
    from cayu.knowledge.checks import (
        UNTIL_CHANGED,
        KnowledgeCheck,
        KnowledgeChecks,
        KnowledgeCheckVerdict,
        knowledge_check_producer,
    )
    from cayu.knowledge.records import current_knowledge_validity

    looked: list[int] = []

    async def look(subject):
        looked.append(subject.entry.revision)
        return KnowledgeCheckVerdict.still_correct()

    check = KnowledgeCheck(
        id="look",
        reasons=frozenset({"wrong"}),
        run=look,
        basis_kinds=frozenset({"file"}),
        fresh_for=UNTIL_CHANGED,
    )
    written, _ = await _confirmed_at_other_versions(any_store)
    sqlite = isinstance(any_store, SQLiteKnowledgeStore)
    notices = SQLiteNoticeStore(tmp_path / "notices.db") if sqlite else InMemoryNoticeStore()
    try:
        entry = await any_store.get_entry("returns", access_scope=SCOPE)
        await confirm_knowledge_entry(
            any_store,
            notices,
            notices,
            entry,
            by="local:grace",
            expected_revision=1,
            access_scope=SCOPE,
        )

        async def scan() -> None:
            await knowledge_check_producer(
                KnowledgeChecks([check]),
                any_store,
                notices,
                namespace=entry.namespace,
                access_scope=SCOPE,
            ).scan()

        # The person's confirmation spares the check on the revision it was made on.
        await scan()
        assert looked == []

        assert (await _revise(any_store, **change, notices=notices))["revision"] == 2
        assert await _protected(any_store, notices)
        (mark,) = await _marks(notices, any_store)
        assert (mark.status, mark.acknowledged_by) == ("acknowledged", "local:grace")
        assert "Carried from revision 1" in mark.acknowledged_reason

        # What is shown of the new revision is what it was written with.
        current = await any_store.get_entry("returns", access_scope=SCOPE)
        confirmation = await any_store.read_confirmation("returns", access_scope=SCOPE)
        assert confirmation is None
        shown = current_knowledge_validity(current, confirmation)
        assert (shown.basis, shown.last_confirmed_at, shown.last_confirmed_by) == (
            [_source("1", written)],
            written,
            None,
        )
        await scan()
        assert looked == [2]

        # The next such edit carries it on, still in the name of who confirmed it.
        assert (await _revise(any_store, 2, kind="policy", notices=notices))["revision"] == 3
        assert await _protected(
            any_store, notices, KnowledgeRevisionRef(entry_id="returns", revision=3)
        )
    finally:
        await notices.close()


@pytest.mark.parametrize(
    "case", ["new text", "correction", "nobody confirmed", "a check confirmed", "no edit"]
)
def test_nothing_else_carries_a_persons_confirmation(case):
    async def scenario() -> None:
        store, notices = InMemoryKnowledgeStore(access_scope=SCOPE), InMemoryNoticeStore()
        text = "Returns within 30 days."
        entry = await store.create_entry(KnowledgeEntry(id="returns", title="T", text=text))
        if case == "a check confirmed":
            await store.confirm_entry("returns", expected_revision=1, access_scope=SCOPE)
        elif case != "nobody confirmed":
            await _confirm(store, notices, entry)
        change: dict[str, Any] = {"title": "Returns"}
        if case == "new text":
            change["text"] = "Returns within 60 days."
        elif case == "correction":
            change |= {"text": text, "correction": {"entry_id": "proposal"}}
        elif case == "no edit":
            change = {"title": "T", "text": f"{text}\n"}
        edited = await _revise(store, 1, **change, notices=notices)
        assert edited["changed"] is (case != "no edit")
        assert await _marks(notices, store) == []
        assert not await _protected(store, notices)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("said", "named"),
    [
        (["mark"], "local:ada"),
        (["flag"], "local:carol"),
        (["unnamed flag"], None),
        (["record"], "local:grace"),
        (["mark", "record"], "local:grace"),
        (["record", "unnamed flag"], "local:grace"),
        (["mark", "flag"], "local:carol"),
        (["mark", "grace confirms"], "local:grace"),
        # Her confirmation left ada's mark as it was, and the check's record replaced hers.
        (["mark", "grace confirms", "a check confirms"], "local:ada"),
    ],
    ids=lambda value: "+".join(value) if isinstance(value, list) else str(value),
)
def test_the_carried_mark_names_a_person_the_records_still_name(said, named):
    from cayu.knowledge.records import KnowledgeActorType, KnowledgeConfirmer

    async def scenario() -> None:
        store, notices = InMemoryKnowledgeStore(access_scope=SCOPE), InMemoryNoticeStore()
        entry = await store.create_entry(KnowledgeEntry(id="returns", text="Returns in 30 days."))
        for how in said:
            if how == "mark":
                await _confirm(store, notices, entry)
            elif how == "grace confirms":
                await confirm_knowledge_entry(
                    store,
                    notices,
                    notices,
                    entry,
                    by="local:grace",
                    expected_revision=1,
                    access_scope=SCOPE,
                )
            elif how == "a check confirms":
                await store.confirm_entry("returns", expected_revision=1, access_scope=SCOPE)
            elif how == "record":
                await store.confirm_entry(
                    "returns",
                    expected_revision=1,
                    access_scope=SCOPE,
                    confirmed_by=KnowledgeConfirmer(
                        type=KnowledgeActorType.USER, identity="local:grace"
                    ),
                )
            else:
                flag = await raise_knowledge_flag(notices, REF, "user_report", "Wrong?")
                by = "local:carol" if how == "flag" else None
                await notices.acknowledge_notice(flag.notice.key, 1, by=by)
        assert await _protected(store, notices, REF)
        await _revise(store, 1, title="Returns", notices=notices)
        (mark,) = await _marks(notices, store)
        assert (mark.status, mark.acknowledged_by) == ("acknowledged", named)
        assert await _protected(store, notices)

    asyncio.run(scenario())


def test_an_answered_question_the_edit_resolves_still_counts_as_confirmed():
    from cayu.knowledge._cannot_tell_flags import cannot_tell_settlement
    from cayu.knowledge.checks import RECHECK_CANNOT_TELL_REASON

    async def scenario() -> None:
        store, notices = InMemoryKnowledgeStore(access_scope=SCOPE), InMemoryNoticeStore()
        await store.create_entry(KnowledgeEntry(id="returns", text="Returns in 30 days."))
        asked = await raise_knowledge_flag(notices, REF, RECHECK_CANNOT_TELL_REASON, "Right?")
        await notices.acknowledge_notice(asked.notice.key, 1, by="local:carol")
        await _revise(
            store, 1, title="Returns", notices=notices, settle=cannot_tell_settlement(notices)
        )
        assert (await notices.get_notice(asked.notice.key)).status == "resolved"
        assert await _protected(store, notices)

    asyncio.run(scenario())


def test_a_confirmation_that_lands_just_before_the_edit_is_carried():
    class ConfirmedMeanwhile(InMemoryKnowledgeStore):
        async def append_entry_revision(self, *args, **kwargs):
            await _confirm(self, notices, await self.get_entry("returns", access_scope=SCOPE))
            return await super().append_entry_revision(*args, **kwargs)

    notices = InMemoryNoticeStore()

    async def scenario() -> None:
        store = ConfirmedMeanwhile(access_scope=SCOPE)
        await store.create_entry(KnowledgeEntry(id="returns", text="Returns in 30 days."))
        await _revise(store, 1, title="Returns", notices=notices)
        assert await _protected(store, notices)

    asyncio.run(scenario())


class _FailingNotices(InMemoryNoticeStore):
    """Fails one step of leaving the mark on revision 2, before or after it is stored."""

    def __init__(self, step: str) -> None:
        super().__init__()
        self.step = step
        self.reached = asyncio.Event()

    async def raise_notice(self, key, title, **kwargs):
        if "@2:" in key and self.step == "raise":
            self.reached.set()
            raise RuntimeError("no notices now")
        notice = await super().raise_notice(key, title, **kwargs)
        if "@2:" in key and self.step == "raise, once stored":
            self.reached.set()
            raise RuntimeError("no answer")
        return notice

    async def acknowledge_notice(self, key, occurrence, **kwargs):
        if "@2:" in key:
            self.reached.set()
            if self.step == "acknowledge":
                raise RuntimeError("no notices now")
            if self.step == "conflict":
                raise NoticeConflict("This notice occurrence is no longer open.", None)
            await asyncio.sleep(0.01)
        return await super().acknowledge_notice(key, occurrence, **kwargs)

    async def list_notices_with_prefixes(self, prefixes, *, statuses=("open",), **kwargs):
        if statuses == ("acknowledged",) and self.step == "read":
            self.reached.set()
            raise RuntimeError("no notices now")
        return await super().list_notices_with_prefixes(prefixes, statuses=statuses, **kwargs)


@pytest.mark.parametrize("step", ["read", "raise", "raise, once stored", "acknowledge", "conflict"])
def test_an_edit_stands_without_the_mark_when_it_cannot_be_carried(step):
    async def scenario() -> None:
        store, notices = InMemoryKnowledgeStore(access_scope=SCOPE), _FailingNotices(step)
        entry = await store.create_entry(KnowledgeEntry(id="returns", text="Returns in 30 days."))
        await _confirm(store, notices, entry)
        edited = await _revise(store, 1, title="Returns", notices=notices)
        assert (edited["changed"], edited["revision"]) == (True, 2)
        assert notices.reached.is_set()  # The step that fails was tried.
        notices.step = "none"
        assert not await _protected(store, notices)
        assert all(mark.status == "resolved" for mark in await _marks(notices, store))

    asyncio.run(scenario())


def test_a_cancelled_edit_leaves_no_mark_open():
    async def scenario() -> None:
        store, notices = InMemoryKnowledgeStore(access_scope=SCOPE), _FailingNotices("none")
        entry = await store.create_entry(KnowledgeEntry(id="returns", text="Returns in 30 days."))
        await _confirm(store, notices, entry)
        edit = asyncio.create_task(_revise(store, 1, title="Returns", notices=notices))
        async with asyncio.timeout(10):
            await notices.reached.wait()
        edit.cancel()
        with pytest.raises(asyncio.CancelledError):
            await edit
        (mark,) = await _marks(notices, store)
        assert mark.status == "acknowledged"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "beside",
    [
        "nothing",
        "a person's record",
        "a real flag",
        "a passed date",
        "a passed date, given a new one",
    ],
)
def test_a_mark_left_open_refuses_no_edit_and_is_no_confirmation(beside):
    from cayu.knowledge.flags import StoreFlags
    from cayu.knowledge.records import KnowledgeActorType, KnowledgeConfirmer

    async def scenario() -> None:
        store, notices = InMemoryKnowledgeStore(access_scope=SCOPE), InMemoryNoticeStore()
        await store.create_entry(KnowledgeEntry(id="returns", text="Returns in 30 days."))
        flags = await StoreFlags.of(notices, store)
        left = await flags.raise_flag(REF, "person_confirmed", "A person confirmed this")
        refused = {
            "a real flag": ("user_report", "has an open flag"),
            "a passed date": ("valid_until_passed", "its date has passed"),
        }
        if beside == "a person's record":
            grace = KnowledgeConfirmer(type=KnowledgeActorType.USER, identity="local:grace")
            await store.confirm_entry(
                "returns", expected_revision=1, access_scope=SCOPE, confirmed_by=grace
            )
        elif beside in refused:
            reason, said = refused[beside]
            await flags.raise_flag(REF, reason, "Wrong?")
            with pytest.raises(KnowledgeSettlementRefused) as error:
                await _revise(store, 1, title="Returns", notices=notices)
            assert said in str(error.value)
            return

        change: dict[str, Any] = {"title": "Returns"}
        if beside == "a passed date, given a new one":
            await flags.raise_flag(REF, "valid_until_passed", "Its date has passed")
            change = {"valid_until": datetime(2099, 1, 1, tzinfo=UTC)}
        assert not (await flags.current([REF], statuses=("acknowledged",)))
        assert (await _revise(store, 1, **change, notices=notices))["revision"] == 2
        marks = [(mark.status, mark.acknowledged_by) for mark in await _marks(notices, store)]
        carried = beside == "a person's record"
        assert marks == ([("acknowledged", "local:grace")] if carried else [])
        assert await _protected(store, notices) is carried
        # An edit settles no notice of the revision it leaves, this one included.
        assert (await notices.get_notice(left.notice.key)).status == "open"

    asyncio.run(scenario())
