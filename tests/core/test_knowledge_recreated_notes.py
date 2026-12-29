"""A note deleted for good and created again under its ID isn't the one a proposal was made
for: keeping an edit or a retirement of the old one leaves the new one alone."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from tests.core.test_knowledge_change_tools import Policy, _call, _tools
from tests.core.test_knowledge_change_tools import _keep as _keep_retirement
from tests.core.test_knowledge_corrections import NOTE, REASON, Renamed, _notes, _proposal
from tests.core.test_knowledge_corrections import _store as _checked_store
from tests.core.test_knowledge_edits import (
    ALL,
    EDIT,
    KEPT_AND_PENDING,
    NEW,
    REF,
    _entry,
    _keep,
    _workflow,
    store,
)
from tests.core.test_knowledge_flag_tool import (
    _SEARCH,
    WINDOW,
    Script,
    _app,
    _current,
    _flag,
    _session,
    stores,
)
from tests.core.test_knowledge_merge_review import _recreate
from tests.core.test_knowledge_retirements import _PROPOSAL, _before_publish, _drop, proposed

from cayu.knowledge import at_use
from cayu.knowledge._flag_views import knowledge_flag_detail
from cayu.knowledge.checks import (
    MAX_KNOWLEDGE_CHECKS_PER_USE,
    KnowledgeChecks,
    KnowledgeCorrection,
    scoped_knowledge_reader,
)
from cayu.knowledge.corrections import (
    KNOWLEDGE_CORRECTION_METADATA_KEY,
    apply_knowledge_correction,
    find_knowledge_correction,
    knowledge_correction_id,
    knowledge_correction_proposed,
    knowledge_correction_target,
    propose_knowledge_correction,
)
from cayu.knowledge.edits import propose_knowledge_edit
from cayu.knowledge.flags import raise_knowledge_flag
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.records import (
    KnowledgeRevisionConflict,
    KnowledgeRevisionRef,
    KnowledgeStatus,
    knowledge_revision_sha256,
)
from cayu.knowledge.search import KnowledgeListQuery
from cayu.notices import InMemoryNoticeStore
from cayu.tools.knowledge_flagging import FlagKnowledgeTool

__all__ = ["proposed", "store", "stores"]

pytestmark = [pytest.mark.anyio, pytest.mark.store_semantics]

_OTHER = "Something else entirely."


async def _again(store: Any, entry_id: str, how: str) -> Any:
    """Another note under ``entry_id``: with another text and the old creation time, as an
    importer that dates notes by their source writes it, or the same text a day later."""

    if how == "other text":
        return await _recreate(store, entry_id, text=_OTHER)
    old = await store.get_entry(entry_id, access_scope=ALL)
    later = old.created_at + timedelta(days=1)
    return await _recreate(store, entry_id, created_at=later, updated_at=later)


async def _propose(store: Any) -> str:
    made = await propose_knowledge_edit(store, await _entry(store), access_scope=ALL, **EDIT)
    assert made.outcome == "proposed" and made.proposal_id is not None
    return made.proposal_id


async def _without_digest(store: Any, entry_id: str) -> None:
    """The waiting proposal as a release that recorded no digest wrote it."""

    entry = await store.get_entry(entry_id, access_scope=ALL)
    recorded = dict(entry.metadata[KNOWLEDGE_CORRECTION_METADATA_KEY])
    del recorded["revision_sha256"]
    metadata = {**entry.metadata, KNOWLEDGE_CORRECTION_METADATA_KEY: recorded}
    await _recreate(store, entry_id, metadata=metadata)


@pytest.mark.parametrize("how", ["other text", "same text"])
async def test_an_edit_is_not_kept_on_a_note_created_again(store, how) -> None:
    proposal_id = await _propose(store)
    again = await _again(store, REF.entry_id, how)
    for _ in range(2):
        with pytest.raises(ValueError, match=r"created again after .* to correct it.*drop the"):
            await _keep(store, proposal_id)
    assert await _entry(store) == again
    waiting = await store.get_entry(proposal_id, access_scope=ALL)
    assert waiting.status is KnowledgeStatus.PENDING
    dropped = await _workflow(store).reject(
        proposal_id,
        expected_revision=1,
        operation_id="drop-1",
        reviewer_identity="reviewer",
        reviewer_version="1",
    )
    assert dropped.entry.status is KnowledgeStatus.ARCHIVED


@pytest.mark.parametrize("how", ["other text", "same text"])
async def test_the_same_edit_of_a_note_created_again_is_another_proposal(store, how) -> None:
    old = await _propose(store)
    await _again(store, REF.entry_id, how)
    new = await _propose(store)
    assert new != old
    with pytest.raises(ValueError, match="created again after"):
        await _keep(store, old)
    kept = await _workflow(store).keep(
        new, operation_id="keep-2", reviewer_identity="reviewer", reviewer_version="1"
    )
    assert (kept.entry.id, kept.entry.revision, kept.entry.text) == (REF.entry_id, 2, NEW)


@pytest.mark.parametrize("how", ["other text", "same text"])
async def test_an_edit_of_the_old_note_is_not_proposed_for_the_new_one(store, how) -> None:
    read = await _entry(store)
    waiting = await _propose(store)
    again = await _again(store, REF.entry_id, how)
    with pytest.raises(KnowledgeRevisionConflict, match="isn't the one that was read") as refused:
        await propose_knowledge_edit(store, read, access_scope=ALL, **EDIT)
    assert refused.value.recreated
    pending = await store.list_entries(
        KnowledgeListQuery(statuses=[KnowledgeStatus.PENDING]), access_scope=ALL
    )
    assert [item.entry.id for item in pending.entries] == [waiting]
    assert await _entry(store) == again


@pytest.mark.parametrize("how", ["other text", "same text"])
async def test_an_edit_meets_a_note_created_again_as_it_is_written(store, monkeypatch, how) -> None:
    proposal_id = await _propose(store)
    append, made = store.append_entry_revision, []

    async def appends(entry: Any, *args: Any, **kwargs: Any) -> Any:
        if not made:
            made.append(await _again(store, REF.entry_id, how))
        return await append(entry, *args, **kwargs)

    monkeypatch.setattr(store, "append_entry_revision", appends)
    # As with any change made meanwhile, the kept text stays as an entry of its own.
    await _keep(store, proposal_id)
    kept = await store.get_entry(proposal_id, access_scope=ALL)
    assert (kept.status, kept.text) == (KnowledgeStatus.ACTIVE, NEW)
    assert [await _entry(store)] == made


@pytest.mark.parametrize("when", ["before", "during"])
@pytest.mark.parametrize("how", ["other text", "same text"])
async def test_a_retirement_is_not_kept_on_a_note_created_again(
    proposed, monkeypatch, how, when
) -> None:
    async def happens() -> None:
        await _again(proposed, WINDOW.entry_id, how)

    if when == "before":
        await happens()
    else:
        _before_publish(monkeypatch, proposed, WINDOW.entry_id, happens)
    for operation_id in ("keep-1", "keep-1", "keep-2"):
        with pytest.raises(ValueError, match=r"created again after .* to retire it.*drop the"):
            await _keep_retirement(proposed, _PROPOSAL, operation_id)
    note = await _current(proposed)
    assert (note.revision, note.status) == (1, KnowledgeStatus.ACTIVE)
    assert (note.text == _OTHER) is (how == "other text")
    assert (await _drop(proposed)).entry.status is KnowledgeStatus.ARCHIVED


@pytest.mark.parametrize("others", [0, MAX_KNOWLEDGE_CHECKS_PER_USE])
async def test_a_correction_of_the_old_note_does_not_stand_in_for_the_new_one(others) -> None:
    knowledge, notices = await _checked_store(), InMemoryNoticeStore()
    found = await _notes(knowledge, KnowledgeChecks([Renamed().check()]), notices)
    assert NOTE in found.withheld
    read_only = KnowledgeChecks([Renamed().check()], at_use=False)
    refs = [KnowledgeRevisionRef(entry_id=f"other-{n}", revision=1) for n in range(others)]
    notes = await _notes(knowledge, read_only, notices, refs=[*refs, NOTE])
    assert notes.wrong[NOTE].correction == (await _proposal(knowledge)).text
    await _again(knowledge, NOTE.entry_id, "other text")
    notes = await _notes(knowledge, read_only, notices, refs=[*refs, NOTE])
    assert not notes.wrong and NOTE not in notes.withheld


async def test_the_new_note_gets_a_correction_of_its_own_at_use() -> None:
    knowledge, notices = await _checked_store(), InMemoryNoticeStore()
    await _notes(knowledge, KnowledgeChecks([Renamed().check()]), notices)
    await _again(knowledge, NOTE.entry_id, "other text")
    # Another text than the old correction's, to tell the two apart.
    fixed = KnowledgeCorrection(text="What the new note should say.")
    found = KnowledgeChecks([Renamed(correction=fixed).check()])
    for session_id in ("later", "again"):
        notes = await _notes(knowledge, found, InMemoryNoticeStore(), session_id=session_id)
        assert notes.wrong[NOTE].correction == fixed.text
        assert notes.wrong[NOTE].proposal_id != knowledge_correction_id(NOTE, REASON)
    read_only = KnowledgeChecks([Renamed().check()], at_use=False)
    assert (await _notes(knowledge, read_only, notices)).wrong[NOTE].correction == fixed.text


async def test_the_old_correction_stays_away_when_the_new_one_cannot_be_read(monkeypatch) -> None:
    knowledge, notices = await _checked_store(), InMemoryNoticeStore()
    await _notes(knowledge, KnowledgeChecks([Renamed().check()]), notices)
    await _again(knowledge, NOTE.entry_id, "other text")
    read, asked = at_use.current_knowledge_entries, []

    async def fails_after_the_first(store, ids):
        asked.append(ids)
        if len(asked) > 1:
            raise RuntimeError("gone")
        return await read(store, ids)

    monkeypatch.setattr(at_use, "current_knowledge_entries", fails_after_the_first)
    read_only = KnowledgeChecks([Renamed().check()], at_use=False)
    notes = await _notes(knowledge, read_only, notices)
    assert len(asked) == 2 and knowledge_correction_id(NOTE, REASON) not in asked[1]
    assert not notes.wrong and NOTE not in notes.withheld


_FOUND: dict[str, Any] = {
    "reason": "wrong_window",
    "check_id": "window",
    "evidence": KnowledgeContradictionEvidence(source="file", summary="It says ten days."),
    "at": datetime(2026, 3, 1, tzinfo=UTC),
}


@pytest.mark.parametrize("old", ["waiting", "dropped", "without a digest"])
@pytest.mark.parametrize("how", ["other text", "same text"])
async def test_a_check_corrects_a_note_created_again_too(store, how, old) -> None:
    knowledge, correction = scoped_knowledge_reader(store, ALL), KnowledgeCorrection(text=NEW)
    reason = _FOUND["reason"]
    usual = knowledge_correction_id(REF, reason)

    async def finds() -> tuple[str, Any]:
        entry = await _entry(store)
        await asyncio.gather(
            *(propose_knowledge_correction(knowledge, entry, correction, **_FOUND) for _ in "ab")
        )
        assert await knowledge_correction_proposed(knowledge, entry, reason)
        return await find_knowledge_correction(knowledge.get_review_entry, entry, reason)

    assert (await finds())[0] == usual
    if old == "dropped":
        await _workflow(store).reject(
            usual,
            expected_revision=1,
            operation_id="drop-1",
            reviewer_identity="reviewer",
            reviewer_version="1",
        )
    elif old == "without a digest":
        await _without_digest(store, usual)
    again = await _again(store, REF.entry_id, how)
    if old == "without a digest":
        # Nothing tells that it was made for another note.
        assert (await finds())[0] == usual
        return
    assert await knowledge_correction_proposed(knowledge, again, reason) is False
    new, proposal = await finds()
    assert new != usual and proposal.status is KnowledgeStatus.PENDING
    assert knowledge_correction_target(proposal) == (REF, reason)
    if old == "waiting":
        with pytest.raises(ValueError, match="created again after"):
            await _keep(store, usual)
    kept = await _workflow(store).keep(
        new, operation_id="keep-2", reviewer_identity="reviewer", reviewer_version="1"
    )
    assert (kept.entry.id, kept.entry.revision, kept.entry.text) == (REF.entry_id, 2, NEW)


async def _settle(store: Any, proposal_id: str, how: str, operation_id: str) -> None:
    review = {
        "operation_id": operation_id,
        "reviewer_identity": "reviewer",
        "reviewer_version": "1",
    }
    if how == "dropped":
        await _workflow(store).reject(proposal_id, expected_revision=1, **review)
    elif how == "kept":
        await _workflow(store).keep(proposal_id, **review)


@pytest.mark.parametrize("scope", [ALL, KEPT_AND_PENDING], ids=["full", "active and pending"])
@pytest.mark.parametrize("new", ["none", "pending", "dropped", "kept"])
@pytest.mark.parametrize("old", ["pending", "dropped", "kept", "pruned", "erased"])
async def test_a_note_has_its_own_correction_whatever_became_of_the_old_notes(
    store, old, new, scope
) -> None:
    """Every state of the old note's proposal against every one of the new note's, for a
    lookup, the write, a direct change and the flag."""

    reason = _FOUND["reason"]
    usual = knowledge_correction_id(REF, reason)
    knowledge = scoped_knowledge_reader(store, scope)
    notices = InMemoryNoticeStore()
    due = datetime.now(UTC) + timedelta(days=1)
    if old == "pruned":
        # The old note has an end, which its proposal shares; the new one has none.
        await _recreate(store, REF.entry_id, expires_at=due)

    async def proposes(entry: Any, text: str) -> bool:
        return await propose_knowledge_correction(
            knowledge, entry, KnowledgeCorrection(text=text), **_FOUND
        )

    async def looked_up() -> Any:
        return await find_knowledge_correction(knowledge.get_review_entry, note, reason)

    async def proposals() -> dict[str, KnowledgeStatus]:
        listed = await store.list_entries(
            KnowledgeListQuery(statuses=list(KnowledgeStatus)), access_scope=ALL
        )
        return {
            item.entry.id: item.entry.status
            for item in listed.entries
            if item.entry.id != REF.entry_id
        }

    assert await proposes(await _entry(store), "The old note's correction.")
    await _settle(store, usual, old, "old")
    later = datetime.now(UTC)
    note = await _recreate(
        store,
        REF.entry_id,
        text="Refunds are accepted for thirty days.",
        created_at=later,
        updated_at=later,
        expires_at=None,
    )
    own = None
    if new != "none":
        assert await proposes(note, NEW)
        own, _ = await looked_up()
        assert own != usual
        await _settle(store, own, new, "new")
    if old == "pruned":
        assert await store.prune_expired(access_scope=ALL, now=due, admit_expired=True) == 1
    elif old == "erased":
        await store.delete_entry(usual, expected_revision=1, access_scope=ALL, hard=True)
    before = await proposals()

    # Lookup, and what a direct change asks first.
    found_id, found = await looked_up()
    assert (None if found is None else found.id) == own
    assert await knowledge_correction_proposed(knowledge, note, reason) is (own is not None)

    # Write: once, wherever the lookup said, and never a second one.
    for _ in range(2):
        assert await proposes(note, NEW)
        assert await proposals() == {**before, found_id: before.get(own, KnowledgeStatus.PENDING)}
    assert (await looked_up())[1].text == NEW

    # Flag: the new note's own correction beside it.
    await raise_knowledge_flag(notices, REF, reason=reason, title="Wrong window")

    async def load(entry_id: str, revision: int | None) -> Any:
        return await store.get_entry(entry_id, revision=revision, access_scope=ALL)

    shown = await knowledge_flag_detail(notices, load, REF.entry_id)
    assert [flag["correction"] for flag in shown["flags"]] == [
        {"entry_id": found_id, "state": "pending" if new == "none" else new}
    ]


@pytest.mark.parametrize("past_text", [True, False])
async def test_a_flag_shows_the_correction_that_ran_and_not_the_old_notes(store, past_text) -> None:
    knowledge, notices = scoped_knowledge_reader(store, ALL), InMemoryNoticeStore()
    correction = KnowledgeCorrection(text=NEW)
    await propose_knowledge_correction(knowledge, await _entry(store), correction, **_FOUND)
    again = await _again(store, REF.entry_id, "same text")
    await raise_knowledge_flag(notices, REF, reason=_FOUND["reason"], title="Wrong window")
    assert await apply_knowledge_correction(knowledge, again, correction, **_FOUND)

    async def load(entry_id: str, revision: int | None) -> Any:
        return await store.get_entry(entry_id, revision=revision, access_scope=ALL)

    shown = await knowledge_flag_detail(notices, load, REF.entry_id, past_text=past_text)
    assert [flag["correction"] for flag in shown["flags"]] == [
        {"entry_id": None, "state": "applied", "revision": 2, "check_id": "window"}
    ]


@pytest.mark.parametrize("call", ["retire", "revise", "flag"])
async def test_a_model_proposes_for_a_note_created_again_too(stores, call) -> None:
    knowledge, notices = stores
    script = Script()
    tool = FlagKnowledgeTool() if call == "flag" else _tools()[call]
    asked = _flag(corrected_text=NEW) if call == "flag" else _call(call)
    outcome = "correction" if call == "flag" else "outcome"
    app = _app(knowledge, notices, script, tool)
    try:
        _, first = await _session(app, script, "first", [_SEARCH, asked])
        assert first.structured[outcome] == "proposed", first.content
        await _again(knowledge, WINDOW.entry_id, "same text")
        _, second = await _session(app, script, "second", [_SEARCH, asked])
        assert second.structured[outcome] == "proposed", second.content
        new = second.structured["proposal_id"]
        assert new != first.structured["proposal_id"] and new in second.content
        _, third = await _session(app, script, "third", [_SEARCH, asked])
        assert third.structured["proposal_id"] == new
    finally:
        await app.aclose()
    if call == "flag":

        async def load(entry_id: str, revision: int | None) -> Any:
            return await knowledge.get_entry(entry_id, revision=revision, access_scope=ALL)

        shown = await knowledge_flag_detail(notices, load, WINDOW.entry_id)
        assert [flag["correction"] for flag in shown["flags"]] == [
            {"entry_id": new, "state": "pending"}
        ]


async def test_a_model_retires_a_note_created_again_too(stores) -> None:
    knowledge, notices = stores
    script = Script()
    app = _app(knowledge, notices, script, _tools(Policy())["retire"])
    try:
        for session_id in ("first", "second"):
            kept = await _current(knowledge)
            _, made = await _session(app, script, session_id, [_SEARCH, _call("retire")])
            assert made.structured["outcome"] == "applied", made.content
            later = kept.created_at + timedelta(days=1)
            await _recreate(
                knowledge,
                kept.id,
                **{**kept.model_dump(exclude={"id"}), "created_at": later, "updated_at": later},
            )
    finally:
        await app.aclose()


async def test_an_edit_without_a_digest_is_held_to_the_revision_number(store) -> None:
    edit = await _propose(store)
    await _without_digest(store, edit)
    kept = await _keep(store, edit)
    assert (kept.entry.id, kept.entry.revision, kept.entry.text) == (REF.entry_id, 2, NEW)


async def test_a_retirement_without_a_digest_is_held_to_the_revision_number(proposed) -> None:
    await _without_digest(proposed, _PROPOSAL)
    kept = await _keep_retirement(proposed, _PROPOSAL)
    assert (kept.entry.id, kept.entry.status) == (WINDOW.entry_id, KnowledgeStatus.ARCHIVED)


@pytest.mark.parametrize("write", ["append", "publish"])
async def test_a_store_writes_only_on_the_revision_the_digest_names(store, write) -> None:
    read = await _entry(store)
    digest = knowledge_revision_sha256(read)
    chunks = [
        chunk.model_copy(update={"id": f"{chunk.id}:next", "entry_revision": 2})
        for chunk in await store.read_chunks(read.id, access_scope=ALL)
    ]
    successor = read.model_copy(update={"revision": 2, "title": "Another title"})

    async def writes() -> Any:
        fence = {"expected_revision": 1, "expected_sha256": digest, "access_scope": ALL}
        if write == "append":
            return await store.append_entry_revision(successor, chunks, **fence)
        return await store.publish_entry_revision(successor, chunks, operation_id="w-1", **fence)

    again = await _again(store, read.id, "other text")
    with pytest.raises(KnowledgeRevisionConflict, match="isn't the one that was read") as refused:
        await writes()
    assert refused.value.recreated and refused.value.actual_revision == 1
    assert await _entry(store) == again
    await _recreate(store, read.id, text=read.text)
    await writes()
    assert (await _entry(store)).title == "Another title"
    if write == "publish":
        # A replay answers from its receipt, whatever the entry is by now.
        assert (await writes()).replayed
