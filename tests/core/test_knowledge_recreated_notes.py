"""A note deleted for good and created again under its ID isn't the one a proposal was made
for: keeping an edit or a retirement of the old one leaves the new one alone."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from tests.core.test_knowledge_change_tools import _keep as _keep_retirement
from tests.core.test_knowledge_corrections import NOTE, Renamed, _notes, _proposal
from tests.core.test_knowledge_corrections import _store as _checked_store
from tests.core.test_knowledge_edits import ALL, EDIT, NEW, REF, _entry, _keep, _workflow, store
from tests.core.test_knowledge_flag_tool import WINDOW, _current, stores
from tests.core.test_knowledge_merge_review import _recreate
from tests.core.test_knowledge_retirements import _PROPOSAL, _before_publish, _drop, proposed

from cayu.knowledge.checks import MAX_KNOWLEDGE_CHECKS_PER_USE, KnowledgeChecks
from cayu.knowledge.corrections import KNOWLEDGE_CORRECTION_METADATA_KEY
from cayu.knowledge.edits import propose_knowledge_edit
from cayu.knowledge.records import (
    KnowledgeRevisionConflict,
    KnowledgeRevisionRef,
    KnowledgeStatus,
    knowledge_revision_sha256,
)
from cayu.knowledge.search import KnowledgeListQuery
from cayu.notices import InMemoryNoticeStore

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
