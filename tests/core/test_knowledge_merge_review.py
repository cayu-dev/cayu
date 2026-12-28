"""Keeping or dropping a merge that a maintenance proposal asks for, in every store."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Any

import pytest
from tests.core.test_knowledge_maintenance_persistence import (
    _PRIVILEGED,
    _REVIEW_SCOPE,
    _accepted,
    _decision,
    _publisher,
    rejections_leave_the_replacement_pending,
)

from cayu.knowledge.edits import propose_knowledge_edit
from cayu.knowledge.maintenance_contracts import (
    KnowledgeMaintenanceDecisionKind,
    KnowledgeMaintenanceStale,
)
from cayu.knowledge.note_rules import KnowledgeNoteRefused, KnowledgeNoteRules, SimilarNoteRule
from cayu.knowledge.publication_contracts import KnowledgePublicationConflict
from cayu.knowledge.records import (
    KnowledgeChunk,
    KnowledgeEntry,
    KnowledgeRevisionConflict,
    KnowledgeStatus,
    KnowledgeVisibility,
)
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.knowledge.search import KnowledgeListQuery
from cayu.knowledge.similarity import LexicalKnowledgeSimilarity
from cayu.storage._knowledge_merge import (
    KnowledgeMergeKept,
    KnowledgeMergeOutOfDate,
    closed_out_of_date,
    drop_merge,
)
from cayu.storage._knowledge_rejection import KnowledgeRejectionDecision, verified_rejection
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
from cayu.storage.knowledge_review import KnowledgeReviewWorkflow
from cayu.storage.migrations import SchemaMode

pytestmark = [pytest.mark.anyio, pytest.mark.store_semantics]

_ACTIVE, _PENDING = KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING
_ARCHIVED = KnowledgeStatus.ARCHIVED


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def store(request, tmp_path):
    if request.param == "memory":
        opened: Any = InMemoryKnowledgeStore()
    elif request.param == "sqlite":
        from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore

        opened = SQLiteKnowledgeStore(tmp_path / "knowledge.sqlite")
    else:
        from cayu.storage.knowledge_postgres import PostgresKnowledgeStore

        opened = PostgresKnowledgeStore(
            request.getfixturevalue("postgres_test_dsn"),
            min_size=1,
            max_size=4,
            schema_mode=SchemaMode.CREATE,
        )
    try:
        yield opened
    finally:
        close = getattr(opened, "close", None)
        if close is not None:
            await close()


async def _merge(store: Any, prefix: str = "merge") -> Any:
    """A published proposal that merges two notes."""

    return await _publisher(store).publish(*await _accepted(store, prefix))


def _review(store: Any, scope: KnowledgeAccessScope = _REVIEW_SCOPE) -> KnowledgeReviewWorkflow:
    return KnowledgeReviewWorkflow(
        store, access_scope=scope, namespace="project:cayu", labels={"project": "cayu"}
    )


async def _keep(store: Any, merge: Any, operation_id: str = "keep-1", **changes: Any) -> Any:
    return await _review(store, changes.pop("scope", _REVIEW_SCOPE)).keep(
        merge.replacement.id,
        operation_id=operation_id,
        **{
            "reviewer_identity": "person-one",
            "reviewer_version": "1",
            "annotations": {"channel": "test", "reason": "They say the same."},
            **changes,
        },
    )


async def _drop(store: Any, merge: Any, operation_id: str = "drop-1", **changes: Any) -> Any:
    return await _review(store, changes.pop("scope", _REVIEW_SCOPE)).reject(
        merge.replacement.id,
        operation_id=operation_id,
        **{
            "expected_revision": 1,
            "reviewer_identity": "person-one",
            "reviewer_version": "1",
            "reason": "They are about different things.",
            "annotations": {"channel": "test"},
            **changes,
        },
    )


async def _now(
    store: Any, merge: Any
) -> tuple[KnowledgeStatus | None, list[KnowledgeStatus | None]]:
    """The status of the replacement and of the notes it was made from; None for one erased."""

    replacement = await store.get_entry(merge.replacement.id, access_scope=_PRIVILEGED)
    sources = [
        await store.get_entry(ref.entry_id, access_scope=_PRIVILEGED)
        for ref in merge.proposal.sources
    ]
    return (
        None if replacement is None else replacement.status,
        [None if source is None else source.status for source in sources],
    )


async def _change(store: Any, merge: Any, how: str = "edited") -> None:
    ref = merge.proposal.sources[0]
    source = await store.get_entry(ref.entry_id, access_scope=_PRIVILEGED)
    if how in ("deleted", "erased"):
        await store.delete_entry(
            source.id, expected_revision=1, access_scope=_PRIVILEGED, hard=how == "erased"
        )
        return
    if how == "archived":
        await store.transition_entry_status(
            source.id,
            expected_revision=1,
            access_scope=_PRIVILEGED,
            from_status=_ACTIVE,
            to_status=_ARCHIVED,
        )
        return
    update: dict[str, Any] = {"revision": 2, "updated_at": source.updated_at + timedelta(days=1)}
    # Moved: the next revision is not this reviewer's to read.
    update |= (
        {"visibility": KnowledgeVisibility.USER}
        if how == "moved"
        else {"text": "It says more now."}
    )
    await store.append_entry_revision(
        source.model_copy(update=update), expected_revision=1, access_scope=_PRIVILEGED
    )


async def _list(store: Any, **query: Any) -> list[str]:
    found = await store.list_entries(
        KnowledgeListQuery(namespace="project:cayu", **query), access_scope=_PRIVILEGED
    )
    return [item.entry.id for item in found.entries]


async def test_a_keep_replaces_the_notes_and_replays(store) -> None:
    merge = await _merge(store)
    review = _review(store)
    assert await review.waits_for_review(merge.replacement)
    notes = await review.merged_notes(merge.replacement)
    assert [(note.ref, note.unchanged, note.archived_by_keep) for note in notes] == [
        (ref, True, True) for ref in merge.proposal.sources
    ]
    kept = await _keep(store, merge)
    assert isinstance(kept, KnowledgeMergeKept)
    current = await store.get_entry(merge.replacement.id, access_scope=_PRIVILEGED)
    assert kept.entry == current and current.status is _ACTIVE
    assert (kept.reason, kept.reviewer_identity) == ("They say the same.", "person-one")
    assert kept.annotations == {"channel": "test"}
    assert {ref.entry_id for ref in kept.archived} == {
        ref.entry_id for ref in merge.proposal.sources
    }
    assert await _now(store, merge) == (_ACTIVE, [_ARCHIVED, _ARCHIVED])
    again = await _keep(store, merge)
    assert again.replayed and again.entry == kept.entry and not kept.replayed
    found = await review.kept_merge(current)
    assert found is not None and (found.reason, found.kept_at) == (kept.reason, kept.kept_at)
    # Anything else about the decision makes it another one.
    for change in (
        {"operation_id": "keep-2"},
        {"reviewer_identity": "person-two"},
        {"annotations": {"reason": "Another."}},
    ):
        with pytest.raises(ValueError, match="already kept"):
            await _keep(store, merge, **change)
    with pytest.raises(ValueError, match="already kept"):
        await _drop(store, merge)


async def test_a_drop_archives_the_replacement_and_replays(store) -> None:
    merge = await _merge(store)
    dropped = await _drop(store, merge)
    current = await store.get_entry(merge.replacement.id, access_scope=_PRIVILEGED)
    assert dropped.entry == current
    assert (current.status, current.revision) == (_ARCHIVED, 2)
    assert dropped.decision.reason == "They are about different things."
    assert dropped.decision.annotations["channel"] == "test"
    assert await _now(store, merge) == (_ARCHIVED, [_ACTIVE, _ACTIVE])
    again = await _drop(store, merge)
    assert again.receipt.replayed and again.entry == current
    with pytest.raises(ValueError, match="already dropped"):
        await _drop(store, merge, reviewer_identity="person-two")
    with pytest.raises(ValueError, match="already dropped"):
        await _keep(store, merge)
    # It is read back as any other drop is, and listed with them.
    found = await verified_rejection(_review(store), current)
    assert found is not None and found.decision == dropped.decision
    assert await _list(store, rejected=True, statuses=[_ARCHIVED]) == [current.id]
    evidence = await store.read_evidence(current.id, access_scope=_PRIVILEGED)
    assert len(evidence.evidence) == 2


async def test_a_reason_is_not_required(store) -> None:
    kept = await _keep(store, await _merge(store, "one"), annotations=None)
    assert kept.reason is None and kept.annotations == {}
    dropped = await _drop(store, await _merge(store, "two"), "drop-2", reason=None)
    assert dropped.decision.reason is None


@pytest.mark.parametrize("how", ["edited", "archived", "deleted", "erased", "moved"])
async def test_a_keep_after_a_note_changed_merges_nothing_and_closes_it(store, how) -> None:
    merge = await _merge(store)
    await _change(store, merge, how)
    notes = await _review(store).merged_notes(merge.replacement)
    assert [note.unchanged for note in notes] == [False, True]
    before = (await _now(store, merge))[1]
    with pytest.raises(KnowledgeMergeOutOfDate, match="nothing was merged"):
        await _keep(store, merge)
    assert await _now(store, merge) == (_ARCHIVED, before)
    current = await store.get_entry(merge.replacement.id, access_scope=_PRIVILEGED)
    closed = await verified_rejection(_review(store), current)
    assert closed is not None and closed_out_of_date(closed)
    assert not await _review(store).waits_for_review(current)
    for decide in (_keep, _drop):
        with pytest.raises(ValueError, match="was closed, because a note it merges"):
            await decide(store, merge)


async def test_a_changed_note_does_not_stop_a_drop(store) -> None:
    merge = await _merge(store)
    await _change(store, merge)
    await _drop(store, merge)
    assert (await _now(store, merge))[0] is _ARCHIVED


async def _erase(store: Any, merge: Any) -> None:
    current = await store.get_entry(merge.replacement.id, access_scope=_PRIVILEGED)
    await store.delete_entry(
        current.id, expected_revision=current.revision, access_scope=_PRIVILEGED, hard=True
    )


@pytest.mark.parametrize("settled", [None, "kept", "dropped"])
async def test_an_erased_merge_is_gone_for_every_question(store, settled) -> None:
    merge = await _merge(store)
    if settled is not None:
        await (_keep if settled == "kept" else _drop)(store, merge)
    before = (await _now(store, merge))[1]
    held = await store.get_entry(merge.replacement.id, access_scope=_PRIVILEGED)
    await _erase(store, merge)
    review = _review(store)
    # Also of the revision someone read just before it was erased.
    assert not await review.waits_for_review(merge.replacement)
    for ask in (review.merged_notes, review.kept_merge):
        with pytest.raises(KeyError, match="does not exist"):
            await ask(held)
    assert await verified_rejection(review, held) is None
    # As for any entry that doesn't exist.
    with pytest.raises(KeyError):
        await _keep(store, merge)
    with pytest.raises(KnowledgePublicationConflict) as gone:
        await _drop(store, merge)
    assert gone.value.reason == "proposal_unavailable"
    assert await _list(store, rejected=True, statuses=[_ARCHIVED]) == []
    assert await _now(store, merge) == (None, before)


@pytest.mark.parametrize("decide", [_keep, _drop])
async def test_a_merge_erased_while_it_is_decided_is_gone(store, decide, monkeypatch) -> None:
    merge = await _merge(store)
    apply = store.apply_maintenance_decision

    async def erased_first(*args: Any, **options: Any) -> Any:
        await _erase(store, merge)
        return await apply(*args, **options)

    monkeypatch.setattr(store, "apply_maintenance_decision", erased_first)
    with pytest.raises(KeyError, match="does not exist"):
        await decide(store, merge)
    assert await _now(store, merge) == (None, [_ACTIVE, _ACTIVE])


async def test_of_two_decisions_at_once_one_counts(store) -> None:
    merge = await _merge(store)
    results = await asyncio.gather(_keep(store, merge), _drop(store, merge), return_exceptions=True)
    [refused] = [result for result in results if isinstance(result, BaseException)]
    assert isinstance(refused, ValueError) and "already" in str(refused)
    replacement, sources = await _now(store, merge)
    assert (replacement, sources) in [
        (_ACTIVE, [_ARCHIVED, _ARCHIVED]),
        (_ARCHIVED, [_ACTIVE, _ACTIVE]),
    ]
    same = await _merge(store, "same")
    results = await asyncio.gather(_drop(store, same, "d"), _drop(store, same, "d"))
    assert results[0].entry == results[1].entry


async def test_who_made_it_may_not_keep_it_and_nobody_approves_it_alone(store) -> None:
    merge = await _merge(store)
    for maker in ("knowledge_maintenance", "test-publisher", "test-planner", "test-evaluator"):
        with pytest.raises(ValueError, match="someone else must keep it"):
            await _keep(store, merge, reviewer_identity=maker)
    with pytest.raises(ValueError, match="can't be approved on its own"):
        await _review(store).approve(
            merge.replacement.id,
            operation_id="approve-1",
            reviewer_identity="person-one",
            reviewer_version="1",
        )
    with pytest.raises(KnowledgeRevisionConflict):
        await _keep(store, merge, expected_revision=2)
    assert await _now(store, merge) == (_PENDING, [_ACTIVE, _ACTIVE])


async def test_a_wider_or_a_narrower_scope_that_covers_every_note_decides(store) -> None:
    kept = await _keep(store, await _merge(store, "one"), scope=_PRIVILEGED)
    assert kept.entry.status is _ACTIVE
    merge = await _merge(store, "two")
    narrower = KnowledgeAccessScope.for_namespace(
        "project:cayu",
        required_labels={"project": "cayu"},
        allowed_visibilities=[KnowledgeVisibility.PROJECT],
        allowed_statuses=[_ACTIVE, _PENDING],
        allowed_source_ids=[
            merge.replacement.source_id,
            *(f"artifact:{ref.entry_id}" for ref in merge.proposal.sources),
        ],
        include_expired=True,
    )
    dropped = await _drop(store, merge, "drop-2", scope=narrower)
    assert dropped.entry.status is _ARCHIVED


async def test_who_may_not_read_one_note_can_not_tell_that_it_exists(store) -> None:
    merge = await _merge(store)
    hidden = merge.proposal.sources[1].entry_id
    lacking = KnowledgeAccessScope.for_namespace(
        "project:cayu",
        required_labels={"project": "cayu"},
        allowed_visibilities=[KnowledgeVisibility.PROJECT],
        allowed_statuses=[_ACTIVE, _PENDING],
        allowed_source_ids=[
            merge.replacement.source_id,
            f"artifact:{merge.proposal.sources[0].entry_id}",
        ],
        include_expired=True,
    )
    review = _review(store, lacking)
    # The replacement alone is theirs to read; that it is a merge isn't.
    assert await review.get_review_entry(merge.replacement.id) == merge.replacement
    assert not await review.waits_for_review(merge.replacement)
    refusals = []
    for ask in (
        lambda: _keep(store, merge, scope=lacking),
        lambda: _drop(store, merge, scope=lacking),
        lambda: review.merged_notes(merge.replacement),
    ):
        with pytest.raises(KeyError) as refused:
            await ask()
        refusals.append(str(refused.value))
    with pytest.raises(KeyError) as absent:
        await review.keep(
            "absent", operation_id="k", reviewer_identity="person-one", reviewer_version="1"
        )
    assert {text.replace(merge.replacement.id, "absent") for text in refusals} == {
        str(absent.value)
    }
    assert hidden not in "".join(refusals)
    clusters = await review.list_pending_clusters(similarity=LexicalKnowledgeSimilarity())
    assert merge.replacement.id not in str(clusters)
    assert await _now(store, merge) == (_PENDING, [_ACTIVE, _ACTIVE])


async def test_a_decision_made_elsewhere_settles_it(store) -> None:
    """By a policy, or by an application's own maintenance decision."""

    kinds = KnowledgeMaintenanceDecisionKind
    for kind, now, words in (
        (kinds.REJECT, _ARCHIVED, "dropped"),
        (kinds.APPROVE, _ACTIVE, "kept"),
    ):
        merge = await _merge(store, words)
        await _review(store).decide_maintenance(
            merge.proposal, _decision(merge.proposal, kind=kind, suffix=words)
        )
        assert (await _now(store, merge))[0] is now
        for decide in (_keep, _drop):
            with pytest.raises(ValueError, match=f"already {words}"):
                await decide(store, merge, f"after-{words}")
    current = await store.get_entry(
        (await _merge(store, "dropped-2")).replacement.id, access_scope=_PRIVILEGED
    )
    assert await _review(store).waits_for_review(current)


async def test_one_rejected_before_is_not_listed_and_can_still_be_dropped(store) -> None:
    merge = await _merge(store)
    review = _review(store)
    with rejections_leave_the_replacement_pending(store):
        await review.decide_maintenance(
            merge.proposal,
            _decision(merge.proposal, kind=KnowledgeMaintenanceDecisionKind.REJECT, suffix="old"),
        )
    assert await _now(store, merge) == (_PENDING, [_ACTIVE, _ACTIVE])
    assert not await review.waits_for_review(merge.replacement)
    with pytest.raises(ValueError, match="already dropped"):
        await _keep(store, merge)
    dropped = await _drop(store, merge)
    assert dropped.entry.status is _ARCHIVED
    assert (await _drop(store, merge)).receipt.replayed


async def test_a_dropped_merge_does_not_say_that_its_text_is_wrong(store) -> None:
    """The rule remembers notes a reviewer turned down. A dropped merge only says that the
    notes shouldn't be one, so it is none of those, and doesn't hide one with its text."""

    merge = await _merge(store)
    await _drop(store, merge)
    rules = KnowledgeNoteRules(similar=SimilarNoteRule(word_threshold=0.9, rejected=True))

    async def propose(entry_id: str) -> None:
        note = KnowledgeEntry(
            id=entry_id,
            namespace="project:cayu",
            labels={"project": "cayu"},
            visibility=KnowledgeVisibility.PROJECT,
            text=merge.replacement.text,
            title=merge.replacement.title,
            status=_PENDING,
        )
        chunk = KnowledgeChunk(id=f"{entry_id}:c", entry_id=entry_id, chunk_index=0, text=note.text)
        await store.publish_entry_revision(
            note,
            [chunk],
            operation_id=f"propose-{entry_id}",
            access_scope=_PRIVILEGED,
            note_rules=rules,
        )

    await propose("fact")
    await _review(store).reject(
        "fact",
        expected_revision=1,
        operation_id="turned-down",
        reviewer_identity="person-one",
        reviewer_version="1",
    )
    with pytest.raises(KnowledgeNoteRefused) as refused:
        await propose("fact-again")
    assert (refused.value.entry_id, refused.value.status) == ("fact", _ARCHIVED)
    assert set(await _list(store, rejected=True, statuses=[_ARCHIVED])) == {
        "fact",
        merge.replacement.id,
    }


async def test_an_edit_or_a_copy_of_a_kept_merge_is_an_ordinary_proposal(store) -> None:
    merge = await _merge(store)
    kept = (await _keep(store, merge)).entry
    proposed = await propose_knowledge_edit(
        store,
        kept,
        text="The merged note, said better.",
        reason="Clearer.",
        proposer="application",
        access_scope=_PRIVILEGED,
    )
    edit = await store.get_entry(proposed.proposal_id, access_scope=_PRIVILEGED)
    assert (edit.source_type, edit.source_id) == (kept.source_type, kept.source_id)
    copy = merge.replacement.model_copy(update={"id": "copied"})
    await store.create_entry(copy, access_scope=_PRIVILEGED)
    review = _review(store)
    for entry in (edit, copy):
        assert await review.waits_for_review(entry)
        assert await review.merged_notes(entry) is None
    assert await review.review_merges([edit, copy]) == {}
    dropped = await review.reject(
        copy.id,
        expected_revision=1,
        operation_id="drop-copy",
        reviewer_identity="person-one",
        reviewer_version="1",
    )
    assert dropped.entry.status is _ARCHIVED
    became = await review.keep(
        edit.id, operation_id="keep-edit", reviewer_identity="person-one", reviewer_version="1"
    )
    assert (became.entry.id, became.entry.revision) == (kept.id, kept.revision + 1)
    assert became.entry.text == "The merged note, said better."


async def test_a_turned_down_edit_of_a_kept_merge_is_a_rejected_note(store) -> None:
    kept = (await _keep(store, await _merge(store))).entry
    proposed = await propose_knowledge_edit(
        store,
        kept,
        text="An edit that a reviewer turns down.",
        reason="Clearer.",
        proposer="application",
        access_scope=_PRIVILEGED,
    )
    await _review(store).reject(
        proposed.proposal_id,
        expected_revision=1,
        operation_id="turned-down",
        reviewer_identity="person-one",
        reviewer_version="1",
    )
    note = kept.model_copy(
        update={
            "id": "again",
            "revision": 1,
            "status": _PENDING,
            "text": "An edit that a reviewer turns down.",
            "source_type": None,
            "source_id": None,
            "metadata": {},
        }
    )
    with pytest.raises(KnowledgeNoteRefused) as refused:
        await store.publish_entry_revision(
            note,
            [KnowledgeChunk(id="again:c", entry_id="again", chunk_index=0, text=note.text)],
            operation_id="propose-again",
            access_scope=_PRIVILEGED,
            note_rules=KnowledgeNoteRules(
                similar=SimilarNoteRule(word_threshold=0.9, rejected=True)
            ),
        )
    assert refused.value.entry_id == proposed.proposal_id


async def test_a_repeated_maintenance_decision_is_replayed(store) -> None:
    """Also through a scope that can't read what the first one archived."""

    kinds = KnowledgeMaintenanceDecisionKind
    for kind in (kinds.REJECT, kinds.APPROVE):
        merge = await _merge(store, str(kind.value))
        decision = _decision(merge.proposal, kind=kind, suffix=str(kind.value))
        review = _review(store)
        assert _ARCHIVED not in review.access_scope.allowed_statuses
        first = await review.decide_maintenance(merge.proposal, decision)
        again = await review.decide_maintenance(merge.proposal, decision)
        assert again.replayed and again.model_copy(update={"replayed": False}) == first


async def test_a_drop_that_arrives_twice_at_once_is_one_drop(store) -> None:
    """The second one read the entry before the first one was recorded."""

    merge = await _merge(store)
    first = await _drop(store, merge)
    decision = KnowledgeRejectionDecision(
        reviewer_identity="person-one",
        reviewer_version="1",
        reason="They are about different things.",
        annotations={"channel": "test"},
    )
    again = await drop_merge(_review(store), merge.replacement, 1, "drop-1", decision)
    assert again is not None and again.receipt.replayed
    assert again.entry == first.entry
    with pytest.raises(ValueError, match="already dropped"):
        await drop_merge(_review(store), merge.replacement, 1, "drop-2", decision)


async def test_entries_are_read_together_as_each_would_be(store) -> None:
    merge = await _merge(store)
    ids = [merge.replacement.id, *(ref.entry_id for ref in merge.proposal.sources)]
    found = await store.get_entries([*ids, "absent", ids[0]], access_scope=_PRIVILEGED)
    assert found == {
        entry_id: await store.get_entry(entry_id, access_scope=_PRIVILEGED) for entry_id in ids
    }
    active = KnowledgeAccessScope.for_namespace(
        "project:cayu", allowed_visibilities=[KnowledgeVisibility.PROJECT]
    )
    assert set(await store.get_entries(ids, access_scope=active)) == set(ids[1:])
    assert await store.get_entries([], access_scope=_PRIVILEGED) == {}


async def _recreate(store: Any, entry_id: str, **changes: Any) -> KnowledgeEntry:
    """Delete an entry for good and create one under its ID, at revision 1 again."""

    entry = await store.get_entry(entry_id, access_scope=_PRIVILEGED)
    await store.delete_entry(
        entry_id, expected_revision=entry.revision, access_scope=_PRIVILEGED, hard=True
    )
    again = entry.model_copy(update={"revision": 1, **changes})
    await store.create_entry(again, access_scope=_PRIVILEGED)
    return again


@pytest.mark.parametrize("listed_first", [True, False])
@pytest.mark.parametrize("text", ["Something else entirely.", None])
async def test_a_note_created_again_is_not_the_one_that_was_merged(
    store, text, listed_first
) -> None:
    """Whatever its text: with another creation time it is another note."""

    merge = await _merge(store)
    review = _review(store)
    if listed_first:
        merges = await review.review_merges([merge.replacement])
        assert all(note.unchanged for note in merges[merge.replacement.id].notes)
    source = await store.get_entry(merge.proposal.sources[0].entry_id, access_scope=_PRIVILEGED)
    later = source.created_at + timedelta(days=1)
    again = await _recreate(
        store,
        source.id,
        created_at=later,
        updated_at=later,
        **({} if text is None else {"text": text}),
    )
    if not listed_first:
        merges = await review.review_merges([merge.replacement])
        first, *others = merges[merge.replacement.id].notes
        assert not first.unchanged and first.entry is None
        assert all(note.unchanged for note in others)
    approve = _decision(
        merge.proposal, kind=KnowledgeMaintenanceDecisionKind.APPROVE, suffix="direct"
    )
    with pytest.raises(KnowledgeMaintenanceStale):
        await review.decide_maintenance(merge.proposal, approve)
    with pytest.raises(KnowledgeMergeOutOfDate, match="nothing was merged"):
        await _keep(store, merge)
    assert await _now(store, merge) == (_ARCHIVED, [_ACTIVE, _ACTIVE])
    assert await store.get_entry(source.id, access_scope=_PRIVILEGED) == again
    assert merge.replacement.id not in await _list(store, statuses=[_PENDING])


async def test_a_note_restored_as_it_was_is_still_the_one_that_was_merged(store) -> None:
    merge = await _merge(store)
    await _recreate(store, merge.proposal.sources[0].entry_id)
    await _keep(store, merge)
    assert await _now(store, merge) == (_ACTIVE, [_ARCHIVED, _ARCHIVED])


async def test_a_confirmed_note_is_still_the_one_that_was_merged(store) -> None:
    merge = await _merge(store)
    await store.confirm_entry(
        merge.proposal.sources[0].entry_id, expected_revision=1, access_scope=_PRIVILEGED
    )
    await _keep(store, merge)
    assert await _now(store, merge) == (_ACTIVE, [_ARCHIVED, _ARCHIVED])


async def test_a_decision_is_replayed_after_a_note_was_created_again(store) -> None:
    for name, decide in (("kept", _keep), ("dropped", _drop)):
        merge = await _merge(store, name)
        first = await decide(store, merge, name)
        await _recreate(
            store, merge.proposal.sources[0].entry_id, text="Something else.", status=_ACTIVE
        )
        again = await decide(store, merge, name)
        assert again.entry == first.entry


@pytest.mark.parametrize("copied", [True, False])
async def test_a_replacement_created_again_is_not_the_merge(store, copied) -> None:
    """Its proposal went with it. One that still names it is hidden, any other is ordinary."""

    merge = await _merge(store)
    again = await _recreate(
        store,
        merge.replacement.id,
        **({} if copied else {"text": "Something else.", "source_type": None, "source_id": None}),
    )
    review = _review(store)
    assert await review.waits_for_review(again) is not copied
    if copied:
        for decide in (_keep, _drop):
            with pytest.raises(KeyError):
                await decide(store, merge)
    else:
        assert (await _drop(store, merge)).entry.status is _ARCHIVED
    assert (await _now(store, merge))[1] == [_ACTIVE, _ACTIVE]
