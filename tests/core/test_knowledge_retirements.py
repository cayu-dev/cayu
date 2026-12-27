"""Keeping or dropping a proposed retirement, whatever happens to the note meanwhile."""

from __future__ import annotations

from typing import Any

import pytest
from tests.core.test_knowledge_change_tools import _WHY, Policy, _call, _keep, _tools, _workflow
from tests.core.test_knowledge_flag_tool import (
    _OLD,
    _SEARCH,
    NAMESPACE,
    SCOPE,
    WINDOW,
    Script,
    _app,
    _current,
    _session,
    stores,
)

from cayu.knowledge._activation_rules import _validate_review_approval_authority
from cayu.knowledge.activation_contracts import (
    KnowledgeActivationSource,
    KnowledgeGovernanceMode,
    prepare_knowledge_activation_request,
)
from cayu.knowledge.corrections import KNOWLEDGE_RETIREMENT, knowledge_correction_id
from cayu.knowledge.governance import reviewed_approval_authority
from cayu.knowledge.records import (
    KnowledgeChunk,
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeEvidenceRole,
    KnowledgeStatus,
    KnowledgeVisibility,
)
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.storage.knowledge_review import KnowledgeCorrectionKept, KnowledgeReviewWorkflow

__all__ = ["stores"]

pytestmark = [pytest.mark.anyio, pytest.mark.store_semantics]

_PROPOSAL = knowledge_correction_id(WINDOW, KNOWLEDGE_RETIREMENT)
_ARCHIVED = KnowledgeStatus.ARCHIVED
_ALL = KnowledgeAccessScope.privileged()
_TEAM_A = KnowledgeAccessScope(
    allowed_namespaces=[NAMESPACE],
    required_labels={"team": "a"},
    allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
)


@pytest.fixture
async def proposed(stores):
    """A store with the note and its proposed retirement."""

    knowledge, notices = stores
    script = Script()
    app = _app(knowledge, notices, script, _tools()["retire"])
    try:
        _, made = await _session(app, script, "told", [_SEARCH, _call("retire")])
        assert made.structured["outcome"] == "proposed", made.content
    finally:
        await app.aclose()
    return knowledge


async def _edit(knowledge) -> None:
    entry = await _current(knowledge)
    await knowledge.append_entry_revision(
        entry.model_copy(update={"revision": entry.revision + 1, "text": "Returns: 45 days."}),
        expected_revision=entry.revision,
        access_scope=SCOPE,
    )


async def _archive(knowledge) -> None:
    await _workflow(knowledge).archive_reviewed(
        WINDOW.entry_id,
        expected_revision=1,
        operation_id="archived-by-hand",
        reviewer_identity="someone",
        reviewer_version="1",
    )


async def _delete(knowledge) -> None:
    await knowledge.delete_entry(WINDOW.entry_id, expected_revision=1, access_scope=SCOPE)


async def _drop(knowledge, operation_id: str = "drop-1", reviewer: str = "second"):
    return await _workflow(knowledge).reject(
        _PROPOSAL,
        expected_revision=1,
        operation_id=operation_id,
        reviewer_identity=reviewer,
        reviewer_version="1",
    )


def _before_publish(monkeypatch, knowledge, entry_id: str, happens) -> None:
    """Run ``happens`` once, just before the store publishes a revision of ``entry_id``."""

    publish, waiting = knowledge.publish_entry_revision, [happens]

    async def publishes(entry, *args, **kwargs):
        if entry.id == entry_id and waiting:
            await waiting.pop()()
        return await publish(entry, *args, **kwargs)

    monkeypatch.setattr(knowledge, "publish_entry_revision", publishes)


async def _was_ever_active(knowledge, entry_id: str) -> bool:
    review = _workflow(knowledge)
    latest = await review.get_review_entry(entry_id)
    assert latest is not None
    for revision in range(1, latest.revision + 1):
        found = await review.get_review_entry(entry_id, revision=revision)
        if found is not None and found.status is KnowledgeStatus.ACTIVE:
            return True
    return False


async def _stops() -> None:
    raise ConnectionError("stopped")


@pytest.mark.parametrize("meanwhile", [_edit, _archive, _delete])
@pytest.mark.parametrize("when", ["before", "during"])
async def test_a_note_that_changed_first_refuses_the_keep(
    proposed, monkeypatch, meanwhile, when
) -> None:
    if when == "before":
        await meanwhile(proposed)
    else:
        _before_publish(monkeypatch, proposed, WINDOW.entry_id, lambda: meanwhile(proposed))
    words = "isn't among the notes" if meanwhile is _delete else "has changed"
    for operation_id in ("keep-1", "keep-1", "keep-2"):
        with pytest.raises(ValueError, match=f"{words}.*drop the proposal"):
            await _keep(proposed, _PROPOSAL, operation_id)
    # What the reviewer wanted gone isn't kept under the proposal's id, and it can be dropped.
    assert (await _current(proposed, _PROPOSAL)).status is KnowledgeStatus.PENDING
    if meanwhile is _edit:
        assert (await _current(proposed)).text == "Returns: 45 days."
    dropped = await _drop(proposed)
    assert dropped.entry.status is _ARCHIVED
    assert not await _was_ever_active(proposed, _PROPOSAL)


async def test_keeping_never_makes_the_proposal_active_and_records_who_did_it(proposed) -> None:
    kept = await _keep(proposed, _PROPOSAL)
    assert isinstance(kept, KnowledgeCorrectionKept) and not kept.replayed
    review = _workflow(proposed)
    ended = await review.get_archived(_PROPOSAL)
    assert ended is not None and ended.revision == 2
    assert not await _was_ever_active(proposed, _PROPOSAL)
    decision = await review.archived_decision(ended)
    assert decision == {
        "decision": "archive",
        "decided_by": "reviewer",
        "reason": f"Retired {WINDOW.entry_id}.",
    }
    # It was kept, so it isn't among what reviewers turned down.
    listed = await review.list_archived(dropped=True)
    assert [item.entry.id for item in listed.entries] == []
    with pytest.raises(ValueError, match="already kept: it retired"):
        await _drop(proposed)


@pytest.mark.parametrize("then", ["same", "other", "drop"])
async def test_a_keep_cut_short_after_the_note_is_finished_by_the_next_decision(
    proposed, monkeypatch, then
) -> None:
    with monkeypatch.context() as patched:
        _before_publish(patched, proposed, _PROPOSAL, _stops)
        with pytest.raises(ConnectionError):
            await _keep(proposed, _PROPOSAL)
    # The note is retired; the proposal is left waiting, never active.
    assert await _current(proposed) is None
    assert (await _current(proposed, _PROPOSAL)).status is KnowledgeStatus.PENDING
    if then == "same":
        kept = await _keep(proposed, _PROPOSAL)
        assert isinstance(kept, KnowledgeCorrectionKept) and kept.replayed
        assert (kept.entry.id, kept.entry.status) == (WINDOW.entry_id, _ARCHIVED)
    else:
        with pytest.raises(ValueError, match="already kept: it retired"):
            await (_drop(proposed) if then == "drop" else _keep(proposed, _PROPOSAL, "keep-2"))
    kept = await _workflow(proposed).kept_correction(_PROPOSAL)
    assert kept is not None and (kept.operation_id, kept.reviewer_identity) == (
        "keep-1",
        "reviewer",
    )
    assert not await _was_ever_active(proposed, _PROPOSAL)


async def test_a_keep_cut_short_before_the_note_changes_nothing(proposed, monkeypatch) -> None:
    with monkeypatch.context() as patched:
        _before_publish(patched, proposed, WINDOW.entry_id, _stops)
        with pytest.raises(ConnectionError):
            await _keep(proposed, _PROPOSAL)
    assert (await _current(proposed)).revision == 1
    assert (await _current(proposed, _PROPOSAL)).status is KnowledgeStatus.PENDING
    assert not (await _keep(proposed, _PROPOSAL)).replayed


@pytest.mark.parametrize("same", [True, False])
async def test_two_keeps_at_once_retire_the_note_once(proposed, monkeypatch, same) -> None:
    async def first() -> None:
        await _keep(proposed, _PROPOSAL)

    _before_publish(monkeypatch, proposed, WINDOW.entry_id, first)
    if same:
        assert (await _keep(proposed, _PROPOSAL)).replayed
    else:
        with pytest.raises(ValueError, match="already kept: it retired"):
            await _keep(proposed, _PROPOSAL, "keep-2")
    kept = await _workflow(proposed).kept_correction(_PROPOSAL)
    assert kept is not None and kept.operation_id == "keep-1" and kept.entry.revision == 2


async def test_a_drop_that_meets_a_keep_says_the_note_was_retired(proposed, monkeypatch) -> None:
    async def keeps() -> None:
        with monkeypatch.context() as patched:
            _before_publish(patched, proposed, _PROPOSAL, _stops)
            with pytest.raises(ConnectionError):
                await _keep(proposed, _PROPOSAL)

    # The note is archived after the drop looked and before it is written.
    _before_publish(monkeypatch, proposed, _PROPOSAL, keeps)
    with pytest.raises(ValueError, match="already kept: it retired"):
        await _drop(proposed)
    kept = await _workflow(proposed).kept_correction(_PROPOSAL)
    assert kept is not None and kept.reviewer_identity == "reviewer"
    assert not await _was_ever_active(proposed, _PROPOSAL)


async def test_no_write_makes_a_proposed_retirement_active(proposed) -> None:
    proposal = await _current(proposed, _PROPOSAL)
    active = proposal.model_copy(update={"revision": 2, "status": KnowledgeStatus.ACTIVE})
    chunks = await proposed.read_chunks(_PROPOSAL, access_scope=SCOPE)
    authority = reviewed_approval_authority(
        prepare_knowledge_activation_request(
            proposal,
            chunks,
            access_scope=SCOPE,
            operation_id="approve-1",
            governance_mode=KnowledgeGovernanceMode.REVIEWED,
            source=KnowledgeActivationSource.REVIEW_APPROVAL,
            expected_revision=1,
        ),
        reviewer_identity="reviewer",
        reviewer_version="1",
    )
    with pytest.raises(ValueError, match="retire"):
        _validate_review_approval_authority(authority, access_scope=SCOPE)
    writes = [
        _workflow(proposed).approve(
            _PROPOSAL, operation_id="o", reviewer_identity="reviewer", reviewer_version="1"
        ),
        proposed.approve_pending_entry(authority, access_scope=SCOPE),
        proposed.transition_entry_status(
            _PROPOSAL,
            expected_revision=1,
            access_scope=SCOPE,
            from_status=KnowledgeStatus.PENDING,
            to_status=KnowledgeStatus.ACTIVE,
        ),
        proposed.append_entry_revision(active, expected_revision=1, access_scope=SCOPE),
        proposed.publish_entry_revision(
            active,
            [
                chunk.model_copy(update={"id": f"{chunk.id}:2", "entry_revision": 2})
                for chunk in chunks
            ],
            access_scope=SCOPE,
            operation_id="publish-1",
            expected_revision=1,
        ),
    ]
    for write in writes:
        with pytest.raises(ValueError, match="retire"):
            await write
    assert (await _current(proposed, _PROPOSAL)).status is KnowledgeStatus.PENDING


async def test_the_rule_sees_the_note_that_would_go_as_it_is(stores) -> None:
    knowledge, notices = stores
    await knowledge.create_entry(
        KnowledgeEntry(
            id="sure",
            namespace=NAMESPACE,
            title="Shoes",
            text="Returns window for shoes is 30 days.",
            confidence=0.95,
            created_by="ada",
            metadata={"team": "returns"},
        ),
        [KnowledgeChunk(id="sure-1", entry_id="sure", chunk_index=0, text="Shoes: 30 days.")],
        evidence=[
            KnowledgeEvidence(
                id=name,
                entry_id="sure",
                source_type="document",
                source_id=name,
                source_revision="v1",
                role=role,
            )
            for name, role in (
                ("page", KnowledgeEvidenceRole.SUPPORTING),
                ("mail", KnowledgeEvidenceRole.CONTRADICTING),
            )
        ],
        access_scope=SCOPE,
    )
    script, rule = Script(), Policy()
    app = _app(knowledge, notices, script, _tools(rule)["retire"])
    try:
        _, made = await _session(app, script, "told", [_SEARCH, _call("retire", entry_id="sure")])
        assert made.structured["outcome"] == "applied", made.content
    finally:
        await app.aclose()
    [request] = rule.requests
    shown = request.candidate_entry
    assert (shown.confidence, shown.created_by, shown.title) == (0.95, "ada", "Shoes")
    assert shown.metadata == {"team": "returns"}
    assert [chunk.text for chunk in request.chunks] == ["Shoes: 30 days."]
    assert [item.source_id for item in request.evidence] == ["page"]
    assert [item.source_id for item in request.candidate_contradicting] == ["mail"]
    asked = request.candidate_retirement
    assert (asked.reason, asked.requested_by, asked.session_id) == (_WHY, "support", "told")
    assert _OLD not in str(request)


async def test_who_proposed_a_retirement_cannot_keep_it(proposed) -> None:
    proposer: Any = (await _current(proposed, _PROPOSAL)).created_by
    with pytest.raises(ValueError, match="someone else"):
        await _workflow(proposed).keep(
            _PROPOSAL, operation_id="own", reviewer_identity=proposer, reviewer_version="1"
        )
    assert (await _current(proposed)).revision == 1


async def _another_revision(knowledge, **changes) -> None:
    entry = await _current(knowledge)
    await knowledge.append_entry_revision(
        entry.model_copy(update={"revision": entry.revision + 1, **changes}),
        expected_revision=entry.revision,
        access_scope=_ALL,
    )


async def _move_team(knowledge) -> None:
    await _another_revision(knowledge, labels={"team": "secret-b"})


async def _narrow(knowledge) -> None:
    await _another_revision(knowledge, visibility=KnowledgeVisibility.SESSION)


async def _delete_for_good(knowledge) -> None:
    current = await knowledge.get_entry(WINDOW.entry_id, access_scope=_ALL)
    await knowledge.delete_entry(
        WINDOW.entry_id, expected_revision=current.revision, access_scope=_ALL, hard=True
    )


def _team_a(knowledge, *, narrow: bool) -> KnowledgeReviewWorkflow:
    """Team A's reviewers, on a store scope of their own or on one that reads everything."""

    return KnowledgeReviewWorkflow(
        knowledge,
        access_scope=_TEAM_A if narrow else _ALL,
        namespace=NAMESPACE,
        labels={"team": "a"},
    )


async def _proposed_for_team_a(stores, change: str):
    """A store with a note of team A and a proposed ``change`` of it."""

    knowledge, notices = stores
    await _delete_for_good(knowledge)
    await knowledge.create_entry(
        KnowledgeEntry(
            id=WINDOW.entry_id,
            namespace=NAMESPACE,
            title="Returns window",
            text=_OLD,
            labels={"team": "a"},
        ),
        access_scope=_ALL,
    )
    script = Script()
    app = _app(knowledge, notices, script, _tools()[change])
    try:
        _, made = await _session(app, script, "told", [_SEARCH, _call(change)])
        assert made.structured["outcome"] == "proposed", made.content
    finally:
        await app.aclose()
    return knowledge


@pytest.fixture
async def proposed_to_a(stores):
    return await _proposed_for_team_a(stores, "retire")


def _decide(review: KnowledgeReviewWorkflow, decision: str, operation_id: str):
    decide = {"operation_id": operation_id, "reviewer_version": "1"}
    if decision == "keep":
        return review.keep(_PROPOSAL, reviewer_identity="reviewer", **decide)
    return review.reject(_PROPOSAL, expected_revision=1, reviewer_identity="second", **decide)


_LEAVES = [_move_team, _narrow, _delete_for_good]


@pytest.mark.parametrize("leaves", _LEAVES)
@pytest.mark.parametrize("narrow", [True, False])
async def test_a_note_that_left_the_reviewers_refuses_the_keep_and_lets_the_drop(
    proposed_to_a, leaves, narrow
) -> None:
    if leaves is _narrow and not narrow:
        pytest.skip("A scope that reads everything still reads a narrower note.")
    review = _team_a(proposed_to_a, narrow=narrow)
    await leaves(proposed_to_a)
    waiting = await review.list_pending()
    assert [item.entry.id for item in waiting.entries] == [_PROPOSAL]
    with pytest.raises(ValueError) as refused:
        await _decide(review, "keep", "keep-1")
    # The same words wherever the note went, and none about where that is.
    assert str(refused.value) == (
        f"{WINDOW.entry_id!r}, which {_PROPOSAL!r} asked to retire, isn't among the notes you "
        "review any more, so nothing was retired; drop the proposal."
    )
    dropped = await _decide(review, "drop", "drop-1")
    assert dropped.entry.status is _ARCHIVED and "secret-b" not in repr(dropped)
    assert (await _decide(review, "drop", "drop-1")).receipt.replayed
    assert (await review.list_pending()).entries == []
    assert not await _was_ever_active(proposed_to_a, _PROPOSAL)


@pytest.mark.parametrize("leaves", [_move_team, _delete_for_good])
async def test_a_note_that_leaves_while_it_is_kept_refuses_the_keep(
    proposed_to_a, monkeypatch, leaves
) -> None:
    _before_publish(monkeypatch, proposed_to_a, WINDOW.entry_id, lambda: leaves(proposed_to_a))
    review = _team_a(proposed_to_a, narrow=False)
    with pytest.raises(ValueError, match="isn't among the notes you review any more"):
        await _decide(review, "keep", "keep-1")
    assert (await _decide(review, "drop", "drop-1")).entry.status is _ARCHIVED


async def _bring_back_elsewhere(knowledge) -> None:
    archived = await knowledge.get_entry(WINDOW.entry_id, access_scope=_ALL)
    await knowledge.append_entry_revision(
        archived.model_copy(
            update={
                "revision": archived.revision + 1,
                "status": KnowledgeStatus.ACTIVE,
                "labels": {"team": "secret-b"},
            }
        ),
        expected_revision=archived.revision,
        access_scope=_ALL,
    )


@pytest.mark.parametrize("leaves", [_bring_back_elsewhere, _delete_for_good])
@pytest.mark.parametrize("narrow", [True, False])
@pytest.mark.parametrize("then", ["keep", "drop"])
async def test_a_keep_cut_short_is_known_after_the_note_left(
    proposed_to_a, monkeypatch, leaves, narrow, then
) -> None:
    review = _team_a(proposed_to_a, narrow=narrow)
    with monkeypatch.context() as patched:
        _before_publish(patched, proposed_to_a, _PROPOSAL, _stops)
        with pytest.raises(ConnectionError):
            await _decide(review, "keep", "keep-1")
    await leaves(proposed_to_a)
    for _ in range(2):
        with pytest.raises(ValueError, match="already kept: it retired") as told:
            await _decide(review, then, "next-1")
        assert "secret-b" not in str(told.value)
    # Settled, and recorded as kept rather than as turned down.
    assert (await review.list_pending()).entries == []
    ended = await review.get_archived(_PROPOSAL)
    assert ended is not None
    assert (await review.archived_decision(ended))["decision"] == "archive"
    assert (await review.list_archived(dropped=True)).entries == []


async def test_a_kept_retirement_reads_as_kept_after_its_note_left(proposed_to_a) -> None:
    review = _team_a(proposed_to_a, narrow=False)
    await _decide(review, "keep", "keep-1")
    await _bring_back_elsewhere(proposed_to_a)
    with pytest.raises(ValueError, match="already kept: it retired"):
        await _decide(review, "drop", "drop-1")
    ended = await review.get_archived(_PROPOSAL)
    assert ended is not None
    assert (await review.archived_decision(ended))["decided_by"] == "reviewer"
