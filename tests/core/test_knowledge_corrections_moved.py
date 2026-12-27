"""Keeping a proposed correction whose note left the reviewers meanwhile."""

from __future__ import annotations

import pytest
from tests.core.test_knowledge_flag_tool import WINDOW, stores
from tests.core.test_knowledge_retirements import (
    _ALL,
    _OLD,
    _before_publish,
    _delete_for_good,
    _move_team,
    _narrow,
    _proposed_for_team_a,
    _stops,
    _team_a,
)

from cayu.knowledge.corrections import knowledge_correction_id
from cayu.knowledge.records import KnowledgeStatus

__all__ = ["stores"]

pytestmark = [pytest.mark.anyio, pytest.mark.store_semantics]

_PROPOSAL = knowledge_correction_id(WINDOW, "revise")


@pytest.fixture
async def corrected(stores):
    return await _proposed_for_team_a(stores, "revise")


async def _keep(review):
    return await review.keep(
        _PROPOSAL, operation_id="keep-1", reviewer_identity="reviewer", reviewer_version="1"
    )


async def _read(knowledge, entry_id: str):
    return await knowledge.get_entry(entry_id, access_scope=_ALL)


@pytest.mark.parametrize("leaves", [_move_team, _narrow, _delete_for_good])
@pytest.mark.parametrize("narrow", [True, False])
async def test_a_note_that_left_before_the_keep_refuses_it_and_lets_the_drop(
    corrected, leaves, narrow
) -> None:
    if leaves is _narrow and not narrow:
        pytest.skip("A scope that reads everything still reads a narrower note.")
    review = _team_a(corrected, narrow=narrow)
    await leaves(corrected)
    with pytest.raises(ValueError) as refused:
        await _keep(review)
    assert str(refused.value) == (
        f"{WINDOW.entry_id!r}, which {_PROPOSAL!r} corrects, isn't among the notes you review "
        "any more, so nothing was corrected; drop the proposal."
    )
    dropped = await review.reject(
        _PROPOSAL,
        expected_revision=1,
        operation_id="drop-1",
        reviewer_identity="second",
        reviewer_version="1",
    )
    assert dropped.entry.status is KnowledgeStatus.ARCHIVED


@pytest.mark.parametrize("leaves", [_move_team, _delete_for_good])
@pytest.mark.parametrize("between", ["approval and read", "read and write"])
async def test_a_note_that_leaves_during_the_keep_is_left_as_an_edited_one_is(
    corrected, monkeypatch, leaves, between
) -> None:
    review = _team_a(corrected, narrow=False)
    name = "approve_pending_entry" if between == "approval and read" else "append_entry_revision"
    real = getattr(corrected, name)

    async def moved(*args, **kwargs):
        monkeypatch.setattr(corrected, name, real)
        if name == "append_entry_revision":
            await leaves(corrected)
            return await real(*args, **kwargs)
        done = await real(*args, **kwargs)
        await leaves(corrected)
        return done

    monkeypatch.setattr(corrected, name, moved)
    # The same keep again answers the same.
    for _ in range(2):
        kept = await _keep(review)
        assert kept.entry.id == _PROPOSAL and kept.entry.status is KnowledgeStatus.ACTIVE
        assert "secret-b" not in repr(kept)
    note = await _read(corrected, WINDOW.entry_id)
    assert note is None or note.text == _OLD


@pytest.mark.parametrize("narrow", [True, False])
async def test_an_applied_correction_is_ended_after_its_note_moved(
    corrected, monkeypatch, narrow
) -> None:
    review = _team_a(corrected, narrow=narrow)
    with monkeypatch.context() as patched:
        _before_publish(patched, corrected, _PROPOSAL, _stops)
        with pytest.raises(ConnectionError):
            await _keep(review)
    applied = await _read(corrected, WINDOW.entry_id)
    assert applied.revision == 2 and applied.text != _OLD
    await _move_team(corrected)
    for _ in range(2):
        assert "secret-b" not in repr(await _keep(review))
    answered = await review.kept_correction(_PROPOSAL)
    proposal = await _read(corrected, _PROPOSAL)
    if narrow:
        # A scope of the team's own can't tell that it was applied, so the text stays.
        assert answered is None and proposal.status is KnowledgeStatus.ACTIVE
    else:
        # The revision it became was the team's, so the keep is still answered with it.
        assert answered is not None and answered.entry.revision == 2
        assert proposal.status is KnowledgeStatus.ARCHIVED
