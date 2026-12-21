"""Editing, retiring or correcting an entry resolves the question asked about the revision
it leaves (``recheck_cannot_tell``) once the change is stored, and only that question."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from tests.core.test_knowledge_cannot_tell_flags import KEY, REF, SCOPE, Counting, _entry, stores
from tests.core.test_knowledge_review_wait import _ask
from tests.core.test_knowledge_review_wake import _EARLY_ID, _swept, _World

from cayu.knowledge._cannot_tell_flags import cannot_tell_settlement
from cayu.knowledge._flag_settlement import KnowledgeSettlementRefused, revise_knowledge_entry
from cayu.knowledge.checks import (
    KnowledgeChecks,
    KnowledgeCorrection,
    knowledge_checks_scope,
    scoped_knowledge_reader,
)
from cayu.knowledge.corrections import apply_knowledge_correction
from cayu.knowledge.flags import knowledge_flag_key, raise_knowledge_flag
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.storage import InMemoryKnowledgeStore, KnowledgeStatus

pytestmark = pytest.mark.anyio
_ = stores  # the fixture, parametrized over memory and SQLite
OTHER = knowledge_flag_key(REF, "plain_gone")
ASKS = KnowledgeChecks(ask_on_cannot_tell=True)


class Writer:
    """Resolves in ``notices`` as the app would, recording each key; or fails."""

    def __init__(self, notices, fail: bool = False) -> None:
        self.notices, self.fail, self.resolved = notices, fail, []

    async def raise_notice(self, key, title, **options):
        return await self.notices.raise_notice(key, title, **options)

    async def resolve_notice(self, key, *, seen=None):
        self.resolved.append(key)
        if self.fail:
            raise RuntimeError("notice store unavailable")
        return await self.notices.resolve_notice(key, seen=seen)


async def _flagged(notices, acknowledged: bool = False) -> None:
    await _ask(notices)
    await raise_knowledge_flag(notices, REF, "plain_gone", "The file is gone")
    if acknowledged:
        await notices.acknowledge_notice(KEY, 1, by="person")


async def _edit(knowledge, settle, entry=None, **edit):
    entry = entry or await knowledge.get_entry(REF.entry_id, access_scope=SCOPE)
    options = {"text": "Moved.", "expected_revision": 1, "by": "person", "access_scope": SCOPE}
    return await revise_knowledge_entry(knowledge, entry, settle=settle, **{**options, **edit})


async def _status(notices, key: str = KEY) -> str:
    return (await notices.get_notice(key)).status


@pytest.mark.parametrize("acknowledged", [False, True])
async def test_an_edit_resolves_only_the_question_on_the_revision_it_leaves(
    stores, acknowledged
) -> None:
    knowledge, notices = stores
    await _flagged(notices, acknowledged)
    writer = Writer(notices)
    edited = await _edit(knowledge, cannot_tell_settlement(notices, writer, ASKS))
    assert edited["revision"] == 2 and writer.resolved == [KEY]
    # Acknowledged or not, as the flag maintenance pass resolves a moved-on revision's.
    question = await notices.get_notice(KEY)
    assert question.status == "resolved"
    assert (question.acknowledged_by is not None) is acknowledged
    # Another reason's flag is its producer's to settle, as before.
    assert await _status(notices, OTHER) == "open"
    # A replay reads it again and writes nothing more.
    assert (await _edit(knowledge, cannot_tell_settlement(notices, writer, ASKS)))["replayed"]
    assert writer.resolved == [KEY]


@pytest.mark.parametrize("change", ["same text", "title only", "lost to another edit"])
async def test_an_edit_that_publishes_nothing_leaves_the_question_open(stores, change) -> None:
    knowledge, notices = stores
    await _flagged(notices)
    writer = Writer(notices)
    settle = cannot_tell_settlement(notices, writer, ASKS)
    seen = await knowledge.get_entry(REF.entry_id, access_scope=SCOPE)
    if change == "same text":
        assert (await _edit(knowledge, settle, text=seen.text))["changed"] is False
    else:
        if change == "title only":
            edit = {"text": None, "title": "Parsing", "notices": notices}
        else:
            await _edit(knowledge, None, text="Moved elsewhere.", by="someone else")
            edit = {}
        with pytest.raises(KnowledgeSettlementRefused) as refused:
            await _edit(knowledge, settle, seen, **edit)
        assert refused.value.kind == "conflict"
    assert writer.resolved == [] and await _status(notices) == "open"


async def test_a_replay_resolves_what_the_first_attempt_left_open(stores) -> None:
    knowledge, notices = stores
    await _flagged(notices)
    await _edit(knowledge, None)
    assert await _status(notices) == "open"
    writer = Writer(notices)
    assert (await _edit(knowledge, cannot_tell_settlement(notices, writer, ASKS)))["replayed"]
    assert writer.resolved == [KEY] and await _status(notices) == "resolved"


async def test_a_failed_edit_keeps_the_question_and_a_failed_resolve_keeps_the_edit(
    stores, monkeypatch
) -> None:
    knowledge, notices = stores
    await _flagged(notices)
    writer = Writer(notices)

    async def down(*args, **kwargs):
        raise RuntimeError("knowledge store unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(knowledge, "append_entry_revision", down)
        with pytest.raises(RuntimeError):
            await _edit(knowledge, cannot_tell_settlement(notices, writer, ASKS))
    assert writer.resolved == [] and await _status(notices) == "open"
    failing = Writer(notices, fail=True)
    assert (await _edit(knowledge, cannot_tell_settlement(notices, failing, ASKS)))["revision"] == 2
    # Left open for the flag maintenance pass, which settles a moved-on revision's flag.
    assert failing.resolved == [KEY] and await _status(notices) == "open"


async def test_without_a_question_or_with_the_option_off_nothing_more_is_written() -> None:
    knowledge, notices = InMemoryKnowledgeStore(), Counting()
    await knowledge.create_entry(_entry(), access_scope=SCOPE)
    writer = Writer(notices)
    await _edit(knowledge, cannot_tell_settlement(notices, writer, ASKS))
    # The question raised before questions named their store, and the one naming it.
    assert (notices.reads, writer.resolved) == (2, [])
    # Off, or without a notice store: no settlement, so not even that read.
    assert cannot_tell_settlement(notices, writer, KnowledgeChecks()) is None
    assert cannot_tell_settlement(None, writer, ASKS) is None


@pytest.mark.parametrize("racing", ["pass", "acknowledge"])
async def test_a_question_settled_at_the_same_moment_ends_resolved(racing) -> None:
    class Racing(Counting):
        async def get_notice(self, key):
            found = await super().get_notice(key)
            if self.reads == 1:
                # Between this read and the resolve.
                if racing == "pass":
                    await self.resolve_notice(key)
                else:
                    await self.acknowledge_notice(key, 1, by="person")
            return found

    knowledge, notices = InMemoryKnowledgeStore(), Racing()
    await knowledge.create_entry(_entry(), access_scope=SCOPE)
    await _ask(notices)
    assert (await _edit(knowledge, cannot_tell_settlement(notices, None, ASKS)))["revision"] == 2
    question = await notices.get_notice(KEY)
    assert question.status == "resolved"
    assert (question.acknowledged_by == "person") is (racing == "acknowledge")


@pytest.mark.parametrize("bound", [True, False])
async def test_a_published_correction_resolves_the_question_where_checks_are_bound(
    stores, bound
) -> None:
    knowledge, notices = stores
    await _flagged(notices)
    writer, entry = Writer(notices), await knowledge.get_entry(REF.entry_id, access_scope=SCOPE)
    found = {
        "reason": "plain_gone",
        "check_id": "plain",
        "evidence": KnowledgeContradictionEvidence(source="files", summary="It moved."),
        "at": datetime.now(UTC),
    }
    with knowledge_checks_scope(ASKS if bound else None, notices=notices, writer=writer):
        reader = scoped_knowledge_reader(knowledge, SCOPE)
        fixed = KnowledgeCorrection(text="Moved.")
        assert await apply_knowledge_correction(reader, entry, fixed, **found)
    # Unbound (a scheduled pass), the flag maintenance pass settles it.
    assert await _status(notices) == ("resolved" if bound else "open")
    assert writer.resolved == ([KEY] if bound else [])


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("how", ["edit", "archive", "edit in the store"])
async def test_a_waiting_session_wakes_once_the_entry_is_edited_or_archived(
    backend, how, tmp_path
) -> None:
    async with _World(backend, tmp_path) as world:
        await world.run()
        assert await world.wake_ids() == ["1"]
        writer = world.notices if how == "edit in the store" else world.app
        settle = cannot_tell_settlement(world.notices, writer, world.checks)
        if how == "archive":
            await world.knowledge.transition_entry_status(
                REF.entry_id,
                expected_revision=1,
                access_scope=SCOPE,
                from_status=KnowledgeStatus.ACTIVE,
                to_status=KnowledgeStatus.ARCHIVED,
            )
            await settle(REF, world.knowledge)
        else:
            await _edit(world.knowledge, settle)
        await _swept(world.app)
        # Through the app the sweep makes the early attempt at once; through the store
        # alone the worker's reconcile pass finds the question settled.
        fast = ["1"] if how == "edit in the store" else ["1", _EARLY_ID]
        assert await world.wake_ids() == fast
        assert await world.work() == 1 and world.clock.now < world.end
        await world.woke()
