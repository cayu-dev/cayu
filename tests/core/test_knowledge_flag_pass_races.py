"""A maintenance pass changes a flag only while it is the one the pass judged."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, NamedTuple
from uuid import uuid4

import pytest
from tests.core.test_knowledge_check_maintenance import stores as store_pair  # noqa: F401

from cayu.knowledge.checks import (
    KnowledgeCheck,
    KnowledgeChecks,
    KnowledgeCheckVerdict,
    KnowledgeCorrection,
    knowledge_check_producer,
)
from cayu.knowledge.flag_maintenance import KnowledgeFlagMaintenance
from cayu.knowledge.flags import (
    KnowledgeFlag,
    knowledge_flag_key,
    list_knowledge_flags,
    raise_knowledge_flag,
    resolve_knowledge_flag,
)
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.records import KnowledgeEntry, KnowledgeRevisionRef
from cayu.notices import NoticeConflict, NoticeStore
from cayu.storage import KnowledgeAccessScope

pytestmark = pytest.mark.anyio

SCOPE = KnowledgeAccessScope.privileged()
REASON = "row_changed"


class Stores(NamedTuple):
    knowledge: Any
    notices: NoticeStore
    #: Unique to each test, as its namespace is: a module's tests share a Postgres database.
    entry_id: str

    def ref(self, revision: int = 1) -> KnowledgeRevisionRef:
        return KnowledgeRevisionRef(entry_id=self.entry_id, revision=revision)

    async def flag(self, revision: int = 1, text: str | None = None) -> KnowledgeFlag:
        return await raise_knowledge_flag(
            self.notices, self.ref(revision), REASON, "The row changed", text=text
        )

    async def edit(self) -> None:
        entry = await self.knowledge.get_entry(self.entry_id, access_scope=SCOPE)
        await self.knowledge.append_entry_revision(
            entry.model_copy(
                update={"revision": 2, "text": "Ten days.", "updated_at": datetime.now(UTC)}
            ),
            expected_revision=1,
            access_scope=SCOPE,
        )

    async def open_revisions(self) -> list[int]:
        flags = await list_knowledge_flags(self.notices, entry_ids=[self.entry_id])
        return [flag.ref.revision for flag in flags]


@pytest.fixture
async def stores(store_pair):  # noqa: F811
    knowledge, notices = store_pair
    entry_id = f"returns-{uuid4().hex}"
    now = datetime.now(UTC)
    await knowledge.create_entry(
        KnowledgeEntry(
            id=entry_id, text="Thirty days.", namespace=entry_id, created_at=now, updated_at=now
        ),
        access_scope=SCOPE,
    )
    return Stores(knowledge, notices, entry_id)


async def _pass(stores: Stores, verdict: str, meanwhile: Callable[[], Awaitable[Any]]) -> Any:
    """One pass whose only check answers ``verdict`` after ``meanwhile`` has happened."""

    knowledge, notices, namespace = stores

    async def run(_subject: Any) -> KnowledgeCheckVerdict:
        await meanwhile()
        return getattr(KnowledgeCheckVerdict, verdict)()

    check = KnowledgeCheck(id="rows", reasons=frozenset({REASON}), run=run, without_basis=True)
    producer = knowledge_check_producer(
        KnowledgeChecks([check]), knowledge, notices, namespace=namespace, access_scope=SCOPE
    )
    return await KnowledgeFlagMaintenance(
        knowledge, notices, namespace=namespace, access_scope=SCOPE, producers=[producer]
    ).run()


async def _nothing() -> None:
    return None


@pytest.mark.parametrize("verdict", ["cannot_tell", "still_correct"])
async def test_a_flag_on_a_revision_the_pass_never_read_stays(stores, verdict) -> None:
    async def edited_and_flagged() -> None:
        await stores.edit()
        await stores.flag(2)

    result = await _pass(stores, verdict, edited_and_flagged)
    assert await stores.open_revisions() == [2]
    assert result.resolved == ()


async def test_a_flag_resolved_meanwhile_is_not_opened_again(stores) -> None:
    await stores.flag()
    result = await _pass(
        stores,
        "cannot_tell",
        lambda: resolve_knowledge_flag(stores.notices, stores.ref(), REASON),
    )
    assert await stores.open_revisions() == []
    notice = await stores.notices.get_notice(knowledge_flag_key(stores.ref(), REASON))
    assert notice is not None and (notice.status, notice.occurrence) == ("resolved", 1)
    assert result.raised == ()


@pytest.mark.parametrize("verdict", ["cannot_tell", "still_correct"])
async def test_a_flag_raised_meanwhile_waits_for_the_next_pass(stores, verdict) -> None:
    result = await _pass(stores, verdict, stores.flag)
    assert await stores.open_revisions() == [1]
    assert result.resolved == ()


@pytest.mark.parametrize("change", ["updated", "opened_again", "acknowledged"])
async def test_a_flag_changed_meanwhile_is_not_the_one_the_pass_judged(stores, change) -> None:
    before = await stores.flag()

    async def changed() -> None:
        if change == "acknowledged":
            await stores.notices.acknowledge_notice(
                before.notice.key, before.notice.occurrence, by="reviewer"
            )
            return
        if change == "opened_again":
            await resolve_knowledge_flag(stores.notices, stores.ref(), REASON)
        await stores.flag(text="It changed again.")

    result = await _pass(stores, "still_correct", changed)
    assert result.resolved == ()
    notice = await stores.notices.get_notice(before.notice.key)
    assert notice is not None
    assert notice.status == ("acknowledged" if change == "acknowledged" else "open")


async def test_a_flag_still_as_the_pass_read_it_is_resolved(stores) -> None:
    await stores.flag()
    result = await _pass(stores, "still_correct", _nothing)
    assert [flag.ref for flag in result.resolved] == [stores.ref()]
    assert await stores.open_revisions() == []
    # Kept by a check that couldn't tell, a flag still settles once its revision is replaced.
    await stores.flag()
    result = await _pass(stores, "cannot_tell", stores.edit)
    assert [flag.ref for flag in result.resolved] == [stores.ref()]


@pytest.mark.parametrize("flagged_before", [False, True])
async def test_a_flag_the_pass_replaced_with_its_own_correction_settles(
    stores, flagged_before
) -> None:
    knowledge, notices, namespace = stores
    if flagged_before:
        await stores.flag(text="What an earlier pass found.")

    async def wrong(_subject: Any) -> KnowledgeCheckVerdict:
        return KnowledgeCheckVerdict.wrong(
            REASON,
            KnowledgeContradictionEvidence(source="rows", summary="It says ten days now."),
            correction=KnowledgeCorrection(text="Ten days."),
        )

    check = KnowledgeCheck(id="rows", reasons=frozenset({REASON}), run=wrong, without_basis=True)
    producer = knowledge_check_producer(
        KnowledgeChecks([check], wrong="correct"),
        knowledge,
        notices,
        namespace=namespace,
        access_scope=SCOPE,
    )
    result = await KnowledgeFlagMaintenance(
        knowledge, notices, namespace=namespace, access_scope=SCOPE, producers=[producer]
    ).run()
    entry = await knowledge.get_entry(stores.entry_id, access_scope=SCOPE)
    assert (entry.revision, entry.text) == (2, "Ten days.")
    assert [flag.ref for flag in result.resolved] == [stores.ref()]
    assert await stores.open_revisions() == []


async def test_only_the_pass_that_resolved_a_flag_reports_it(stores) -> None:
    await stores.flag()
    result = await _pass(
        stores,
        "still_correct",
        lambda: resolve_knowledge_flag(stores.notices, stores.ref(), REASON),
    )
    assert result.resolved == ()
    assert await stores.open_revisions() == []


async def test_corrected_revisions_settle_without_the_read_budget(stores, monkeypatch) -> None:
    from cayu.knowledge import flag_maintenance

    # No entry may be read to settle a flag: the router already saw the revision replaced.
    monkeypatch.setattr(flag_maintenance, "MAX_KNOWLEDGE_FLAG_SETTLE_READS", 0)
    knowledge, notices, namespace = stores

    async def wrong(_subject: Any) -> KnowledgeCheckVerdict:
        return KnowledgeCheckVerdict.wrong(
            REASON,
            KnowledgeContradictionEvidence(source="rows", summary="It says ten days now."),
            correction=KnowledgeCorrection(text="Ten days."),
        )

    check = KnowledgeCheck(id="rows", reasons=frozenset({REASON}), run=wrong, without_basis=True)
    producer = knowledge_check_producer(
        KnowledgeChecks([check], wrong="correct"),
        knowledge,
        notices,
        namespace=namespace,
        access_scope=SCOPE,
    )
    result = await KnowledgeFlagMaintenance(
        knowledge, notices, namespace=namespace, access_scope=SCOPE, producers=[producer]
    ).run()
    assert [flag.ref for flag in result.resolved] == [stores.ref()]


async def test_a_notice_is_resolved_only_while_it_is_the_one_seen(stores) -> None:
    key = f"notice-{stores.entry_id}"
    seen = await stores.notices.raise_notice(key, "Failing")
    current = await stores.notices.raise_notice(key, "Failing", text="Twice now.")
    with pytest.raises(NoticeConflict) as conflict:
        await stores.notices.resolve_notice(key, seen=seen)
    assert conflict.value.notice == current
    resolved = await stores.notices.resolve_notice(key, seen=current)
    assert resolved is not None and resolved.status == "resolved"
    # Someone who read it open learns that it was resolved meanwhile, not that they did it.
    with pytest.raises(NoticeConflict):
        await stores.notices.resolve_notice(key, seen=current)
