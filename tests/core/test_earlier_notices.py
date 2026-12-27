"""An occurrence of a notice that a later one replaced stays readable as it stood."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.test_notice_text_audience import backend  # noqa: F401 - the three stores

from cayu.knowledge.flags import (
    knowledge_evidence_audience,
    knowledge_flag,
    knowledge_flag_for_reader,
    raise_knowledge_flag,
    resolve_knowledge_flag,
)
from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.notices import InMemoryNoticeStore, NoticeQuestion, notice_text_audience
from cayu.storage._notice_schema import EARLIER_NOTICES_REVISION, NOTICE_REVISION
from cayu.storage.migrations import revision

pytestmark = pytest.mark.anyio


async def test_each_occurrence_keeps_its_text_values_and_how_it_ended(backend) -> None:  # noqa: F811
    store = backend.open()
    try:
        await store.raise_notice(
            "k", "First", text="one", role="analyst", fields={"n": 1}, text_audience="few"
        )
        await store.raise_notice(
            "k", "First", text="updated", role="analyst", fields={"n": 2}, text_audience="few"
        )
        await store.acknowledge_notice("k", 1, by="ada", reason="Looking.")
        first = await store.resolve_notice("k", reason="Fixed.")
        second = await store.raise_notice("k", "Second", question=NoticeQuestion(choices=("a",)))
        # An update of an occurrence isn't one of its own.
        [kept] = await store.list_earlier_notices("k", limit=5)
        assert kept == first.model_copy(update={"replaced_at": second.raised_at})
        assert (kept.text, kept.role, kept.fields[0].value) == ("updated", "analyst", "2")
        assert (kept.acknowledged_by, kept.acknowledged_reason) == ("ada", "Looking.")
        assert kept.resolved_reason == "Fixed." and notice_text_audience(kept) == "few"

        answered = await store.answer_notice("k", 2, "a", by="bob")
        third = await store.raise_notice("k", "Third", reopen=2)
        kept = await store.get_notice_occurrence("k", 2)
        assert kept == answered.model_copy(update={"replaced_at": third.raised_at})
        assert (kept.answer.text, kept.answer.by, kept.question_state) == ("a", "bob", "answered")

        assert await store.get_notice("k") == await store.get_notice_occurrence("k", 3) == third
        assert third.replaced_at is None
        assert await store.get_notice_occurrence("k", 4) is None
        assert await store.get_notice_occurrence("other", 1) is None
        assert await store.list_earlier_notices("other", limit=5) == []
        # Newest first, in pages.
        page = await store.list_earlier_notices("k", limit=1)
        rest = await store.list_earlier_notices("k", limit=1, before=page[-1].occurrence)
        assert [n.occurrence for n in (*page, *rest)] == [2, 1]
        assert await store.list_earlier_notices("k", limit=1, before=1) == []
        # They are neither listed nor counted.
        everything = ("open", "acknowledged", "resolved")
        assert await store.list_notices(limit=9, statuses=everything) == [third]
        assert await store.count_notices(statuses=everything) == 1
    finally:
        await store.close()


async def test_a_question_replaced_unanswered_waits_on_nobody(backend, monkeypatch) -> None:  # noqa: F811
    store = backend.open()
    try:
        answer_by = datetime.now(UTC) + timedelta(hours=1)
        await store.raise_notice("k", "A?", question=NoticeQuestion(answer_by=answer_by))
        await store.raise_notice("k", "B?", question=NoticeQuestion())
        kept = await store.get_notice_occurrence("k", 1)
        assert (kept.status, kept.question_state, kept.waits_on_person) == (
            "open",
            "withdrawn",
            False,
        )
        # The deadline that passes afterwards doesn't rewrite what happened.
        monkeypatch.setattr("cayu.notices._now", lambda: answer_by + timedelta(hours=1))
        assert kept.question_state == "withdrawn"
    finally:
        await store.close()


async def test_raisings_at_once_leave_each_occurrence_once(backend) -> None:  # noqa: F811
    stores = [backend.open()] if backend.name == "memory" else [backend.open() for _ in range(3)]
    try:

        async def cycle(store, name: str) -> None:
            for n in range(5):
                await store.raise_notice("k", f"{name}{n}", text=f"{name}{n}")
                await store.resolve_notice("k")

        await asyncio.gather(*(cycle(store, f"w{i}-") for i, store in enumerate(stores)))
        current = await stores[0].get_notice("k")
        kept = await stores[-1].list_earlier_notices("k", limit=100)
        assert [n.occurrence for n in kept] == list(range(current.occurrence - 1, 0, -1))
        assert all(n.status == "resolved" and n.text == n.title for n in kept)
        assert len({n.title for n in (*kept, current)}) == current.occurrence
    finally:
        for store in stores:
            await store.close()


async def test_an_occurrence_an_older_release_replaced_is_missing_and_no_other(
    backend,  # noqa: F811
) -> None:
    if backend.name == "memory":
        pytest.skip("One process.")
    store = backend.open()
    try:
        first = await store.raise_notice("k", "First")
        # What a release without the table writes when it raises a resolved notice again.
        record = first.model_copy(update={"occurrence": 2, "title": "Second"}).model_dump_json()
        await backend.execute(
            "UPDATE cayu_notices SET notice_json = ? WHERE notice_key = 'k'", (record,)
        )
        await store.resolve_notice("k")
        await store.raise_notice("k", "Third")
        assert await store.get_notice_occurrence("k", 1) is None
        assert [n.title for n in await store.list_earlier_notices("k", limit=5)] == ["Second"]
    finally:
        await store.close()


async def test_an_earlier_flag_keeps_the_audience_of_its_own_evidence(backend) -> None:  # noqa: F811
    store = backend.open()
    ref = KnowledgeRevisionRef(entry_id="returns", revision=1)
    support = KnowledgeAccessScope.for_namespace("support")
    elsewhere = KnowledgeAccessScope.for_namespace("elsewhere")
    try:
        for text, scope in (("private", elsewhere), ("shared", support)):
            flag = await raise_knowledge_flag(
                store,
                ref,
                "changed",
                "Old",
                text=text,
                audience=knowledge_evidence_audience([scope]),
            )
            if text == "private":
                await resolve_knowledge_flag(store, ref, "changed")
        [earlier] = await store.list_earlier_notices(flag.notice.key, limit=5)

        def shown(notice, reader) -> str | None:
            found = knowledge_flag(notice)
            assert found is not None
            return knowledge_flag_for_reader(found, reader, ()).notice.text

        current = await store.get_notice(flag.notice.key)
        assert (shown(current, support), shown(earlier, support)) == ("shared", None)
        assert (shown(current, elsewhere), shown(earlier, elsewhere)) == (None, "private")
    finally:
        await store.close()


async def test_a_store_that_does_not_keep_them_says_so() -> None:
    class Plain(InMemoryNoticeStore):
        keeps_earlier = False

    store = Plain()
    await store.raise_notice("k", "First")
    await store.resolve_notice("k")
    await store.raise_notice("k", "Second")
    assert await store.get_notice_occurrence("k", 1) is None
    with pytest.raises(NotImplementedError, match="keeps_earlier"):
        await store.list_earlier_notices("k", limit=1)
    for bad in (0, True, "1"):
        with pytest.raises(ValueError):
            await store.get_notice_occurrence("k", bad)
        with pytest.raises(ValueError):
            await InMemoryNoticeStore().list_earlier_notices("k", limit=1, before=bad)


def test_the_revision_adds_a_table_and_keeps_the_floor() -> None:
    added = revision(EARLIER_NOTICES_REVISION)
    assert added.kind == "additive"
    assert added.compatible_from == revision(NOTICE_REVISION).compatible_from
