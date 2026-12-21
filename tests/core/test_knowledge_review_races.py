"""A verdict belongs to the revision the recheck read, even across a concurrent edit."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.test_knowledge_cannot_tell_flags import (
    REF,
    SCOPE,
    WAIT,
    _app,
    _cannot_tell,
    _entry,
    _pass,
    _pass_checks,
    _registry,
    _use,
)
from tests.core.test_knowledge_flag_tool import stores as stores
from tests.core.test_knowledge_review_settle import ASKS, _edit
from tests.core.test_knowledge_review_wait import _ask

from cayu.knowledge._cannot_tell_flags import RECHECK_CANNOT_TELL_REASON, cannot_tell_settlement
from cayu.knowledge.at_use import knowledge_use_notes
from cayu.knowledge.checks import (
    KnowledgeCheckBinding,
    KnowledgeChecks,
    KnowledgeCorrection,
    scoped_knowledge_reader,
)
from cayu.knowledge.corrections import knowledge_correction_id, propose_knowledge_correction
from cayu.knowledge.flags import StoreFlags
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.storage import KnowledgeStatus
from cayu.storage.knowledge_review import KnowledgeCorrectionKept, KnowledgeReviewWorkflow

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
async def _subject(stores):
    knowledge, _ = stores
    await knowledge.create_entry(_entry(), access_scope=SCOPE)


async def _change(knowledge, notices, how):
    settle = cannot_tell_settlement(notices, checks=ASKS)
    if how == "edit":
        assert (await _edit(knowledge, settle))["revision"] == 2
        return
    if how == "retire":
        await knowledge.transition_entry_status(
            REF.entry_id,
            expected_revision=1,
            access_scope=SCOPE,
            from_status=KnowledgeStatus.ACTIVE,
            to_status=KnowledgeStatus.ARCHIVED,
        )
    else:
        await propose_knowledge_correction(
            scoped_knowledge_reader(knowledge, SCOPE),
            await knowledge.get_entry(REF.entry_id, access_scope=SCOPE),
            KnowledgeCorrection(text="Moved."),
            reason="plain_gone",
            check_id="plain",
            evidence=KnowledgeContradictionEvidence(source="files", summary="It moved."),
            at=datetime.now(UTC),
        )
        kept = await KnowledgeReviewWorkflow(knowledge, access_scope=SCOPE).keep(
            knowledge_correction_id(REF, "plain_gone"),
            operation_id="keep",
            reviewer_identity="person",
            reviewer_version="1",
        )
        assert isinstance(kept, KnowledgeCorrectionKept) and kept.entry.revision == 2
    await settle(REF, knowledge)


@pytest.mark.parametrize("how", ["edit", "retire", "keep"])
@pytest.mark.parametrize("when", ["model", "resolved", "writing", "written"])
async def test_change_during_recheck(stores, monkeypatch, how, when):
    knowledge, notices = stores
    provider = _cannot_tell()
    app = _app(provider)
    paused, resume = asyncio.Event(), asyncio.Event()
    stream, publish = provider.stream, notices.raise_notice

    async def answer(request):
        if when in ("model", "resolved"):
            paused.set()
            await resume.wait()
        async for event in stream(request):
            yield event

    async def write(*args, **kwargs):
        if when == "writing":
            paused.set()
            await resume.wait()
        notice = await publish(*args, **kwargs)
        if when == "written":
            paused.set()
            await resume.wait()
        return notice

    monkeypatch.setattr(provider, "stream", answer)
    monkeypatch.setattr(notices, "raise_notice", write)
    try:
        task = asyncio.create_task(
            _use(_registry(app, ask_wait=timedelta(seconds=WAIT)), knowledge, notices)
        )
        try:
            await asyncio.wait_for(paused.wait(), WAIT)
            if when == "resolved":
                # A different use asked while this model was still answering.
                await _ask(notices)
            if when == "written":
                await notices.acknowledge_notice((await _question(notices)).key, 1, by="person")
            await _change(knowledge, notices, how)
        finally:
            resume.set()
            notes = await task
        question = await _question(notices)
        assert question is None or question.status == "resolved"
        if when == "model":
            assert question is None
        if when == "resolved":
            assert question.occurrence == 1
        assert REF not in notes.awaiting
    finally:
        await app.aclose()


async def test_a_pass_cannot_publish_a_question_after_its_routing_read(stores, monkeypatch):
    knowledge, notices = stores
    app = _app(_cannot_tell())
    paused, resume = asyncio.Event(), asyncio.Event()
    publish = notices.raise_notice

    async def write(*args, **kwargs):
        paused.set()
        await resume.wait()
        return await publish(*args, **kwargs)

    monkeypatch.setattr(notices, "raise_notice", write)
    try:
        task = asyncio.create_task(_pass(knowledge, notices, _pass_checks(app)).run())
        try:
            await asyncio.wait_for(paused.wait(), WAIT)
            await _change(knowledge, notices, "edit")
        finally:
            resume.set()
            await task
        question = await _question(notices)
        assert question is None or question.status == "resolved"
    finally:
        await app.aclose()


@pytest.mark.parametrize("with_reader", [True, False])
async def test_an_open_question_read_before_an_edit_cannot_offer_a_wait(
    stores, monkeypatch, with_reader
):
    knowledge, notices = stores
    await _ask(notices)
    listed, resume = asyncio.Event(), asyncio.Event()
    read = notices.list_notices_with_prefixes

    async def snapshot(*args, **kwargs):
        found = await read(*args, **kwargs)
        listed.set()
        await resume.wait()
        return found

    monkeypatch.setattr(notices, "list_notices_with_prefixes", snapshot)
    checks = KnowledgeChecks(ask_on_cannot_tell=True, ask_wait=timedelta(seconds=WAIT))
    task = asyncio.create_task(
        knowledge_use_notes(
            [REF],
            flags=notices,
            checks=KnowledgeCheckBinding(checks, notices=notices),
            knowledge=scoped_knowledge_reader(knowledge, SCOPE) if with_reader else None,
        )
    )
    try:
        await asyncio.wait_for(listed.wait(), WAIT)
        await _change(knowledge, notices, "edit")
    finally:
        resume.set()
        notes = await task
    assert REF not in notes.awaiting


async def test_a_background_recheck_cannot_ask_across_an_edit(stores, monkeypatch):
    knowledge, notices = stores
    app = _app(_cannot_tell())
    paused, resume = asyncio.Event(), asyncio.Event()
    publish = notices.raise_notice
    writing = []

    async def write(*args, **kwargs):
        writing.append(asyncio.current_task())
        paused.set()
        await resume.wait()
        return await publish(*args, **kwargs)

    monkeypatch.setattr(notices, "raise_notice", write)
    try:
        notes = await _use(_registry(app, while_rechecking="proceed"), knowledge, notices)
        assert REF in notes.rechecking
        try:
            await asyncio.wait_for(paused.wait(), WAIT)
            await _change(knowledge, notices, "edit")
        finally:
            resume.set()
            await asyncio.gather(*writing)
        question = await _question(notices)
        assert question is None or question.status == "resolved"
    finally:
        await app.aclose()


async def test_a_reader_limited_to_active_entries_can_settle_a_racing_retirement(
    stores, monkeypatch
):
    knowledge, notices = stores
    scope = SCOPE.model_copy(update={"allowed_statuses": [KnowledgeStatus.ACTIVE]})
    app = _app(_cannot_tell())
    publish = notices.raise_notice

    async def retire_then_write(*args, **kwargs):
        await _change(knowledge, notices, "retire")
        return await publish(*args, **kwargs)

    monkeypatch.setattr(notices, "raise_notice", retire_then_write)
    try:
        notes = await knowledge_use_notes(
            [REF],
            flags=notices,
            knowledge=scoped_knowledge_reader(knowledge, scope),
            checks=KnowledgeCheckBinding(
                _registry(app, ask_wait=timedelta(seconds=WAIT)), notices=notices
            ),
        )
        assert REF not in notes.awaiting
        assert (await _question(notices)).status == "resolved"
    finally:
        await app.aclose()


async def test_cancelling_the_publisher_after_commit_cannot_skip_settlement(stores):
    from cayu.knowledge._cannot_tell_flags import RECHECK_CANNOT_TELL_REASON, publish_question
    from cayu.knowledge.flag_maintenance import KnowledgeFlagFinding

    knowledge, notices = stores
    checking, release = asyncio.Event(), asyncio.Event()
    finding = KnowledgeFlagFinding(ref=REF, reason=RECHECK_CANNOT_TELL_REASON, title="Asked")

    async def read(entry_id):
        if await _question(notices) is not None:
            checking.set()
            await release.wait()
        return await knowledge.get_entry(entry_id, access_scope=SCOPE)

    class Writer:
        async def raise_notice(self, key, title, **kwargs):
            await _change(knowledge, notices, "edit")
            return await notices.raise_notice(key, title, **kwargs)

        async def resolve_notice(self, key, *, seen=None):
            return await notices.resolve_notice(key, seen=seen)

    task = asyncio.create_task(
        publish_question(
            StoreFlags(notices, await knowledge.read_store_identity(), writer=Writer()),
            finding,
            read,
        )
    )
    try:
        await asyncio.wait_for(checking.wait(), WAIT)
        task.cancel()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert (await _question(notices)).status == "resolved"


@pytest.mark.parametrize("via", ["cancel", "deadline"])
@pytest.mark.parametrize("read_fails", [False, True])
async def test_cancel_while_the_writer_is_parked_after_commit(stores, via, read_fails):
    from cayu.knowledge._cannot_tell_flags import ask_about_cannot_tell
    from cayu.knowledge.checks import KnowledgeCheckVerdict

    knowledge, notices = stores
    committed, checked = asyncio.Event(), asyncio.Event()
    verdict = KnowledgeCheckVerdict.cannot_tell(
        KnowledgeContradictionEvidence(source="files", summary="Could not find it.")
    )

    class Publisher:
        async def get_entry(self, entry_id):
            if committed.is_set():
                checked.set()
                if read_fails:
                    raise RuntimeError("read failed")
            return await knowledge.get_entry(entry_id, access_scope=SCOPE)

        async def raise_notice(self, key, title, **kwargs):
            await _change(knowledge, notices, "edit")
            await notices.raise_notice(key, title, **kwargs)
            committed.set()
            await asyncio.Event().wait()

        async def resolve_notice(self, key, *, seen=None):
            return await notices.resolve_notice(key, seen=seen)

    publisher = Publisher()
    deadline = asyncio.timeout(None)

    async def ask():
        async with deadline:
            await ask_about_cannot_tell(publisher, notices, REF, verdict, knowledge=publisher)

    task = asyncio.create_task(ask())
    await asyncio.wait_for(committed.wait(), WAIT)
    if via == "deadline":
        deadline.reschedule(asyncio.get_running_loop().time())
        with pytest.raises(TimeoutError):
            await task
    else:
        task.cancel("stop")
        with pytest.raises(asyncio.CancelledError, match="stop"):
            await task
    assert checked.is_set()
    if not read_fails:
        assert (await _question(notices)).status == "resolved"


@pytest.mark.parametrize("cancel_at", ["write", "read"])
async def test_a_cancelled_publisher_stops_waiting_for_a_stuck_read(stores, cancel_at):
    from cayu.knowledge._cannot_tell_flags import RECHECK_CANNOT_TELL_REASON, publish_question
    from cayu.knowledge.at_use import DEFAULT_KNOWLEDGE_FLAG_LOOKUP_SECONDS
    from cayu.knowledge.flag_maintenance import KnowledgeFlagFinding

    knowledge, notices = stores
    committed, checking, release, ended = (asyncio.Event() for _ in range(4))
    finding = KnowledgeFlagFinding(ref=REF, reason=RECHECK_CANNOT_TELL_REASON, title="Asked")

    async def read(entry_id):
        if committed.is_set():
            checking.set()
            try:
                await release.wait()
            finally:
                ended.set()
        return await knowledge.get_entry(entry_id, access_scope=SCOPE)

    class Writer:
        async def raise_notice(self, key, title, **kwargs):
            notice = await notices.raise_notice(key, title, **kwargs)
            committed.set()
            if cancel_at == "write":
                await release.wait()
            return notice

    task = asyncio.create_task(
        publish_question(
            StoreFlags(notices, await knowledge.read_store_identity(), writer=Writer()),
            finding,
            read,
        )
    )
    try:
        parked = committed if cancel_at == "write" else checking
        await asyncio.wait_for(parked.wait(), WAIT)
        task.cancel("stop")
        await asyncio.wait_for(checking.wait(), WAIT)
        done, _ = await asyncio.wait([task], timeout=2 * DEFAULT_KNOWLEDGE_FLAG_LOOKUP_SECONDS)
        assert task in done
        with pytest.raises(asyncio.CancelledError, match="stop"):
            await task
        await asyncio.wait_for(ended.wait(), WAIT)
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


async def _question(notices):
    """The question asked about ``REF``, under the key without a store or its store's."""

    from cayu.knowledge.flags import current_knowledge_flags

    found = await current_knowledge_flags(
        notices, [REF], statuses=("open", "acknowledged", "resolved")
    )
    asked = [flag for flag in found.get(REF, ()) if flag.reason == RECHECK_CANNOT_TELL_REASON]
    return asked[0].notice if asked else None
