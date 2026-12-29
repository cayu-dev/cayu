"""A wrong verdict that knows the fix proposes the correction for review."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from cayu.knowledge._flag_settlement import revise_knowledge_entry
from cayu.knowledge._flag_views import knowledge_flag_detail
from cayu.knowledge.at_use import (
    KNOWLEDGE_CORRECTION_INFIX,
    KNOWLEDGE_WRONG_PREFIX,
    KNOWLEDGE_WRONG_WITHHELD_SUFFIX,
    MAX_KNOWLEDGE_WRONG_LINE_BYTES,
    KnowledgeWrongNote,
    is_knowledge_check_line,
    knowledge_use_notes,
)
from cayu.knowledge.checks import (
    KnowledgeBasisRefresh,
    KnowledgeCheck,
    KnowledgeCheckBinding,
    KnowledgeChecks,
    KnowledgeCheckSubject,
    KnowledgeCheckVerdict,
    KnowledgeCorrection,
    knowledge_check_producer,
    knowledge_checks_scope,
)
from cayu.knowledge.corrections import (
    KNOWLEDGE_CORRECTION_METADATA_KEY,
    knowledge_correction_id,
    knowledge_correction_target,
)
from cayu.knowledge.flags import list_knowledge_flags, raise_knowledge_flag
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.records import (
    KnowledgeBasisItem,
    KnowledgeBasisRequirement,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.knowledge.search import KnowledgeListQuery
from cayu.notices import InMemoryNoticeStore
from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest
from cayu.storage.knowledge_review import KnowledgeReviewWorkflow
from cayu.storage.memory import InMemoryKnowledgeStore, KnowledgeAccessScope
from cayu.tools.base import ToolContext
from cayu.tools.knowledge import ReadKnowledgeTool, SearchKnowledgeTool

_SCOPE = KnowledgeAccessScope.privileged()
NOTE = KnowledgeRevisionRef(entry_id="refunds", revision=1)
REASON = "function_renamed"
_OBSERVED = datetime.now(UTC) - timedelta(days=30)
_OLD = "Refunds are computed by compute_refund in the billing module."
_NEW = "Refunds are computed by calculate_refund in the billing module."
_EVIDENCE = KnowledgeContradictionEvidence(
    source="code-index", summary="compute_refund is now named calculate_refund."
)


class Renamed:
    """A check that finds the function renamed and, unless told otherwise, knows the fix."""

    def __init__(self, *, correction: KnowledgeCorrection | None = None, fixed: bool = True):
        self.correction = correction or KnowledgeCorrection(
            text=_NEW,
            basis=(
                KnowledgeBasisRefresh(
                    kind="function", reference="calculate_refund", fingerprint="d2"
                ),
            ),
        )
        self.fixed = fixed
        self.calls = 0

    async def __call__(self, subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        self.calls += 1
        return KnowledgeCheckVerdict.wrong(
            REASON,
            _EVIDENCE,
            title="Names a function that was renamed",
            correction=self.correction if self.fixed else None,
        )

    def check(self, **fields) -> KnowledgeCheck:
        return KnowledgeCheck(id="function-names", reasons=frozenset({REASON}), run=self, **fields)


async def _store(
    *, basis: bool = True, requirement: KnowledgeBasisRequirement | None = None
) -> InMemoryKnowledgeStore:
    store = InMemoryKnowledgeStore(access_scope=_SCOPE)
    await KnowledgeIndexer(store).index_text(
        KnowledgeIndexRequest(
            entry_id="refunds",
            text=_OLD,
            title="Refund computation",
            basis=(
                [
                    KnowledgeBasisItem(
                        kind="function",
                        reference="compute_refund",
                        fingerprint="d1",
                        observed_at=_OBSERVED,
                    )
                ]
                if basis
                else []
            ),
        )
    )
    # The rule comes after the entry was kept, which keeps it readable as it is.
    store._set_basis_requirement(requirement)
    return store


async def _notes(store, checks, notices, *, session_id="session_1", scope=_SCOPE, refs=(NOTE,)):
    from cayu.knowledge.checks import scoped_knowledge_reader

    return await knowledge_use_notes(
        list(refs),
        flags=notices,
        knowledge=scoped_knowledge_reader(store, scope),
        session_id=session_id,
        checks=KnowledgeCheckBinding(checks, notices=notices),
    )


async def _proposal(store):
    return await store.get_entry(knowledge_correction_id(NOTE, REASON), access_scope=_SCOPE)


def _workflow(store) -> KnowledgeReviewWorkflow:
    return KnowledgeReviewWorkflow(store, access_scope=_SCOPE)


# ---------------------------------------------------------------------------
# The verdict
# ---------------------------------------------------------------------------


def test_only_a_wrong_verdict_carries_a_correction() -> None:
    correction = KnowledgeCorrection(text=_NEW)
    verdict = KnowledgeCheckVerdict.wrong(REASON, _EVIDENCE, correction=correction)
    assert verdict.correction == correction
    assert KnowledgeCheckVerdict.wrong(REASON, _EVIDENCE).correction is None
    with pytest.raises(ValueError, match="correction"):
        KnowledgeCheckVerdict(outcome="cannot_tell", correction=correction)
    with pytest.raises(ValueError):
        KnowledgeCorrection(text="   ")
    with pytest.raises(ValueError, match="wrong"):
        KnowledgeChecks(wrong="publish")  # type: ignore[arg-type]
    assert KnowledgeChecks().wrong == "propose"


def test_the_line_for_a_wrong_revision_is_bounded_and_recognized() -> None:
    withheld = KnowledgeWrongNote(title="Renamed").line()
    assert withheld == KNOWLEDGE_WRONG_PREFIX + "Renamed" + KNOWLEDGE_WRONG_WITHHELD_SUFFIX
    long = KnowledgeWrongNote(title="t" * 5000, correction="c" * 5000).line()
    assert KNOWLEDGE_CORRECTION_INFIX in long
    assert len(long.encode("utf-8")) <= MAX_KNOWLEDGE_WRONG_LINE_BYTES
    assert is_knowledge_check_line(withheld) and is_knowledge_check_line(long)
    assert not is_knowledge_check_line("May be out of date: x")
    redacted = KnowledgeWrongNote(title="T", correction="token abc").line(
        lambda text: text.replace("abc", "[redacted]")
    )
    assert redacted.endswith("token [redacted]")


# ---------------------------------------------------------------------------
# Propose
# ---------------------------------------------------------------------------


def test_a_wrong_verdict_with_a_fix_proposes_it_and_the_model_uses_it() -> None:
    async def run():
        store = await _store()
        notices = InMemoryNoticeStore()
        check = Renamed()
        notes = await _notes(store, KnowledgeChecks([check.check()]), notices)
        return store, notices, notes

    store, notices, notes = asyncio.run(run())
    proposal = asyncio.run(_proposal(store))
    assert proposal is not None and proposal.status is KnowledgeStatus.PENDING
    assert proposal.text == _NEW
    assert (proposal.namespace, proposal.kind, proposal.title) == (
        "default",
        "fact",
        "Refund computation",
    )
    assert proposal.created_by == "knowledge-check:function-names"
    recorded = proposal.metadata[KNOWLEDGE_CORRECTION_METADATA_KEY]
    assert (recorded["entry_id"], recorded["revision"], recorded["reason"]) == (
        "refunds",
        1,
        REASON,
    )
    assert recorded["check_id"] == "function-names"
    assert recorded["evidence"] == _EVIDENCE.model_dump(mode="json")
    assert knowledge_correction_target(proposal) == (NOTE, REASON)
    # The check said what the corrected text rests on; the runner dated it.
    assert [(item.kind, item.reference, item.fingerprint) for item in proposal.basis] == [
        ("function", "calculate_refund", "d2")
    ]
    # The old text is withheld and the correction shown, marked unreviewed.
    assert NOTE in notes.withheld
    assert notes.check_state(NOTE) == "withheld"
    [line] = notes.check_lines(NOTE)
    assert line.startswith(KNOWLEDGE_WRONG_PREFIX + "Names a function that was renamed")
    assert line.endswith(KNOWLEDGE_CORRECTION_INFIX + _NEW)
    assert [flag.reason for flag in notes.flags_for(NOTE)] == [REASON]
    # The flag is raised as for any wrong verdict.
    flags = asyncio.run(list_knowledge_flags(notices, statuses=("open",)))
    assert [(flag.ref, flag.reason) for flag in flags] == [(NOTE, REASON)]


def test_without_a_basis_the_correction_rests_on_the_revisions_sources_unfingerprinted() -> None:
    async def run():
        store = await _store()
        check = Renamed(correction=KnowledgeCorrection(text=_NEW, title="Refunds"))
        await _notes(store, KnowledgeChecks([check.check()]), InMemoryNoticeStore())
        return await _proposal(store)

    proposal = asyncio.run(run())
    assert proposal.title == "Refunds"
    assert [(item.kind, item.reference, item.fingerprint) for item in proposal.basis] == [
        ("function", "compute_refund", None)
    ]


def test_the_same_finding_again_writes_no_second_proposal() -> None:
    async def run():
        store = await _store()
        notices = InMemoryNoticeStore()
        check = Renamed()
        checks = KnowledgeChecks([check.check()])
        # Two sessions meet the wrong revision at once, then more sessions later.
        first, second = await asyncio.gather(
            _notes(store, checks, notices, session_id="a"),
            _notes(store, checks, notices, session_id="b"),
        )
        third = await _notes(store, checks, notices, session_id="c")
        pending = await store.list_entries(
            KnowledgeListQuery(statuses=[KnowledgeStatus.PENDING]), access_scope=_SCOPE
        )
        return first, second, third, pending

    first, second, third, pending = asyncio.run(run())
    assert [item.entry.id for item in pending.entries] == [knowledge_correction_id(NOTE, REASON)]
    for notes in (first, second, third):
        assert notes.check_lines(NOTE)[0].endswith(_NEW)


def test_a_wrong_verdict_without_a_fix_behaves_as_before() -> None:
    async def run():
        store = await _store()
        notices = InMemoryNoticeStore()
        notes = await _notes(store, KnowledgeChecks([Renamed(fixed=False).check()]), notices)
        return notes, await _proposal(store)

    notes, proposal = asyncio.run(run())
    assert proposal is None
    assert not notes.withheld and not notes.wrong
    assert notes.check_lines(NOTE) == []
    assert [flag.reason for flag in notes.flags_for(NOTE)] == [REASON]


def test_a_reader_whose_scope_admits_no_pending_entries_sees_the_flag_alone() -> None:
    active_only = KnowledgeAccessScope(allow_all_namespaces=True)

    async def run():
        store = InMemoryKnowledgeStore()
        await KnowledgeIndexer(store, access_scope=_SCOPE).index_text(
            KnowledgeIndexRequest(entry_id="refunds", text=_OLD)
        )
        notices = InMemoryNoticeStore()
        checks = KnowledgeChecks([Renamed().check(without_basis=True)])
        notes = await _notes(store, checks, notices, scope=active_only)
        proposal = await store.get_entry(knowledge_correction_id(NOTE, REASON), access_scope=_SCOPE)
        return notes, proposal

    notes, proposal = asyncio.run(run())
    assert proposal is None
    assert not notes.withheld
    assert [flag.reason for flag in notes.flags_for(NOTE)] == [REASON]


def test_a_store_requiring_a_basis_refuses_a_correction_with_none_and_the_flag_stands() -> None:
    async def run():
        store = await _store(basis=False, requirement=KnowledgeBasisRequirement())
        notices = InMemoryNoticeStore()
        check = Renamed(correction=KnowledgeCorrection(text=_NEW))
        notes = await _notes(store, KnowledgeChecks([check.check(without_basis=True)]), notices)
        return notes, await _proposal(store)

    notes, proposal = asyncio.run(run())
    assert proposal is None
    assert not notes.withheld
    assert [flag.reason for flag in notes.flags_for(NOTE)] == [REASON]


def test_a_persons_still_correct_stands_against_a_correction() -> None:
    async def run():
        store = await _store()
        notices = InMemoryNoticeStore()
        flag = await raise_knowledge_flag(
            notices,
            NOTE,
            REASON,
            "Renamed",
            text=f"Contradicted by {_EVIDENCE.source}: {_EVIDENCE.summary}",
        )
        await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="person")
        check = Renamed()
        checks = KnowledgeChecks([check.check()])
        notes = await _notes(store, checks, notices)
        producer = knowledge_check_producer(
            checks, store, notices, namespace="default", access_scope=_SCOPE
        )
        await producer.scan()
        return notes, await _proposal(store), check.calls

    notes, proposal, calls = asyncio.run(run())
    assert calls == 1  # the scheduled pass reruns it; use doesn't
    assert proposal is None
    assert not notes.withheld


def test_the_scheduled_pass_proposes_too_and_use_then_shows_it() -> None:
    async def run():
        store = await _store()
        notices = InMemoryNoticeStore()
        checks = KnowledgeChecks([Renamed().check()])
        producer = knowledge_check_producer(
            checks, store, notices, namespace="default", access_scope=_SCOPE
        )
        scan = await producer.scan()
        proposal = await _proposal(store)
        # The pass's flag, as the maintenance pass would raise it.
        [finding] = scan.findings
        await raise_knowledge_flag(
            notices, finding.ref, finding.reason, finding.title, text=finding.flag_text
        )
        again = await producer.scan()
        notes = await _notes(store, checks, notices)
        return proposal, again, notes

    proposal, again, notes = asyncio.run(run())
    assert proposal is not None and proposal.status is KnowledgeStatus.PENDING
    assert len(again.findings) == 1
    assert notes.check_lines(NOTE)[0].endswith(_NEW)


# ---------------------------------------------------------------------------
# Keep and drop
# ---------------------------------------------------------------------------


def test_keeping_the_correction_publishes_it_as_the_entrys_next_revision() -> None:
    async def run():
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        await KnowledgeIndexer(store).index_text(
            KnowledgeIndexRequest(
                entry_id="refunds",
                text=_OLD,
                title="Refund computation",
                labels={"team": "billing"},
                source_type="document",
                source_id="handbook",
                expires_at=datetime.now(UTC) + timedelta(days=90),
                basis=[
                    KnowledgeBasisItem(
                        kind="function", reference="compute_refund", observed_at=_OBSERVED
                    )
                ],
            )
        )
        original = await store.get_entry("refunds", access_scope=_SCOPE)
        notices = InMemoryNoticeStore()
        checks = KnowledgeChecks([Renamed().check()])
        await _notes(store, checks, notices)
        pending = await _proposal(store)
        workflow = _workflow(store)
        pid = knowledge_correction_id(NOTE, REASON)
        approval = await workflow.approve(
            pid, operation_id="keep-1", reviewer_identity="person-two", reviewer_version="1"
        )
        replay = await workflow.approve(
            pid, operation_id="keep-1", reviewer_identity="person-two", reviewer_version="1"
        )
        detail = await knowledge_flag_detail(
            notices,
            lambda entry_id, revision: workflow.get_review_entry(entry_id, revision=revision),
            "refunds",
        )
        notes = await _notes(store, checks, notices, session_id="later")
        return (
            original,
            pending,
            approval,
            replay,
            await workflow.get_review_entry("refunds"),
            await workflow.get_review_entry(pid),
            detail,
            notes,
        )

    original, pending, approval, replay, entry, proposal, detail, notes = asyncio.run(run())
    # While it waits, the proposal has the audience and retention of what it corrects.
    for name in ("namespace", "labels", "visibility", "source_type", "source_id", "expires_at"):
        assert getattr(pending, name) == getattr(original, name), name
    assert approval.entry.id == replay.entry.id
    # The entry keeps its id and every field but the corrected text, title and basis.
    assert entry.id == "refunds" and entry.revision == 2
    assert entry.status is KnowledgeStatus.ACTIVE and entry.text == _NEW
    for name in ("labels", "visibility", "source_type", "source_id", "expires_at", "kind"):
        assert getattr(entry, name) == getattr(original, name), name
    assert [(item.kind, item.reference, item.fingerprint) for item in entry.basis] == [
        ("function", "calculate_refund", "d2")
    ]
    edit = entry.metadata["cayu:revision_edit"]
    # The revision records the keep: the proposal, the operation, the decision's notes.
    assert (edit["edited_by"], edit["previous_revision"]) == ("person-two", 1)
    assert edit["correction"] == {
        "entry_id": knowledge_correction_id(NOTE, REASON),
        "operation_id": "keep-1",
        "reviewer_version": "1",
        "annotations": {},
    }
    # The proposal is archived as applied, and flags show says it was kept.
    assert proposal.status is KnowledgeStatus.ARCHIVED
    assert proposal.metadata["cayu:review_archive"]["annotations"]["applied_to"] == "refunds"
    [flag] = detail["flags"]
    assert flag["state"] == "edited" and flag["settled"]
    assert flag["correction"] == {"entry_id": proposal.id, "state": "kept"}
    # The edited revision has no flag, so nothing is withheld.
    assert not notes.wrong


def test_a_retried_keep_finishes_what_an_interrupted_one_left_undone() -> None:
    class Interrupted(KnowledgeReviewWorkflow):
        fail = True

        async def archive_reviewed(self, *args, **kwargs):
            if self.fail:
                self.fail = False
                raise ConnectionError("lost")
            return await super().archive_reviewed(*args, **kwargs)

    async def run():
        store = await _store()
        await _notes(store, KnowledgeChecks([Renamed().check()]), InMemoryNoticeStore())
        workflow = Interrupted(store, access_scope=_SCOPE)
        pid = knowledge_correction_id(NOTE, REASON)
        with pytest.raises(ConnectionError):
            await workflow.approve(
                pid, operation_id="keep-1", reviewer_identity="person-two", reviewer_version="1"
            )
        midway = await workflow.get_review_entry(pid)
        await workflow.approve(
            pid, operation_id="keep-1", reviewer_identity="person-two", reviewer_version="1"
        )
        return (
            midway,
            await workflow.get_review_entry(pid),
            await workflow.get_review_entry("refunds"),
        )

    midway, proposal, entry = asyncio.run(run())
    assert midway.status is KnowledgeStatus.ACTIVE
    assert proposal.status is KnowledgeStatus.ARCHIVED
    # The edit is applied once, not twice.
    assert entry.revision == 2 and entry.text == _NEW


def test_dropping_the_correction_leaves_the_flag_and_it_is_not_proposed_again() -> None:
    async def run():
        store = await _store()
        notices = InMemoryNoticeStore()
        check = Renamed()
        checks = KnowledgeChecks([check.check()])
        await _notes(store, checks, notices)
        workflow = _workflow(store)
        pid = knowledge_correction_id(NOTE, REASON)
        await workflow.reject(
            pid,
            expected_revision=1,
            operation_id="drop",
            reviewer_identity="person-two",
            reviewer_version="1",
        )
        # The check fires again: in a new session at use and on the next pass.
        notes = await _notes(store, checks, notices, session_id="later")
        producer = knowledge_check_producer(
            checks, store, notices, namespace="default", access_scope=_SCOPE
        )
        await producer.scan()
        detail = await knowledge_flag_detail(
            notices,
            lambda entry_id, revision: workflow.get_review_entry(entry_id, revision=revision),
            "refunds",
        )
        return notes, await _proposal(store), await workflow.get_review_entry("refunds"), detail

    notes, proposal, entry, detail = asyncio.run(run())
    assert proposal.status is KnowledgeStatus.ARCHIVED and proposal.revision == 2
    assert entry.status is KnowledgeStatus.ACTIVE and entry.revision == 1
    assert not notes.withheld
    assert [flag.reason for flag in notes.flags_for(NOTE)] == [REASON]
    [flag] = detail["flags"]
    assert flag["state"] == "open"
    assert flag["correction"] == {"entry_id": proposal.id, "state": "dropped"}


def test_a_correction_of_a_revision_a_person_edited_meanwhile_cant_be_kept() -> None:
    async def run():
        store = await _store()
        notices = InMemoryNoticeStore()
        checks = KnowledgeChecks([Renamed().check()])
        await _notes(store, checks, notices)
        entry = await store.get_entry("refunds", access_scope=_SCOPE)
        await revise_knowledge_entry(
            store,
            entry,
            text="Refunds are computed by refund_total.",
            expected_revision=1,
            by="person",
            access_scope=_SCOPE,
        )
        workflow = _workflow(store)
        with pytest.raises(ValueError, match="no longer its current"):
            await workflow.approve(
                knowledge_correction_id(NOTE, REASON),
                operation_id="keep-1",
                reviewer_identity="person-two",
                reviewer_version="1",
            )
        await workflow.reject(
            knowledge_correction_id(NOTE, REASON),
            expected_revision=1,
            operation_id="drop",
            reviewer_identity="person-two",
            reviewer_version="1",
        )
        return await store.get_entry("refunds", access_scope=_SCOPE)

    entry = asyncio.run(run())
    assert entry.status is KnowledgeStatus.ACTIVE and entry.revision == 2


# ---------------------------------------------------------------------------
# Withhold only, and the read paths
# ---------------------------------------------------------------------------


def test_withhold_only_writes_no_correction_and_withholds_the_revision() -> None:
    async def run():
        store = await _store()
        notices = InMemoryNoticeStore()
        notes = await _notes(store, KnowledgeChecks([Renamed().check()], wrong="withhold"), notices)
        # A wrong verdict without a fix is withheld as well.
        other = await _store()
        plain = await _notes(
            other,
            KnowledgeChecks([Renamed(fixed=False).check()], wrong="withhold"),
            InMemoryNoticeStore(),
        )
        return notes, plain, await _proposal(store)

    notes, plain, proposal = asyncio.run(run())
    assert proposal is None
    for found in (notes, plain):
        assert found.check_lines(NOTE) == [
            KNOWLEDGE_WRONG_PREFIX
            + "Names a function that was renamed"
            + KNOWLEDGE_WRONG_WITHHELD_SUFFIX
        ]
        assert found.check_state(NOTE) == "withheld"


def test_the_tools_show_the_correction_in_place_of_the_old_text() -> None:
    async def run():
        store = await _store()
        notices = InMemoryNoticeStore()
        binding = KnowledgeCheckBinding(KnowledgeChecks([Renamed().check()]), notices=notices)
        ctx = ToolContext(session_id="session_1", knowledge_store=store)
        with knowledge_checks_scope(binding):
            search = await SearchKnowledgeTool().run(ctx, {"query": "refunds"})
            read = await ReadKnowledgeTool().run(ctx, {"entry_id": "refunds"})
        return search, read

    search, read = asyncio.run(run())
    for result in (search, read):
        assert _NEW in result.content
        assert "compute_refund" not in result.content.replace(_EVIDENCE.summary, "")
        assert KNOWLEDGE_CORRECTION_INFIX.strip() in result.content
    assert read.structured["chunks"] == []
    assert read.structured["check"] == "withheld"


def test_flags_show_points_at_a_waiting_correction() -> None:
    async def run():
        store = await _store()
        notices = InMemoryNoticeStore()
        await _notes(store, KnowledgeChecks([Renamed().check()]), notices)
        workflow = _workflow(store)
        return await knowledge_flag_detail(
            notices,
            lambda entry_id, revision: workflow.get_review_entry(entry_id, revision=revision),
            "refunds",
        )

    detail = asyncio.run(run())
    [flag] = detail["flags"]
    assert flag["correction"] == {
        "entry_id": knowledge_correction_id(NOTE, REASON),
        "state": "pending",
    }


def test_flags_without_a_correction_name_none() -> None:
    async def run():
        notices = InMemoryNoticeStore()
        store = await _store()
        await raise_knowledge_flag(notices, NOTE, "other_reason", "Other")
        workflow = _workflow(store)

        async def load(entry_id, revision):
            found = await workflow.get_review_entry(entry_id, revision=revision)
            if found is None:
                raise PermissionError("not visible")
            return found

        return await knowledge_flag_detail(notices, load, "refunds")

    [flag] = asyncio.run(run())["flags"]
    assert flag["correction"] is None


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_durable_stores_propose_keep_and_drop_corrections(backend, tmp_path, request) -> None:
    def open_store():
        if backend == "sqlite":
            from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore

            return SQLiteKnowledgeStore(tmp_path / "knowledge.db", access_scope=_SCOPE)
        from cayu.storage.knowledge_postgres import PostgresKnowledgeStore
        from cayu.storage.migrations import SchemaMode

        return PostgresKnowledgeStore(
            request.getfixturevalue("postgres_dsn"),
            schema_mode=SchemaMode.CREATE,
            access_scope=_SCOPE,
        )

    async def run():
        store = open_store()
        try:
            indexer = KnowledgeIndexer(store)
            for entry_id in ("refunds", "returns"):
                await indexer.index_text(
                    KnowledgeIndexRequest(
                        entry_id=entry_id,
                        text=f"{entry_id}: computed by compute_refund.",
                        basis=[
                            KnowledgeBasisItem(
                                kind="function", reference="compute_refund", observed_at=_OBSERVED
                            )
                        ],
                    )
                )
            notices = InMemoryNoticeStore()
            checks = KnowledgeChecks([Renamed().check()])
            producer = knowledge_check_producer(
                checks, store, notices, namespace="default", access_scope=_SCOPE
            )
            await producer.scan()
            await producer.scan()
            workflow = _workflow(store)
            kept_id = knowledge_correction_id(NOTE, REASON)
            dropped_id = knowledge_correction_id(
                KnowledgeRevisionRef(entry_id="returns", revision=1), REASON
            )
            await workflow.approve(
                kept_id, operation_id="keep-1", reviewer_identity="person-two", reviewer_version="1"
            )
            await workflow.reject(
                dropped_id,
                expected_revision=1,
                operation_id="drop",
                reviewer_identity="person-two",
                reviewer_version="1",
            )
            await producer.scan()
            return (
                await workflow.get_review_entry("refunds"),
                await workflow.get_review_entry("returns"),
                await workflow.get_review_entry(kept_id),
                await workflow.get_review_entry(dropped_id),
            )
        finally:
            await store.close()

    refunds, returns, kept, dropped = asyncio.run(run())
    assert refunds.status is KnowledgeStatus.ACTIVE and refunds.revision == 2
    assert refunds.text == _NEW
    assert returns.status is KnowledgeStatus.ACTIVE and returns.revision == 1
    assert kept.status is KnowledgeStatus.ARCHIVED
    assert dropped.status is KnowledgeStatus.ARCHIVED and dropped.revision == 2


def test_a_recheck_after_a_change_proposes_the_same_way() -> None:
    from cayu.knowledge.on_change import recheck_knowledge_on_change

    async def run():
        store = await _store()
        notices = InMemoryNoticeStore()
        checks = KnowledgeChecks([Renamed().check()])
        for _ in range(2):
            await recheck_knowledge_on_change(
                checks,
                store,
                notices,
                kind="function",
                reference="compute_refund",
                access_scope=_SCOPE,
                deadline_seconds=30,
            )
        return await _proposal(store), await _notes(store, checks, notices)

    proposal, notes = asyncio.run(run())
    assert proposal is not None and proposal.status is KnowledgeStatus.PENDING
    assert notes.check_lines(NOTE)[0].endswith(_NEW)


@pytest.mark.parametrize("wrong", ["propose", "withhold"])
def test_with_checks_off_at_use_a_tool_read_still_shows_what_they_recorded(wrong) -> None:
    async def run():
        store = await _store()
        notices = InMemoryNoticeStore()
        check = Renamed()
        checks = KnowledgeChecks([check.check()], at_use=False, wrong=wrong)
        # The scheduled pass finds it wrong (and proposes), and the pass raises the flag.
        producer = knowledge_check_producer(
            checks, store, notices, namespace="default", access_scope=_SCOPE
        )
        [finding] = (await producer.scan()).findings
        await raise_knowledge_flag(
            notices, finding.ref, finding.reason, finding.title, text=finding.flag_text
        )
        calls = check.calls
        ctx = ToolContext(session_id="session_1", knowledge_store=store)
        with knowledge_checks_scope(KnowledgeCheckBinding(checks, notices=notices)):
            read = await ReadKnowledgeTool().run(ctx, {"entry_id": "refunds"})
        return read, check.calls - calls

    read, calls_at_use = asyncio.run(run())
    assert calls_at_use == 0
    assert read.structured["check"] == "withheld" and read.structured["chunks"] == []
    assert KNOWLEDGE_WRONG_PREFIX in read.content
    if wrong == "propose":
        assert KNOWLEDGE_CORRECTION_INFIX + _NEW in read.content
    else:
        assert KNOWLEDGE_WRONG_WITHHELD_SUFFIX in read.content and _NEW not in read.content


def test_after_a_keep_the_check_judges_the_new_revision_on_its_own() -> None:
    async def run():
        store = await _store()
        notices = InMemoryNoticeStore()
        check = Renamed()
        checks = KnowledgeChecks([check.check()])
        await _notes(store, checks, notices)
        await _workflow(store).approve(
            knowledge_correction_id(NOTE, REASON),
            operation_id="keep-1",
            reviewer_identity="person-two",
            reviewer_version="1",
        )
        # A correction that says what the kept revision says would change nothing, so it
        # is never written; this one says something else.
        check.correction = KnowledgeCorrection(text=_OLD)
        producer = knowledge_check_producer(
            checks, store, notices, namespace="default", access_scope=_SCOPE
        )
        await producer.scan()
        later = KnowledgeRevisionRef(entry_id="refunds", revision=2)
        return await store.get_entry(knowledge_correction_id(later, REASON), access_scope=_SCOPE)

    # This check finds every revision wrong, so the new one gets a proposal of its own.
    again = asyncio.run(run())
    assert again is not None and again.status is KnowledgeStatus.PENDING
    assert knowledge_correction_target(again) == (
        KnowledgeRevisionRef(entry_id="refunds", revision=2),
        REASON,
    )


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_a_store_bound_to_active_and_pending_replays_a_kept_correction(
    backend, tmp_path, request
) -> None:
    """As generated projects build it: the store is bound to active and pending entries,
    so the applied proposal is out of its scope; the keep is read from the revision."""

    scope = KnowledgeAccessScope(
        allow_all_namespaces=True,
        allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
    )
    entry_id = f"refunds-{backend}-{tmp_path.name[-12:]}"
    ref = KnowledgeRevisionRef(entry_id=entry_id, revision=1)
    pid = knowledge_correction_id(ref, REASON)

    def open_store():
        if backend == "memory":
            return InMemoryKnowledgeStore(access_scope=scope)
        if backend == "sqlite":
            from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore

            return SQLiteKnowledgeStore(tmp_path / "knowledge.db", access_scope=scope)
        from cayu.storage.knowledge_postgres import PostgresKnowledgeStore
        from cayu.storage.migrations import SchemaMode

        return PostgresKnowledgeStore(
            request.getfixturevalue("postgres_dsn"),
            schema_mode=SchemaMode.CREATE,
            access_scope=scope,
        )

    async def run():
        store = open_store()
        try:
            await KnowledgeIndexer(store).index_text(
                KnowledgeIndexRequest(entry_id=entry_id, text=_OLD)
            )
            entry = await store.get_entry(entry_id)
            check = Renamed(correction=KnowledgeCorrection(text=_NEW))
            await _propose_via(store, scope, entry, check)
            workflow = KnowledgeReviewWorkflow(store)
            keep = {"reviewer_version": "1", "annotations": {"reason": "Renamed."}}
            first = await workflow.keep(
                pid, operation_id=f"{entry_id}-k1", reviewer_identity="person-two", **keep
            )
            again = await workflow.keep(
                pid, operation_id=f"{entry_id}-k1", reviewer_identity="person-two", **keep
            )
            with pytest.raises(ValueError, match="already kept"):
                await workflow.keep(
                    pid, operation_id=f"{entry_id}-k2", reviewer_identity="person-three", **keep
                )
            return first, again
        finally:
            close = getattr(store, "close", None)
            if close is not None:
                await close()

    first, again = asyncio.run(run())
    assert (first.entry.id, first.entry.revision, first.entry.text) == (entry_id, 2, _NEW)
    assert (first.reason, first.replayed, again.replayed) == ("Renamed.", False, True)
    assert again.entry == first.entry and again.reviewer_identity == "person-two"


async def _propose_via(store, scope, entry, check) -> None:
    from cayu.knowledge.checks import scoped_knowledge_reader
    from cayu.knowledge.corrections import propose_knowledge_correction

    verdict = await check(None)
    assert await propose_knowledge_correction(
        scoped_knowledge_reader(store, scope),
        entry,
        verdict.correction,
        reason=REASON,
        check_id="function-names",
        evidence=verdict.evidence,
        at=datetime.now(UTC),
    )


def test_a_correction_too_long_to_review_leaves_the_flag_alone() -> None:
    # It fits one entry, but nobody could keep or drop it through review.
    check = Renamed(correction=KnowledgeCorrection(text="word " * 100_000)).check()

    async def run():
        store, notices = await _store(), InMemoryNoticeStore()
        await _notes(store, KnowledgeChecks([check]), notices)
        return await _proposal(store), await list_knowledge_flags(notices)

    proposal, flags = asyncio.run(run())
    assert proposal is None
    assert [flag.ref for flag in flags] == [NOTE]
