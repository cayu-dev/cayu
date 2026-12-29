"""Check corrections follow their source across revisions, respect drops, and can stay hidden."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from tests.core.test_automatic_recall_context import (
    _CountingSessionStore,
    _direct_context_memory_evidence_key,  # noqa: F401 - autouse key fixture for recall tests
    _manifest,
    _policy,
)

from cayu.agents import AgentSpec
from cayu.cli import main as cli_main
from cayu.context.base import ContextRequest
from cayu.knowledge._flag_views import knowledge_flag_detail
from cayu.knowledge.at_use import (
    KNOWLEDGE_CORRECTION_INFIX,
    KNOWLEDGE_WRONG_PREFIX,
    KNOWLEDGE_WRONG_WITHHELD_SUFFIX,
    knowledge_flags_scope,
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
    scoped_knowledge_reader,
)
from cayu.knowledge.corrections import (
    KNOWLEDGE_CORRECTION_METADATA_KEY,
    knowledge_correction_id,
    model_correction_author,
    propose_knowledge_correction,
    settle_model_knowledge_correction,
)
from cayu.knowledge.flag_maintenance import KnowledgeFlagMaintenance
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.on_change import recheck_knowledge_on_change
from cayu.knowledge.records import (
    KnowledgeActorType,
    KnowledgeBasisItem,
    KnowledgeEntry,
    KnowledgeRevisionConflict,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.knowledge.search import KnowledgeListQuery
from cayu.memory.context import AutomaticRecallSourceConfig
from cayu.messages import Message
from cayu.notices import InMemoryNoticeStore
from cayu.sessions.records import SessionIdentity
from cayu.sessions.requests import RunRequest
from cayu.storage import (
    InMemoryKnowledgeStore,
    KnowledgeAccessScope,
    PostgresKnowledgeStore,
    SQLiteKnowledgeStore,
)
from cayu.storage import migrations as schema
from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest
from cayu.storage.knowledge_review import KnowledgeCorrectionKept, KnowledgeReviewWorkflow
from cayu.storage.notices_sqlite import SQLiteNoticeStore
from cayu.tools.base import ToolContext
from cayu.tools.knowledge import ListKnowledgeTool, ReadKnowledgeTool, SearchKnowledgeTool
from cayu.tools.knowledge_lookup import FindKnowledgeTool

pytestmark = [pytest.mark.anyio, pytest.mark.store_semantics]

ALL = KnowledgeAccessScope.privileged()
KEPT_AND_PENDING = KnowledgeAccessScope(
    allowed_namespaces=["default"],
    allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
)
REF = KnowledgeRevisionRef(entry_id="shipping-cutoff", revision=1)
REASON = "cutoff_changed"
OLD_TEXT = "Same-day shipping closes at 2 PM."
FIRST_TEXT = "Same-day shipping closes at 3 PM."
SECOND_TEXT = "Same-day shipping closes at 4 PM."
THIRD_TEXT = "Same-day shipping closes at 5 PM."
OBSERVED = datetime(2026, 3, 1, tzinfo=UTC)


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def store(request, tmp_path):
    made: Any
    if request.param == "memory":
        made = InMemoryKnowledgeStore()
    elif request.param == "sqlite":
        made = SQLiteKnowledgeStore(tmp_path / "cayu.sqlite")
    else:
        dsn = request.getfixturevalue("postgres_test_dsn")
        name = f"corr_revs_{uuid4().hex}"
        with psycopg.connect(dsn, autocommit=True) as connection:
            connection.execute(f'CREATE DATABASE "{name}"')
        made = PostgresKnowledgeStore(
            make_conninfo(dsn, dbname=name),
            min_size=1,
            max_size=2,
            schema_mode=schema.SchemaMode.CREATE,
        )
    await KnowledgeIndexer(made, access_scope=ALL).index_text(
        KnowledgeIndexRequest(
            entry_id=REF.entry_id,
            text=OLD_TEXT,
            title="Shipping cutoff",
            basis=[
                KnowledgeBasisItem(
                    kind="policy_doc",
                    reference="shipping/cutoff",
                    fingerprint="v1",
                    observed_at=OBSERVED,
                )
            ],
        )
    )
    yield made
    close = getattr(made, "close", None)
    if close is not None:
        await close()


def _check(state: dict[str, Any], *, check_id: str = "cutoff-check") -> KnowledgeCheck:
    async def run(subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        return KnowledgeCheckVerdict.wrong(
            REASON,
            KnowledgeContradictionEvidence(
                source="shipping-guide",
                summary=f"Guide now says {state['summary']}.",
            ),
            title="Shipping cutoff changed",
            correction=KnowledgeCorrection(
                text=state["text"],
                title=state.get("title"),
                basis=(
                    None
                    if state.get("basis") is None
                    else tuple(
                        KnowledgeBasisRefresh(kind=kind, reference=ref, fingerprint=fp)
                        for kind, ref, fp in state["basis"]
                    )
                ),
            ),
        )

    return KnowledgeCheck(
        id=check_id,
        reasons=frozenset({REASON}),
        run=run,
        basis_kinds=frozenset({"policy_doc"}),
    )


async def _pending_proposals(store: Any) -> list[KnowledgeEntry]:
    listed = await store.list_entries(
        KnowledgeListQuery(statuses=[KnowledgeStatus.PENDING]), access_scope=ALL
    )
    return [item.entry for item in listed.entries]


async def _workflow(store: Any) -> KnowledgeReviewWorkflow:
    return KnowledgeReviewWorkflow(store, access_scope=ALL)


def test_show_proposed_validation() -> None:
    with pytest.raises(ValueError, match="show_proposed"):
        KnowledgeChecks([], wrong="withhold", show_proposed=False)
    with pytest.raises(TypeError, match="show_proposed"):
        KnowledgeChecks([], show_proposed="no")  # type: ignore[arg-type]
    assert KnowledgeChecks([]).show_proposed is True
    assert KnowledgeChecks([], show_proposed=False).show_proposed is False


@pytest.mark.parametrize("trigger", ["scheduled", "on_change"])
@pytest.mark.parametrize("scope", [ALL, KEPT_AND_PENDING], ids=["full", "active-and-pending"])
async def test_source_changing_twice_updates_waiting_proposal_and_flags_show_names_it(
    store, trigger, scope
) -> None:
    state: dict[str, Any] = {
        "text": FIRST_TEXT,
        "summary": "3 PM",
        "basis": [("policy_doc", "shipping/cutoff", "v2")],
    }
    checks = KnowledgeChecks([_check(state)])
    notices = InMemoryNoticeStore()
    proposal_id = knowledge_correction_id(REF, REASON)

    async def run_check(fingerprint: str | None = None) -> None:
        if trigger == "scheduled":
            producer = knowledge_check_producer(
                checks, store, notices, namespace="default", access_scope=scope
            )
            await KnowledgeFlagMaintenance(
                store, notices, namespace="default", access_scope=scope, producers=[producer]
            ).run()
        else:
            await recheck_knowledge_on_change(
                checks,
                store,
                notices,
                kind="policy_doc",
                reference="shipping/cutoff",
                fingerprint=fingerprint,
                access_scope=scope,
                deadline_seconds=10.0,
            )

    await run_check("v2")
    waiting = await _pending_proposals(store)
    assert [(entry.id, entry.revision, entry.text) for entry in waiting] == [
        (proposal_id, 1, FIRST_TEXT)
    ]

    # Same wording again writes nothing (idempotent, even at a later timestamp).
    await run_check("v2")
    waiting = await _pending_proposals(store)
    assert [(entry.id, entry.revision, entry.text) for entry in waiting] == [
        (proposal_id, 1, FIRST_TEXT)
    ]

    # Source changes a second time before anyone reviews: same entry id, revision 2.
    state["text"] = SECOND_TEXT
    state["summary"] = "4 PM"
    state["basis"] = [("policy_doc", "shipping/cutoff", "v3")]
    await run_check("v3")

    waiting = await _pending_proposals(store)
    assert [(entry.id, entry.revision, entry.text) for entry in waiting] == [
        (proposal_id, 2, SECOND_TEXT)
    ]

    async def load(entry_id: str, revision: int | None) -> KnowledgeEntry | None:
        return await store.get_entry(entry_id, revision=revision, access_scope=ALL)

    detail = await knowledge_flag_detail(notices, load, REF.entry_id, checks=checks)
    assert detail is not None
    assert detail["flags"][0]["correction"] == {"entry_id": proposal_id, "state": "pending"}

    # Keeping with revision 1 is refused.
    workflow = await _workflow(store)
    with pytest.raises(KnowledgeRevisionConflict):
        await workflow.keep(
            proposal_id,
            operation_id="keep-stale",
            reviewer_identity="reviewer",
            reviewer_version="1",
            expected_revision=1,
        )
    assert (await store.get_entry(REF.entry_id, access_scope=ALL)).revision == 1

    # Keeping revision 2 publishes one new revision of the original entry.
    kept = await workflow.keep(
        proposal_id,
        operation_id="keep-current",
        reviewer_identity="reviewer",
        reviewer_version="1",
        expected_revision=2,
    )
    assert isinstance(kept, KnowledgeCorrectionKept)
    assert (kept.entry.id, kept.entry.revision, kept.entry.text) == (
        REF.entry_id,
        2,
        SECOND_TEXT,
    )
    assert await _pending_proposals(store) == []


def test_flags_show_cli_names_updated_proposal(tmp_path, capsys) -> None:
    db_path = tmp_path / "flags.sqlite"

    async def seed() -> None:
        store = SQLiteKnowledgeStore(db_path)
        notices = SQLiteNoticeStore(db_path)
        try:
            await KnowledgeIndexer(store, access_scope=ALL).index_text(
                KnowledgeIndexRequest(
                    entry_id=REF.entry_id,
                    text=OLD_TEXT,
                    title="Shipping cutoff",
                    basis=[
                        KnowledgeBasisItem(
                            kind="policy_doc",
                            reference="shipping/cutoff",
                            fingerprint="v1",
                            observed_at=OBSERVED,
                        )
                    ],
                )
            )
            state: dict[str, Any] = {
                "text": FIRST_TEXT,
                "summary": "3 PM",
                "basis": [("policy_doc", "shipping/cutoff", "v2")],
            }
            checks = KnowledgeChecks([_check(state)])
            for text, summary, fp in (
                (FIRST_TEXT, "3 PM", "v2"),
                (SECOND_TEXT, "4 PM", "v3"),
            ):
                state.update(
                    text=text, summary=summary, basis=[("policy_doc", "shipping/cutoff", fp)]
                )
                await recheck_knowledge_on_change(
                    checks,
                    store,
                    notices,
                    kind="policy_doc",
                    reference="shipping/cutoff",
                    fingerprint=fp,
                    access_scope=KEPT_AND_PENDING,
                    deadline_seconds=10.0,
                )
        finally:
            await store.close()
            await notices.close()

    asyncio.run(seed())
    proposal_id = knowledge_correction_id(REF, REASON)
    code = cli_main(["knowledge", "flags", "show", REF.entry_id, "--sqlite", str(db_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert proposal_id in out
    assert "waits for review" in out


async def test_title_or_basis_change_also_replaces_waiting_proposal(store) -> None:
    knowledge = scoped_knowledge_reader(store, KEPT_AND_PENDING)
    entry = await store.get_entry(REF.entry_id, access_scope=ALL)
    evidence = KnowledgeContradictionEvidence(source="shipping-guide", summary="Updated.")
    proposal_id = knowledge_correction_id(REF, REASON)

    assert await propose_knowledge_correction(
        knowledge,
        entry,
        KnowledgeCorrection(
            text=FIRST_TEXT,
            title="Cutoff A",
            basis=(
                KnowledgeBasisRefresh(
                    kind="policy_doc", reference="shipping/cutoff", fingerprint="v2"
                ),
            ),
        ),
        reason=REASON,
        check_id="cutoff-check",
        evidence=evidence,
        at=OBSERVED + timedelta(minutes=1),
    )
    assert (await store.get_entry(proposal_id, access_scope=ALL)).revision == 1

    # Same text, title and basis at a later time -> writes nothing.
    assert await propose_knowledge_correction(
        knowledge,
        entry,
        KnowledgeCorrection(
            text=FIRST_TEXT,
            title="Cutoff A",
            basis=(
                KnowledgeBasisRefresh(
                    kind="policy_doc", reference="shipping/cutoff", fingerprint="v2"
                ),
            ),
        ),
        reason=REASON,
        check_id="cutoff-check",
        evidence=evidence,
        at=OBSERVED + timedelta(minutes=2),
    )
    assert (await store.get_entry(proposal_id, access_scope=ALL)).revision == 1

    # Title-only change -> revision 2.
    assert await propose_knowledge_correction(
        knowledge,
        entry,
        KnowledgeCorrection(
            text=FIRST_TEXT,
            title="Cutoff B",
            basis=(
                KnowledgeBasisRefresh(
                    kind="policy_doc", reference="shipping/cutoff", fingerprint="v2"
                ),
            ),
        ),
        reason=REASON,
        check_id="cutoff-check",
        evidence=evidence,
        at=OBSERVED + timedelta(minutes=3),
    )
    rev2 = await store.get_entry(proposal_id, access_scope=ALL)
    assert (rev2.revision, rev2.title) == (2, "Cutoff B")

    # Basis-only change -> revision 3.
    assert await propose_knowledge_correction(
        knowledge,
        entry,
        KnowledgeCorrection(
            text=FIRST_TEXT,
            title="Cutoff B",
            basis=(
                KnowledgeBasisRefresh(
                    kind="policy_doc", reference="shipping/cutoff", fingerprint="v3"
                ),
            ),
        ),
        reason=REASON,
        check_id="cutoff-check",
        evidence=evidence,
        at=OBSERVED + timedelta(minutes=4),
    )
    rev3 = await store.get_entry(proposal_id, access_scope=ALL)
    assert rev3.revision == 3
    assert [item.fingerprint for item in rev3.basis] == ["v3"]


@pytest.mark.parametrize("interleaving", ["keep_pauses_before_approve", "concurrent_keep_rev2"])
async def test_keep_racing_with_second_wording_publishes_nothing_or_second(
    store, monkeypatch, interleaving
) -> None:
    knowledge = scoped_knowledge_reader(store, KEPT_AND_PENDING)
    entry = await store.get_entry(REF.entry_id, access_scope=ALL)
    evidence = KnowledgeContradictionEvidence(source="shipping-guide", summary="Changed.")
    proposal_id = knowledge_correction_id(REF, REASON)
    workflow = await _workflow(store)

    assert await propose_knowledge_correction(
        knowledge,
        entry,
        KnowledgeCorrection(text=FIRST_TEXT),
        reason=REASON,
        check_id="cutoff-check",
        evidence=evidence,
        at=OBSERVED + timedelta(minutes=1),
    )

    if interleaving == "keep_pauses_before_approve":
        # Keep reads revision 1 (with expected_revision=None or 1) and pauses before
        # committing approval; meanwhile the check writes revision 2 (SECOND_TEXT).
        paused, resume = asyncio.Event(), asyncio.Event()
        original_approve = store.approve_pending_entry

        async def paused_approve(*args: Any, **kwargs: Any) -> Any:
            paused.set()
            await resume.wait()
            return await original_approve(*args, **kwargs)

        monkeypatch.setattr(store, "approve_pending_entry", paused_approve)
        keep_task = asyncio.create_task(
            workflow.keep(
                proposal_id,
                operation_id="keep-race",
                reviewer_identity="reviewer",
                reviewer_version="1",
            )
        )
        await asyncio.wait_for(paused.wait(), 5.0)
        assert await propose_knowledge_correction(
            knowledge,
            entry,
            KnowledgeCorrection(text=SECOND_TEXT),
            reason=REASON,
            check_id="cutoff-check",
            evidence=evidence,
            at=OBSERVED + timedelta(minutes=2),
        )
        resume.set()
        with pytest.raises(KnowledgeRevisionConflict):
            await keep_task
        current = await store.get_entry(REF.entry_id, access_scope=ALL)
        assert (current.revision, current.text) == (1, OLD_TEXT)
        waiting = await store.get_entry(proposal_id, access_scope=ALL)
        assert (waiting.revision, waiting.status, waiting.text) == (
            2,
            KnowledgeStatus.PENDING,
            SECOND_TEXT,
        )
    else:
        # A keep targeting revision 2 racing with the second write either fails (publishes
        # nothing) or publishes SECOND_TEXT — never FIRST_TEXT.
        async def try_keep() -> KnowledgeCorrectionKept | None:
            try:
                result = await workflow.keep(
                    proposal_id,
                    operation_id="keep-race-2",
                    reviewer_identity="reviewer",
                    reviewer_version="1",
                    expected_revision=2,
                )
                assert isinstance(result, KnowledgeCorrectionKept)
                return result
            except KnowledgeRevisionConflict:
                return None

        proposed, kept = await asyncio.gather(
            propose_knowledge_correction(
                knowledge,
                entry,
                KnowledgeCorrection(text=SECOND_TEXT),
                reason=REASON,
                check_id="cutoff-check",
                evidence=evidence,
                at=OBSERVED + timedelta(minutes=2),
            ),
            try_keep(),
        )
        assert proposed is True
        current = await store.get_entry(REF.entry_id, access_scope=ALL)
        if kept is None:
            assert (current.revision, current.text) == (1, OLD_TEXT)
        else:
            assert (current.revision, current.text) == (2, SECOND_TEXT)


@pytest.mark.parametrize("scope", [ALL, KEPT_AND_PENDING], ids=["full", "active-and-pending"])
async def test_dropped_wording_stays_dropped_and_different_wording_is_proposed(
    store, scope
) -> None:
    knowledge = scoped_knowledge_reader(store, scope)
    entry = await store.get_entry(REF.entry_id, access_scope=ALL)
    evidence = KnowledgeContradictionEvidence(source="shipping-guide", summary="Changed.")
    proposal_id = knowledge_correction_id(REF, REASON)
    workflow = await _workflow(store)

    # First wording proposed (rev 1) and dropped (rev 2, archived).
    assert await propose_knowledge_correction(
        knowledge,
        entry,
        KnowledgeCorrection(text=FIRST_TEXT),
        reason=REASON,
        check_id="cutoff-check",
        evidence=evidence,
        at=OBSERVED + timedelta(minutes=1),
    )
    await workflow.reject(
        proposal_id,
        expected_revision=1,
        operation_id="drop-1",
        reviewer_identity="reviewer",
        reviewer_version="1",
        reason="Wrong time.",
    )

    # Same wording again is NOT proposed.
    assert await propose_knowledge_correction(
        knowledge,
        entry,
        KnowledgeCorrection(text=FIRST_TEXT),
        reason=REASON,
        check_id="cutoff-check",
        evidence=evidence,
        at=OBSERVED + timedelta(minutes=2),
    )
    dropped_rev = await store.get_entry(proposal_id, access_scope=ALL)
    assert (dropped_rev.revision, dropped_rev.status) == (2, KnowledgeStatus.ARCHIVED)

    # Different wording IS proposed as rev 3 (pending), carrying earlier drop metadata.
    assert await propose_knowledge_correction(
        knowledge,
        entry,
        KnowledgeCorrection(text=SECOND_TEXT),
        reason=REASON,
        check_id="cutoff-check",
        evidence=evidence,
        at=OBSERVED + timedelta(minutes=3),
    )
    rev3 = await store.get_entry(proposal_id, access_scope=ALL)
    assert (rev3.revision, rev3.status, rev3.text) == (3, KnowledgeStatus.PENDING, SECOND_TEXT)
    earlier = await workflow.earlier_rejection(rev3)
    assert earlier is not None and earlier.decision.reason == "Wrong time."

    # While rev 3 waits, the earlier dropped wording (FIRST_TEXT) does NOT come back.
    assert await propose_knowledge_correction(
        knowledge,
        entry,
        KnowledgeCorrection(text=FIRST_TEXT),
        reason=REASON,
        check_id="cutoff-check",
        evidence=evidence,
        at=OBSERVED + timedelta(minutes=4),
    )
    still_rev3 = await store.get_entry(proposal_id, access_scope=ALL)
    assert (still_rev3.revision, still_rev3.text) == (3, SECOND_TEXT)

    # Drop rev 3 as well (rev 4, archived): now neither FIRST_TEXT nor SECOND_TEXT comes back,
    # while THIRD_TEXT IS proposed as rev 5.
    await workflow.reject(
        proposal_id,
        expected_revision=3,
        operation_id="drop-2",
        reviewer_identity="reviewer",
        reviewer_version="1",
        reason="Still wrong.",
    )
    for refused_text in (FIRST_TEXT, SECOND_TEXT):
        assert await propose_knowledge_correction(
            knowledge,
            entry,
            KnowledgeCorrection(text=refused_text),
            reason=REASON,
            check_id="cutoff-check",
            evidence=evidence,
            at=OBSERVED + timedelta(minutes=5),
        )
        still_rev4 = await store.get_entry(proposal_id, access_scope=ALL)
        assert (still_rev4.revision, still_rev4.status) == (4, KnowledgeStatus.ARCHIVED)

    assert await propose_knowledge_correction(
        knowledge,
        entry,
        KnowledgeCorrection(text=THIRD_TEXT),
        reason=REASON,
        check_id="cutoff-check",
        evidence=evidence,
        at=OBSERVED + timedelta(minutes=6),
    )
    rev5 = await store.get_entry(proposal_id, access_scope=ALL)
    assert (rev5.revision, rev5.status, rev5.text) == (5, KnowledgeStatus.PENDING, THIRD_TEXT)
    kept = await workflow.keep(
        proposal_id,
        operation_id="keep-third",
        reviewer_identity="reviewer",
        reviewer_version="1",
        expected_revision=5,
    )
    assert isinstance(kept, KnowledgeCorrectionKept)
    assert (kept.entry.revision, kept.entry.text) == (2, THIRD_TEXT)


@pytest.mark.parametrize("owner", ["model", "person", "other_check"])
async def test_waiting_correction_by_model_person_or_other_check_is_not_replaced(
    store, owner
) -> None:
    knowledge = scoped_knowledge_reader(store, ALL)
    entry = await store.get_entry(REF.entry_id, access_scope=ALL)
    evidence = KnowledgeContradictionEvidence(source="shipping-guide", summary="Changed.")
    proposal_id = knowledge_correction_id(REF, REASON)

    if owner == "model":
        outcome = await settle_model_knowledge_correction(
            knowledge,
            entry,
            KnowledgeCorrection(text=FIRST_TEXT),
            reason=REASON,
            tool="flag_knowledge",
            evidence=evidence,
            at=OBSERVED + timedelta(minutes=1),
            author=model_correction_author("assistant"),
            title="Shipping cutoff changed",
        )
        assert outcome == "proposed"
    elif owner == "person":
        await KnowledgeIndexer(store, access_scope=ALL).index_text(
            KnowledgeIndexRequest(
                entry_id=proposal_id,
                text=FIRST_TEXT,
                status=KnowledgeStatus.PENDING,
                created_by_type=KnowledgeActorType.USER,
                created_by="curator",
                metadata={
                    KNOWLEDGE_CORRECTION_METADATA_KEY: {
                        "entry_id": entry.id,
                        "revision": entry.revision,
                        "reason": REASON,
                        "check_id": "cutoff-check",
                    }
                },
                basis=[
                    KnowledgeBasisItem(
                        kind="policy_doc",
                        reference="shipping/cutoff",
                        observed_at=OBSERVED,
                    )
                ],
            )
        )
    else:
        assert await propose_knowledge_correction(
            knowledge,
            entry,
            KnowledgeCorrection(text=FIRST_TEXT),
            reason=REASON,
            check_id="another-check",
            evidence=evidence,
            at=OBSERVED + timedelta(minutes=1),
        )

    before = await store.get_entry(proposal_id, access_scope=ALL)
    assert (before.revision, before.text) == (1, FIRST_TEXT)

    assert await propose_knowledge_correction(
        knowledge,
        entry,
        KnowledgeCorrection(text=SECOND_TEXT),
        reason=REASON,
        check_id="cutoff-check",
        evidence=evidence,
        at=OBSERVED + timedelta(minutes=2),
    )
    after = await store.get_entry(proposal_id, access_scope=ALL)
    assert (after.revision, after.text) == (1, FIRST_TEXT)


@pytest.mark.parametrize("show_proposed", [False, True])
async def test_show_proposed_controls_tools_recall_and_use_notes(store, show_proposed) -> None:
    state: dict[str, Any] = {
        "text": FIRST_TEXT,
        "summary": "3 PM",
        "basis": [("policy_doc", "shipping/cutoff", "v2")],
    }
    checks = KnowledgeChecks([_check(state)], show_proposed=show_proposed)
    notices = InMemoryNoticeStore()
    binding = KnowledgeCheckBinding(checks, notices=notices)
    proposal_id = knowledge_correction_id(REF, REASON)

    # First wording raised via scheduled pass, then replaced by second wording before review.
    for text, summary, fp in ((FIRST_TEXT, "3 PM", "v2"), (SECOND_TEXT, "4 PM", "v3")):
        state.update(text=text, summary=summary, basis=[("policy_doc", "shipping/cutoff", fp)])
        await recheck_knowledge_on_change(
            checks,
            store,
            notices,
            kind="policy_doc",
            reference="shipping/cutoff",
            fingerprint=fp,
            access_scope=KEPT_AND_PENDING,
            deadline_seconds=10.0,
        )

    waiting = await store.get_entry(proposal_id, access_scope=ALL)
    assert (waiting.revision, waiting.status, waiting.text) == (
        2,
        KnowledgeStatus.PENDING,
        SECOND_TEXT,
    )

    # 1. knowledge_use_notes
    notes = await knowledge_use_notes(
        [REF],
        flags=notices,
        knowledge=scoped_knowledge_reader(store, KEPT_AND_PENDING),
        checks=binding,
        session_id="sess-notes",
    )
    assert REF in notes.withheld and REF in notes.wrong
    line = notes.check_lines(REF)[0]
    assert line.startswith(KNOWLEDGE_WRONG_PREFIX)
    if show_proposed:
        assert KNOWLEDGE_CORRECTION_INFIX in line
        assert SECOND_TEXT in line and FIRST_TEXT not in line and OLD_TEXT not in line
        assert notes.correction_shown(REF) == KnowledgeRevisionRef(entry_id=proposal_id, revision=2)
    else:
        assert line.endswith(KNOWLEDGE_WRONG_WITHHELD_SUFFIX)
        assert OLD_TEXT not in line and FIRST_TEXT not in line and SECOND_TEXT not in line
        assert notes.correction_shown(REF) is None

    # 2. Knowledge tools (read_knowledge and search_knowledge)
    ctx = ToolContext(
        session_id="sess-tools",
        knowledge_store=store,
        knowledge_access_scope=KEPT_AND_PENDING,
    )
    with knowledge_flags_scope(notices), knowledge_checks_scope(binding):
        read_out = (await ReadKnowledgeTool().run(ctx, {"entry_id": REF.entry_id})).content
        search_out = (await SearchKnowledgeTool().run(ctx, {"query": "shipping"})).content
    for out in (read_out, search_out):
        assert OLD_TEXT not in out and FIRST_TEXT not in out
        if show_proposed:
            assert SECOND_TEXT in out
        else:
            assert SECOND_TEXT not in out
            assert KNOWLEDGE_WRONG_WITHHELD_SUFFIX in out

    # 3. Automatic recall
    sessions = _CountingSessionStore()
    session = await sessions.create(
        RunRequest(agent_name="assistant", session_id="sess-recall", messages=[]),
        identity=SessionIdentity(provider_name="fake", model="fake-model"),
    )
    policy = _policy(sources=AutomaticRecallSourceConfig(knowledge_namespace="default"))
    with knowledge_flags_scope(notices), knowledge_checks_scope(binding):
        recalled = await policy.build_with_checkpoint(
            ContextRequest(
                session=session,
                agent=AgentSpec(name="assistant", model="fake-model"),
                messages=[Message.text("user", "When does same-day shipping close?")],
                step=1,
                interaction_id="interaction-one",
                model_step_id="mstep_00000000000000000000000000000001",
                session_store=sessions,
                knowledge_store=store,
                knowledge_access_scope=KEPT_AND_PENDING,
            ),
            checkpoint=None,
        )
    manifest = _manifest(recalled)
    assert OLD_TEXT not in manifest and FIRST_TEXT not in manifest
    if show_proposed:
        assert SECOND_TEXT in manifest
    else:
        assert SECOND_TEXT not in manifest
        assert KNOWLEDGE_WRONG_WITHHELD_SUFFIX in manifest


async def test_raw_bound_store_in_limited_reader_sees_existing_and_dropped_proposals() -> None:
    """Passing a scope-bound KnowledgeStore directly to knowledge_use_notes wraps it in
    _LimitedReader, which must still perform review reads for updates, re-proposals, and
    wrong='correct' guards."""

    from cayu.knowledge.checks import KnowledgeAtUseVerdicts, _LimitedReader
    from cayu.knowledge.corrections import (
        _reviewer_read,
        knowledge_correction_proposed,
    )

    bound_store = InMemoryKnowledgeStore(access_scope=KEPT_AND_PENDING)
    await KnowledgeIndexer(bound_store).index_text(
        KnowledgeIndexRequest(
            entry_id=REF.entry_id,
            text=OLD_TEXT,
            title="Shipping cutoff",
            basis=[
                KnowledgeBasisItem(
                    kind="policy_doc",
                    reference="shipping/cutoff",
                    fingerprint="v1",
                    observed_at=OBSERVED,
                )
            ],
        )
    )
    entry = await bound_store.get_entry(REF.entry_id)
    assert entry is not None
    proposal_id = knowledge_correction_id(REF, REASON)
    evidence = KnowledgeContradictionEvidence(source="shipping-guide", summary="Changed.")
    limited = _LimitedReader(
        bound_store, asyncio.Semaphore(2), asyncio.Semaphore(2), KnowledgeAtUseVerdicts()
    )

    # First proposal written through _LimitedReader wrapping raw bound store.
    assert await knowledge_correction_proposed(limited, entry, REASON) is False
    assert await propose_knowledge_correction(
        limited,
        entry,
        KnowledgeCorrection(text=FIRST_TEXT),
        reason=REASON,
        check_id="cutoff-check",
        evidence=evidence,
        at=OBSERVED + timedelta(minutes=1),
    )
    assert await knowledge_correction_proposed(limited, entry, REASON) is True

    # Updating waiting proposal through _LimitedReader appends revision 2.
    assert await propose_knowledge_correction(
        limited,
        entry,
        KnowledgeCorrection(text=SECOND_TEXT),
        reason=REASON,
        check_id="cutoff-check",
        evidence=evidence,
        at=OBSERVED + timedelta(minutes=2),
    )
    rev2 = await bound_store.get_entry(proposal_id)
    assert rev2 is not None and (rev2.revision, rev2.text) == (2, SECOND_TEXT)

    # Drop rev 2 -> rev 3 archived; raw bound store in knowledge_use_notes with wrong="correct"
    # must NOT bypass review and publish directly over the dropped proposal!
    workflow = KnowledgeReviewWorkflow(bound_store, access_scope=KEPT_AND_PENDING)
    await workflow.reject(
        proposal_id,
        expected_revision=2,
        operation_id="drop-raw-bound",
        reviewer_identity="reviewer",
        reviewer_version="1",
    )
    assert await knowledge_correction_proposed(limited, entry, REASON) is True

    notices = InMemoryNoticeStore()
    state: dict[str, Any] = {
        "text": SECOND_TEXT,
        "summary": "4 PM",
        "basis": None,
    }
    checks = KnowledgeChecks([_check(state)], wrong="correct")
    binding = KnowledgeCheckBinding(checks, notices=notices)
    await knowledge_use_notes(
        [REF], flags=notices, knowledge=bound_store, checks=binding, session_id="s-raw-1"
    )
    # Dropped wording stayed dropped and entry was NOT directly corrected.
    assert (await bound_store.get_entry(REF.entry_id)).revision == 1
    assert (await workflow.get_review_entry(proposal_id)).status is KnowledgeStatus.ARCHIVED

    # A different wording via knowledge_use_notes with wrong="correct" on a fresh notice store
    # is proposed as rev 4 (NOT published directly over the drop).
    state["text"] = THIRD_TEXT
    state["summary"] = "5 PM"
    notices2 = InMemoryNoticeStore()
    await knowledge_use_notes(
        [REF],
        flags=notices2,
        knowledge=bound_store,
        checks=KnowledgeCheckBinding(checks, notices=notices2),
        session_id="s-raw-2",
    )
    assert (await bound_store.get_entry(REF.entry_id)).revision == 1
    rev4 = await bound_store.get_entry(proposal_id)
    assert rev4 is not None and (rev4.revision, rev4.status, rev4.text) == (
        4,
        KnowledgeStatus.PENDING,
        THIRD_TEXT,
    )

    # A custom reader without review reads wrapped in _LimitedReader still reports None.
    class _BareReader:
        def bound_access_scope(self) -> KnowledgeAccessScope:
            return KEPT_AND_PENDING

    bare_limited = _LimitedReader(
        _BareReader(), asyncio.Semaphore(1), asyncio.Semaphore(1), KnowledgeAtUseVerdicts()
    )
    assert _reviewer_read(bare_limited) is None
    assert await knowledge_correction_proposed(bare_limited, entry, REASON) is None


async def test_keep_replay_expected_revision_with_scope_override_and_retirement_crash(
    monkeypatch,
) -> None:
    from cayu.knowledge._model_retirements import settle_model_knowledge_retirement
    from cayu.knowledge.activation_contracts import KnowledgeActivationConflict
    from cayu.knowledge.scopes import KnowledgeAccessDenied
    from cayu.storage import _knowledge_retirement

    store = InMemoryKnowledgeStore()
    await KnowledgeIndexer(store, access_scope=ALL).index_text(
        KnowledgeIndexRequest(
            entry_id=REF.entry_id,
            text=OLD_TEXT,
            title="Shipping cutoff",
            basis=[
                KnowledgeBasisItem(
                    kind="policy_doc",
                    reference="shipping/cutoff",
                    fingerprint="v1",
                    observed_at=OBSERVED,
                )
            ],
        )
    )
    reader = scoped_knowledge_reader(store, KEPT_AND_PENDING)
    entry = await reader.get_entry(REF.entry_id)
    evidence = KnowledgeContradictionEvidence(source="shipping-guide", summary="Changed.")
    proposal_id = knowledge_correction_id(REF, REASON)

    # Propose rev 1, update to rev 2, then keep rev 2 (archives proposal as rev 4).
    for text, minutes in ((FIRST_TEXT, 1), (SECOND_TEXT, 2)):
        assert await propose_knowledge_correction(
            reader,
            entry,
            KnowledgeCorrection(text=text),
            reason=REASON,
            check_id="cutoff-check",
            evidence=evidence,
            at=OBSERVED + timedelta(minutes=minutes),
        )
    workflow = KnowledgeReviewWorkflow(store, access_scope=KEPT_AND_PENDING)
    kept = await workflow.keep(
        proposal_id,
        operation_id="keep-rev2",
        reviewer_identity="reviewer",
        reviewer_version="1",
        expected_revision=2,
    )
    assert isinstance(kept, KnowledgeCorrectionKept) and kept.entry.revision == 2

    # Simulate a store wrapper whose load_activation_receipt returns None for access_scope
    # and raises access_scope_override for review_access_scope: fallback uses archived.revision - 2.
    async def no_override(operation_id: str, *, access_scope: Any = None) -> Any:
        if access_scope != KEPT_AND_PENDING:
            raise KnowledgeAccessDenied("access_scope_override")
        return None

    with monkeypatch.context() as patched:
        patched.setattr(store, "load_activation_receipt", no_override)
        replayed = await workflow.keep(
            proposal_id,
            operation_id="keep-rev2",
            reviewer_identity="reviewer",
            reviewer_version="1",
            expected_revision=2,
        )
        assert isinstance(replayed, KnowledgeCorrectionKept) and replayed.replayed is True
        for wrong_rev in (1, 3):
            with pytest.raises(KnowledgeActivationConflict):
                await workflow.keep(
                    proposal_id,
                    operation_id="keep-rev2",
                    reviewer_identity="reviewer",
                    reviewer_version="1",
                    expected_revision=wrong_rev,
                )

    # Retirement crash recovery: crash after archiving target and before _end(proposal).
    retire_store = InMemoryKnowledgeStore()
    await KnowledgeIndexer(retire_store, access_scope=ALL).index_text(
        KnowledgeIndexRequest(entry_id="retire-me", text="Old fact.")
    )
    retire_entry = await retire_store.get_entry("retire-me", access_scope=ALL)
    outcome = await settle_model_knowledge_retirement(
        scoped_knowledge_reader(retire_store, KEPT_AND_PENDING),
        retire_entry,
        session_id="sess-retire",
        tool="retire_knowledge",
        evidence=KnowledgeContradictionEvidence(source="agent", summary="Obsolete."),
        at=OBSERVED,
        author=model_correction_author("assistant"),
        retire=lambda _decision: asyncio.sleep(0, result=False),
    )
    assert outcome == "proposed"
    retire_pid = knowledge_correction_id(
        KnowledgeRevisionRef(entry_id="retire-me", revision=1), "retire"
    )
    retire_wf = KnowledgeReviewWorkflow(retire_store, access_scope=KEPT_AND_PENDING)

    async def fail_end(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("simulated crash before ending retirement proposal")

    with monkeypatch.context() as patched:
        patched.setattr(_knowledge_retirement, "_end", fail_end)
        with pytest.raises(RuntimeError, match="simulated crash"):
            await retire_wf.keep(
                retire_pid,
                operation_id="keep-retire-1",
                reviewer_identity="reviewer",
                reviewer_version="1",
                expected_revision=1,
            )

    # Proposal is still pending at rev 1 while target is archived: wrong expected_revision is refused.
    assert (await retire_wf.get_review_entry(retire_pid)).status is KnowledgeStatus.PENDING
    with pytest.raises(KnowledgeActivationConflict):
        await retire_wf.keep(
            retire_pid,
            operation_id="keep-retire-1",
            reviewer_identity="reviewer",
            reviewer_version="1",
            expected_revision=2,
        )
    finished = await retire_wf.keep(
        retire_pid,
        operation_id="keep-retire-1",
        reviewer_identity="reviewer",
        reviewer_version="1",
        expected_revision=1,
    )
    assert isinstance(finished, KnowledgeCorrectionKept) and finished.replayed is True


async def test_propose_retries_when_proposal_is_deleted_and_recreated_at_same_revision(
    monkeypatch,
) -> None:
    store = InMemoryKnowledgeStore()
    await KnowledgeIndexer(store, access_scope=ALL).index_text(
        KnowledgeIndexRequest(
            entry_id=REF.entry_id,
            text=OLD_TEXT,
            title="Shipping cutoff",
            basis=[
                KnowledgeBasisItem(
                    kind="policy_doc",
                    reference="shipping/cutoff",
                    fingerprint="v1",
                    observed_at=OBSERVED,
                )
            ],
        )
    )
    reader = scoped_knowledge_reader(store, ALL)
    entry = await reader.get_entry(REF.entry_id)
    evidence = KnowledgeContradictionEvidence(source="shipping-guide", summary="Changed.")
    proposal_id = knowledge_correction_id(REF, REASON)

    assert await propose_knowledge_correction(
        reader,
        entry,
        KnowledgeCorrection(text=FIRST_TEXT),
        reason=REASON,
        check_id="cutoff-check",
        evidence=evidence,
        at=OBSERVED + timedelta(minutes=1),
    )

    # Intercept the first append_entry_revision to hard-delete and recreate proposal rev 1 with
    # another digest before forwarding, forcing an expected_sha256 conflict at revision 1.
    from tests.core.test_knowledge_merge_review import _recreate

    original_append = store.append_entry_revision
    swapped = False

    async def swap_once(*args: Any, **kwargs: Any) -> Any:
        nonlocal swapped
        if not swapped:
            swapped = True
            await _recreate(store, proposal_id, text=THIRD_TEXT)
        return await original_append(*args, **kwargs)

    monkeypatch.setattr(store, "append_entry_revision", swap_once)
    assert await propose_knowledge_correction(
        reader,
        entry,
        KnowledgeCorrection(text=SECOND_TEXT),
        reason=REASON,
        check_id="cutoff-check",
        evidence=evidence,
        at=OBSERVED + timedelta(minutes=3),
    )
    assert swapped is True
    final = await store.get_entry(proposal_id, access_scope=ALL)
    assert final is not None and (final.revision, final.text) == (2, SECOND_TEXT)


async def test_show_proposed_false_withholds_pending_proposal_when_read_directly() -> None:
    store = InMemoryKnowledgeStore()
    notices = InMemoryNoticeStore()
    await KnowledgeIndexer(store, access_scope=ALL).index_text(
        KnowledgeIndexRequest(
            entry_id=REF.entry_id,
            text=OLD_TEXT,
            title="Shipping cutoff",
            basis=[
                KnowledgeBasisItem(
                    kind="policy_doc",
                    reference="shipping/cutoff",
                    fingerprint="v1",
                    observed_at=OBSERVED,
                )
            ],
        )
    )
    # Also write an ordinary pending note (not a check correction) to confirm it is unaffected.
    await KnowledgeIndexer(store, access_scope=ALL).index_text(
        KnowledgeIndexRequest(
            entry_id="other-pending-note",
            text="Ordinary pending note text.",
            title="Ordinary pending title",
            status=KnowledgeStatus.PENDING,
        )
    )

    secret_title = "Unreviewed secret cutoff title"
    secret_text = "Unreviewed secret cutoff at 6 PM."

    async def check_fn(_subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        return KnowledgeCheckVerdict.wrong(
            REASON,
            KnowledgeContradictionEvidence(source="shipping-guide", summary="Cutoff changed."),
            correction=KnowledgeCorrection(
                text=secret_text,
                title=secret_title,
                basis=[
                    KnowledgeBasisRefresh(
                        kind="policy_doc", reference="shipping/cutoff", fingerprint="v2"
                    )
                ],
            ),
        )

    checks = KnowledgeChecks(
        [KnowledgeCheck(id="cutoff-check", reasons=frozenset({REASON}), run=check_fn)],
        show_proposed=False,
        clock=lambda: OBSERVED + timedelta(minutes=5),
    )
    producer = knowledge_check_producer(
        checks, store, notices, namespace="default", access_scope=KEPT_AND_PENDING
    )
    await KnowledgeFlagMaintenance(
        store, notices, namespace="default", access_scope=KEPT_AND_PENDING, producers=[producer]
    ).run()
    proposal_id = knowledge_correction_id(REF, REASON)
    proposal = await store.get_entry(proposal_id, access_scope=KEPT_AND_PENDING)
    assert proposal is not None and proposal.status is KnowledgeStatus.PENDING
    proposal_ref = KnowledgeRevisionRef(entry_id=proposal_id, revision=proposal.revision)

    reader = scoped_knowledge_reader(store, KEPT_AND_PENDING)
    ctx = ToolContext(
        session_id="show-proposed-direct-read",
        knowledge_store=store,
        knowledge_access_scope=KEPT_AND_PENDING,
    )
    binding = KnowledgeCheckBinding(checks, notices=notices)
    with knowledge_flags_scope(notices), knowledge_checks_scope(binding):
        found = await FindKnowledgeTool().run(ctx, {"text": secret_text})
        assert secret_text not in found.content
        assert secret_title not in found.content
        assert any(row["entry_id"] == proposal_id for row in found.structured["matches"])
        for row in found.structured["matches"]:
            if row["entry_id"] == proposal_id:
                assert row["title"] is None
                assert row["check"] == "withheld"

        searched = await SearchKnowledgeTool().run(
            ctx, {"query": "Unreviewed secret cutoff", "namespace": "default"}
        )
        assert secret_text not in searched.content
        assert secret_title not in searched.content
        for hit in searched.structured["hits"]:
            if hit["entry_id"] == proposal_id:
                assert hit["check"] == "withheld"
                assert hit["title"] is None
                assert hit["text_preview"] is None

        found_other = await FindKnowledgeTool().run(ctx, {"text": "Ordinary pending note text."})
        assert "Ordinary pending title" in found_other.content

        listed = await ListKnowledgeTool().run(ctx, {"namespace": "default"})
        assert secret_text not in listed.content
        assert secret_title not in listed.content
        for item in listed.structured["entries"]:
            if item["entry_id"] == proposal_id:
                assert item["check"] == "withheld"
                assert item["title"] is None
                assert item["text_preview"] is None

        read_prop = await ReadKnowledgeTool().run(ctx, {"entry_id": proposal_id})
        assert secret_text not in read_prop.content
        assert secret_title not in read_prop.content
        assert read_prop.structured["chunks"] == []
        assert read_prop.structured["check"] == "withheld"

        read_other = await ReadKnowledgeTool().run(ctx, {"entry_id": "other-pending-note"})
        assert "Ordinary pending note text." in read_other.content
        assert read_other.structured.get("check") != "withheld"

        direct_notes = await knowledge_use_notes(
            [proposal_ref], flags=notices, knowledge=reader, checks=binding
        )
        assert proposal_ref in direct_notes.withheld
        assert direct_notes.check_state(proposal_ref) == "withheld"
        assert direct_notes.wrong[proposal_ref].correction is None

    # Also withheld when at-use checks are turned off.
    off_checks = KnowledgeChecks(
        [KnowledgeCheck(id="cutoff-check", reasons=frozenset({REASON}), run=check_fn)],
        show_proposed=False,
        at_use=False,
        clock=lambda: OBSERVED + timedelta(minutes=5),
    )
    off_binding = KnowledgeCheckBinding(off_checks, notices=notices)
    with knowledge_flags_scope(notices), knowledge_checks_scope(off_binding):
        read_prop_off = await ReadKnowledgeTool().run(ctx, {"entry_id": proposal_id})
        assert secret_text not in read_prop_off.content
        assert read_prop_off.structured["chunks"] == []
        assert read_prop_off.structured["check"] == "withheld"

    # Once a reviewer keeps the proposal, the approved revision is shown normally.
    workflow = KnowledgeReviewWorkflow(store, access_scope=KEPT_AND_PENDING)
    await workflow.keep(
        proposal_id,
        operation_id="keep-secret-1",
        reviewer_identity="reviewer",
        reviewer_version="1",
        expected_revision=1,
    )
    with knowledge_flags_scope(notices), knowledge_checks_scope(off_binding):
        read_kept = await ReadKnowledgeTool().run(ctx, {"entry_id": REF.entry_id})
        assert secret_text in read_kept.content


async def test_show_proposed_false_withholds_proposal_when_entry_read_times_out(
    monkeypatch,
) -> None:
    store = InMemoryKnowledgeStore()
    notices = InMemoryNoticeStore()
    await KnowledgeIndexer(store, access_scope=ALL).index_text(
        KnowledgeIndexRequest(
            entry_id=REF.entry_id,
            text=OLD_TEXT,
            title="Shipping cutoff",
            basis=[
                KnowledgeBasisItem(
                    kind="policy_doc",
                    reference="shipping/cutoff",
                    fingerprint="v1",
                    observed_at=OBSERVED,
                )
            ],
        )
    )
    secret_title = "Unreviewed timeout cutoff title"
    secret_text = "Unreviewed timeout cutoff at 7 PM."

    async def check_fn(_subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        return KnowledgeCheckVerdict.wrong(
            REASON,
            KnowledgeContradictionEvidence(source="shipping-guide", summary="Cutoff changed."),
            correction=KnowledgeCorrection(
                text=secret_text,
                title=secret_title,
                basis=[
                    KnowledgeBasisRefresh(
                        kind="policy_doc", reference="shipping/cutoff", fingerprint="v2"
                    )
                ],
            ),
        )

    checks = KnowledgeChecks(
        [KnowledgeCheck(id="cutoff-check", reasons=frozenset({REASON}), run=check_fn)],
        show_proposed=False,
        at_use=False,
        clock=lambda: OBSERVED + timedelta(minutes=5),
    )
    producer = knowledge_check_producer(
        checks, store, notices, namespace="default", access_scope=KEPT_AND_PENDING
    )
    await KnowledgeFlagMaintenance(
        store, notices, namespace="default", access_scope=KEPT_AND_PENDING, producers=[producer]
    ).run()
    proposal_id = knowledge_correction_id(REF, REASON)

    async def fail_entry_read(*_args: Any, **_kwargs: Any) -> dict[str, KnowledgeEntry]:
        raise TimeoutError("simulated follow-up read timeout")

    monkeypatch.setattr("cayu.knowledge.at_use.current_knowledge_entries", fail_entry_read)

    ctx = ToolContext(
        session_id="show-proposed-timeout",
        knowledge_store=store,
        knowledge_access_scope=KEPT_AND_PENDING,
    )
    binding = KnowledgeCheckBinding(checks, notices=notices)
    with knowledge_flags_scope(notices), knowledge_checks_scope(binding):
        found = await FindKnowledgeTool().run(ctx, {"text": secret_text})
        assert secret_text not in found.content
        assert secret_title not in found.content
        assert KNOWLEDGE_WRONG_WITHHELD_SUFFIX in found.content
        matched = [row for row in found.structured["matches"] if row["entry_id"] == proposal_id]
        assert len(matched) == 1
        assert matched[0]["check"] == "withheld"
        assert matched[0]["title"] is None
        assert matched[0]["score"] is None

        searched = await SearchKnowledgeTool().run(
            ctx, {"query": "Unreviewed timeout cutoff", "namespace": "default"}
        )
        assert secret_text not in searched.content
        assert secret_title not in searched.content
        for hit in searched.structured["hits"]:
            if hit["entry_id"] == proposal_id:
                assert hit["check"] == "withheld"
                assert hit["title"] is None
                assert hit["score"] is None
                assert hit["text_preview"] is None

        read_prop = await ReadKnowledgeTool().run(ctx, {"entry_id": proposal_id})
        assert secret_text not in read_prop.content
        assert secret_title not in read_prop.content
        assert read_prop.structured["chunks"] == []
        assert read_prop.structured["check"] == "withheld"

    # When BOTH current_knowledge_entries and get_entry time out, ReadKnowledgeTool still
    # fails closed under show_proposed=False (while show_proposed=True keeps unchecked="mark").
    async def fail_get_entry(*_args: Any, **_kwargs: Any) -> Any:
        raise TimeoutError("simulated get_entry timeout")

    monkeypatch.setattr(store, "get_entry", fail_get_entry)
    with knowledge_flags_scope(notices), knowledge_checks_scope(binding):
        read_both_timeout = await ReadKnowledgeTool().run(ctx, {"entry_id": proposal_id})
        assert secret_text not in read_both_timeout.content
        assert secret_title not in read_both_timeout.content
        assert read_both_timeout.structured["chunks"] == []
        assert read_both_timeout.structured["check"] == "withheld"

    shown_checks = KnowledgeChecks(
        [KnowledgeCheck(id="cutoff-check", reasons=frozenset({REASON}), run=check_fn)],
        show_proposed=True,
        at_use=False,
        clock=lambda: OBSERVED + timedelta(minutes=5),
    )
    shown_binding = KnowledgeCheckBinding(shown_checks, notices=notices)
    with knowledge_flags_scope(notices), knowledge_checks_scope(shown_binding):
        read_default = await ReadKnowledgeTool().run(ctx, {"entry_id": proposal_id})
        assert secret_text in read_default.content
        assert read_default.structured["check"] == "not_checked"


async def test_model_written_recheck_correction_does_not_churn_across_scheduled_passes(
    store: Any,
) -> None:
    notices = InMemoryNoticeStore()
    wordings = [
        FIRST_TEXT,
        SECOND_TEXT,
        FIRST_TEXT,
        THIRD_TEXT,
    ]
    call_count = 0

    async def recheck_fn(_subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        nonlocal call_count
        idx = call_count
        call_count += 1
        return KnowledgeCheckVerdict.wrong(
            REASON,
            KnowledgeContradictionEvidence(source="recheck-agent", summary="Out of date."),
            correction=KnowledgeCorrection(
                text=wordings[idx],
                session_id=f"knowledge-recheck-session-{idx + 1}",
            ),
        )

    now = OBSERVED + timedelta(minutes=1)
    checks = KnowledgeChecks(
        [KnowledgeCheck(id="agent-recheck", reasons=frozenset({REASON}), run=recheck_fn)],
        clock=lambda: now,
    )
    proposal_id = knowledge_correction_id(REF, REASON)

    async def run_pass() -> None:
        producer = knowledge_check_producer(
            checks, store, notices, namespace="default", access_scope=KEPT_AND_PENDING
        )
        await KnowledgeFlagMaintenance(
            store,
            notices,
            namespace="default",
            access_scope=KEPT_AND_PENDING,
            producers=[producer],
        ).run(now=now)

    # Three scheduled passes with rotating model phrasings leave rev 1 untouched.
    for step in range(3):
        now = OBSERVED + timedelta(minutes=step + 1)
        await run_pass()
        proposal = await store.get_entry(proposal_id, access_scope=ALL)
        assert proposal is not None
        assert (proposal.revision, proposal.status, proposal.text) == (
            1,
            KnowledgeStatus.PENDING,
            FIRST_TEXT,
        )

    # Dropping rev 1 stays dropped even when the next pass rephrases the wording.
    workflow = KnowledgeReviewWorkflow(store, access_scope=KEPT_AND_PENDING)
    await workflow.reject(
        proposal_id,
        expected_revision=1,
        operation_id="drop-recheck-1",
        reviewer_identity="reviewer",
        reviewer_version="1",
        reason="Not needed",
    )
    now = OBSERVED + timedelta(minutes=10)
    await run_pass()
    after_drop = await store.get_entry(proposal_id, access_scope=ALL)
    assert after_drop is not None
    assert (after_drop.revision, after_drop.status) == (2, KnowledgeStatus.ARCHIVED)
