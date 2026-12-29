"""A check that knows the fix publishes it as the entry's next revision, when allowed."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from cayu.knowledge._flag_settlement import KNOWLEDGE_EDIT_METADATA_KEY, revise_knowledge_entry
from cayu.knowledge._flag_views import knowledge_flag_detail
from cayu.knowledge.activation_contracts import (
    KnowledgeActivationDecision,
    KnowledgeActivationDisposition,
    KnowledgeActivationSource,
    KnowledgeGovernanceConfig,
    KnowledgeGovernanceMode,
)
from cayu.knowledge.at_use import (
    KNOWLEDGE_CORRECTED_INFIX,
    KNOWLEDGE_CORRECTION_INFIX,
    KNOWLEDGE_WRONG_PREFIX,
    MAX_KNOWLEDGE_WRONG_LINE_BYTES,
    KnowledgeWrongNote,
    is_knowledge_check_line,
    knowledge_use_notes,
)
from cayu.knowledge.checks import (
    MAX_KNOWLEDGE_CHECKS_PER_USE,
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
    KnowledgeCorrectionApplied,
    apply_knowledge_correction,
    knowledge_correction_applied,
    knowledge_correction_id,
)
from cayu.knowledge.flags import list_knowledge_flags
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.on_change import recheck_knowledge_on_change
from cayu.knowledge.records import (
    KnowledgeBasisItem,
    KnowledgeBasisRequirement,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.notices import InMemoryNoticeStore
from cayu.storage import migrations as schema
from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest
from cayu.storage.knowledge_review import KnowledgeReviewWorkflow
from cayu.storage.memory import InMemoryKnowledgeStore, KnowledgeAccessScope
from cayu.tools.base import ToolContext
from cayu.tools.knowledge import ReadKnowledgeTool

pytestmark = pytest.mark.anyio

NOTE = KnowledgeRevisionRef(entry_id="refunds", revision=1)
NEXT = KnowledgeRevisionRef(entry_id="refunds", revision=2)
REASON = "function_renamed"
CHECK = "function-names"
TITLE = "Names a function that was renamed"
_NOW = datetime(2026, 6, 1, 12, tzinfo=UTC)
_OBSERVED = _NOW - timedelta(days=30)
_OLD = "Refunds are computed by compute_refund in the billing module."
_NEW = "Refunds are computed by calculate_refund in the billing module."
_EVIDENCE = KnowledgeContradictionEvidence(
    source="code-index", summary="compute_refund is now named calculate_refund."
)
_PRIVILEGED = KnowledgeAccessScope.privileged()
# As a generated project binds its store: kept and proposed entries, no archived ones.
_ACTIVE_PENDING = KnowledgeAccessScope(
    allow_all_namespaces=True,
    allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
)
# Pinned to the session's organization label, as an application with organizations is.
_PINNED = KnowledgeAccessScope(
    allow_all_namespaces=True,
    session_label_keys=("org",),
    allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
)
_SCOPES = {"bound": _ACTIVE_PENDING, "privileged": _PRIVILEGED, "pinned": _PINNED}


def _fixed(fingerprint: str = "d2", text: str = _NEW) -> KnowledgeCorrection:
    return KnowledgeCorrection(
        text=text,
        basis=(
            KnowledgeBasisRefresh(
                kind="function", reference="calculate_refund", fingerprint=fingerprint
            ),
        ),
    )


class Renamed:
    """A check that finds every revision wrong that doesn't say what ``correction`` says,
    and returns it as the fix."""

    def __init__(self, correction: KnowledgeCorrection | None = None) -> None:
        self.correction = correction or _fixed()
        self.during: Any = None

    async def __call__(self, subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        if self.during is not None:
            await self.during()
        if subject.entry.text == self.correction.text:
            return KnowledgeCheckVerdict.still_correct()
        return KnowledgeCheckVerdict.wrong(
            REASON, _EVIDENCE, title=TITLE, correction=self.correction
        )

    def check(self, **fields: Any) -> KnowledgeCheck:
        return KnowledgeCheck(id=CHECK, reasons=frozenset({REASON}), run=self, **fields)


@dataclass
class Env:
    store: Any
    scope: KnowledgeAccessScope
    bound: bool
    notices: InMemoryNoticeStore

    @property
    def reader(self) -> Any:
        return scoped_knowledge_reader(self.store, self.scope)

    async def entry(self, entry_id: str = "refunds", *, revision: int | None = None) -> Any:
        return await self.store.get_entry(entry_id, revision=revision, access_scope=self.scope)

    def workflow(self) -> KnowledgeReviewWorkflow:
        if self.bound:
            return KnowledgeReviewWorkflow(self.store)
        return KnowledgeReviewWorkflow(self.store, access_scope=_PRIVILEGED)

    def producer(self, checks: KnowledgeChecks):
        return knowledge_check_producer(
            checks, self.store, self.notices, namespace="default", access_scope=self.scope
        )

    async def notes(self, checks: KnowledgeChecks, refs=(NOTE,)):
        return await knowledge_use_notes(
            list(refs),
            flags=self.notices,
            knowledge=self.reader,
            session_id="session_1",
            checks=KnowledgeCheckBinding(checks, notices=self.notices),
        )


def _open(backend: str, scope: KnowledgeAccessScope | None, tmp_path, request) -> Any:
    bound = {} if scope is None else {"access_scope": scope}
    if backend == "memory":
        return InMemoryKnowledgeStore(**bound)
    if backend == "sqlite":
        from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore

        return SQLiteKnowledgeStore(tmp_path / "knowledge.db", **bound)
    from cayu.storage.knowledge_postgres import PostgresKnowledgeStore

    return PostgresKnowledgeStore(
        request.getfixturevalue("postgres_test_dsn"),
        min_size=1,
        max_size=4,
        schema_mode=schema.SchemaMode.CREATE,
        **bound,
    )


@pytest.fixture(
    params=[
        (backend, scope)
        for backend in ("memory", "sqlite", "postgres")
        for scope in ("bound", "privileged", "pinned")
    ],
    ids=lambda param: f"{param[0]}-{param[1]}",
)
async def env(request, tmp_path):
    backend, kind = request.param
    scope = _SCOPES[kind]
    store = _open(backend, scope if kind == "bound" else None, tmp_path, request)
    try:
        await _keep(store, scope)
        yield Env(store, scope, kind == "bound", InMemoryNoticeStore())
    finally:
        close = getattr(store, "close", None)
        if close is not None:
            await close()


async def _keep(
    store: Any, scope: KnowledgeAccessScope, *, basis: bool = True, entry_id: str = "refunds"
) -> None:
    built = KnowledgeIndexer().build(
        KnowledgeIndexRequest(
            entry_id=entry_id,
            text=_OLD,
            title="Refund computation",
            labels={"org": "example"},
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
    await store.create_entry(built.entry, list(built.chunks), access_scope=scope)


def _checks(check: Renamed | None = None, **options: Any) -> KnowledgeChecks:
    return KnowledgeChecks(
        [(check or Renamed()).check()],
        wrong=options.pop("wrong", "correct"),
        clock=lambda: _NOW,
        **options,
    )


def _assert_corrected(entry: Any, *, fingerprint: str = "d2") -> None:
    assert (entry.revision, entry.status, entry.text) == (2, KnowledgeStatus.ACTIVE, _NEW)
    # The entry keeps what it was; only the text and what it rests on change.
    assert (entry.title, entry.labels) == ("Refund computation", {"org": "example"})
    assert [(item.reference, item.fingerprint, item.observed_at) for item in entry.basis] == [
        ("calculate_refund", fingerprint, _NOW)
    ]
    edit = entry.metadata[KNOWLEDGE_EDIT_METADATA_KEY]
    assert edit["edited_by"] == f"knowledge-check:{CHECK}"
    assert edit["previous_revision"] == 1
    assert knowledge_correction_applied(entry) == KnowledgeCorrectionApplied(
        corrected=NOTE, reason=REASON, check_id=CHECK, title=TITLE
    )


# ---------------------------------------------------------------------------
# Every trigger, every store and scope
# ---------------------------------------------------------------------------


async def test_at_use_the_correction_is_the_next_revision_and_the_session_reads_it(env) -> None:
    notes = await env.notes(_checks())

    _assert_corrected(await env.entry())
    # No proposal is left behind.
    assert await env.entry(knowledge_correction_id(NOTE, REASON)) is None
    # The session that met the wrong revision reads the corrected text in its place.
    assert NOTE in notes.withheld
    assert notes.check_lines(NOTE) == [
        KNOWLEDGE_WRONG_PREFIX + TITLE + KNOWLEDGE_CORRECTED_INFIX + _NEW
    ]
    assert notes.wrong[NOTE].corrected_revision == 2
    # A lookup records the revision whose text was shown in its place.
    assert notes.correction_shown(NOTE) == NEXT
    # The flag on the old revision reads as settled by the edit, applied by the check.
    detail = await knowledge_flag_detail(
        env.notices, lambda entry_id, revision: env.entry(entry_id, revision=revision), "refunds"
    )
    assert detail is not None
    [flag] = detail["flags"]
    assert flag["state"] == "edited"
    assert flag["correction"] == {
        "entry_id": None,
        "state": "applied",
        "revision": 2,
        "check_id": CHECK,
    }


@pytest.mark.parametrize("trigger", ["scheduled", "on_change"])
async def test_the_scheduled_pass_and_a_change_correct_the_same_way(env, trigger) -> None:
    checks = _checks()

    async def run() -> None:
        if trigger == "scheduled":
            await env.producer(checks).scan()
        else:
            await recheck_knowledge_on_change(
                checks,
                env.store,
                env.notices,
                kind="function",
                reference="compute_refund",
                access_scope=env.scope,
                deadline_seconds=30,
            )

    await run()
    _assert_corrected(await env.entry())
    # The flag records what the check found, on the revision it corrected.
    assert [(flag.ref, flag.reason) for flag in await list_knowledge_flags(env.notices)] == [
        (NOTE, REASON)
    ]
    # Again: the corrected revision says what the check would write, so nothing more is.
    await run()
    assert (await env.entry()).revision == 2
    assert await env.entry(knowledge_correction_id(NOTE, REASON)) is None


async def test_runs_at_once_on_one_revision_write_one_revision(env) -> None:
    checks = _checks()
    await asyncio.gather(
        env.producer(checks).scan(),
        env.producer(checks).scan(),
        env.notes(checks),
        env.notes(checks),
    )
    _assert_corrected(await env.entry())


@pytest.mark.parametrize("meanwhile", ["edited", "archived"])
async def test_a_change_between_the_verdict_and_the_write_stands(env, meanwhile) -> None:
    check = Renamed()

    async def change() -> None:
        check.during = None
        current = await env.entry()
        if meanwhile == "edited":
            await revise_knowledge_entry(
                env.reader,
                current,
                text="Refunds are computed by the refunds service.",
                expected_revision=1,
                by="person-two",
            )
        else:
            await env.workflow().archive_reviewed(
                "refunds",
                expected_revision=1,
                operation_id="archive-1",
                reviewer_identity="person-two",
                reviewer_version="1",
            )

    check.during = change
    notes = await env.notes(_checks(check))

    current = await env.workflow().get_review_entry("refunds")
    assert current.revision == 2 and knowledge_correction_applied(current) is None
    if meanwhile == "edited":
        assert current.text == "Refunds are computed by the refunds service."
    else:
        assert current.status is KnowledgeStatus.ARCHIVED
    # The tool call went on: the old revision shows with its flag, not replaced.
    assert NOTE not in notes.wrong
    assert [flag.ref for flag in await list_knowledge_flags(env.notices)] == [NOTE]


async def test_a_waiting_proposal_stays_with_a_person_when_the_setting_changes(env) -> None:
    await env.producer(_checks(wrong="propose")).scan()
    pid = knowledge_correction_id(NOTE, REASON)
    assert (await env.entry(pid)).status is KnowledgeStatus.PENDING

    checks = _checks(wrong="correct")
    await env.producer(checks).scan()
    notes = await env.notes(checks)

    assert (await env.entry()).revision == 1
    assert (await env.entry(pid)).status is KnowledgeStatus.PENDING
    assert notes.check_lines(NOTE) == [
        KNOWLEDGE_WRONG_PREFIX + TITLE + KNOWLEDGE_CORRECTION_INFIX + _NEW
    ]


async def test_a_dropped_proposal_is_not_published_by_a_check(env) -> None:
    await env.producer(_checks(wrong="propose")).scan()
    await env.workflow().reject(
        knowledge_correction_id(NOTE, REASON),
        expected_revision=1,
        operation_id="drop",
        reviewer_identity="person-two",
        reviewer_version="1",
    )
    # Whatever the finder's scope admits, at use and on the schedule: the drop is read as
    # a reviewer of that scope reads it.
    checks = _checks(wrong="correct")
    await env.notes(checks)
    await env.producer(checks).scan()
    await recheck_knowledge_on_change(
        checks,
        env.store,
        env.notices,
        kind="function",
        reference="compute_refund",
        access_scope=env.scope,
        deadline_seconds=30,
    )
    assert (await env.entry()).revision == 1


async def test_with_a_basis_required_a_correction_answers_to_it_as_an_edit(env) -> None:
    await _keep(env.store, env.scope, basis=False, entry_id="returns")
    env.store._set_basis_requirement(KnowledgeBasisRequirement())
    check = Renamed(KnowledgeCorrection(text=_NEW)).check(without_basis=True)
    await env.producer(KnowledgeChecks([check], wrong="correct", clock=lambda: _NOW)).scan()

    # Without a basis from the check, the corrected text keeps the sources the revision
    # rests on, without their fingerprints, so the rule holds.
    refunds = await env.entry()
    assert (refunds.revision, refunds.text) == (2, _NEW)
    assert [(item.reference, item.fingerprint) for item in refunds.basis] == [
        ("compute_refund", None)
    ]
    # An entry kept before the rule, resting on nothing, is edited as it may be by hand.
    returns = await env.entry("returns")
    assert (returns.revision, returns.text, returns.basis) == (2, _NEW, [])


# ---------------------------------------------------------------------------
# No churn
# ---------------------------------------------------------------------------


async def test_a_check_does_not_rewrite_its_own_correction_unless_the_source_changed(
    env,
) -> None:
    flipping = Renamed()
    checks = _checks(flipping)
    await env.producer(checks).scan()
    _assert_corrected(await env.entry())

    # The check now wants the old text back, resting on the same fingerprint: it flips
    # between two answers, so this goes to review instead of becoming revision 3.
    flipping.correction = _fixed(text=_OLD)
    for _ in range(2):
        await env.producer(checks).scan()
    assert (await env.entry()).revision == 2
    proposal = await env.entry(knowledge_correction_id(NEXT, REASON))
    assert proposal is not None and proposal.status is KnowledgeStatus.PENDING


async def test_a_changed_source_lets_the_check_correct_its_own_correction(env) -> None:
    check = Renamed()
    checks = _checks(check)
    await env.producer(checks).scan()
    check.correction = _fixed(fingerprint="d3", text=_OLD)
    await env.producer(checks).scan()
    current = await env.entry()
    assert (current.revision, current.text) == (3, _OLD)
    assert [item.fingerprint for item in current.basis] == ["d3"]
    assert await env.entry(knowledge_correction_id(NEXT, REASON)) is None


# ---------------------------------------------------------------------------
# A scope that can't write
# ---------------------------------------------------------------------------


class ReadOnly(InMemoryKnowledgeStore):
    """A store this reader may read but not write, as under a read-only access grant."""

    refuse = True

    async def append_entry_revision(self, *args: Any, **kwargs: Any) -> Any:
        if self.refuse:
            raise PermissionError("Knowledge access denied.")
        return await super().append_entry_revision(*args, **kwargs)


async def test_a_reader_that_cannot_write_keeps_the_flag_and_the_pass_corrects_later() -> None:
    store = ReadOnly(access_scope=_ACTIVE_PENDING)
    await _keep(store, _ACTIVE_PENDING)
    notices = InMemoryNoticeStore()
    checks = _checks()
    ctx = ToolContext(session_id="session_1", knowledge_store=store)
    with knowledge_checks_scope(KnowledgeCheckBinding(checks, notices=notices)):
        read = await ReadKnowledgeTool().run(ctx, {"entry_id": "refunds"})
    # The tool call went on: the old revision, with its flag.
    assert "May be out of date" in read.content and _OLD in read.content
    assert (await store.get_entry("refunds")).revision == 1
    assert [flag.ref for flag in await list_knowledge_flags(notices)] == [NOTE]

    store.refuse = False
    await knowledge_check_producer(
        checks, store, notices, namespace="default", access_scope=_ACTIVE_PENDING
    ).scan()
    _assert_corrected(await store.get_entry("refunds"))


@pytest.mark.parametrize("bound", [True, False])
async def test_a_tool_read_shows_the_correction_it_published(bound) -> None:
    store = InMemoryKnowledgeStore(**({"access_scope": _ACTIVE_PENDING} if bound else {}))
    await _keep(store, _ACTIVE_PENDING)
    notices = InMemoryNoticeStore()
    ctx = ToolContext(
        session_id="session_1",
        knowledge_store=store,
        **({} if bound else {"knowledge_access_scope": _ACTIVE_PENDING}),
    )
    with knowledge_checks_scope(KnowledgeCheckBinding(_checks(), notices=notices)):
        read = await ReadKnowledgeTool().run(ctx, {"entry_id": "refunds"})
    assert read.structured["check"] == "withheld" and read.structured["chunks"] == []
    assert KNOWLEDGE_CORRECTED_INFIX + _NEW in read.content
    _assert_corrected(await store.get_entry("refunds", access_scope=_ACTIVE_PENDING))


# ---------------------------------------------------------------------------
# The default follows the application's rule for new knowledge
# ---------------------------------------------------------------------------


class Policy:
    """An activation policy that answers ``disposition`` and keeps what it was asked."""

    def __init__(self, disposition: KnowledgeActivationDisposition | None) -> None:
        self.disposition = disposition
        self.requests: list[Any] = []

    async def decide_activation(self, request: Any) -> KnowledgeActivationDecision:
        self.requests.append(request)
        if self.disposition is None:
            raise RuntimeError("policy down")
        return KnowledgeActivationDecision(
            request_sha256=request.fingerprint,
            disposition=self.disposition,
            policy_identity="example-policy",
            policy_version="1",
            code="checked",
        )


_AUTOMATIC = KnowledgeGovernanceConfig(
    mode=KnowledgeGovernanceMode.POLICY_AUTOMATIC,
    policy_identity="example-policy",
    policy_version="1",
)


@pytest.mark.parametrize(
    ("disposition", "outcome"),
    [
        (KnowledgeActivationDisposition.ACTIVATE, "applied"),
        (KnowledgeActivationDisposition.ROUTE_TO_REVIEW, "proposed"),
        (KnowledgeActivationDisposition.REJECT, "nothing"),
        (None, "proposed"),
    ],
)
async def test_propose_follows_the_applications_rule_for_new_knowledge(
    disposition, outcome
) -> None:
    store = InMemoryKnowledgeStore(access_scope=_ACTIVE_PENDING)
    await _keep(store, _ACTIVE_PENDING)
    policy = Policy(disposition)
    checks = _checks(wrong="propose", governance=_AUTOMATIC, activation_policy=policy)
    env = Env(store, _ACTIVE_PENDING, True, InMemoryNoticeStore())
    notes = await env.notes(checks)

    [request] = policy.requests
    # The policy is asked as for the application's own code, about the exact revision.
    assert request.source is KnowledgeActivationSource.CURATOR
    assert (request.expected_revision, request.target_revision) == (1, 2)
    assert request.candidate_entry.text == _NEW
    assert request.access_scope == _ACTIVE_PENDING
    current = await env.entry()
    proposal = await env.entry(knowledge_correction_id(NOTE, REASON))
    assert request.candidate_validity.entry_revision == 2
    if outcome == "applied":
        assert request.candidate_validity.basis == current.basis != []
        _assert_corrected(current)
        recorded = current.metadata[KNOWLEDGE_EDIT_METADATA_KEY]["correction"]
        assert recorded["activation"] == {
            "policy_identity": "example-policy",
            "policy_version": "1",
            "code": "checked",
        }
        assert proposal is None and KNOWLEDGE_CORRECTED_INFIX in notes.check_lines(NOTE)[0]
    elif outcome == "proposed":
        assert current.revision == 1 and proposal.status is KnowledgeStatus.PENDING
    else:
        assert current.revision == 1 and proposal is None
        assert NOTE not in notes.wrong


@pytest.mark.parametrize(
    "governance", [None, KnowledgeGovernanceConfig(mode=KnowledgeGovernanceMode.REVIEWED)]
)
async def test_with_no_rule_or_a_reviewed_one_a_correction_waits_for_a_person(governance) -> None:
    store = InMemoryKnowledgeStore(access_scope=_ACTIVE_PENDING)
    await _keep(store, _ACTIVE_PENDING)
    env = Env(store, _ACTIVE_PENDING, True, InMemoryNoticeStore())
    await env.notes(_checks(wrong="propose", governance=governance))
    assert (await env.entry()).revision == 1
    assert (await env.entry(knowledge_correction_id(NOTE, REASON))).status is (
        KnowledgeStatus.PENDING
    )


async def test_a_check_that_reviews_its_corrections_only_proposes() -> None:
    store = InMemoryKnowledgeStore(access_scope=_ACTIVE_PENDING)
    await _keep(store, _ACTIVE_PENDING)
    env = Env(store, _ACTIVE_PENDING, True, InMemoryNoticeStore())
    policy = Policy(KnowledgeActivationDisposition.ACTIVATE)
    for options in (
        {"wrong": "correct"},
        {"wrong": "propose", "governance": _AUTOMATIC, "activation_policy": policy},
    ):
        checks = KnowledgeChecks(
            [Renamed().check(review_corrections=True)], clock=lambda: _NOW, **options
        )
        await env.notes(checks)
    assert (await env.entry()).revision == 1
    assert policy.requests == []
    assert (await env.entry(knowledge_correction_id(NOTE, REASON))).status is (
        KnowledgeStatus.PENDING
    )


def test_the_rule_is_checked_as_a_knowledge_tool_checks_it() -> None:
    policy = Policy(KnowledgeActivationDisposition.ACTIVATE)
    with pytest.raises(ValueError, match="require activation_policy"):
        KnowledgeChecks(governance=_AUTOMATIC)
    with pytest.raises(ValueError, match="Reviewed governance"):
        KnowledgeChecks(
            governance=KnowledgeGovernanceConfig(mode=KnowledgeGovernanceMode.REVIEWED),
            activation_policy=policy,
        )
    with pytest.raises(ValueError, match="needs the governance"):
        KnowledgeChecks(activation_policy=policy)
    with pytest.raises(TypeError, match="governance"):
        KnowledgeChecks(governance="automatic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="'correct'"):
        KnowledgeChecks(wrong="publish")  # type: ignore[arg-type]
    assert KnowledgeChecks(wrong="correct").wrong == "correct"
    assert KnowledgeChecks().governance is None


def test_the_line_for_a_published_correction_is_bounded_and_recognized() -> None:
    line = KnowledgeWrongNote(title="t" * 5000, correction="c" * 5000, corrected_revision=2).line()
    assert KNOWLEDGE_CORRECTED_INFIX in line
    assert len(line.encode("utf-8")) <= MAX_KNOWLEDGE_WRONG_LINE_BYTES
    assert is_knowledge_check_line(line)


def test_flags_show_says_a_check_applied_it_not_a_person(capsys) -> None:
    from cayu.cli._knowledge_flags import _print_correction

    _print_correction({"entry_id": None, "state": "applied", "revision": 2, "check_id": CHECK})
    applied = capsys.readouterr().out
    _print_correction({"entry_id": "knowledge_x", "state": "kept"})
    kept = capsys.readouterr().out
    assert f"A check ({CHECK}) corrected it without review" in applied
    assert "revision 2" in applied
    assert "A person reviewed and kept it." in kept and "without review" not in kept


def test_knowledge_show_names_the_check_that_corrected_a_revision() -> None:
    from cayu.cli.knowledge import _applied_correction_rows

    metadata = {
        KNOWLEDGE_EDIT_METADATA_KEY: {
            "edited_by": f"knowledge-check:{CHECK}",
            "previous_revision": 1,
            "correction": {
                "applied_by": "check",
                "check_id": CHECK,
                "revision": 1,
                "reason": REASON,
            },
        }
    }
    rows = {row["field"]: row["value"] for row in _applied_correction_rows(metadata, 2)}
    assert rows == {
        "corrected_by_check": CHECK,
        "corrects": "revision 1",
        "correction_reason": REASON,
    }
    # Carried over to a later revision, it says nothing about that one.
    assert _applied_correction_rows(metadata, 3) == []


# ---------------------------------------------------------------------------
# What a read of a replaced revision shows, after its flag is settled
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("at_use", [True, False])
async def test_a_replaced_revision_shows_the_correction_after_its_flag_settles(env, at_use) -> None:
    from cayu.knowledge.flag_maintenance import KnowledgeFlagMaintenance

    checks = _checks(at_use=at_use)
    maintenance = KnowledgeFlagMaintenance(
        env.store,
        env.notices,
        namespace="default",
        access_scope=env.scope,
        producers=[env.producer(checks)],
    )
    await maintenance.run()
    await maintenance.run()
    _assert_corrected(await env.entry())
    # The pass settled the flag on the replaced revision.
    settled = await list_knowledge_flags(env.notices, statuses=("open", "resolved"))
    assert [(flag.ref, flag.notice.status) for flag in settled] == [(NOTE, "resolved")]
    # A read of that older revision (a recall frozen before, a search index behind, an
    # explicit read) still gets the correction in its place, from the entry's own record.
    notes = await env.notes(checks)
    assert notes.check_lines(NOTE) == [
        KNOWLEDGE_WRONG_PREFIX + TITLE + KNOWLEDGE_CORRECTED_INFIX + _NEW
    ]
    assert NOTE in notes.withheld and NOTE not in notes.unchecked
    # The current revision is shown as it is.
    current = await env.notes(checks, refs=(NEXT,))
    assert NEXT not in current.withheld


async def test_after_a_later_edit_the_replaced_revision_is_shown_as_it_was(env) -> None:
    checks = _checks()
    await env.producer(checks).scan()
    await revise_knowledge_entry(
        env.reader,
        await env.entry(),
        text="Refunds are computed by the refunds service.",
        expected_revision=2,
        by="person-two",
    )
    notes = await env.notes(_checks(at_use=False))
    # The correction is no longer what the entry says: nothing stands in for revision 1.
    assert NOTE not in notes.wrong


# ---------------------------------------------------------------------------
# Several checks wrong on one revision
# ---------------------------------------------------------------------------

OTHER = "price_changed"


class Repriced(Renamed):
    def __init__(self) -> None:
        super().__init__(_fixed(text="Refunds are computed by calculate_refund, at cost."))

    async def __call__(self, subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        return KnowledgeCheckVerdict.wrong(
            OTHER, _EVIDENCE, title="Names a price that changed", correction=self.correction
        )

    def check(self, **fields: Any) -> KnowledgeCheck:
        return KnowledgeCheck(id="prices", reasons=frozenset({OTHER}), run=self, **fields)


@pytest.mark.parametrize("trigger", ["at_use", "scheduled", "on_change"])
async def test_several_wrong_checks_flag_the_revision_and_one_correction_replaces_it(
    env, trigger
) -> None:
    checks = KnowledgeChecks(
        [Renamed().check(), Repriced().check()], wrong="correct", clock=lambda: _NOW
    )
    if trigger == "at_use":
        await env.notes(checks)
    elif trigger == "scheduled":
        await env.producer(checks).scan()
    else:
        report = await recheck_knowledge_on_change(
            checks,
            env.store,
            env.notices,
            kind="function",
            reference="compute_refund",
            access_scope=env.scope,
            deadline_seconds=30,
        )
        # The run flagged and corrected it; it didn't find it replaced by someone else.
        assert (report.flagged, report.replaced) == (1, 0)
    # One correction, the first check's; the other's verdict is about revision 1.
    _assert_corrected(await env.entry())
    assert {(flag.ref, flag.reason) for flag in await list_knowledge_flags(env.notices)} == {
        (NOTE, REASON),
        (NOTE, OTHER),
    }
    assert await env.entry(knowledge_correction_id(NOTE, OTHER)) is None


# ---------------------------------------------------------------------------
# A correction that names no fingerprints can't rewrite the check's own correction
# ---------------------------------------------------------------------------


async def test_a_correction_without_fingerprints_does_not_rewrite_its_own_correction(
    env,
) -> None:
    check = Renamed(
        KnowledgeCorrection(
            text=_NEW, basis=(KnowledgeBasisRefresh(kind="file", reference="billing/a.py"),)
        )
    )
    checks = _checks(check)
    await env.producer(checks).scan()
    assert (await env.entry()).revision == 2
    # Other text, other sources, still no fingerprint: nothing shows a source changed.
    check.correction = KnowledgeCorrection(
        text=_OLD,
        basis=(
            KnowledgeBasisRefresh(kind="file", reference="billing/b.py"),
            KnowledgeBasisRefresh(kind="file", reference="billing/a.py"),
        ),
    )
    for _ in range(2):
        await env.producer(checks).scan()
    assert (await env.entry()).revision == 2
    proposal = await env.entry(knowledge_correction_id(NEXT, REASON))
    assert proposal is not None and proposal.status is KnowledgeStatus.PENDING


def _own(basis: list[tuple[str, str, str | None]], *, check_id: str = CHECK) -> Any:
    from cayu.knowledge.records import KnowledgeEntry

    return KnowledgeEntry(
        id="refunds",
        revision=2,
        text=_NEW,
        basis=[
            KnowledgeBasisItem(kind=kind, reference=ref, fingerprint=fp, observed_at=_NOW)
            for kind, ref, fp in basis
        ],
        metadata={
            KNOWLEDGE_EDIT_METADATA_KEY: {
                "edited_by": f"knowledge-check:{check_id}",
                "previous_revision": 1,
                "correction": {
                    "applied_by": "check",
                    "check_id": check_id,
                    "revision": 1,
                    "reason": REASON,
                },
            }
        },
    )


def _given(basis: list[tuple[str, str, str | None]] | None) -> KnowledgeCorrection:
    return KnowledgeCorrection(
        text=_OLD,
        basis=None
        if basis is None
        else tuple(
            KnowledgeBasisRefresh(kind=kind, reference=ref, fingerprint=fp)
            for kind, ref, fp in basis
        ),
    )


_FN = ("function", "calculate_refund")


@pytest.mark.parametrize(
    ("revision", "correction", "repeats"),
    [
        # Not this check's own correction: never held back by this rule.
        ("original", [(*_FN, "d2")], False),
        ("other check", [(*_FN, "d2")], False),
        # Its own correction. The new one gives no basis, or no fingerprint.
        ("own d2", None, True),
        ("own d2", [(*_FN, None)], True),
        # The revision was written without a fingerprint.
        ("own none", [(*_FN, "d3")], True),
        ("own none", [(*_FN, None)], True),
        # The same source, the same fingerprint: nothing changed.
        ("own d2", [(*_FN, "d2")], True),
        # The same source, another fingerprint: the source changed.
        ("own d2", [(*_FN, "d3")], False),
        # Other sources only, with or without fingerprints: proves nothing.
        ("own d2", [("function", "refund_total", "d9")], True),
        ("own d2", [("symbol", "calculate_refund", "d9")], True),
        # The same source unchanged, plus another one: nothing changed in the first.
        ("own d2", [(*_FN, "d2"), ("function", "refund_total", "d9")], True),
        # The same source changed, plus another one.
        ("own d2", [(*_FN, "d3"), ("function", "refund_total", None)], False),
    ],
)
def test_the_rule_against_rewriting_its_own_correction(revision, correction, repeats) -> None:
    from cayu.knowledge.corrections import repeats_own_correction
    from cayu.knowledge.records import KnowledgeEntry

    entry = {
        "original": KnowledgeEntry(id="refunds", text=_OLD),
        "other check": _own([(*_FN, "d2")], check_id="prices"),
        "own d2": _own([(*_FN, "d2")]),
        "own none": _own([(*_FN, None)]),
    }[revision]
    assert repeats_own_correction(entry, CHECK, _given(correction)) is repeats


# ---------------------------------------------------------------------------
# A slow rule for new knowledge at use
# ---------------------------------------------------------------------------


class SlowPolicy(Policy):
    def __init__(self, disposition, seconds: float) -> None:
        super().__init__(disposition)
        self.seconds = seconds

    async def decide_activation(self, request: Any) -> KnowledgeActivationDecision:
        await asyncio.sleep(self.seconds)
        return await super().decide_activation(request)


async def _settled() -> None:
    from cayu.knowledge import checks as module

    for _ in range(200):
        if not module._SETTLING:
            return
        await asyncio.sleep(0.05)
    raise AssertionError("corrections still settling")


@pytest.mark.parametrize(
    ("seconds", "timeout", "outcome"),
    [
        # Slower than the read waits, within the rule's own bound: published after the read.
        (0.6, 5.0, "applied"),
        # Past the rule's own bound: it goes to review.
        (5.0, 0.3, "proposed"),
    ],
)
async def test_a_rule_slower_than_the_read_loses_nothing(seconds, timeout, outcome) -> None:
    store = InMemoryKnowledgeStore(access_scope=_ACTIVE_PENDING)
    await _keep(store, _ACTIVE_PENDING)
    env = Env(store, _ACTIVE_PENDING, True, InMemoryNoticeStore())
    governance = KnowledgeGovernanceConfig(
        mode=KnowledgeGovernanceMode.POLICY_AUTOMATIC,
        policy_identity="example-policy",
        policy_version="1",
        policy_timeout_seconds=timeout,
    )
    checks = KnowledgeChecks(
        [Renamed().check()],
        clock=lambda: _NOW,
        deadline_seconds=0.3,
        governance=governance,
        activation_policy=SlowPolicy(KnowledgeActivationDisposition.ACTIVATE, seconds),
    )
    first = await env.notes(checks)
    # The read went on, showing the flag, within its deadline.
    assert [flag.reason for flag in first.flags_for(NOTE)] == [REASON]
    await _settled()
    proposal = await env.entry(knowledge_correction_id(NOTE, REASON))
    if outcome == "applied":
        _assert_corrected(await env.entry())
        assert proposal is None
    else:
        assert (await env.entry()).revision == 1
        assert proposal.status is KnowledgeStatus.PENDING
    # The next read shows what became of it.
    later = await env.notes(checks)
    assert later.wrong[NOTE].correction == _NEW


async def test_a_check_that_repeats_its_correction_writes_one_revision(env) -> None:
    judged = await env.entry()

    async def publish(entry) -> bool:
        return await apply_knowledge_correction(
            env.reader,
            entry,
            _fixed(),
            reason=REASON,
            check_id=CHECK,
            evidence=_EVIDENCE,
            at=_NOW,
        )

    assert await publish(judged) is True
    corrected = await env.entry()
    assert (corrected.revision, corrected.text) == (2, _NEW)
    # Repeated against the revision it judged, after a crash say: refused, nothing written.
    assert await publish(judged) is False
    assert await env.entry() == corrected


@pytest.mark.parametrize("at_use", [True, False])
async def test_a_waiting_correction_past_the_bound_leaves_a_published_one_in_place(
    env, at_use
) -> None:
    from cayu.knowledge.flag_maintenance import KnowledgeFlagMaintenance

    maintenance = KnowledgeFlagMaintenance(
        env.store,
        env.notices,
        namespace="default",
        access_scope=env.scope,
        producers=[env.producer(_checks())],
    )
    await maintenance.run()
    await maintenance.run()
    _assert_corrected(await env.entry())
    later = KnowledgeRevisionRef(entry_id="later", revision=1)
    await _keep(env.store, env.scope, entry_id="later")
    await env.notes(_checks(wrong="propose"), [later])
    # Only the waiting one has an open flag; the published one's is settled.
    flags = await list_knowledge_flags(env.notices, statuses=("open", "resolved"))
    assert {flag.ref: flag.notice.status for flag in flags} == {NOTE: "resolved", later: "open"}
    others = [
        KnowledgeRevisionRef(entry_id=f"other-{number}", revision=1)
        for number in range(MAX_KNOWLEDGE_CHECKS_PER_USE - 1)
    ]
    notes = await env.notes(_checks(wrong="propose", at_use=at_use), [*others, NOTE, later])
    assert notes.wrong[NOTE].corrected_revision == 2
    assert notes.wrong[later].correction == _NEW
