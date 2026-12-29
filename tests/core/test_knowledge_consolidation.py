"""One pass over the notes: what becomes of a group, what a pass costs, and what a crash leaves."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest
from tests.core.test_knowledge_agent_maintenance import (
    BUDGET,
    FINE,
    MERGE,
    _app,
    _close_apps,  # noqa: F401 - closes the applications that _app makes
    _scripted,
)

from cayu.knowledge.activation_contracts import KnowledgeGovernanceConfig, KnowledgeGovernanceMode
from cayu.knowledge.agent_maintenance import (
    _plan,
    _ref,
    _sources,
    agent_maintenance_evaluator,
    agent_maintenance_planner,
)
from cayu.knowledge.consolidation import (
    KnowledgeConsolidation,
    KnowledgeConsolidationOutcome,
    KnowledgeConsolidationReport,
)
from cayu.knowledge.maintenance_governance import (
    KnowledgeMaintenanceGovernanceDecision,
    KnowledgeMaintenanceGovernanceDisposition,
)
from cayu.knowledge.maintenance_persistence import (
    KnowledgeMaintenanceProposalPublicationConflict,
    KnowledgeMaintenanceProposalPublisherConfig,
)
from cayu.knowledge.maintenance_planning import (
    KnowledgeMaintenanceAttemptsUsed,
    KnowledgeMaintenanceBudgetRefused,
    KnowledgeMaintenanceEvaluationFinding,
    KnowledgeMaintenanceEvaluationVerdict,
    KnowledgeMaintenanceEvaluatorDecision,
    KnowledgeMaintenanceEvaluatorOutput,
    KnowledgeMaintenanceInferenceUsage,
    KnowledgeMaintenancePlannerDecline,
    KnowledgeMaintenancePlannerOutput,
)
from cayu.knowledge.records import (
    KnowledgeBasisRequirement,
    KnowledgeEntry,
    KnowledgeStatus,
    KnowledgeVisibility,
)
from cayu.knowledge.relations import KnowledgeRelationKind
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.knowledge.search import KnowledgeListQuery
from cayu.storage import InMemoryKnowledgeStore, SQLiteKnowledgeStore, SQLiteSessionStore
from cayu.storage.knowledge_review import KnowledgeReviewWorkflow
from cayu.storage.migrations import SchemaMode

pytestmark = pytest.mark.anyio

Outcome = KnowledgeConsolidationOutcome
Disposition = KnowledgeMaintenanceGovernanceDisposition
_ACTIVE, _ARCHIVED = KnowledgeStatus.ACTIVE, KnowledgeStatus.ARCHIVED
_PENDING = KnowledgeStatus.PENDING
#: What a scheduled pass needs: no archived notes, as in an agent's recall scope.
SCOPE = KnowledgeAccessScope.for_namespace("support", allowed_statuses=[_ACTIVE, _PENDING])
ALL = KnowledgeAccessScope.privileged()
RETURNS = (
    "Returns are accepted within 30 days.",
    "Returns: accepted within 30 days, with the receipt.",
    "Returns are accepted for 30 days, within the country.",
)
FEES = ("Express shipping costs nine dollars.", "Express shipping costs always nine dollars.")
AUTOMATIC = KnowledgeGovernanceConfig(
    mode=KnowledgeGovernanceMode.POLICY_AUTOMATIC, policy_identity="merges", policy_version="1"
)


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def store(request, tmp_path):
    if request.param == "memory":
        opened: Any = InMemoryKnowledgeStore()
    elif request.param == "sqlite":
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


async def _write(store: Any, name: str, texts: tuple[str, ...], **changes: Any) -> None:
    for number, text in enumerate(texts, start=1):
        entry = KnowledgeEntry(id=f"{name}-{number}", namespace="support", text=text)
        await store.create_entry(entry.model_copy(update=changes), access_scope=ALL)


async def _edit(store: Any, entry_id: str, text: str | None = None) -> None:
    entry = await store.get_entry(entry_id, access_scope=ALL)
    await store.append_entry_revision(
        entry.model_copy(
            update={"revision": entry.revision + 1, "text": text or f"{entry.text} Always."}
        ),
        expected_revision=entry.revision,
        access_scope=ALL,
    )


async def _state(store: Any) -> dict[str, str]:
    """The status of every entry, with merged ones under the name ``merge``."""

    found = await store.list_entries(
        KnowledgeListQuery(statuses=[_ACTIVE, _PENDING, _ARCHIVED], limit=100), access_scope=ALL
    )
    return {
        "merge" if item.entry.id.startswith("maintenance-") else item.entry.id: item.entry.status
        for item in found.entries
    }


USED = KnowledgeMaintenanceInferenceUsage(
    model_calls=1, input_tokens=10, output_tokens=2, cost_micro_usd=None, model_id="m"
)


class _Merger:
    """Merges whatever it is given, or does what ``does`` says for a group."""

    def __init__(
        self, does: Callable[[tuple[str, ...]], Any] | None = None, text: str = ""
    ) -> None:
        self.asked: list[tuple[str, ...]] = []
        self._does = does
        self._text = text

    async def propose_maintenance(self, request) -> KnowledgeMaintenancePlannerOutput:
        entries = _sources(request.snapshot)
        ids = tuple(entry.id for entry in entries)
        self.asked.append(ids)
        answer = None if self._does is None else self._does(ids)
        if asyncio.iscoroutine(answer):
            answer = await answer
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, tuple):
            return KnowledgeMaintenancePlannerOutput(
                declined=KnowledgeMaintenancePlannerDecline(
                    reason="They differ.",
                    same_sources=tuple(_ref(entry) for entry in entries if entry.id in answer),
                ),
                usage=USED,
            )
        merged = {
            "reason": "They say the same.",
            "text": self._text or f"All of: {' '.join(entry.text for entry in entries)}",
            "claims": [{"claim": "The rule.", "notes": list(range(1, len(entries) + 1))}],
            "kind": entries[0].kind,
        }
        return KnowledgeMaintenancePlannerOutput(
            plan=_plan(request, entries, merged, "plan"), usage=USED
        )


class _Judge:
    """Accepts a merge, or finds the ``findings`` in it."""

    def __init__(self, *findings: str, does: Callable[[], Any] | None = None) -> None:
        self.asked = 0
        self._findings = findings
        self._does = does

    async def evaluate_maintenance_plan(self, request) -> KnowledgeMaintenanceEvaluatorOutput:
        self.asked += 1
        if self._does is not None:
            await self._does()
        verdict = KnowledgeMaintenanceEvaluationVerdict
        return KnowledgeMaintenanceEvaluatorOutput(
            decision=KnowledgeMaintenanceEvaluatorDecision(
                plan_fingerprint=request.plan.fingerprint,
                routing_result_fingerprint=request.planner_input.snapshot.routing_result_fingerprint,
                configuration_fingerprint=request.planner_input.configuration_fingerprint,
                verdict=verdict.REJECTED if self._findings else verdict.ACCEPTED,
                findings=tuple(
                    KnowledgeMaintenanceEvaluationFinding(kind=kind, code=kind)
                    for kind in self._findings
                ),
            ),
            usage=USED,
        )


class _Policy:
    def __init__(
        self, disposition: Disposition = Disposition.APPROVE, does: Callable[[], Any] | None = None
    ) -> None:
        self.asked = 0
        self._disposition = disposition
        self._does = does

    async def decide_maintenance(self, request) -> KnowledgeMaintenanceGovernanceDecision:
        self.asked += 1
        if self._does is not None:
            await self._does()
        return KnowledgeMaintenanceGovernanceDecision(
            request_sha256=request.fingerprint,
            disposition=self._disposition,
            policy_identity="merges",
            policy_version="1",
            code="same_rule",
        )


def _pass(store: Any, planner: Any = None, evaluator: Any = None, **options: Any):
    if "policy" in options:
        options.setdefault("governance", AUTOMATIC)
    return KnowledgeConsolidation(
        store,
        access_scope=options.pop("access_scope", SCOPE),
        planner=planner or _Merger(),
        evaluator=evaluator or _Judge(),
        **options,
    )


def _outcomes(report: KnowledgeConsolidationReport) -> list[str]:
    return [group.outcome for group in report.groups]


# ── The table of the design, row by row ──────────────────────────────────────


async def test_a_dry_run_plans_evaluates_and_writes_nothing(store) -> None:
    await _write(store, "returns", RETURNS)
    before = await store.newest_change_sequence()
    planner, evaluator, policy = _Merger(), _Judge(), _Policy()
    consolidation = _pass(store, planner, evaluator, policy=policy)

    report = await consolidation.run(dry_run=True, since=before - 1)

    [group] = report.groups
    assert group.outcome is Outcome.PLANNED and group.reason == "They say the same."
    assert [ref.entry_id for ref in group.notes] == ["returns-1", "returns-2", "returns-3"]
    assert group.replacement is not None and RETURNS[1] in group.replacement.text
    assert group.proposal_id is None
    assert (report.model_calls, report.input_tokens, report.output_tokens) == (2, 20, 4)
    assert (len(planner.asked), evaluator.asked, policy.asked) == (1, 1, 0)
    assert await store.newest_change_sequence() == before
    # The number stays the caller's, so the pass that writes isn't taken for an idle one.
    assert report.since == before - 1
    assert _outcomes(await consolidation.run(since=report.since)) == [Outcome.APPLIED]


@pytest.mark.parametrize("how", ["edited", "archived", "deleted", "recreated"])
@pytest.mark.parametrize(
    "when", ["listed", "planned", "validated", "evaluated", "published", "decided"]
)
async def test_a_note_that_changes_meanwhile_is_skipped(store, monkeypatch, when, how) -> None:
    await _write(store, "returns", RETURNS[:2])

    async def change() -> None:
        if how == "edited":
            await _edit(store, "returns-1", "Refunds take a week.")
        elif how == "archived":
            # Out of what the scope of the pass can read.
            await store.transition_entry_status(
                "returns-1",
                expected_revision=1,
                access_scope=ALL,
                from_status=_ACTIVE,
                to_status=_ARCHIVED,
            )
        else:
            old = await store.get_entry("returns-1", access_scope=ALL)
            await store.delete_entry("returns-1", expected_revision=1, access_scope=ALL, hard=True)
            if how == "recreated":
                # Another note with the ID, the revision and the times of the first one.
                other = old.model_copy(update={"text": FEES[0]})
                await store.create_entry(other, access_scope=ALL)

    publish = store.publish_maintenance_proposal

    async def publish_after_change(*args: Any, **kwargs: Any) -> Any:
        await change()
        return await publish(*args, **kwargs)

    async def validate(_) -> None:
        await change()

    options: dict[str, Any] = {}
    planner, evaluator, policy = _Merger(), _Judge(), _Policy()
    if when == "listed":
        options["similarity"] = _changing(change)
    elif when == "planned":
        planner = _Merger(lambda _: change())
    elif when == "validated":
        options["validate"] = validate
    elif when == "evaluated":
        evaluator = _Judge(does=change)
    elif when == "published":
        monkeypatch.setattr(store, "publish_maintenance_proposal", publish_after_change)
    else:
        policy = _Policy(does=change)

    report = await _pass(store, planner, evaluator, policy=policy, **options).run()

    assert _outcomes(report) == [Outcome.SOURCE_CHANGED]
    state = await _state(store)
    left = {"edited": _ACTIVE, "archived": _ARCHIVED, "recreated": _ACTIVE}
    assert state.get("returns-1") == left.get(how)
    assert state["returns-2"] == _ACTIVE
    # The one that was proposed first is closed: nobody could keep it.
    assert state.get("merge") == (_ARCHIVED if when == "decided" else None)
    assert len(planner.asked) == (0 if when == "listed" else 1)
    assert evaluator.asked == (0 if when in ("listed", "planned") else 1)
    # The change is newer than the number, so the next pass isn't idle.
    assert not (await _pass(store).run(since=report.since)).idle


def _changing(change: Callable[[], Any]) -> Any:
    from cayu.knowledge.similarity import LexicalKnowledgeSimilarity

    class Changing(LexicalKnowledgeSimilarity):
        async def matches_many(self, subjects, candidates=()):
            found = await super().matches_many(subjects, candidates)
            await change()
            return found

    return Changing()


async def test_what_validate_refuses_is_not_evaluated(store) -> None:
    await _write(store, "returns", RETURNS[:2])
    evaluator, seen = _Judge(), []

    def validate(merge) -> str | None:
        seen.append(merge)
        return "Two regions."

    report = await _pass(store, None, evaluator, validate=validate).run()

    [group] = report.groups
    assert (group.outcome, group.reason) == (Outcome.REFUSED, "Two regions.")
    assert group.replacement is not None and evaluator.asked == 0
    assert [note.id for note in seen[0].notes] == ["returns-1", "returns-2"]
    assert seen[0].replacement == group.replacement and seen[0].reason == "They say the same."
    assert "merge" not in await _state(store)
    assert report.since == await store.newest_change_sequence()


async def test_what_the_evaluator_refuses_is_not_proposed(store) -> None:
    await _write(store, "returns", RETURNS[:2])
    report = await _pass(store, None, _Judge("information_loss"), validate=lambda _: None).run()
    [group] = report.groups
    assert (group.outcome, group.reason) == (Outcome.REFUSED, "information_loss")
    assert "merge" not in await _state(store)


async def test_a_validate_that_fails_leaves_the_group_for_the_next_pass() -> None:
    store = InMemoryKnowledgeStore()
    await _write(store, "returns", RETURNS[:2])
    await _write(store, "fees", FEES)

    def validate(merge) -> str | None:
        if merge.notes[0].id.startswith("fees"):
            raise KeyError("region")
        return None

    report = await _pass(store, validate=validate).run()
    assert _outcomes(report) == [Outcome.FAILED, Outcome.PROPOSED]
    assert report.groups[0].reason == "validate raised KeyError"
    assert report.since is None


async def test_a_merge_waits_for_a_person_by_default(store) -> None:
    await _write(store, "returns", RETURNS[:2])
    report = await _pass(store).run()

    [group] = report.groups
    assert group.outcome is Outcome.PROPOSED and group.proposal_id is not None
    assert await _state(store) == {
        "returns-1": _ACTIVE,
        "returns-2": _ACTIVE,
        "merge": _PENDING,
    }
    review = KnowledgeReviewWorkflow(store, access_scope=SCOPE)
    [waiting] = (await review.list_pending()).entries
    assert await review.waits_for_review(waiting.entry)
    await review.keep(
        waiting.entry.id,
        operation_id="keep",
        reviewer_identity="person",
        reviewer_version="1",
    )
    assert await _state(store) == {
        "returns-1": _ARCHIVED,
        "returns-2": _ARCHIVED,
        "merge": _ACTIVE,
    }
    # The new note is an ordinary one, and alone.
    assert (await _pass(store).run(since=report.since)).groups == ()


@pytest.mark.parametrize(
    ("disposition", "outcome", "merge"),
    [
        (Disposition.APPROVE, Outcome.APPLIED, _ACTIVE),
        (Disposition.REJECT, Outcome.REFUSED, _ARCHIVED),
        (Disposition.ROUTE_TO_REVIEW, Outcome.PROPOSED, _PENDING),
    ],
)
async def test_a_policy_decides(store, disposition, outcome, merge) -> None:
    await _write(store, "returns", RETURNS[:2])
    policy = _Policy(disposition)
    report = await _pass(store, policy=policy).run()

    assert _outcomes(report) == [outcome] and report.groups[0].reason == "same_rule"
    note = _ARCHIVED if disposition is Disposition.APPROVE else _ACTIVE
    assert await _state(store) == {"returns-1": note, "returns-2": note, "merge": merge}


@pytest.mark.parametrize("settled", ["waiting", "dropped"])
async def test_the_same_notes_are_not_asked_about_twice(store, settled) -> None:
    await _write(store, "returns", RETURNS)
    await _pass(store).run()
    if settled == "dropped":
        await _drop(store)
    planner = _Merger(text="Other words this time.")
    found = await _pass(store, planner).run()

    assert _outcomes(found) == [Outcome.WAITING if settled == "waiting" else Outcome.DECIDED]
    assert found.groups[0].proposal_id is not None and found.model_calls == 0
    assert planner.asked == []

    # Until one of them changes, or is another note under the same ID.
    await _edit(store, "returns-2")
    assert _outcomes(await _pass(store, planner).run()) == [Outcome.PROPOSED]


async def test_a_waiting_merge_is_closed_once_a_note_changed(store) -> None:
    await _write(store, "returns", RETURNS[:2])
    await _write(store, "fees", FEES)
    theirs = KnowledgeMaintenanceProposalPublisherConfig(
        publisher_id="other", publisher_version="1"
    )
    await _pass(store, publisher=theirs).run()
    review = KnowledgeReviewWorkflow(store, access_scope=SCOPE)
    assert len((await review.list_pending()).entries) == 2
    await _edit(store, "returns-2")

    # Not what somebody else published, and a dry run writes nothing.
    assert (await _pass(store).run(dry_run=True)).closed == 0
    others = await _pass(store).run()
    assert others.closed == 0
    assert _outcomes(others) == [Outcome.WAITING, Outcome.PROPOSED]
    before = {item.entry.id for item in (await review.list_pending()).entries}
    assert len(before) == 3

    # Its own is closed also when no group of alike notes is left.
    await _edit(store, "returns-1", "Refunds take a week.")
    report = await _pass(store).run(since=others.since)
    assert report.closed == 1 and _outcomes(report) == [Outcome.WAITING]
    after = {item.entry.id for item in (await review.list_pending()).entries}
    assert len(after) == 2 and after < before

    # Closing moved the number once, and there is nothing to close again.
    again = await _pass(store).run(since=report.since)
    assert not again.idle and again.closed == 0
    assert (await _pass(store).run(since=again.since)).idle


@pytest.mark.parametrize("replaced", [0, 1])
async def test_a_plan_that_does_not_replace_every_note_is_refused(store, replaced) -> None:
    await _write(store, "returns", RETURNS[:2])

    class Adds(_Merger):
        async def propose_maintenance(self, request) -> KnowledgeMaintenancePlannerOutput:
            answer = await super().propose_maintenance(request)
            relations = tuple(
                relation
                if number < replaced
                else relation.model_copy(update={"kind": KnowledgeRelationKind.DERIVED_FROM})
                for number, relation in enumerate(answer.plan.relations)
            )
            return answer.model_copy(
                update={"plan": answer.plan.model_copy(update={"relations": relations})}
            )

    planner, evaluator, policy = Adds(), _Judge(), _Policy()
    report = await _pass(store, planner, evaluator, policy=policy).run()

    [group] = report.groups
    assert group.outcome is Outcome.REFUSED
    assert group.reason == "the plan does not replace every note"
    assert evaluator.asked == policy.asked == 0
    assert await _state(store) == {"returns-1": _ACTIVE, "returns-2": _ACTIVE}
    # Nothing is left to finish, so it isn't asked again until something changes.
    assert (await _pass(store, planner).run(since=report.since)).idle
    assert len(planner.asked) == 1


async def _drop(store: Any) -> None:
    review = KnowledgeReviewWorkflow(store, access_scope=SCOPE)
    [waiting] = (await review.list_pending()).entries
    await review.reject(
        waiting.entry.id,
        expected_revision=1,
        operation_id="drop",
        reviewer_identity="person",
        reviewer_version="1",
        reason="Two rules.",
    )


async def test_a_note_created_again_under_its_id_is_another_note(store) -> None:
    await _write(store, "returns", RETURNS[:2])
    await _pass(store).run()
    await _drop(store)
    old = await store.get_entry("returns-1", access_scope=ALL)
    await store.delete_entry("returns-1", expected_revision=1, access_scope=ALL, hard=True)
    # Even with the times of the first one.
    await store.create_entry(
        old.model_copy(update={"text": "Returns are accepted within 60 days."}), access_scope=ALL
    )
    planner = _Merger()
    assert _outcomes(await _pass(store, planner).run()) == [Outcome.PROPOSED]
    assert len(planner.asked) == 1


async def test_used_up_attempts_are_reported_until_a_note_changes() -> None:
    store = InMemoryKnowledgeStore()
    await _write(store, "returns", RETURNS[:2])
    report = await _pass(store, _Merger(lambda _: KnowledgeMaintenanceAttemptsUsed("3"))).run()
    assert _outcomes(report) == [Outcome.ATTEMPTS_USED]
    # Nothing is left to try, so the next pass is idle.
    assert report.since == await store.newest_change_sequence()


async def test_more_notes_than_one_merge_takes_are_reported_and_not_cut() -> None:
    store = InMemoryKnowledgeStore()
    await _write(store, "returns", tuple(f"{RETURNS[0]} ({number})" for number in range(51)))
    planner = _Merger()
    report = await _pass(store, planner).run()
    [group] = report.groups
    assert group.outcome is Outcome.TOO_MANY_NOTES and "51" in str(group.reason)
    assert len(group.notes) == 51 and planner.asked == []
    # One fewer is a merge.
    await store.delete_entry("returns-1", expected_revision=1, access_scope=ALL)
    assert _outcomes(await _pass(store, planner).run()) == [Outcome.PROPOSED]
    assert len(planner.asked[0]) == 50


async def test_the_second_of_two_passes_is_refused_and_leaves_nothing_open(store) -> None:
    await _write(store, "returns", RETURNS[:2])
    other = _pass(store, _Merger(text="Returns: 30 days."), policy=_Policy())
    reports = []

    async def meanwhile() -> None:
        reports.append(await other.run())

    report = await _pass(store, _Merger(), None, policy=_Policy(does=meanwhile)).run()

    # The first had proposed its merge already, and the other pass found it by its notes.
    [found] = reports
    assert _outcomes(found) == [Outcome.APPLIED]
    assert found.groups[0].proposal_id == report.groups[0].proposal_id
    assert (await _state(store))["merge"] == _ACTIVE


async def test_a_pass_that_finishes_first_wins(store) -> None:
    await _write(store, "returns", RETURNS[:2])
    other = _pass(store, _Merger(text="Returns: 30 days."), policy=_Policy())
    reports = []

    async def meanwhile() -> None:
        reports.append(await other.run())

    # The other one proposes and applies while this one is evaluating.
    report = await _pass(store, _Merger(), _Judge(does=meanwhile), policy=_Policy()).run()
    assert _outcomes(reports[0]) == [Outcome.APPLIED]
    assert _outcomes(report) == [Outcome.SOURCE_CHANGED]
    [merged] = await _pending_and_kept(store)
    assert merged.text == "Returns: 30 days."


@pytest.mark.parametrize("text", ["", "Returns: 30 days."], ids=["same", "other"])
async def test_two_passes_that_both_proposed_apply_one(store, text) -> None:
    await _write(store, "returns", RETURNS[:2])
    looked, proposed, applied = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def first_applies() -> None:
        proposed.set()
        await asyncio.wait_for(applied.wait(), 60)

    async def quick() -> KnowledgeConsolidationReport:
        # It has looked for earlier merges before the slow one proposes its own.
        planner = _Merger(lambda _: looked.set(), text)
        waits = _Judge(does=lambda: asyncio.wait_for(proposed.wait(), 60))
        report = await _pass(store, planner, waits, policy=_Policy()).run()
        applied.set()
        return report

    winner = asyncio.create_task(quick())
    planner = _Merger(lambda _: asyncio.wait_for(looked.wait(), 60))
    slow = await _pass(store, planner, policy=_Policy(does=first_applies)).run()

    assert _outcomes(await winner) == [Outcome.APPLIED]
    # The same text is the same proposal, and it was decided. Another text is stale, and closed.
    [group] = slow.groups
    if text:
        assert group.outcome is Outcome.SOURCE_CHANGED
        assert group.proposal_id != (await winner).groups[0].proposal_id
    else:
        assert group.outcome in (Outcome.APPLIED, Outcome.DECIDED)
        assert group.proposal_id == (await winner).groups[0].proposal_id
    [kept] = await _pending_and_kept(store)
    assert kept.status is _ACTIVE


async def _pending_and_kept(store: Any) -> list[KnowledgeEntry]:
    found = await store.list_entries(
        KnowledgeListQuery(statuses=[_ACTIVE, _PENDING], limit=100), access_scope=ALL
    )
    return [item.entry for item in found.entries]


# ── What a pass costs ────────────────────────────────────────────────────────


async def test_an_idle_pass_reads_one_number(store) -> None:
    await _write(store, "returns", RETURNS[:2])
    planner = _Merger()
    first = await _pass(store, planner).run()
    assert _outcomes(first) == [Outcome.PROPOSED]
    # Its own proposal moved the number: the next one looks once, and writes nothing.
    second = await _pass(store, planner).run(since=first.since)
    assert not second.idle and _outcomes(second) == [Outcome.WAITING]
    assert len(planner.asked) == 1

    class OneNumber:
        """Refuses every read but the one."""

        def __init__(self) -> None:
            self.read: list[str] = []

        def __getattr__(self, name: str) -> Any:
            value = getattr(store, name)
            if not callable(value):
                return value

            def called(*args: Any, **kwargs: Any) -> Any:
                self.read.append(name)
                return value(*args, **kwargs)

            return called

    watched = OneNumber()
    idle = await _pass(watched, planner).run(since=second.since)
    assert idle.idle and idle.since == second.since and idle.notes_read == 0
    assert watched.read == ["newest_change_sequence"]


async def test_a_change_during_the_pass_is_seen_by_the_next(store) -> None:
    await _write(store, "returns", RETURNS[:2])

    async def another() -> None:
        await _write(store, "fees", FEES)

    first = await _pass(store, None, _Judge(does=another)).run()
    second = await _pass(store).run(since=first.since)
    assert _outcomes(second) == [Outcome.PROPOSED, Outcome.WAITING]


async def test_the_pass_stops_at_a_budget_refusal_and_goes_on_later() -> None:
    store = InMemoryKnowledgeStore()
    await _write(store, "fees", FEES)
    await _write(store, "returns", RETURNS[:2])
    planner = _Merger(lambda _: KnowledgeMaintenanceBudgetRefused("spent"))
    report = await _pass(store, planner).run()
    assert _outcomes(report) == [Outcome.BUDGET_REFUSED]
    assert (report.not_reached, report.since, len(planner.asked)) == (1, None, 1)
    # Nothing changed since, and it still isn't taken for idle.
    later = await _pass(store).run(since=report.since)
    assert _outcomes(later) == [Outcome.PROPOSED, Outcome.PROPOSED]


async def test_one_group_that_fails_does_not_stop_the_others() -> None:
    store = InMemoryKnowledgeStore()
    await _write(store, "fees", FEES)
    await _write(store, "returns", RETURNS[:2])
    report = await _pass(
        store, _Merger(lambda ids: RuntimeError("down") if ids[0] == "fees-1" else None)
    ).run()
    assert _outcomes(report) == [Outcome.FAILED, Outcome.PROPOSED] and report.since is None


async def test_the_ones_that_are_the_same_are_asked_about_alone() -> None:
    store = InMemoryKnowledgeStore()
    await _write(store, "returns", RETURNS)
    same = ("returns-1", "returns-3")
    planner = _Merger(lambda ids: same if len(ids) == 3 else None)
    report = await _pass(store, planner).run()

    [group] = report.groups
    assert group.outcome is Outcome.PROPOSED
    assert tuple(ref.entry_id for ref in group.notes) == same
    assert planner.asked == [("returns-1", "returns-2", "returns-3"), same]
    # Both answers of the planner and the evaluator's one.
    assert group.model_calls == 3
    # A smaller group is found by its notes as well.
    again = await _pass(store, planner).run()
    assert _outcomes(again) == [Outcome.WAITING] and len(planner.asked) == 3


async def test_notes_that_are_not_one_are_left() -> None:
    store = InMemoryKnowledgeStore()
    await _write(store, "returns", RETURNS)
    report = await _pass(store, _Merger(lambda _: ())).run()
    assert [(group.outcome, group.reason) for group in report.groups] == [
        (Outcome.DECLINED, "They differ.")
    ]


# ── Which notes are compared ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    "other",
    [
        {"namespace": "sales"},
        {"labels": {"region": "eu"}},
        {"visibility": KnowledgeVisibility.USER},
        {"status": _PENDING},
    ],
    ids=["namespace", "labels", "visibility", "status"],
)
async def test_only_kept_notes_of_the_same_readers_are_compared(store, other) -> None:
    await _write(store, "returns", RETURNS[:1])
    await _write(store, "other", RETURNS[:1], **other)
    planner = _Merger()
    assert (await _pass(store, planner, access_scope=ALL).run()).groups == ()
    assert planner.asked == []


async def test_a_pass_can_be_narrowed() -> None:
    store = InMemoryKnowledgeStore()
    await _write(store, "returns", RETURNS[:2], labels={"region": "eu"})
    await _write(store, "fees", FEES, kind="procedure")
    for options, read in (
        ({"labels": {"region": "eu"}}, "returns-1"),
        ({"kinds": ["procedure"]}, "fees-1"),
    ):
        planner = _Merger()
        await _pass(store, planner, **options).run(dry_run=True)
        assert [ids[0] for ids in planner.asked] == [read]
    planner = _Merger()
    assert (await _pass(store, planner, namespace="sales", access_scope=ALL).run()).notes_read == 0


async def test_every_page_of_notes_is_read(monkeypatch) -> None:
    monkeypatch.setattr("cayu.knowledge.consolidation._PAGE_ENTRIES", 2)
    store = InMemoryKnowledgeStore()
    await _write(store, "returns", RETURNS)
    await _write(store, "fees", FEES)
    report = await _pass(store).run()
    assert report.notes_read == 5 and _outcomes(report) == [Outcome.PROPOSED] * 2


async def test_notes_without_the_basis_a_store_requires_are_not_paid_for() -> None:
    store = InMemoryKnowledgeStore()
    await _write(store, "returns", RETURNS[:2])
    store._set_basis_requirement(KnowledgeBasisRequirement())
    planner = _Merger()
    [group] = (await _pass(store, planner).run()).groups
    assert group.outcome is Outcome.REFUSED and "says nothing it rests on" in str(group.reason)
    assert planner.asked == []


async def test_notes_too_large_for_the_pipeline_are_reported() -> None:
    store = InMemoryKnowledgeStore()
    await _write(store, "returns", tuple(text * 5_000 for text in RETURNS))
    planner = _Merger()
    report = await _pass(store, planner).run()
    assert _outcomes(report) == [Outcome.TOO_LARGE] and planner.asked == []


# ── Merges that something else made or removed ───────────────────────────────


async def test_an_erased_merge_is_not_made_again(store) -> None:
    await _write(store, "returns", RETURNS[:2])
    await _pass(store).run()
    [erased] = [entry for entry in await _pending_and_kept(store) if entry.status is _PENDING]
    await store.delete_entry(erased.id, expected_revision=1, access_scope=ALL, hard=True)
    [group] = (await _pass(store).run()).groups
    assert (group.outcome, group.reason) == (Outcome.DECIDED, "erased")
    assert "merge" not in await _state(store)


@pytest.mark.parametrize(
    ("reason", "outcome"),
    [
        ("concurrent_occupancy", Outcome.FAILED),
        ("proposal_already_decided", Outcome.DECIDED),
    ],
)
async def test_a_proposal_the_store_refuses_does_not_stop_the_pass(
    monkeypatch, reason, outcome
) -> None:
    store = InMemoryKnowledgeStore()
    await _write(store, "fees", FEES)
    await _write(store, "returns", RETURNS[:2])
    publish, refused = store.publish_maintenance_proposal, []

    async def refuses_the_first(*args: Any, **kwargs: Any) -> Any:
        if not refused:
            refused.append(reason)
            raise KnowledgeMaintenanceProposalPublicationConflict(reason)
        return await publish(*args, **kwargs)

    monkeypatch.setattr(store, "publish_maintenance_proposal", refuses_the_first)
    report = await _pass(store).run()
    assert _outcomes(report) == [outcome, Outcome.PROPOSED]
    assert (report.since is None) is (outcome is Outcome.FAILED)


async def test_a_proposal_of_another_publisher_is_left_to_it() -> None:
    store = InMemoryKnowledgeStore()
    await _write(store, "returns", RETURNS[:2])
    other = KnowledgeMaintenanceProposalPublisherConfig(publisher_id="other", publisher_version="1")
    await _pass(store, publisher=other).run()
    policy, planner = _Policy(), _Merger()
    assert _outcomes(await _pass(store, planner, policy=policy).run()) == [Outcome.WAITING]
    assert policy.asked == 0 and planner.asked == []


async def test_a_merge_left_to_a_person_stays_theirs_under_another_policy(store) -> None:
    await _write(store, "returns", RETURNS[:2])
    await _pass(store).run()
    policy = _Policy()
    assert _outcomes(await _pass(store, policy=policy).run()) == [Outcome.WAITING]
    assert policy.asked == 0 and (await _state(store))["merge"] == _PENDING


async def test_a_person_who_decides_during_the_pass_wins(store) -> None:
    await _write(store, "returns", RETURNS[:2])

    async def drop() -> None:
        await _drop(store)

    report = await _pass(store, policy=_Policy(does=drop)).run()
    assert _outcomes(report) == [Outcome.DECIDED]
    assert (await _state(store))["merge"] == _ARCHIVED


async def test_a_policy_that_fails_leaves_the_proposal_for_the_next_pass(store) -> None:
    await _write(store, "returns", RETURNS[:2])

    async def fails() -> None:
        raise RuntimeError("down")

    planner = _Merger()
    report = await _pass(store, planner, policy=_Policy(does=fails)).run()
    assert _outcomes(report) == [Outcome.FAILED] and report.since is None
    assert (await _state(store))["merge"] == _PENDING
    assert _outcomes(await _pass(store, planner, policy=_Policy()).run()) == [Outcome.APPLIED]
    assert len(planner.asked) == 1


# ── A pass that dies ─────────────────────────────────────────────────────────


async def _dies_at(consolidation: KnowledgeConsolidation, reached: asyncio.Event) -> None:
    running = asyncio.create_task(consolidation.run())
    await asyncio.wait_for(reached.wait(), 60)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running


def _hangs() -> tuple[asyncio.Event, Callable[..., Any]]:
    reached = asyncio.Event()

    async def hang(*_: Any, **__: Any) -> None:
        reached.set()
        await asyncio.Event().wait()

    return reached, hang


def _agents(app: Any, store: Any, **options: Any) -> KnowledgeConsolidation:
    asks = {"store": store, "access_scope": SCOPE, "budget": BUDGET, "timeout_seconds": 300}
    return _pass(
        store,
        agent_maintenance_planner(app, "merger", **asks),
        agent_maintenance_evaluator(app, "reviewer", **asks),
        **options,
    )


@pytest.mark.parametrize("after", ["planning", "evaluating"])
async def test_what_was_paid_for_before_a_crash_is_not_paid_for_again(
    tmp_path, monkeypatch, after
) -> None:
    store = SQLiteKnowledgeStore(tmp_path / "knowledge.sqlite")
    await _write(store, "returns", RETURNS)
    sessions = tmp_path / "sessions.sqlite"
    reached, hang = _hangs()
    provider = _scripted(MERGE, FINE)
    app = _app(provider, session_store=SQLiteSessionStore(sessions))
    if after == "planning":
        await _dies_at(_agents(app, store, validate=hang), reached)
    else:
        with monkeypatch.context() as patched:
            patched.setattr(type(store), "publish_maintenance_proposal", hang)
            await _dies_at(_agents(app, store), reached)
    assert len(provider.requests) == (1 if after == "planning" else 2)
    assert "merge" not in await _state(store)

    # Another process, which has only the answers that are still missing.
    provider = _scripted(*([FINE] if after == "planning" else []))
    app = _app(provider, session_store=SQLiteSessionStore(sessions))
    report = await _agents(app, store).run()
    assert _outcomes(report) == [Outcome.PROPOSED]
    assert report.model_calls == len(provider.requests) == (1 if after == "planning" else 0)
    await store.close()


async def test_a_dry_run_and_the_pass_after_it_pay_once(tmp_path) -> None:
    store = InMemoryKnowledgeStore()
    await _write(store, "returns", RETURNS)
    provider = _scripted(MERGE, FINE)
    consolidation = _agents(_app(provider), store)
    assert _outcomes(await consolidation.run(dry_run=True)) == [Outcome.PLANNED]
    report = await consolidation.run()
    assert _outcomes(report) == [Outcome.PROPOSED] and report.model_calls == 0
    assert report.groups[0].replacement is not None
    assert report.groups[0].replacement.text == MERGE["text"]
    assert len(provider.requests) == 2


@pytest.mark.parametrize("automatic", [False, True])
async def test_a_proposal_nobody_was_asked_about_is_handed_on_by_the_next_pass(
    store, monkeypatch, automatic
) -> None:
    """The pass died after it published and before anyone was to decide."""

    await _write(store, "returns", RETURNS[:2])
    reached, hang = _hangs()
    if automatic:
        await _dies_at(_pass(store, policy=_Policy(does=hang)), reached)
    else:
        with monkeypatch.context() as patched:
            patched.setattr(type(store), "record_maintenance_governance_route", hang)
            await _dies_at(_pass(store), reached)
    assert (await _state(store))["merge"] == _PENDING

    planner = _Merger()
    options = {"policy": _Policy()} if automatic else {}
    report = await _pass(store, planner, **options).run()
    assert _outcomes(report) == [Outcome.APPLIED if automatic else Outcome.PROPOSED]
    assert planner.asked == [] and report.model_calls == 0
    if not automatic:
        assert _outcomes(await _pass(store, planner).run()) == [Outcome.WAITING]


async def test_a_pass_that_dies_while_it_applies_leaves_all_or_nothing(store, monkeypatch) -> None:
    await _write(store, "returns", RETURNS[:2])
    apply = type(store).apply_maintenance_decision
    reached, hang = _hangs()

    async def applied(self, *args: Any, **kwargs: Any) -> Any:
        await apply(self, *args, **kwargs)
        await hang()

    with monkeypatch.context() as patched:
        patched.setattr(type(store), "apply_maintenance_decision", applied)
        await _dies_at(_pass(store, policy=_Policy()), reached)
    assert await _state(store) == {
        "returns-1": _ARCHIVED,
        "returns-2": _ARCHIVED,
        "merge": _ACTIVE,
    }
    assert (await _pass(store, policy=_Policy()).run()).groups == ()


# ── How it is built ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"policy": _Policy(), "governance": KnowledgeGovernanceConfig()}, "automatic mode"),
        ({"governance": AUTOMATIC}, "automatic mode"),
        (
            {
                "access_scope": KnowledgeAccessScope.for_namespace(
                    "support", allowed_statuses=[_ACTIVE]
                )
            },
            "doesn't allow pending",
        ),
    ],
)
async def test_what_can_not_work_is_refused_at_once(options, message) -> None:
    with pytest.raises(ValueError, match=message):
        _pass(InMemoryKnowledgeStore(), **options)
