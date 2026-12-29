"""One pass that merges kept notes which say the same thing.

The parts of knowledge maintenance work one at a time: a router, a planner and an evaluator,
a publisher, a governor. ``KnowledgeConsolidation`` puts them together. It groups the kept
notes that look alike, asks about each group whether it is one note, and proposes the merge::

    consolidation = KnowledgeConsolidation(
        knowledge, access_scope=scope, planner=planner, evaluator=evaluator
    )
    report = await consolidation.run(since=last)
    last = report.since

By default a person decides every merge, in the inbox or with ``cayu knowledge keep``. With
``governance`` and a ``policy`` the application's own rule may decide.

Nothing runs unless you schedule it. A pass can stop at any point: whatever it finished is
stored, and the next one goes on from there. It only merges. To rewrite or retire a single
note, give a scheduled agent ``revise_knowledge`` and ``retire_knowledge``.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from cayu._validation import canonical_durable_json_bytes, copy_label_map, require_clean_nonblank
from cayu.knowledge._maintenance_rules import _is_reviewed_source
from cayu.knowledge._revision_rules import (
    KNOWLEDGE_MERGE_METADATA_KEY,
    KNOWLEDGE_MERGE_SOURCE_TYPE,
)
from cayu.knowledge.activation_contracts import KnowledgeGovernanceConfig, KnowledgeGovernanceMode
from cayu.knowledge.maintenance import (
    KnowledgeMaintenanceCandidateSignal,
    KnowledgeMaintenanceRouter,
    KnowledgeMaintenanceRouterConfig,
    KnowledgeMaintenanceRoutingOmissionReason,
    KnowledgeMaintenanceRoutingRequest,
    KnowledgeMaintenanceRoutingResult,
    KnowledgeMaintenanceRoutingTimeout,
    KnowledgeMaintenanceSignalKind,
)
from cayu.knowledge.maintenance_contracts import (
    MAX_KNOWLEDGE_MAINTENANCE_SOURCES,
    KnowledgeMaintenanceConflict,
    KnowledgeMaintenanceStale,
)
from cayu.knowledge.maintenance_erasure import PROPOSAL_ERASED
from cayu.knowledge.maintenance_governance import (
    KnowledgeMaintenanceGovernanceDisposition,
    KnowledgeMaintenanceGovernancePolicy,
    KnowledgeMaintenanceGovernancePolicyError,
    KnowledgeMaintenanceGovernor,
)
from cayu.knowledge.maintenance_persistence import (
    KnowledgeMaintenanceProposalPublication,
    KnowledgeMaintenanceProposalPublicationConflict,
    KnowledgeMaintenanceProposalPublicationOutcome,
    KnowledgeMaintenanceProposalPublisher,
    KnowledgeMaintenanceProposalPublisherConfig,
)
from cayu.knowledge.maintenance_planning import (
    KnowledgeMaintenanceEvaluationFinding,
    KnowledgeMaintenanceEvaluationFindingCode,
    KnowledgeMaintenanceEvaluationFindingKind,
    KnowledgeMaintenanceEvaluationVerdict,
    KnowledgeMaintenanceEvaluatorDecision,
    KnowledgeMaintenanceEvaluatorInput,
    KnowledgeMaintenanceEvaluatorOutput,
    KnowledgeMaintenancePlanEvaluator,
    KnowledgeMaintenancePlanner,
    KnowledgeMaintenancePlanningConfig,
    KnowledgeMaintenancePlanningLimitExceeded,
    KnowledgeMaintenancePlanningOutcome,
    KnowledgeMaintenancePlanningResult,
    KnowledgeMaintenancePlanningWorkflow,
    KnowledgeMaintenanceReplacementDraft,
)
from cayu.knowledge.records import (
    KnowledgeBasisRequired,
    KnowledgeEntry,
    KnowledgeRevisionRef,
    KnowledgeStatus,
    require_knowledge_basis,
)
from cayu.knowledge.relations import KnowledgeRelationKind
from cayu.knowledge.review_clusters import cluster_knowledge_proposals
from cayu.knowledge.scopes import (
    KnowledgeAccessDenied,
    KnowledgeAccessScope,
    copy_knowledge_access_scope,
    knowledge_review_scope,
)
from cayu.knowledge.search import KnowledgeListQuery, encode_knowledge_list_cursor
from cayu.knowledge.similarity import KnowledgeSimilarity, LexicalKnowledgeSimilarity

if TYPE_CHECKING:
    from cayu.knowledge.base import KnowledgeStore
    from cayu.knowledge.evidence_confidence import EvidenceConfidence

_LOG = logging.getLogger(__name__)

_IDENTITY = "cayu.knowledge-consolidation"
_VERSION = "1"
_PAGE_ENTRIES = 200
_PAGE_BYTES = 1_048_576


class KnowledgeConsolidationOutcome(StrEnum):
    """What became of one group of notes in a pass."""

    #: A dry run would have proposed this merge.
    PLANNED = "planned"
    #: This pass proposed the merge, and it waits for a person.
    PROPOSED = "proposed"
    #: The policy kept it: the replacement is active and the notes it replaces are archived.
    APPLIED = "applied"
    #: A merge of the same notes waits for a person already. Nothing was asked.
    WAITING = "waiting"
    #: A merge of the same notes was decided before. Nothing was asked.
    DECIDED = "decided"
    #: The planner says that they aren't one note.
    DECLINED = "declined"
    #: ``validate``, the evaluator, the pipeline's own checks or the policy refused the merge.
    REFUSED = "refused"
    #: A note changed after the pass read it.
    SOURCE_CHANGED = "source_changed"
    #: The group has more notes than one merge can take.
    TOO_MANY_NOTES = "too_many_notes"
    #: The notes or the plan are larger than a limit of the pipeline.
    TOO_LARGE = "too_large"
    #: The question about it failed as often as its caller allows, until a note changes.
    ATTEMPTS_USED = "attempts_used"
    #: A budget refused the question. The pass stopped here.
    BUDGET_REFUSED = "budget_refused"
    #: It couldn't be finished this time; a later pass tries again.
    FAILED = "failed"


#: Those that a later pass may settle although no note changed.
_UNFINISHED = frozenset(
    {KnowledgeConsolidationOutcome.BUDGET_REFUSED, KnowledgeConsolidationOutcome.FAILED}
)


@dataclass(frozen=True)
class KnowledgeMergeCandidate:
    """A planned merge, as ``validate`` is asked about it: the notes it would replace, the
    note that would replace them, and why the planner proposes it."""

    notes: tuple[KnowledgeEntry, ...]
    replacement: KnowledgeMaintenanceReplacementDraft
    reason: str


#: The application's own rule: why a merge is refused, or ``None`` when it may go on.
KnowledgeMergeValidator = Callable[[KnowledgeMergeCandidate], str | None | Awaitable[str | None]]


@dataclass(frozen=True)
class KnowledgeConsolidationGroup:
    """One group of notes and what the pass did about it. ``replacement`` is the note that was
    planned, on the outcomes that have one, and ``proposal_id`` the proposal it is in. The
    usage is what this pass spent on it, as far as the planner and the evaluator reported it:
    a question that failed isn't in it, and the budget ledger has it."""

    notes: tuple[KnowledgeRevisionRef, ...]
    outcome: KnowledgeConsolidationOutcome
    reason: str | None = None
    replacement: KnowledgeMaintenanceReplacementDraft | None = None
    proposal_id: str | None = None
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class KnowledgeConsolidationReport:
    """What one pass did.

    ``since`` is for the next call. It is ``None`` when something was left to finish, so that
    the next pass looks again although nothing changed; a dry run gives back what it got.
    ``idle`` says that nothing had changed, so no note was read. ``not_reached`` counts the
    groups after the one that a budget refused. ``closed`` counts the earlier proposals of the
    pass that it closed, because a note they were made from had changed since.
    """

    groups: tuple[KnowledgeConsolidationGroup, ...] = ()
    since: int | None = None
    idle: bool = False
    notes_read: int = 0
    not_reached: int = 0
    closed: int = 0

    @property
    def model_calls(self) -> int:
        return sum(group.model_calls for group in self.groups)

    @property
    def input_tokens(self) -> int:
        return sum(group.input_tokens for group in self.groups)

    @property
    def output_tokens(self) -> int:
        return sum(group.output_tokens for group in self.groups)

    def count(self, outcome: KnowledgeConsolidationOutcome) -> int:
        return sum(group.outcome is outcome for group in self.groups)


class _ValidatedEvaluator:
    """Refuses a plan that isn't a merge, and asks ``validate`` about one that is, before the
    evaluator, which may cost a model call."""

    def __init__(
        self,
        evaluator: KnowledgeMaintenancePlanEvaluator,
        validate: KnowledgeMergeValidator | None,
        notes: tuple[KnowledgeEntry, ...],
    ) -> None:
        self._evaluator = evaluator
        self._validate = validate
        self._notes = notes
        self.refused: str | None = None
        self.failed: str | None = None

    async def evaluate_maintenance_plan(
        self, request: KnowledgeMaintenanceEvaluatorInput
    ) -> KnowledgeMaintenanceEvaluatorOutput:
        replaced = {
            (relation.source_reference.entry_id, relation.source_reference.revision)
            for relation in request.plan.relations
            if relation.kind is KnowledgeRelationKind.SUPERSEDES
        }
        if replaced != {(note.id, note.revision) for note in self._notes}:
            # The workflow also takes a note that is added beside its sources.
            self.refused = "the plan does not replace every note"
            return self._rejects(request)
        if self._validate is not None:
            try:
                refused = self._validate(
                    KnowledgeMergeCandidate(
                        notes=self._notes,
                        replacement=request.plan.replacement,
                        reason=request.plan.rationale,
                    )
                )
                if inspect.isawaitable(refused):
                    refused = await refused
                if refused is not None and type(refused) is not str:
                    raise TypeError("validate must return why it refuses a merge, or None.")
            except Exception as error:
                _LOG.exception("The validate rule of a knowledge consolidation failed.")
                self.failed = f"validate raised {type(error).__name__}"
                raise
            if refused is not None:
                self.refused = refused.strip() or "validate refused it"
                return self._rejects(request)
        return await self._evaluator.evaluate_maintenance_plan(request)

    @staticmethod
    def _rejects(
        request: KnowledgeMaintenanceEvaluatorInput,
    ) -> KnowledgeMaintenanceEvaluatorOutput:
        return KnowledgeMaintenanceEvaluatorOutput(
            decision=KnowledgeMaintenanceEvaluatorDecision(
                plan_fingerprint=request.plan.fingerprint,
                routing_result_fingerprint=(
                    request.planner_input.snapshot.routing_result_fingerprint
                ),
                configuration_fingerprint=request.planner_input.configuration_fingerprint,
                verdict=KnowledgeMaintenanceEvaluationVerdict.REJECTED,
                findings=(
                    KnowledgeMaintenanceEvaluationFinding(
                        kind=KnowledgeMaintenanceEvaluationFindingKind.POLICY_VIOLATION,
                        code=KnowledgeMaintenanceEvaluationFindingCode.POLICY_VIOLATION,
                    ),
                ),
            )
        )


#: What each result of planning means for a group. ``ACCEPTED`` goes on to be proposed.
_PLANNING = KnowledgeMaintenancePlanningOutcome
_OUTCOMES = {
    _PLANNING.NO_CANDIDATES: KnowledgeConsolidationOutcome.SOURCE_CHANGED,
    _PLANNING.ROUTING_INCOMPLETE: KnowledgeConsolidationOutcome.TOO_LARGE,
    _PLANNING.SOURCE_SET_CHANGED: KnowledgeConsolidationOutcome.SOURCE_CHANGED,
    _PLANNING.SOURCE_REVALIDATION_FAILED: KnowledgeConsolidationOutcome.FAILED,
    _PLANNING.SOURCE_REVALIDATION_FAILED_AFTER_PLANNING: KnowledgeConsolidationOutcome.FAILED,
    _PLANNING.SOURCE_REVALIDATION_FAILED_AFTER_EVALUATION: KnowledgeConsolidationOutcome.FAILED,
    _PLANNING.PLANNER_TIMED_OUT: KnowledgeConsolidationOutcome.FAILED,
    _PLANNING.PLANNER_FAILED: KnowledgeConsolidationOutcome.FAILED,
    _PLANNING.PLANNER_INVALID: KnowledgeConsolidationOutcome.REFUSED,
    _PLANNING.PLANNER_OVER_BUDGET: KnowledgeConsolidationOutcome.TOO_LARGE,
    _PLANNING.PLANNER_DECLINED: KnowledgeConsolidationOutcome.DECLINED,
    _PLANNING.PLANNER_BUDGET_REFUSED: KnowledgeConsolidationOutcome.BUDGET_REFUSED,
    _PLANNING.PLANNER_ATTEMPTS_USED: KnowledgeConsolidationOutcome.ATTEMPTS_USED,
    _PLANNING.DETERMINISTIC_REJECTED: KnowledgeConsolidationOutcome.REFUSED,
    _PLANNING.EVALUATOR_TIMED_OUT: KnowledgeConsolidationOutcome.FAILED,
    _PLANNING.EVALUATOR_FAILED: KnowledgeConsolidationOutcome.FAILED,
    _PLANNING.EVALUATOR_INVALID: KnowledgeConsolidationOutcome.REFUSED,
    _PLANNING.EVALUATOR_OVER_BUDGET: KnowledgeConsolidationOutcome.TOO_LARGE,
    _PLANNING.EVALUATOR_BUDGET_REFUSED: KnowledgeConsolidationOutcome.BUDGET_REFUSED,
    _PLANNING.EVALUATOR_ATTEMPTS_USED: KnowledgeConsolidationOutcome.ATTEMPTS_USED,
    _PLANNING.EVALUATOR_REJECTED: KnowledgeConsolidationOutcome.REFUSED,
}
#: The workflow couldn't confirm the notes. That is also what it says of another note that was
#: created under the ID and the revision of one that was deleted for good.
_NOT_CONFIRMED = frozenset(
    {
        _PLANNING.SOURCE_REVALIDATION_FAILED,
        _PLANNING.SOURCE_REVALIDATION_FAILED_AFTER_PLANNING,
        _PLANNING.SOURCE_REVALIDATION_FAILED_AFTER_EVALUATION,
    }
)
_CHANGED = "source_changed"
_OUT_OF_SCOPE = "source_out_of_scope"
_TOO_LARGE_TO_ROUTE = frozenset(
    {
        KnowledgeMaintenanceRoutingOmissionReason.CANDIDATE_BYTES,
        KnowledgeMaintenanceRoutingOmissionReason.CANDIDATE_LIMIT,
    }
)

_Notes = tuple[KnowledgeEntry, ...]


class KnowledgeConsolidation:
    """Finds kept notes that say the same thing and merges them, one pass per ``run``.

    ``planner`` and ``evaluator`` are the parts of ``KnowledgeMaintenancePlanningWorkflow``;
    ``agent_maintenance_planner`` and ``agent_maintenance_evaluator`` ask your own agents, and
    remember their answers. Give them the same ``store`` and ``access_scope`` as here.

    The pass sees the active notes that ``access_scope`` can read, narrowed by ``namespace``,
    ``labels`` (each has to match) and ``kinds``. The scope needs active and pending notes.
    Only notes with the same namespace, visibility and labels are ever compared, since those
    decide who may read a note. ``similarity`` says which of them look alike; notes that are
    alike through a third one are one group. A group of more than 50 is reported and left, so
    raise its thresholds when groups grow together.

    ``validate`` is your own rule about a planned merge. It is asked before the evaluator and
    returns why it refuses, or ``None``.

    ``governance`` says who decides: a person by default. In an automatic mode ``policy``
    decides, under the identity that the configuration names, and may still leave a merge to
    a person.

    ``evidence_confidence`` and ``counts_as_evidence`` are those of
    ``KnowledgeMaintenanceProposalPublisher``. ``planning`` and ``publisher`` replace the
    configurations the pass makes for the parts, with their names and size limits. Without
    ``planning`` a replacement may have any kind that one of its notes has.
    """

    def __init__(
        self,
        store: KnowledgeStore,
        *,
        access_scope: KnowledgeAccessScope,
        planner: KnowledgeMaintenancePlanner,
        evaluator: KnowledgeMaintenancePlanEvaluator,
        governance: KnowledgeGovernanceConfig | None = None,
        policy: KnowledgeMaintenanceGovernancePolicy | None = None,
        similarity: KnowledgeSimilarity | None = None,
        validate: KnowledgeMergeValidator | None = None,
        namespace: str | None = None,
        labels: Mapping[str, str] | None = None,
        kinds: Iterable[str] | None = None,
        evidence_confidence: EvidenceConfidence | None = None,
        counts_as_evidence: Callable[[KnowledgeEntry], bool | Awaitable[bool]] | None = None,
        planning: KnowledgeMaintenancePlanningConfig | None = None,
        publisher: KnowledgeMaintenanceProposalPublisherConfig | None = None,
    ) -> None:
        if planner is evaluator:
            raise ValueError("planner and evaluator must be separate components.")
        if not callable(getattr(planner, "propose_maintenance", None)):
            raise TypeError("planner must implement `propose_maintenance`.")
        if not callable(getattr(evaluator, "evaluate_maintenance_plan", None)):
            raise TypeError("evaluator must implement `evaluate_maintenance_plan`.")
        if validate is not None and not callable(validate):
            raise TypeError("validate must be callable.")
        if similarity is not None and not isinstance(similarity, KnowledgeSimilarity):
            raise TypeError("similarity must be a KnowledgeSimilarity.")
        governance = KnowledgeGovernanceConfig() if governance is None else governance
        if type(governance) is not KnowledgeGovernanceConfig:
            raise TypeError("governance must be a KnowledgeGovernanceConfig.")
        if (governance.mode is KnowledgeGovernanceMode.REVIEWED) != (policy is None):
            raise ValueError(
                "governance names an automatic mode exactly when a policy is given to decide."
            )
        self._scope = copy_knowledge_access_scope(access_scope)
        missing = {KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING} - set(
            self._scope.allowed_statuses
        )
        if missing:
            raise ValueError(
                "access_scope must allow active and pending notes; it doesn't allow "
                + " and ".join(sorted(status.value for status in missing))
                + "."
            )
        self._store = store
        self._planner = planner
        self._evaluator = evaluator
        self._similarity = LexicalKnowledgeSimilarity() if similarity is None else similarity
        self._validate = validate
        self._query = KnowledgeListQuery(
            namespace=None if namespace is None else require_clean_nonblank(namespace, "namespace"),
            labels=copy_label_map(dict(labels or {}), "labels"),
            kinds=None if kinds is None else list(kinds),
            limit=_PAGE_ENTRIES,
            max_bytes=_PAGE_BYTES,
            count_total=False,
        )
        self._planning = planning
        self._publisher_config = (
            KnowledgeMaintenanceProposalPublisherConfig(
                publisher_id=_IDENTITY, publisher_version=_VERSION
            )
            if publisher is None
            else publisher
        )
        self._publisher = KnowledgeMaintenanceProposalPublisher(
            store,
            access_scope=self._scope,
            config=self._publisher_config,
            evidence_confidence=evidence_confidence,
            counts_as_evidence=counts_as_evidence,
        )
        self._router = KnowledgeMaintenanceRouter(
            store,
            config=KnowledgeMaintenanceRouterConfig(
                max_candidates=MAX_KNOWLEDGE_MAINTENANCE_SOURCES
            ),
        )
        self._governor = KnowledgeMaintenanceGovernor(store, config=governance, policy=policy)

    async def run(
        self, *, dry_run: bool = False, since: int | None = None
    ) -> KnowledgeConsolidationReport:
        """Look at the notes once and merge the groups that are one note.

        Give ``since`` from the last report. When nothing in the store changed since, the pass
        ends after reading that one number. Leave it out after you change the planner, the
        evaluator, ``validate`` or a budget's price, since those don't move it.

        ``dry_run`` plans, evaluates and reports, and writes no knowledge. The questions are
        asked and paid for; with the agents' planner and evaluator the real pass then reads
        the same answers back.

        An error of the store is raised. What was finished before it stays.
        """

        # Before the notes, so that a change made during the pass is seen by the next one.
        newest = await self._store.newest_change_sequence()
        if since is not None and newest == since:
            return KnowledgeConsolidationReport(since=since, idle=True)
        notes = await self._list(self._query, self._scope)
        waiting = await self._list(
            self._merge_query({"statuses": [KnowledgeStatus.PENDING]}), self._scope
        )
        # First, so that a merge of the notes as they are now isn't proposed beside an old one.
        closed = 0 if dry_run else await self._close_out_of_date(waiting)
        groups = await self._groups(notes)
        merges = await self._merges(notes, waiting) if groups else {}
        done: list[KnowledgeConsolidationGroup] = []
        for group in groups:
            done.append(await self._group(group, merges, dry_run=dry_run))
            if done[-1].outcome is KnowledgeConsolidationOutcome.BUDGET_REFUSED:
                # Whatever is asked next would be refused alike.
                break
        if dry_run:
            following = since
        elif any(group.outcome in _UNFINISHED for group in done):
            following = None
        else:
            following = newest
        return KnowledgeConsolidationReport(
            groups=tuple(done),
            since=following,
            notes_read=len(notes),
            not_reached=len(groups) - len(done),
            closed=closed,
        )

    # ── Finding groups ───────────────────────────────────────────────────────

    async def _list(
        self, query: KnowledgeListQuery, scope: KnowledgeAccessScope
    ) -> list[KnowledgeEntry]:
        found: dict[str, KnowledgeEntry] = {}
        while True:
            page = await self._store.list_entries(query, access_scope=scope)
            for item in page.entries:
                # An entry that changed while the pages were read can come twice.
                known = found.get(item.entry.id)
                if known is None or known.revision < item.entry.revision:
                    found[item.entry.id] = item.entry
            if not page.truncated:
                return list(found.values())
            if not page.entries:
                raise RuntimeError(
                    "The knowledge store returned an empty page before the last one."
                )
            query = query.model_copy(
                update={"cursor": encode_knowledge_list_cursor(page.entries[-1].entry)}
            )

    async def _groups(self, notes: Sequence[KnowledgeEntry]) -> list[_Notes]:
        """The groups of two notes or more that look alike, in an order that stays the same."""

        audiences: dict[tuple[Any, ...], list[KnowledgeEntry]] = {}
        for note in notes:
            audience = (note.namespace, note.visibility, tuple(sorted(note.labels.items())))
            audiences.setdefault(audience, []).append(note)
        groups: list[_Notes] = []
        for alike in audiences.values():
            if len(alike) < 2:
                continue
            clusters = await cluster_knowledge_proposals(alike, similarity=self._similarity)
            groups.extend(_ordered(cluster.members) for cluster in clusters)
        return sorted(
            (group for group in groups if len(group) > 1),
            key=lambda group: [note.id for note in group],
        )

    def _merge_query(self, update: dict[str, Any]) -> KnowledgeListQuery:
        # A replacement may have another kind than the notes that this pass looks at.
        return self._query.model_copy(
            update={"source_type": KNOWLEDGE_MERGE_SOURCE_TYPE, "kinds": None, **update}
        )

    async def _merges(
        self, notes: Sequence[KnowledgeEntry], waiting: Sequence[KnowledgeEntry]
    ) -> dict[datetime, list[str]]:
        """The proposals of every merge, waiting and decided, by when they were proposed: that
        is the newest change of the notes they are made from, so it finds the few to load."""

        entries = [note for note in notes if note.source_type == KNOWLEDGE_MERGE_SOURCE_TYPE]
        entries += waiting
        try:
            entries += await self._list(
                self._merge_query({"statuses": [KnowledgeStatus.ARCHIVED], "rejected": True}),
                knowledge_review_scope(self._scope),
            )
        except KnowledgeAccessDenied as error:
            if error.operation != "access_scope_override":
                raise
            _LOG.warning(
                "The knowledge store is bound to a scope without archived entries, so merges "
                "that were dropped can't be found and may be proposed again."
            )
        found: dict[datetime, list[str]] = {}
        for entry in entries:
            if entry.source_id is not None:
                found.setdefault(entry.created_at, []).append(entry.source_id)
        return found

    async def _found(
        self, notes: _Notes, merges: Mapping[datetime, list[str]]
    ) -> KnowledgeMaintenanceProposalPublication | None:
        """The merge of exactly these notes that was proposed before. One that waits comes
        before one that was decided."""

        decided = None
        for proposal_id in merges.get(max(note.updated_at for note in notes), ()):
            try:
                merge = await self._publisher.load(proposal_id)
            except ValueError as error:
                _LOG.warning(
                    "The record of knowledge merge %s can't be read: %s",
                    proposal_id,
                    type(error).__name__,
                )
                continue
            if merge is None or not _merges_exactly(merge, notes):
                continue
            if merge.outcome is not KnowledgeMaintenanceProposalPublicationOutcome.EXISTING_DECIDED:
                return merge
            decided = merge
        return decided

    # ── One group ────────────────────────────────────────────────────────────

    async def _group(
        self, notes: _Notes, merges: Mapping[datetime, list[str]], *, dry_run: bool
    ) -> KnowledgeConsolidationGroup:
        spent = KnowledgeConsolidationGroup(
            notes=(), outcome=KnowledgeConsolidationOutcome.DECLINED
        )
        while True:
            result, smaller = await self._ask(notes, merges, dry_run=dry_run)
            result = replace(
                result,
                model_calls=spent.model_calls + result.model_calls,
                input_tokens=spent.input_tokens + result.input_tokens,
                output_tokens=spent.output_tokens + result.output_tokens,
            )
            # Some of them are one note and others not. The planning workflow lets only a
            # smaller group of at least two through, so this ends.
            if smaller is None or not 1 < len(smaller) < len(notes):
                return result
            notes, spent = smaller, result

    async def _ask(
        self, notes: _Notes, merges: Mapping[datetime, list[str]], *, dry_run: bool
    ) -> tuple[KnowledgeConsolidationGroup, _Notes | None]:
        """What becomes of ``notes``, and the ones among them to ask about instead."""

        refs = tuple(_ref(note) for note in notes)

        def outcome(
            what: KnowledgeConsolidationOutcome, reason: str | None = None, **more: Any
        ) -> tuple[KnowledgeConsolidationGroup, None]:
            return KnowledgeConsolidationGroup(refs, what, reason, **more), None

        if len(notes) > MAX_KNOWLEDGE_MAINTENANCE_SOURCES:
            return outcome(
                KnowledgeConsolidationOutcome.TOO_MANY_NOTES,
                f"{len(notes)} notes look alike; one merge takes "
                f"{MAX_KNOWLEDGE_MAINTENANCE_SOURCES}",
            )
        found = await self._found(notes, merges)
        if found is not None:
            return await self._decide(refs, found, dry_run=dry_run), None
        refused = self._without_basis(notes)
        if refused is not None:
            return outcome(KnowledgeConsolidationOutcome.REFUSED, refused)

        request = self._request(notes)
        try:
            routing = await self._router.route(request)
        except KnowledgeMaintenanceRoutingTimeout:
            return outcome(KnowledgeConsolidationOutcome.FAILED, "routing_timed_out")
        if routing.omissions:
            reasons = {omission.reason for omission in routing.omissions}
            return outcome(
                KnowledgeConsolidationOutcome.TOO_LARGE
                if reasons <= _TOO_LARGE_TO_ROUTE
                else KnowledgeConsolidationOutcome.SOURCE_CHANGED,
                ", ".join(sorted(reason.value for reason in reasons)),
            )
        # The router knows a note by its ID and revision, and only these were found to be alike.
        if _ordered(candidate.entry for candidate in routing.candidates) != notes:
            return outcome(KnowledgeConsolidationOutcome.SOURCE_CHANGED, _CHANGED)
        evaluator = _ValidatedEvaluator(self._evaluator, self._validate, notes)
        workflow = KnowledgeMaintenancePlanningWorkflow(
            self._store,
            planner=self._planner,
            evaluator=evaluator,
            config=self._planning_config(notes),
        )
        try:
            planned = await workflow.plan(request, routing)
        except KnowledgeMaintenancePlanningLimitExceeded as error:
            return outcome(KnowledgeConsolidationOutcome.TOO_LARGE, error.limit)
        used = _usage(planned)
        if planned.outcome is KnowledgeMaintenancePlanningOutcome.PLANNER_DECLINED:
            assert planned.declined is not None
            same = {(ref.entry_id, ref.revision) for ref in planned.declined.same_sources}
            smaller = tuple(note for note in notes if (note.id, note.revision) in same)
            group, _ = outcome(
                KnowledgeConsolidationOutcome.DECLINED, planned.declined.reason, **used
            )
            return group, smaller or None
        draft = None if planned.plan is None else planned.plan.replacement
        if planned.outcome in _NOT_CONFIRMED and await self._changed(notes):
            return outcome(
                KnowledgeConsolidationOutcome.SOURCE_CHANGED, _CHANGED, replacement=draft, **used
            )
        if planned.outcome is not KnowledgeMaintenancePlanningOutcome.ACCEPTED:
            return outcome(*_not_accepted(planned, evaluator), replacement=draft, **used)
        if dry_run:
            assert planned.plan is not None
            return outcome(
                KnowledgeConsolidationOutcome.PLANNED,
                planned.plan.rationale,
                replacement=draft,
                **used,
            )
        published = await self._publish(notes, request, routing, planned)
        if isinstance(published, tuple):
            return outcome(*published, replacement=draft, **used)
        return replace(await self._decide(refs, published, dry_run=False, new=True), **used), None

    def _without_basis(self, notes: _Notes) -> str | None:
        """Why the store's basis rule would refuse any merge of ``notes``, before one is paid
        for. A replacement has the kind of one of them, and an exempt kind needs no basis."""

        requirement = self._store.basis_requirement
        if requirement is None or any(note.kind in requirement.exempt_kinds for note in notes):
            return None
        try:
            for note in notes:
                require_knowledge_basis(requirement, note)
        except KnowledgeBasisRequired as error:
            return str(error)
        return None

    def _request(self, notes: _Notes) -> KnowledgeMaintenanceRoutingRequest:
        """The routing request, the same bytes for the same notes: a proposal's identity comes
        from it, so a pass that is repeated finds its own proposal again."""

        at = max(note.updated_at for note in notes)
        refs = [[note.id, note.revision, note.created_at.isoformat()] for note in notes]
        digest = sha256(canonical_durable_json_bytes(refs, "consolidated notes")).hexdigest()
        return KnowledgeMaintenanceRoutingRequest(
            id=f"knowledge-consolidation-{digest}",
            policy_id=_IDENTITY,
            namespace=notes[0].namespace,
            labels=dict(notes[0].labels),
            access_scope=self._scope,
            signals=tuple(
                KnowledgeMaintenanceCandidateSignal(
                    id=f"note-{number}",
                    kind=KnowledgeMaintenanceSignalKind.EXACT_REFERENCE,
                    references=(_ref(note),),
                    producer_id=_IDENTITY,
                    producer_version=_VERSION,
                    reason_code="looks_alike",
                    observed_at=at,
                )
                for number, note in enumerate(notes, start=1)
            ),
            created_at=at,
        )

    def _planning_config(self, notes: _Notes) -> KnowledgeMaintenancePlanningConfig:
        if self._planning is not None:
            return self._planning
        return KnowledgeMaintenancePlanningConfig(
            planner_id=f"{_IDENTITY}.planner",
            planner_version=_VERSION,
            evaluator_id=f"{_IDENTITY}.evaluator",
            evaluator_version=_VERSION,
            allowed_replacement_kinds=tuple(sorted({note.kind for note in notes})),
        )

    async def _publish(
        self,
        notes: _Notes,
        request: KnowledgeMaintenanceRoutingRequest,
        routing: KnowledgeMaintenanceRoutingResult,
        planned: KnowledgeMaintenancePlanningResult,
    ) -> KnowledgeMaintenanceProposalPublication | tuple[KnowledgeConsolidationOutcome, str | None]:
        try:
            return await self._publisher.publish(request, routing, planned)
        except KnowledgeMaintenanceStale as error:
            return KnowledgeConsolidationOutcome.SOURCE_CHANGED, error.reason
        except KnowledgeAccessDenied:
            # A note that was archived meanwhile can be outside what this pass may read.
            if not await self._changed(notes):
                raise
            return KnowledgeConsolidationOutcome.SOURCE_CHANGED, _OUT_OF_SCOPE
        except KnowledgeMaintenanceProposalPublicationConflict as error:
            if error.reason == PROPOSAL_ERASED:
                # Someone erased this very merge for good, so it isn't made again.
                return KnowledgeConsolidationOutcome.DECIDED, "erased"
            if error.reason == "proposal_already_decided":
                return KnowledgeConsolidationOutcome.DECIDED, None
            # Another pass is writing the same one, or a stored record doesn't fit.
            return KnowledgeConsolidationOutcome.FAILED, error.reason
        except ValueError as error:
            # The store compares the digests of the notes too.
            if await self._changed(notes):
                return KnowledgeConsolidationOutcome.SOURCE_CHANGED, _CHANGED
            # The merged text can't be stored: too long, no basis, too much to rest on.
            return KnowledgeConsolidationOutcome.REFUSED, str(error)

    async def _changed(self, notes: _Notes) -> bool:
        now = await self._store.get_entries([note.id for note in notes], access_scope=self._scope)
        return any(now.get(note.id) != note for note in notes)

    async def _decide(
        self,
        refs: tuple[KnowledgeRevisionRef, ...],
        merge: KnowledgeMaintenanceProposalPublication,
        *,
        dry_run: bool,
        new: bool = False,
    ) -> KnowledgeConsolidationGroup:
        """Hand a proposal to whoever decides. Also for one that was found: the pass that made
        it can have died before. Doing it again changes nothing."""

        def outcome(
            what: KnowledgeConsolidationOutcome, reason: str | None = None
        ) -> KnowledgeConsolidationGroup:
            return KnowledgeConsolidationGroup(
                refs,
                what,
                reason,
                replacement=merge.accepted_plan.plan.replacement,
                proposal_id=merge.proposal.id,
            )

        if merge.outcome is KnowledgeMaintenanceProposalPublicationOutcome.EXISTING_DECIDED:
            return outcome(KnowledgeConsolidationOutcome.DECIDED)
        mine = self._published(merge.replacement) and merge.proposal.access_scope == self._scope
        if dry_run or not mine:
            return outcome(KnowledgeConsolidationOutcome.WAITING)
        try:
            governed = await self._governor.govern(
                operation_id=f"knowledge-consolidation-{merge.proposal.id}",
                proposal_id=merge.proposal.id,
                access_scope=self._scope,
            )
        except KnowledgeMaintenanceGovernancePolicyError as error:
            # Nothing was decided, and the proposal is there for the next pass.
            return outcome(KnowledgeConsolidationOutcome.FAILED, error.code)
        except KnowledgeMaintenanceStale as error:
            await self._close_out_of_date([merge.replacement])
            return outcome(KnowledgeConsolidationOutcome.SOURCE_CHANGED, error.reason)
        except KnowledgeAccessDenied:
            # As when another pass merged the notes first: they are archived then, which this
            # pass may not be allowed to read.
            if await self._close_out_of_date([merge.replacement]):
                return outcome(KnowledgeConsolidationOutcome.SOURCE_CHANGED, _OUT_OF_SCOPE)
            now = await self._publisher.load(merge.proposal.id)
            if now is None or now.outcome is not (
                KnowledgeMaintenanceProposalPublicationOutcome.EXISTING_DECIDED
            ):
                raise
            return outcome(KnowledgeConsolidationOutcome.DECIDED)
        except KnowledgeMaintenanceConflict:
            # Decided meanwhile, or left to a person under another configuration.
            now = await self._publisher.load(merge.proposal.id)
            if now is not None and now.outcome is (
                KnowledgeMaintenanceProposalPublicationOutcome.EXISTING_PENDING
            ):
                return outcome(KnowledgeConsolidationOutcome.WAITING)
            return outcome(KnowledgeConsolidationOutcome.DECIDED)
        decision = governed.authority.decision
        if decision.disposition is KnowledgeMaintenanceGovernanceDisposition.APPROVE:
            return outcome(KnowledgeConsolidationOutcome.APPLIED, decision.code)
        if decision.disposition is KnowledgeMaintenanceGovernanceDisposition.REJECT:
            return outcome(KnowledgeConsolidationOutcome.REFUSED, decision.code)
        if governed.replayed and not new:
            return outcome(KnowledgeConsolidationOutcome.WAITING)
        return outcome(KnowledgeConsolidationOutcome.PROPOSED, decision.code)

    def _published(self, replacement: KnowledgeEntry) -> bool:
        published = replacement.metadata.get(KNOWLEDGE_MERGE_METADATA_KEY)
        return (
            isinstance(published, dict)
            and published.get("publisher_id") == self._publisher_config.publisher_id
        )

    async def _close_out_of_date(self, replacements: Iterable[KnowledgeEntry]) -> int:
        """Nobody can keep a merge whose note changed, so don't leave one of this pass's own
        for a person."""

        from cayu.storage._knowledge_merge import close_merges_out_of_date
        from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

        workflow = KnowledgeReviewWorkflow(self._store, access_scope=self._scope)
        return await close_merges_out_of_date(
            workflow, [entry for entry in replacements if self._published(entry)]
        )


def _ref(note: KnowledgeEntry) -> KnowledgeRevisionRef:
    return KnowledgeRevisionRef(entry_id=note.id, revision=note.revision)


def _ordered(notes: Iterable[KnowledgeEntry]) -> _Notes:
    return tuple(sorted(notes, key=lambda note: note.id))


def _merges_exactly(merge: KnowledgeMaintenanceProposalPublication, notes: _Notes) -> bool:
    """Whether ``merge`` is of these very notes, not of others under the same IDs."""

    current = {note.id: note for note in notes}
    sources = merge.proposal.sources
    return len(sources) == len(notes) and all(
        (note := current.get(ref.entry_id)) is not None
        and _is_reviewed_source(ref, note, merge.source_sha256)
        for ref in sources
    )


def _not_accepted(
    planned: KnowledgeMaintenancePlanningResult, evaluator: _ValidatedEvaluator
) -> tuple[KnowledgeConsolidationOutcome, str]:
    if evaluator.failed is not None:
        return KnowledgeConsolidationOutcome.FAILED, evaluator.failed
    findings = () if planned.evaluation is None else planned.evaluation.findings
    if any(
        finding.kind is KnowledgeMaintenanceEvaluationFindingKind.STALE_SOURCE
        for finding in findings
    ):
        return KnowledgeConsolidationOutcome.SOURCE_CHANGED, planned.code
    if evaluator.refused is not None and findings:
        return KnowledgeConsolidationOutcome.REFUSED, evaluator.refused
    found = ", ".join(sorted({finding.code.value for finding in findings}))
    return _OUTCOMES[planned.outcome], found or planned.code


def _usage(planned: KnowledgeMaintenancePlanningResult) -> dict[str, int]:
    stages = [
        usage for usage in (planned.planner_usage, planned.evaluator_usage) if usage is not None
    ]
    return {
        name: sum(getattr(usage, name) for usage in stages)
        for name in ("model_calls", "input_tokens", "output_tokens")
    }


__all__ = [
    "KnowledgeConsolidation",
    "KnowledgeConsolidationGroup",
    "KnowledgeConsolidationOutcome",
    "KnowledgeConsolidationReport",
    "KnowledgeMergeCandidate",
    "KnowledgeMergeValidator",
]
