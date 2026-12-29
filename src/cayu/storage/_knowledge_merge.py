"""A reviewer's keep or drop of a merge: a replacement that a maintenance proposal would put
in place of the notes it was made from.

The store settles a merge with one maintenance decision, in one transaction: a keep makes the
replacement active and archives the notes it supersedes, a drop archives the replacement. So
nothing is left to finish after a crash. A person's decision has an operation id made from the
proposal, which is how it is found again, and records the id its caller gave.

Whoever may not read one of the notes as they were proposed is told that the replacement
doesn't exist, whatever they ask of it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from cayu.knowledge._maintenance_rules import (
    MERGE_REVIEW_METADATA_KEY,
    _is_reviewed_source,
    _rejected_replacement,
)
from cayu.knowledge._revision_rules import (
    KNOWLEDGE_MERGE_METADATA_KEY,
    REJECTION_METADATA_KEY,
    dropped_by_maintenance,
    merges_entries,
)
from cayu.knowledge.maintenance_contracts import (
    KnowledgeMaintenanceConflict,
    KnowledgeMaintenanceDecision,
    KnowledgeMaintenanceDecisionKind,
    KnowledgeMaintenanceDecisionReceipt,
    KnowledgeMaintenanceProposal,
    KnowledgeMaintenanceStale,
)
from cayu.knowledge.maintenance_persistence import KnowledgeMaintenanceProposalPublication
from cayu.knowledge.records import (
    KnowledgeActorType,
    KnowledgeEntry,
    KnowledgeRevisionConflict,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.knowledge.relations import KnowledgeRelationKind
from cayu.storage._knowledge_rejection import KnowledgeRejectionDecision, KnowledgeReviewRejection

if TYPE_CHECKING:
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

_LOG = logging.getLogger(__name__)
#: Who a merge names that was closed because one of its notes changed.
OUT_OF_DATE_REVIEWER = "cayu:out-of-date"
_GIVEN_NO_REASON = "The reviewer gave no reason."


class KnowledgeMergeOutOfDate(ValueError):
    """A kept merge changed nothing, because one of its notes changed first. It is closed."""


@dataclass(frozen=True)
class KnowledgeMergeKept:
    """A kept merge: the note it became, the notes it archived, and who kept it and why."""

    entry: KnowledgeEntry
    archived: tuple[KnowledgeRevisionRef, ...]
    reason: str | None
    replayed: bool
    operation_id: str
    reviewer_identity: str
    annotations: dict[str, object]
    kept_at: datetime


@dataclass(frozen=True)
class KnowledgeMergeNote:
    """One note a merge was made from. ``entry`` is its current revision, ``None`` when it is
    gone or not this reviewer's to read any more; ``unchanged`` says whether that is still the
    revision that was merged, and ``archived_by_keep`` whether a keep archives it. ``withheld``
    says that it is there but whoever asks may not read it as it is now."""

    ref: KnowledgeRevisionRef
    entry: KnowledgeEntry | None
    unchanged: bool
    archived_by_keep: bool
    withheld: bool = False

    def without_text(self) -> KnowledgeMergeNote:
        """This note for somebody who may not read it as it is now. That is only so once it
        changed, since a waiting merge is of notes that its reviewer may read."""

        return replace(self, entry=None, withheld=True)


@dataclass(frozen=True)
class KnowledgeMergeReview:
    """A merge as this reviewer finds it: the notes it was made from, and whether it still
    waits for a decision."""

    notes: tuple[KnowledgeMergeNote, ...]
    waits: bool


@dataclass(frozen=True)
class _Merge:
    """A merge this reviewer may read, with the entry it proposes as it was proposed."""

    proposal: KnowledgeMaintenanceProposal
    replacement: KnowledgeEntry
    decided: bool
    #: Turned down when that still left it pending, and dropped since like any proposal.
    dropped_since: bool
    #: The identities that made the proposal, none of which may keep it.
    makers: frozenset[str]
    #: What each note was when it was merged, to tell it from another one under its ID.
    digests: Mapping[str, str]


@dataclass(frozen=True)
class _Decided:
    decision: KnowledgeMaintenanceDecision
    receipt: KnowledgeMaintenanceDecisionReceipt

    @property
    def kept(self) -> bool:
        return self.decision.kind is KnowledgeMaintenanceDecisionKind.APPROVE

    @property
    def out_of_date(self) -> bool:
        return (
            self.decision.reviewer_type is KnowledgeActorType.SYSTEM
            and self.decision.reviewer == OUT_OF_DATE_REVIEWER
        )

    @property
    def review(self) -> dict[str, Any]:
        recorded = self.decision.metadata.get(MERGE_REVIEW_METADATA_KEY)
        return recorded if isinstance(recorded, dict) else {}


def _absent(entry_id: str) -> KeyError:
    return KeyError(f"Knowledge entry {entry_id!r} does not exist.")


async def _load(workflow: KnowledgeReviewWorkflow, entry: KnowledgeEntry) -> _Merge | None:
    """The merge that ``entry`` is; ``None`` when it is none, or no longer one: an entry that
    was edited after its merge was settled. ``KeyError`` for one this reviewer may not read."""

    if not merges_entries(entry):
        return None
    load = getattr(workflow.store, "load_maintenance_proposal_publication", None)
    if not callable(load) or entry.source_id is None:
        return None
    try:
        # Read with what may be decided through: the notes as they were when it was proposed.
        found: KnowledgeMaintenanceProposalPublication | None = await load(
            entry.source_id, access_scope=workflow.access_scope
        )
    except NotImplementedError:
        return None
    if found is None:
        raise _absent(entry.id)
    if found.proposal.replacement.entry_id != entry.id:
        # A copy of the replacement under another ID, which no proposal waits for.
        return None
    proposed = found.proposal.replacement.revision
    if entry.revision > proposed + 1 or (
        entry.revision > proposed and entry.status is KnowledgeStatus.PENDING
    ):
        return None
    plan = found.accepted_plan
    published = found.replacement.metadata.get(KNOWLEDGE_MERGE_METADATA_KEY)
    return _Merge(
        proposal=found.proposal,
        replacement=found.replacement,
        digests=found.source_sha256,
        decided=found.outcome == "existing_decided",
        dropped_since=(
            entry.status is KnowledgeStatus.ARCHIVED and dropped_by_maintenance(entry) is None
        ),
        makers=frozenset(
            {
                found.replacement.created_by,
                found.proposal.proposed_by,
                found.proposal.policy_id,
                plan.planner_id,
                plan.evaluator_id,
                *([published["publisher_id"]] if isinstance(published, dict) else []),
            }
        ),
    )


def _operation_id(proposal: KnowledgeMaintenanceProposal) -> str:
    """Names the one decision people can make on ``proposal``."""

    return "merge-review-" + sha256(proposal.fingerprint.encode("ascii")).hexdigest()


async def _load_decided(
    workflow: KnowledgeReviewWorkflow, proposal: KnowledgeMaintenanceProposal, operation_id: str
) -> _Decided | None:
    store: Any = workflow.store
    scope = workflow.access_scope
    decision = await store.load_maintenance_decision(operation_id, access_scope=scope)
    receipt = await store.load_maintenance_decision_receipt(operation_id, access_scope=scope)
    if decision is None or receipt is None:
        return None
    if decision.proposal_id != proposal.id or decision.proposal_fingerprint != proposal.fingerprint:
        raise KnowledgeMaintenanceConflict("operation_reuse")
    return _Decided(decision, receipt)


async def _load_readable(
    workflow: KnowledgeReviewWorkflow, entry: KnowledgeEntry
) -> tuple[bool, _Merge | None]:
    """Whether this reviewer may read ``entry`` as what it is, and the merge if it is one."""

    try:
        return True, await _load(workflow, entry)
    except KeyError:
        return False, None
    except ValueError as error:
        _LOG.warning("A merge's record can't be read, so it isn't shown: %s", type(error).__name__)
        return False, None


async def merge_waits(workflow: KnowledgeReviewWorkflow, entry: KnowledgeEntry) -> bool:
    """Whether pending ``entry`` waits for a decision of this reviewer: any proposal but a
    merge does, a merge when nobody settled it and the reviewer may read all its notes."""

    readable, merge = await _load_readable(workflow, entry)
    return readable and (merge is None or not merge.decided)


async def review_merges(
    workflow: KnowledgeReviewWorkflow, entries: Sequence[KnowledgeEntry]
) -> dict[str, KnowledgeMergeReview | None]:
    """The merges among ``entries``, by entry ID; ``None`` for one this reviewer may not read.
    It reads one record per merge, and the notes of all of them together."""

    found: dict[str, _Merge | None] = {}
    for entry in entries:
        readable, merge = await _load_readable(workflow, entry)
        if merge is not None or not readable:
            found[entry.id] = merge
    notes = await _current_notes(workflow, [merge for merge in found.values() if merge is not None])
    return {
        entry_id: None
        if merge is None
        else KnowledgeMergeReview(notes[merge.proposal.id], waits=not merge.decided)
        for entry_id, merge in found.items()
    }


async def merged_notes(
    workflow: KnowledgeReviewWorkflow, entry: KnowledgeEntry
) -> tuple[KnowledgeMergeNote, ...] | None:
    """The notes ``entry`` was merged from; ``None`` when it isn't a merge."""

    merge = await _load(workflow, entry)
    if merge is None:
        return None
    return (await _current_notes(workflow, [merge]))[merge.proposal.id]


async def _current_notes(
    workflow: KnowledgeReviewWorkflow, merges: Sequence[_Merge]
) -> dict[str, tuple[KnowledgeMergeNote, ...]]:
    current = await workflow.get_review_entries(
        [ref.entry_id for merge in merges for ref in merge.proposal.sources]
    )
    found: dict[str, tuple[KnowledgeMergeNote, ...]] = {}
    for merge in merges:
        superseded = {
            (relation.object.entry_id, relation.object.revision)
            for relation in merge.proposal.relations
            if relation.kind is KnowledgeRelationKind.SUPERSEDES
        }
        notes = []
        for ref in merge.proposal.sources:
            entry = current.get(ref.entry_id)
            same = entry is not None and _is_reviewed_source(ref, entry, merge.digests)
            if entry is not None and entry.revision == ref.revision and not same:
                # Another note was created under the ID of one that was deleted for good.
                entry = None
            notes.append(
                KnowledgeMergeNote(
                    ref=ref,
                    entry=entry,
                    unchanged=same and entry is not None and entry.status is KnowledgeStatus.ACTIVE,
                    archived_by_keep=(ref.entry_id, ref.revision) in superseded,
                )
            )
        found[merge.proposal.id] = tuple(notes)
    return found


def merged_notes_json(
    notes: tuple[KnowledgeMergeNote, ...], redact: Callable[[Any], Any]
) -> list[dict[str, Any]]:
    """The notes to show a reviewer beside the merged text, by named fields, never a note's
    metadata: what the notes say now, and whether that is still what was merged. It shows
    whatever ``notes`` hold, so they have to be the ones that were checked for the reader."""

    return [
        {
            "entry_id": redact(note.ref.entry_id),
            "revision": note.ref.revision,
            "kept": "archives" if note.archived_by_keep else "leaves",
            "changed": not note.unchanged,
            "withheld": note.withheld,
            "current_revision": None if note.entry is None else note.entry.revision,
            "status": None if note.entry is None else note.entry.status.value,
            "kind": None if note.entry is None else redact(note.entry.kind),
            "title": None if note.entry is None else redact(note.entry.title),
            "text": None if note.entry is None else redact(note.entry.text),
        }
        for note in notes
    ]


def _decision(
    merge: _Merge,
    kind: KnowledgeMaintenanceDecisionKind,
    *,
    operation_id: str,
    reviewer_identity: str,
    reviewer_version: str,
    reason: str | None,
    annotations: dict[str, object] | None,
) -> KnowledgeMaintenanceDecision:
    given = None if reason is None else reason.strip()
    try:
        return KnowledgeMaintenanceDecision(
            operation_id=_operation_id(merge.proposal),
            proposal_id=merge.proposal.id,
            proposal_fingerprint=merge.proposal.fingerprint,
            kind=kind,
            reviewer_type=KnowledgeActorType.USER,
            reviewer=reviewer_identity,
            reason=given or _GIVEN_NO_REASON,
            decided_at=max(datetime.now(UTC), merge.proposal.created_at),
            metadata={
                MERGE_REVIEW_METADATA_KEY: {
                    "operation_id": operation_id,
                    "reviewer_version": reviewer_version,
                    "reason_given": bool(given),
                    "annotations": dict(annotations or {}),
                }
            },
        )
    except ValueError as error:
        raise ValueError(
            f"The decision on knowledge entry {merge.replacement.id!r} can't be recorded; "
            "decide with a shorter reason."
        ) from error


def _same(left: KnowledgeMaintenanceDecision, right: KnowledgeMaintenanceDecision) -> bool:
    """Whether both are one caller's decision, which only their time tells apart."""

    return left.model_copy(update={"decided_at": right.decided_at}) == right


def _settled(merge: _Merge, decided: _Decided | None, current: KnowledgeEntry | None) -> ValueError:
    """Why a merge that was settled another way takes no more decision."""

    entry_id = merge.replacement.id
    if decided is not None and decided.out_of_date:
        return ValueError(
            f"Knowledge entry {entry_id!r} was closed, because a note it merges was changed or deleted."
        )
    kept = (
        decided.kept
        if decided is not None
        else current is not None and current.status is KnowledgeStatus.ACTIVE
    )
    return ValueError(f"Knowledge entry {entry_id!r} was already {'kept' if kept else 'dropped'}.")


async def _settle(
    workflow: KnowledgeReviewWorkflow, merge: _Merge, decision: KnowledgeMaintenanceDecision
) -> tuple[_Decided, bool]:
    """Record ``decision``, or find it recorded already; with whether it was."""

    async def earlier() -> _Decided | None:
        decided = await _load_decided(workflow, merge.proposal, decision.operation_id)
        if decided is not None and not _same(decided.decision, decision):
            raise _settled(merge, decided, None)
        return decided

    decided = await earlier()
    if decided is not None:
        return decided, True
    if merge.decided:
        raise _settled(merge, None, await workflow.get_review_entry(merge.replacement.id))
    try:
        receipt = await workflow.store.apply_maintenance_decision(
            merge.proposal, decision, access_scope=workflow.access_scope
        )
    except (KnowledgeMaintenanceConflict, KnowledgeMaintenanceStale):
        # Someone else decided first, or this same decision arrived twice.
        decided = await earlier()
        if decided is not None:
            return decided, True
        again = await _load(workflow, merge.replacement)
        if again is not None and again.decided:
            raise _settled(
                merge, None, await workflow.get_review_entry(merge.replacement.id)
            ) from None
        raise
    return _Decided(decision, receipt), receipt.replayed


def _kept(merge: _Merge, decided: _Decided, *, replayed: bool) -> KnowledgeMergeKept:
    decision, review, committed_at = decided.decision, decided.review, decided.receipt.committed_at
    proposed = merge.replacement
    annotations = review.get("annotations")
    return KnowledgeMergeKept(
        entry=proposed.model_copy(
            update={
                "revision": proposed.revision + 1,
                "status": KnowledgeStatus.ACTIVE,
                "updated_at": max(committed_at, proposed.created_at, proposed.updated_at),
            }
        ),
        archived=tuple(decided.receipt.archived_revisions),
        reason=decision.reason if review.get("reason_given") is True else None,
        replayed=replayed,
        operation_id=str(review.get("operation_id")),
        reviewer_identity=decision.reviewer,
        annotations=dict(annotations) if isinstance(annotations, dict) else {},
        kept_at=committed_at,
    )


def _dropped(merge: _Merge, decided: _Decided, *, replayed: bool) -> KnowledgeReviewRejection:
    entry = _rejected_replacement(
        merge.replacement, decided.decision, committed_at=decided.receipt.committed_at
    )
    return KnowledgeReviewRejection(
        entry,
        KnowledgeRejectionDecision.model_validate(entry.metadata[REJECTION_METADATA_KEY]),
        decided.receipt.model_copy(update={"replayed": replayed}),
    )


def _require_revision(merge: _Merge, expected_revision: int | None) -> None:
    proposed = merge.replacement
    if expected_revision is not None and expected_revision != proposed.revision:
        raise KnowledgeRevisionConflict(
            proposed.id, expected_revision=expected_revision, actual_revision=proposed.revision
        )


async def keep_merge(
    workflow: KnowledgeReviewWorkflow,
    entry: KnowledgeEntry,
    *,
    operation_id: str,
    reviewer_identity: str,
    reviewer_version: str,
    annotations: dict[str, object] | None,
    expected_revision: int | None,
) -> KnowledgeMergeKept | None:
    """Keep the merge ``entry`` proposes; ``None`` when it isn't a merge.

    ``KnowledgeMergeOutOfDate`` when one of its notes changed first. The merge is closed then:
    it could never be kept any more."""

    merge = await _load(workflow, entry)
    if merge is None:
        return None
    _require_revision(merge, expected_revision)
    if reviewer_identity in merge.makers:
        raise ValueError(
            f"Knowledge entry {entry.id!r} was proposed by {reviewer_identity!r}, so someone "
            "else must keep it."
        )
    noted = dict(annotations or {})
    reason = noted.pop("reason", None)
    decision = _decision(
        merge,
        KnowledgeMaintenanceDecisionKind.APPROVE,
        operation_id=operation_id,
        reviewer_identity=reviewer_identity,
        reviewer_version=reviewer_version,
        reason=reason if type(reason) is str else None,
        annotations=noted,
    )
    try:
        decided, replayed = await _settle(workflow, merge, decision)
    except (KnowledgeMaintenanceConflict, KnowledgeMaintenanceStale, PermissionError) as error:
        notes = await merged_notes(workflow, merge.replacement) or ()
        if not all(note.unchanged for note in notes):
            await _close_out_of_date(workflow, merge)
            raise KnowledgeMergeOutOfDate(
                f"A note that {entry.id!r} merges was changed or deleted after the merge was proposed, so "
                "nothing was merged and the proposal is closed. The next maintenance pass can "
                "propose a merge of the notes as they are now."
            ) from error
        raise ValueError(
            f"Knowledge entry {entry.id!r} can't be kept as it is stored ({error}); drop it."
        ) from error
    return _kept(merge, decided, replayed=replayed)


async def _close_out_of_date(workflow: KnowledgeReviewWorkflow, merge: _Merge) -> None:
    decision = KnowledgeMaintenanceDecision(
        operation_id=_operation_id(merge.proposal),
        proposal_id=merge.proposal.id,
        proposal_fingerprint=merge.proposal.fingerprint,
        kind=KnowledgeMaintenanceDecisionKind.REJECT,
        reviewer_type=KnowledgeActorType.SYSTEM,
        reviewer=OUT_OF_DATE_REVIEWER,
        reason="A note it merges was changed or deleted after it was proposed.",
        decided_at=max(datetime.now(UTC), merge.proposal.created_at),
    )
    # A decision someone else made meanwhile is refused here, and theirs is what counts.
    await _settle(workflow, merge, decision)


async def close_merges_out_of_date(
    workflow: KnowledgeReviewWorkflow, entries: Sequence[KnowledgeEntry]
) -> int:
    """Close the merges among ``entries`` of which a note changed, since nobody can keep them
    any more, and say how many. Those that can still be kept stay, and so do those that were
    decided or proposed with another access scope. It reads one record per merge, and the
    notes of all of them together."""

    waiting = []
    for entry in entries:
        _, merge = await _load_readable(workflow, entry)
        if (
            merge is not None
            and not merge.decided
            and merge.proposal.access_scope == workflow.access_scope
        ):
            waiting.append(merge)
    notes = await _current_notes(workflow, waiting)
    closed = 0
    for merge in waiting:
        if all(note.unchanged for note in notes[merge.proposal.id]):
            continue
        try:
            await _close_out_of_date(workflow, merge)
        except (
            KnowledgeMaintenanceConflict,
            KnowledgeMaintenanceStale,
            PermissionError,
            KeyError,
            ValueError,
        ):
            # Someone decided, edited or erased it meanwhile, and that is what counts.
            continue
        closed += 1
    return closed


async def drop_merge(
    workflow: KnowledgeReviewWorkflow,
    entry: KnowledgeEntry,
    expected_revision: int,
    operation_id: str,
    decision: KnowledgeRejectionDecision,
) -> KnowledgeReviewRejection | None:
    """Drop the merge ``entry`` proposes: its notes stay as they are.

    ``None`` when it isn't a merge, and for one that was turned down when that still left the
    replacement pending: dropping that one archives it like any other proposal."""

    merge = await _load(workflow, entry)
    if merge is None or merge.dropped_since:
        return None
    _require_revision(merge, expected_revision)
    if merge.decided and entry.status is KnowledgeStatus.PENDING:
        current = await workflow.get_review_entry(entry.id)
        if current is None:
            raise _absent(entry.id)
        if current.revision == entry.revision:
            return None
        # Someone decided between the read of ``entry`` and of its proposal.
        return await drop_merge(workflow, current, expected_revision, operation_id, decision)
    try:
        decided, replayed = await _settle(
            workflow,
            merge,
            _decision(
                merge,
                KnowledgeMaintenanceDecisionKind.REJECT,
                operation_id=operation_id,
                reviewer_identity=decision.reviewer_identity,
                reviewer_version=decision.reviewer_version,
                reason=decision.reason,
                annotations=decision.annotations,
            ),
        )
    except (KnowledgeMaintenanceConflict, KnowledgeMaintenanceStale) as error:
        raise ValueError(f"Knowledge entry {entry.id!r} can't be dropped ({error}).") from error
    return _dropped(merge, decided, replayed=replayed)


async def kept_merge(
    workflow: KnowledgeReviewWorkflow, entry: KnowledgeEntry
) -> KnowledgeMergeKept | None:
    """How a person kept the merge ``entry`` was, if one did."""

    merge = await _load(workflow, entry)
    if merge is None or not merge.decided:
        return None
    decided = await _load_decided(workflow, merge.proposal, _operation_id(merge.proposal))
    if decided is None or not decided.kept:
        return None
    return _kept(merge, decided, replayed=True)


async def verified_merge_drop(
    workflow: KnowledgeReviewWorkflow, entry: KnowledgeEntry
) -> KnowledgeReviewRejection | None:
    """The maintenance decision that left archived revision ``entry``, when it is exactly what
    that decision leaves of the replacement."""

    operation_id = dropped_by_maintenance(entry)
    if operation_id is None:
        return None
    try:
        # The entry as it is stored, so that an edit since doesn't end the search.
        merge = await _load(workflow, entry)
        if merge is None or not merge.decided:
            return None
        decided = await _load_decided(workflow, merge.proposal, operation_id)
    except (KeyError, ValueError, PermissionError, KnowledgeMaintenanceConflict):
        return None
    if decided is None or decided.kept:
        return None
    dropped = _dropped(merge, decided, replayed=False)
    return replace(dropped, entry=entry) if dropped.entry == entry else None


def closed_out_of_date(dropped: KnowledgeReviewRejection) -> bool:
    """Whether a merge was closed because one of its notes changed, not by a person."""

    return (
        dropped.decision.reviewer_identity == OUT_OF_DATE_REVIEWER
        and dropped_by_maintenance(dropped.entry) is not None
    )
