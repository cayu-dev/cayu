"""Keeping a proposed retirement: the note it names goes out of use, and the proposal ends.

A proposed retirement carries the note's own text so that a reviewer reads what would go. It
isn't new knowledge, so keeping it never makes it active: the note is archived first, with
who kept the proposal and which proposal it was, and then the proposal goes from pending to
archived. A proposal still pending beside an archived note is a keep that stopped in between,
and the next decision on it, whichever it is, ends it in the name of whoever kept it.

Whether a proposal was kept is read from the receipt of that archive, which is found from
the proposal alone and read as whoever may read the proposal: the note may have left the
reviewer's sight since (moved, narrowed or deleted for good), and a proposal about it must
still be settled without saying where it went.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC
from hashlib import sha256
from typing import TYPE_CHECKING

from pydantic import ValidationError

from cayu.knowledge._change_evidence import (
    CONTRADICTED_BY,
    carries_evidence,
    evidence_of,
    named_sources,
)
from cayu.knowledge._revision_rules import ARCHIVE_METADATA_KEY
from cayu.knowledge.activation_contracts import KnowledgeActivationConflict
from cayu.knowledge.corrections import (
    KNOWLEDGE_CORRECTION_APPLIED_ANNOTATION,
    knowledge_correction_target,
    proposed_change_reason,
    proposed_revision_sha256,
    still_proposed_revision,
)
from cayu.knowledge.publication_contracts import (
    KnowledgePublicationConflict,
    copy_knowledge_publication_receipt,
)
from cayu.knowledge.records import (
    KnowledgeEntry,
    KnowledgeRevisionConflict,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.storage._knowledge_rejection import KnowledgeRejectionDecision, end_applied

if TYPE_CHECKING:
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

#: Where the archive of an applied correction records the revision it became.
APPLIED_REVISION_ANNOTATION = "applied_revision"
#: Where the archive of a note whose proposed retirement was kept records that keep.
_RETIRED_BY_PROPOSAL = "retired_by_proposal"
#: Who a proposal's end names when the note that records who kept it can't be read any more.
_UNREADABLE_REVIEWER = "cayu:unreadable-reviewer"


@dataclass(frozen=True, slots=True)
class KeptRetirement:
    """The archived note a kept retirement left, and who kept it."""

    entry: KnowledgeEntry
    operation_id: str
    reviewer_identity: str
    reviewer_version: str
    annotations: dict[str, object]


def _target(proposal: KnowledgeEntry) -> KnowledgeRevisionRef:
    target = knowledge_correction_target(proposal)
    if target is None:
        raise ValueError(f"Knowledge entry {proposal.id!r} proposes no change.")
    return target[0]


def _recorded(entry: KnowledgeEntry | None, proposal: KnowledgeEntry) -> KeptRetirement | None:
    """The keep of ``proposal`` that archived ``entry``'s revision, if one did."""

    if entry is None or entry.status is not KnowledgeStatus.ARCHIVED:
        return None
    archive = entry.metadata.get(ARCHIVE_METADATA_KEY)
    annotations = archive.get("annotations") if isinstance(archive, dict) else None
    keep = annotations.get(_RETIRED_BY_PROPOSAL) if isinstance(annotations, dict) else None
    if (
        not isinstance(archive, dict)
        or not isinstance(keep, dict)
        or keep.get("entry_id") != proposal.id
    ):
        return None
    noted = keep.get("annotations")
    return KeptRetirement(
        entry=entry,
        operation_id=str(keep.get("operation_id")),
        reviewer_identity=str(archive.get("reviewer_identity")),
        reviewer_version=str(archive.get("reviewer_version")),
        annotations=dict(noted) if isinstance(noted, dict) else {},
    )


def _keep_digest(proposal: KnowledgeEntry) -> str:
    """Names the one keep ``proposal`` can have. Its creation time tells it from a proposal
    of the same id made after both it and the note were deleted for good."""

    created = proposal.created_at.astimezone(UTC).isoformat()
    return sha256(f"{proposal.id}\n{created}".encode()).hexdigest()


async def _was_kept(workflow: KnowledgeReviewWorkflow, proposal: KnowledgeEntry) -> bool:
    """Whether a keep of ``proposal`` archived the note, wherever that note is now."""

    raw = await workflow.load_review_publication(f"retirement-kept-{_keep_digest(proposal)}")
    if raw is None:
        return False
    receipt, ref = copy_knowledge_publication_receipt(raw), _target(proposal)
    return (receipt.entry_id, receipt.expected_revision) == (ref.entry_id, ref.revision)


async def _read_note(
    workflow: KnowledgeReviewWorkflow, entry_id: str, *, revision: int | None = None
) -> KnowledgeEntry | None:
    """The note as this reviewer reads it; ``None`` alike when it is gone or not theirs."""

    try:
        return await workflow.get_review_entry(entry_id, revision=revision)
    except PermissionError:
        return None


async def kept_retirement(
    workflow: KnowledgeReviewWorkflow, proposal: KnowledgeEntry
) -> KeptRetirement | None:
    """How ``proposal``, a proposed retirement, was kept, read from the note it retired;
    ``None`` too when this reviewer can't read that note any more."""

    ref = _target(proposal)
    return _recorded(await _read_note(workflow, ref.entry_id, revision=ref.revision + 1), proposal)


async def keep_retirement(
    workflow: KnowledgeReviewWorkflow,
    proposal: KnowledgeEntry,
    *,
    operation_id: str,
    reviewer_identity: str,
    reviewer_version: str,
    annotations: dict[str, object] | None,
    expected_revision: int | None,
) -> tuple[KeptRetirement, bool]:
    """Archive the note ``proposal`` names, then end the proposal; with whether the note had
    been archived by this same keep before. Refused (``ValueError``) when the note changed
    first, which leaves the proposal pending, to be dropped, or when someone else kept it."""

    kept = await _kept_before(workflow, proposal)
    replayed = kept is not None
    if kept is not None and expected_revision is not None:
        kept_rev = (
            proposal.revision
            if proposal.status is KnowledgeStatus.PENDING
            else proposal.revision - 1
        )
        if kept_rev != expected_revision:
            raise KnowledgeActivationConflict("operation_mismatch")
    if kept is None:
        pending = await workflow._require_pending_entry(
            proposal.id, expected_revision=expected_revision
        )
        if reviewer_identity in workflow._may_not_keep(pending):
            raise ValueError(
                f"Knowledge entry {pending.id!r} was proposed by {reviewer_identity!r}, so "
                "someone else must keep it."
            )
        ref = _target(pending)
        await _require_unchanged(workflow, pending, ref)
        against = (
            named_sources(
                await evidence_of(workflow.store, pending, access_scope=workflow.access_scope)
            )
            if carries_evidence(pending)
            else []
        )
        try:
            archived = await workflow.archive_reviewed(
                ref.entry_id,
                expected_revision=ref.revision,
                expected_sha256=proposed_revision_sha256(pending),
                operation_id=f"retirement-kept-{_keep_digest(pending)}",
                reviewer_identity=reviewer_identity,
                reviewer_version=reviewer_version,
                reason=proposed_change_reason(pending),
                annotations={
                    **({CONTRADICTED_BY: against} if against else {}),
                    _RETIRED_BY_PROPOSAL: {
                        "entry_id": pending.id,
                        "operation_id": operation_id,
                        "annotations": dict(annotations or {}),
                    },
                },
            )
        except ValidationError as exc:
            raise ValueError(
                f"Knowledge entry {pending.id!r} can't be kept: what the keep records on "
                f"{ref.entry_id!r} isn't valid ({exc.errors()[0]['msg']}). Keep it with "
                "shorter notes, or drop the proposal."
            ) from None
        except (
            KnowledgeRevisionConflict,
            KnowledgePublicationConflict,
            # An archived, moved or deleted note is out of a scope that doesn't admit it.
            PermissionError,
            KeyError,
        ):
            # The note changed between the read and the write, or another keep was first.
            kept = await _kept_before(workflow, pending)
            if kept is None:
                await _require_unchanged(workflow, pending, ref)
                raise
            replayed = True
        else:
            kept = _recorded(archived.entry, pending)
            replayed = archived.receipt.replayed
            if kept is None:
                raise RuntimeError("A kept retirement left no record of its keep.")
    await _end(workflow, proposal, kept)
    if (kept.operation_id, kept.reviewer_identity) != (operation_id, reviewer_identity):
        raise _already_kept(proposal)
    return kept, replayed


async def _kept_before(
    workflow: KnowledgeReviewWorkflow, proposal: KnowledgeEntry
) -> KeptRetirement | None:
    """The keep ``proposal`` had, if any. When the note that records whose it was can't be
    read any more, no keep can answer with it: the proposal is ended and this one refused."""

    if not await _was_kept(workflow, proposal):
        return None
    kept = await kept_retirement(workflow, proposal)
    if kept is None:
        await _end(workflow, proposal, None)
        raise _already_kept(proposal)
    return kept


async def refuse_drop_of_kept(workflow: KnowledgeReviewWorkflow, proposal: KnowledgeEntry) -> None:
    """Raise ``ValueError`` when ``proposal`` was kept: the note it names is retired already,
    so it can't be turned down any more. A proposal that keep left pending is ended."""

    if await _was_kept(workflow, proposal):
        await _end(workflow, proposal, await kept_retirement(workflow, proposal))
        raise _already_kept(proposal)


def _already_kept(proposal: KnowledgeEntry) -> ValueError:
    return ValueError(
        f"Knowledge entry {proposal.id!r} was already kept: it retired "
        f"{_target(proposal).entry_id!r}."
    )


async def _require_unchanged(
    workflow: KnowledgeReviewWorkflow, proposal: KnowledgeEntry, ref: KnowledgeRevisionRef
) -> None:
    current = await _read_note(workflow, ref.entry_id)
    if current is None:
        # Moved, narrowed or deleted: which one isn't for this reviewer to learn.
        raise ValueError(
            f"{ref.entry_id!r}, which {proposal.id!r} asked to retire, isn't among the notes "
            "you review any more, so nothing was retired; drop the proposal."
        )
    if still_proposed_revision(proposal, current):
        return
    if (current.revision, current.status) == (ref.revision, KnowledgeStatus.ACTIVE):
        raise ValueError(created_again(proposal, ref, "retire"))
    raise ValueError(
        f"{ref.entry_id!r} has changed since {proposal.id!r} asked to retire its revision "
        f"{ref.revision}, so nothing was retired; drop the proposal."
    )


def created_again(proposal: KnowledgeEntry, ref: KnowledgeRevisionRef, verb: str) -> str:
    """Why a keep of ``proposal`` is refused when ``ref`` names another entry now."""

    return (
        f"{ref.entry_id!r} was deleted and created again after {proposal.id!r} asked to {verb} "
        "it, so nothing was changed; drop the proposal."
    )


async def _end(
    workflow: KnowledgeReviewWorkflow, proposal: KnowledgeEntry, kept: KeptRetirement | None
) -> None:
    """Archive ``proposal`` as applied, in the name of whoever kept it, if it still waits.
    ``kept`` is ``None`` when it was kept and the note that says by whom can't be read."""

    latest = await workflow.get_review_entry(proposal.id)
    if latest is None or latest.status is not KnowledgeStatus.PENDING:
        return
    ref = _target(proposal)
    reason = f"Retired {ref.entry_id}."
    if kept is None:
        reason += " Who kept this is recorded on that note, which can't be read here any more."
    decision = KnowledgeRejectionDecision(
        reviewer_identity=_UNREADABLE_REVIEWER if kept is None else kept.reviewer_identity,
        reviewer_version="1" if kept is None else kept.reviewer_version,
        reason=reason,
        annotations={
            KNOWLEDGE_CORRECTION_APPLIED_ANNOTATION: ref.entry_id,
            APPLIED_REVISION_ANNOTATION: ref.revision + 1,
        },
    )
    operation_id = f"retirement-ended-{_keep_digest(proposal)}"
    try:
        await end_applied(workflow, latest.id, latest.revision, operation_id, decision)
    except (KnowledgeRevisionConflict, KnowledgePublicationConflict):
        latest = await workflow.get_review_entry(proposal.id)
        if latest is not None and latest.status is KnowledgeStatus.PENDING:
            raise
