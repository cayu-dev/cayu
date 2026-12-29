"""Reviewed rejection and archive through the existing atomic revision-publication owner.

A reviewed rejection archives a pending proposal; a reviewed archive takes a kept (active)
entry out of use. Both publish an archived successor revision that carries the reviewer's
decision in its metadata, bound to the publication receipt of the operation that wrote it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from cayu._validation import (
    canonical_durable_json_bytes,
    copy_durable_metadata,
    require_durable_clean_nonblank,
    require_durable_nonblank,
)
from cayu.knowledge._revision_rules import (
    ARCHIVE_METADATA_KEY,
    REJECTION_METADATA_KEY,
    _copy_chunks_for_revision,
    _copy_evidence_for_revision,
    dropped_by_maintenance,
)
from cayu.knowledge.activation_contracts import (
    MAX_KNOWLEDGE_ACTIVATION_CHUNKS,
    MAX_KNOWLEDGE_ACTIVATION_EVIDENCE_RECORDS,
    _evidence_an_activation_binds,
)
from cayu.knowledge.maintenance_contracts import KnowledgeMaintenanceDecisionReceipt
from cayu.knowledge.publication_contracts import (
    KnowledgePublicationConflict,
    KnowledgePublicationReceipt,
    copy_knowledge_publication_receipt,
    prepare_knowledge_publication,
)
from cayu.knowledge.records import (
    KnowledgeChunk,
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeStatus,
    copy_knowledge_entry,
)
from cayu.knowledge.scopes import KnowledgeAccessDenied

if TYPE_CHECKING:
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

#: The reviewer annotation in which a drop through ``/knowledge/{id}/reject`` names its
#: operation, for stores that find a receipt only by operation ID.
DROP_OPERATION_ANNOTATION = "operation_id"
#: The most chunk text a reviewed archive copies into the archived revision. A kept entry
#: can be far larger than a proposal (an indexed document keeps up to 1,000 chunks of
#: about 4,000 bytes by default), so the archive isn't held to the bound of an approval. A
#: rejection isn't either: a proposal too large to approve can still be turned down.
MAX_KNOWLEDGE_ARCHIVE_MATERIAL_BYTES = 64 * 1024 * 1024


class KnowledgeReviewMaterialTooLarge(ValueError):
    """The entry's chunks or evidence exceed what a reviewed decision copies."""


@dataclass(frozen=True, slots=True)
class _ReviewedKind:
    """What a reviewed decision archives, where it records itself, and how much it copies."""

    from_status: KnowledgeStatus
    metadata_key: str
    max_bytes: int
    unavailable: str


_REJECTION = _ReviewedKind(
    KnowledgeStatus.PENDING,
    REJECTION_METADATA_KEY,
    MAX_KNOWLEDGE_ARCHIVE_MATERIAL_BYTES,
    "proposal_unavailable",
)
_ARCHIVE = _ReviewedKind(
    KnowledgeStatus.ACTIVE,
    ARCHIVE_METADATA_KEY,
    MAX_KNOWLEDGE_ARCHIVE_MATERIAL_BYTES,
    "entry_unavailable",
)
#: The end of a proposal whose change was made without the proposal itself becoming active:
#: archived where an archive records itself, so nothing takes it for a drop.
_APPLIED = _ReviewedKind(
    KnowledgeStatus.PENDING,
    ARCHIVE_METADATA_KEY,
    MAX_KNOWLEDGE_ARCHIVE_MATERIAL_BYTES,
    "proposal_unavailable",
)


class KnowledgeRejectionDecision(BaseModel):
    """Caller attribution and rationale bound to one archived successor revision."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)
    reviewer_identity: str = Field(max_length=256)
    reviewer_version: str = Field(max_length=256)
    reason: str | None = Field(default=None, max_length=4096)
    annotations: dict[str, Any] = Field(default_factory=dict)

    @field_validator("reviewer_identity", "reviewer_version")
    @classmethod
    def clean_identity(cls, value: str, info) -> str:
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("reason")
    @classmethod
    def clean_reason(cls, value: str | None) -> str | None:
        return None if value is None else require_durable_nonblank(value, "reason")

    @field_validator("annotations", mode="before")
    @classmethod
    def copy_annotations(cls, value: Any) -> dict[str, Any]:
        return copy_durable_metadata(value, "reviewer_annotations")


@dataclass(frozen=True, slots=True)
class KnowledgeReviewRejection:
    entry: KnowledgeEntry
    decision: KnowledgeRejectionDecision
    #: The publication that archived the proposal, or the maintenance decision for a merge.
    receipt: KnowledgePublicationReceipt | KnowledgeMaintenanceDecisionReceipt


def records_only_a_rejection(
    current: KnowledgeEntry,
    successor: KnowledgeEntry,
    *,
    current_chunks: list[KnowledgeChunk],
    chunks: list[KnowledgeChunk],
    current_evidence: list[KnowledgeEvidence],
    evidence: list[KnowledgeEvidence],
) -> bool:
    """Whether publishing ``successor`` drops pending ``current`` as ``reject`` does:
    archived with a reviewer's decision, and otherwise the same entry, chunks and evidence.

    The stores ask it for a replacement whose maintenance proposal was rejected, which may
    leave use but not change.
    """

    recorded = successor.metadata.get(REJECTION_METADATA_KEY)
    try:
        KnowledgeRejectionDecision.model_validate(recorded)
    except ValueError:
        return False
    if current.status is not KnowledgeStatus.PENDING or successor != current.model_copy(
        update={
            "revision": current.revision + 1,
            "status": KnowledgeStatus.ARCHIVED,
            "updated_at": successor.updated_at,
            "metadata": {**current.metadata, REJECTION_METADATA_KEY: recorded},
        }
    ):
        return False
    copied_chunks = _copy_chunks_for_revision(current_chunks, successor)
    copied_evidence = _copy_evidence_for_revision(
        current_evidence, entry=successor, previous_chunks=current_chunks, chunks=copied_chunks
    )
    return _by_id(chunks) == _by_id(copied_chunks) and _by_id(evidence) == _by_id(copied_evidence)


def _by_id(records: Sequence[KnowledgeChunk | KnowledgeEvidence]) -> dict[str, Any]:
    return {record.id: record for record in records}


async def _prepare(
    workflow: KnowledgeReviewWorkflow,
    entry_id: str,
    revision: int,
    decision: KnowledgeRejectionDecision,
    updated_at: datetime,
    operation_id: str,
    kind: _ReviewedKind,
) -> tuple[str, KnowledgeEntry, list[KnowledgeChunk], list[KnowledgeEvidence], str]:
    # Once the decision is recorded the entry is archived, and a replay reads the revision
    # it archived from through the review scope; a fresh decision reads it as it decides.
    proposal, scope = await workflow._review_read(entry_id, revision=revision)
    if proposal is not None:
        proposal = copy_knowledge_entry(proposal)
    if proposal is None or proposal.status is not kind.from_status:
        raise KnowledgePublicationConflict(kind.unavailable)
    source_chunks = await workflow.store.read_chunks(
        proposal.id,
        revision=proposal.revision,
        access_scope=scope,
        # Retrieval truncates rather than reporting overflow. Probe one extra
        # chunk and four extra bytes (the maximum UTF-8 codepoint width). Any
        # truncated prefix must then exceed the accepted bound, even if its last
        # incomplete codepoint was omitted. Accepted material is therefore whole.
        max_chunks=MAX_KNOWLEDGE_ACTIVATION_CHUNKS + 1,
        max_bytes=kind.max_bytes + 4,
    )
    if (
        len(source_chunks) > MAX_KNOWLEDGE_ACTIVATION_CHUNKS
        or sum(len(chunk.text.encode("utf-8")) for chunk in source_chunks) > kind.max_bytes
    ):
        raise KnowledgeReviewMaterialTooLarge(
            "Knowledge chunks exceed the review publication bound."
        )
    source_evidence = await workflow.store.read_evidence(
        proposal.id,
        revision=proposal.revision,
        access_scope=scope,
        max_records=MAX_KNOWLEDGE_ACTIVATION_EVIDENCE_RECORDS,
        max_bytes=kind.max_bytes,
    )
    if source_evidence is None:
        raise ValueError("Knowledge evidence is unavailable for review publication.")
    if source_evidence.truncated:
        raise KnowledgeReviewMaterialTooLarge(
            "Knowledge evidence exceeds the review publication bound."
        )
    successor = KnowledgeEntry.model_validate(
        {
            **proposal.model_dump(),
            "revision": revision + 1,
            "status": KnowledgeStatus.ARCHIVED,
            "updated_at": max(updated_at, proposal.updated_at),
            "metadata": {
                **proposal.metadata,
                kind.metadata_key: decision.model_dump(mode="json"),
            },
        }
    )
    chunks = _copy_chunks_for_revision(source_chunks, successor)
    evidence = _copy_evidence_for_revision(
        source_evidence.evidence, entry=successor, previous_chunks=source_chunks, chunks=chunks
    )
    return prepare_knowledge_publication(
        successor, chunks, evidence=evidence, operation_id=operation_id, expected_revision=revision
    )


async def load_review_rejection(
    workflow: KnowledgeReviewWorkflow,
    entry_id: str,
    revision: int,
    operation_id: str,
    kind: _ReviewedKind = _REJECTION,
) -> KnowledgeReviewRejection | None:
    raw = await workflow.load_review_publication(operation_id)
    if raw is None:
        return None
    receipt = copy_knowledge_publication_receipt(raw)
    if (
        receipt.operation_id != operation_id
        or receipt.entry_id != entry_id
        or receipt.expected_revision != revision
        or receipt.entry_revision != revision + 1
    ):
        raise KnowledgePublicationConflict("operation_mismatch")
    successor = await workflow.get_review_entry(entry_id, revision=revision + 1)
    if successor is not None:
        successor = copy_knowledge_entry(successor)
    if successor is None or successor.status is not KnowledgeStatus.ARCHIVED:
        raise KnowledgePublicationConflict("rejection_unavailable")
    try:
        decision = KnowledgeRejectionDecision.model_validate(
            successor.metadata.get(kind.metadata_key)
        )
        _, expected, chunks, evidence, digest = await _prepare(
            workflow, entry_id, revision, decision, receipt.entry_updated_at, operation_id, kind
        )
        kept = _evidence_an_activation_binds(evidence)
        if digest != receipt.request_sha256 and len(kept) < len(evidence):
            # A binary that predates contradicting evidence copied and bound the rest.
            *_, digest = prepare_knowledge_publication(
                expected,
                chunks,
                evidence=kept,
                operation_id=operation_id,
                expected_revision=revision,
            )
    except (TypeError, ValueError):
        raise KnowledgePublicationConflict("malformed_rejection") from None
    if (
        digest != receipt.request_sha256
        or expected != successor
        or receipt.entry_created_at != successor.created_at
        or receipt.entry_updated_at != successor.updated_at
    ):
        raise KnowledgePublicationConflict("operation_mismatch")
    return KnowledgeReviewRejection(copy_knowledge_entry(successor), decision, receipt)


def _same_decision(left: KnowledgeRejectionDecision, right: KnowledgeRejectionDecision) -> bool:
    return canonical_durable_json_bytes(
        left.model_dump(mode="json"), "knowledge rejection decision"
    ) == canonical_durable_json_bytes(right.model_dump(mode="json"), "knowledge rejection decision")


async def load_review_archive(
    workflow: KnowledgeReviewWorkflow, entry_id: str, revision: int, operation_id: str
) -> KnowledgeReviewRejection | None:
    """The reviewed archive ``operation_id`` recorded for kept revision ``revision``."""

    return await load_review_rejection(workflow, entry_id, revision, operation_id, _ARCHIVE)


async def archive_reviewed(
    workflow: KnowledgeReviewWorkflow,
    entry_id: str,
    revision: int,
    operation_id: str,
    decision: KnowledgeRejectionDecision,
    expected_sha256: str | None = None,
) -> KnowledgeReviewRejection:
    """Archive kept revision ``revision`` with the reviewer's decision bound to it."""

    return await _publish_reviewed(
        workflow, entry_id, revision, operation_id, decision, _ARCHIVE, expected_sha256
    )


async def reject(
    workflow: KnowledgeReviewWorkflow,
    entry_id: str,
    revision: int,
    operation_id: str,
    decision: KnowledgeRejectionDecision,
) -> KnowledgeReviewRejection:
    """Archive proposal ``revision`` with the reviewer's decision bound to it."""

    return await _publish_reviewed(workflow, entry_id, revision, operation_id, decision, _REJECTION)


async def end_applied(
    workflow: KnowledgeReviewWorkflow,
    entry_id: str,
    revision: int,
    operation_id: str,
    decision: KnowledgeRejectionDecision,
) -> KnowledgeReviewRejection:
    """Archive proposal ``revision`` whose change was made, with who kept it."""

    return await _publish_reviewed(workflow, entry_id, revision, operation_id, decision, _APPLIED)


async def _publish_reviewed(
    workflow: KnowledgeReviewWorkflow,
    entry_id: str,
    revision: int,
    operation_id: str,
    decision: KnowledgeRejectionDecision,
    kind: _ReviewedKind,
    expected_sha256: str | None = None,
) -> KnowledgeReviewRejection:
    # Revalidate before serialization: post-construction mutation must not be
    # serialized into warnings or alter the exact request behind the caller.
    if type(decision) is not KnowledgeRejectionDecision:
        raise TypeError("Expected a KnowledgeRejectionDecision.")
    decision = KnowledgeRejectionDecision(
        reviewer_identity=decision.reviewer_identity,
        reviewer_version=decision.reviewer_version,
        reason=decision.reason,
        annotations=decision.annotations,
    )
    prior = await load_review_rejection(workflow, entry_id, revision, operation_id, kind)
    if prior is not None:
        if not _same_decision(prior.decision, decision):
            raise KnowledgePublicationConflict("operation_mismatch")
        return replace(prior, receipt=prior.receipt.model_copy(update={"replayed": True}))
    if not callable(getattr(workflow.store, "publish_entry_revision", None)):
        raise NotImplementedError("Audited rejection requires atomic revision publication.")
    _, successor, chunks, evidence, digest = await _prepare(
        workflow, entry_id, revision, decision, datetime.now(UTC), operation_id, kind
    )
    try:
        receipt = await workflow.store.publish_entry_revision(
            successor,
            chunks,
            evidence=evidence,
            access_scope=workflow.access_scope,
            operation_id=operation_id,
            expected_revision=revision,
            **({} if expected_sha256 is None else {"expected_sha256": expected_sha256}),
        )
    except (KnowledgePublicationConflict, KnowledgeAccessDenied):
        # Concurrent identical decisions can choose different server timestamps, and the
        # one that commits first archives the entry, which this scope may not admit.
        # Reconcile only a fully verified receipt with the same caller tuple.
        prior = await load_review_rejection(workflow, entry_id, revision, operation_id, kind)
        if prior is None or not _same_decision(prior.decision, decision):
            raise
        return replace(prior, receipt=prior.receipt.model_copy(update={"replayed": True}))
    receipt = copy_knowledge_publication_receipt(receipt)
    if receipt.request_sha256 != digest:
        raise KnowledgePublicationConflict("operation_mismatch")
    # The receipt's digest covers exactly the successor this call prepared, so that is the
    # revision the store holds. It isn't read back: the workflow's review scope may not
    # admit archived entries, while its access scope may still archive one it sees.
    return KnowledgeReviewRejection(copy_knowledge_entry(successor), decision, receipt)


async def verified_review_decision(
    workflow: KnowledgeReviewWorkflow, entry: KnowledgeEntry
) -> dict[str, Any]:
    """The reviewed archive or drop that published archived revision ``entry``: its
    ``decision`` (``archive`` or ``drop``), ``decided_by`` and ``reason``, each ``None``
    when no verified reviewed decision did (``_verified_decision``)."""

    for kind, decision in ((_ARCHIVE, "archive"), (_APPLIED, "archive"), (_REJECTION, "drop")):
        verified = await _verified_decision(workflow, entry, kind)
        if verified is not None:
            return {
                "decision": decision,
                "decided_by": verified.decision.reviewer_identity,
                "reason": verified.decision.reason,
            }
    return {"decision": None, "decided_by": None, "reason": None}


async def verified_rejection(
    workflow: KnowledgeReviewWorkflow, entry: KnowledgeEntry
) -> KnowledgeReviewRejection | None:
    """The drop that published archived revision ``entry``, whatever its operation ID.

    A store that can't look a receipt up by revision is asked for the operation the drop
    names in its annotations. That name proves nothing by itself: only the store's receipt
    for it, matching this exact revision, makes it a drop.
    """

    verified = await _verified_decision(workflow, entry, _REJECTION)
    decision = entry.metadata.get(REJECTION_METADATA_KEY)
    annotations = decision.get("annotations") if isinstance(decision, dict) else None
    named = annotations.get(DROP_OPERATION_ANNOTATION) if isinstance(annotations, dict) else None
    if verified is not None or entry.revision <= 1 or type(named) is not str or not named.strip():
        return verified
    try:
        verified = await load_review_rejection(
            workflow, entry.id, entry.revision - 1, named, _REJECTION
        )
    except (NotImplementedError, KnowledgePublicationConflict, PermissionError, ValueError):
        return None
    return verified if verified is not None and verified.entry == entry else None


async def own_review_metadata(
    workflow: KnowledgeReviewWorkflow, entry: KnowledgeEntry
) -> dict[str, Any]:
    """``entry``'s metadata without a reviewer's decision copied from an earlier revision.

    Later revisions copy the metadata whole, so an entry brought back still names who dropped
    or archived it and why, which not everyone who may read the entry may know. Only an
    archived revision records a decision of its own: a verified one, or one that the revision
    before it doesn't carry.
    """

    own = dict(entry.metadata)
    for kind in (_ARCHIVE, _REJECTION):
        if own.get(kind.metadata_key) is not None and not await _records_its_own(
            workflow, entry, kind
        ):
            del own[kind.metadata_key]
    return own


async def _records_its_own(
    workflow: KnowledgeReviewWorkflow, entry: KnowledgeEntry, kind: _ReviewedKind
) -> bool:
    if entry.status is not KnowledgeStatus.ARCHIVED:
        return False
    if entry.revision == 1 or await _verified_decision(workflow, entry, kind) is not None:
        return True
    try:
        before = await workflow.get_review_entry(entry.id, revision=entry.revision - 1)
    except (PermissionError, ValueError):
        return False
    return before is not None and before.metadata.get(kind.metadata_key) != entry.metadata.get(
        kind.metadata_key
    )


async def earlier_rejection(
    workflow: KnowledgeReviewWorkflow, proposal: KnowledgeEntry
) -> KnowledgeReviewRejection | None:
    """The drop pending ``proposal`` brings back: that of the last revision before it that
    wasn't pending, when a reviewer turned that one down.

    A proposal that was edited or found another source while it waited has pending revisions
    of its own in between, which are passed over. Nothing is read for a first revision, and a
    store that can't find that revision names no drop.
    """

    load = getattr(workflow.store, "load_revision_before_proposal", None)
    if proposal.status is not KnowledgeStatus.PENDING or proposal.revision <= 1:
        return None
    if not callable(load):
        return None
    try:
        before = await load(proposal, access_scope=workflow.review_access_scope)
        if before is None or before.created_at != proposal.created_at:
            return None
        workflow._require_entry_in_scope(before)
    except (NotImplementedError, PermissionError, ValueError):
        return None
    return await verified_rejection(workflow, before)


def earlier_rejection_json(dropped: KnowledgeReviewRejection) -> dict[str, Any]:
    """``earlier_rejection``'s drop as a reviewer is shown it (``dropped_before``)."""

    return {
        "revision": dropped.entry.revision,
        "decided_by": dropped.decision.reviewer_identity,
        "decided_at": dropped.entry.updated_at.isoformat(),
        "reason": dropped.decision.reason,
    }


async def _verified_decision(
    workflow: KnowledgeReviewWorkflow, entry: KnowledgeEntry, kind: _ReviewedKind
) -> KnowledgeReviewRejection | None:
    """The ``kind`` of reviewed decision that published archived revision ``entry``.

    The publication that wrote this exact revision (``load_entry_revision_publication_receipt``)
    is replayed as ``load_review_archive`` and ``load_review_rejection`` replay it, so the
    decision counts only when the revision is exactly what that decision publishes from the
    revision before. Metadata a later revision copied, or a publication of another kind,
    doesn't count. A merge is dropped by a maintenance decision instead, which is read alike.
    """

    if kind is _REJECTION and dropped_by_maintenance(entry) is not None:
        from cayu.storage._knowledge_merge import verified_merge_drop

        return await verified_merge_drop(workflow, entry)

    if (
        entry.status is not KnowledgeStatus.ARCHIVED
        or entry.revision <= 1
        or entry.metadata.get(kind.metadata_key) is None
    ):
        return None
    load = getattr(workflow.store, "load_entry_revision_publication_receipt", None)
    if not callable(load):
        return None
    try:
        receipt = await load(entry, access_scope=workflow.review_access_scope)
        if receipt is None or receipt.expected_revision != entry.revision - 1:
            return None
        verified = await load_review_rejection(
            workflow, entry.id, entry.revision - 1, receipt.operation_id, kind
        )
    except (NotImplementedError, KnowledgePublicationConflict, PermissionError):
        # Unsupported, malformed, or a store without review reads: no attribution.
        return None
    return verified if verified is not None and verified.entry == entry else None
