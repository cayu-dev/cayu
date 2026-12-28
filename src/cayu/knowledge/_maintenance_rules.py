"""Shared validation and revision transitions for reviewed knowledge maintenance."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime
from hashlib import sha256

from cayu._validation import canonical_durable_json_bytes
from cayu.knowledge import _revision_rules
from cayu.knowledge._access_rules import (
    _require_knowledge_entry_access,
    _require_knowledge_successor_access,
)
from cayu.knowledge.maintenance_contracts import (
    KnowledgeMaintenanceDecision,
    KnowledgeMaintenanceProposal,
    KnowledgeMaintenanceStale,
)
from cayu.knowledge.records import (
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeEvidenceDisposition,
    KnowledgeEvidenceRole,
    KnowledgeRevisionRef,
    KnowledgeStatus,
    _next_knowledge_revision,
)
from cayu.knowledge.relations import KnowledgeRelationKind
from cayu.knowledge.scopes import KnowledgeAccessScope


def _maintenance_source_sha256(source: KnowledgeEntry) -> str:
    """The digest of one exact revision that a proposal's origin evidence records."""

    document = canonical_durable_json_bytes(
        source.model_dump(mode="json"), "maintenance source revision"
    )
    return sha256(document).hexdigest()


def _maintenance_source_digests(evidence: Iterable[KnowledgeEvidence]) -> dict[str, str]:
    """The digest of every source a published proposal was made from, by entry ID."""

    return {
        item.source_id: item.source_hash
        for item in evidence
        if item.role is KnowledgeEvidenceRole.ORIGIN
        and item.source_id is not None
        and item.source_hash is not None
    }


def _is_reviewed_source(
    reference: KnowledgeRevisionRef, entry: KnowledgeEntry, digests: Mapping[str, str]
) -> bool:
    """Whether ``entry`` is the very revision ``reference`` names: an ID that was deleted for
    good can be used again, and its revisions start over. ``digests`` lacks a source only
    when the proposal was never published, so nothing recorded what it was."""

    if entry.id != reference.entry_id or entry.revision != reference.revision:
        return False
    digest = digests.get(entry.id)
    return digest is None or digest == _maintenance_source_sha256(entry)


def _require_knowledge_maintenance_current_entries(
    proposal: KnowledgeMaintenanceProposal,
    current_entries: dict[str, KnowledgeEntry],
    *,
    source_digests: Mapping[str, str],
    access_scope: KnowledgeAccessScope,
    operation: str,
) -> tuple[KnowledgeEntry, list[KnowledgeEntry]]:
    replacement = _require_knowledge_maintenance_current_replacement(
        proposal,
        current_entries,
        access_scope=access_scope,
        operation=operation,
    )

    sources: list[KnowledgeEntry] = []
    for reference in proposal.sources:
        source = current_entries.get(reference.entry_id)
        if source is None:
            raise KnowledgeMaintenanceStale("source_missing")
        _require_knowledge_entry_access(access_scope, source, operation=operation)
        if source.revision != reference.revision:
            raise KnowledgeMaintenanceStale("source_revision")
        if source.status is not KnowledgeStatus.ACTIVE:
            raise KnowledgeMaintenanceStale("source_status")
        if not _is_reviewed_source(reference, source, source_digests):
            raise KnowledgeMaintenanceStale("source_recreated")
        sources.append(source)
    return replacement, sources


def _require_knowledge_maintenance_current_replacement(
    proposal: KnowledgeMaintenanceProposal,
    current_entries: dict[str, KnowledgeEntry],
    *,
    access_scope: KnowledgeAccessScope,
    operation: str,
) -> KnowledgeEntry:
    # Whoever decides needs no more than access to the entries: the scope the proposal was
    # made with is often that of a scheduled pass, which no person has.
    replacement = current_entries.get(proposal.replacement.entry_id)
    if replacement is None:
        raise KnowledgeMaintenanceStale("replacement_missing")
    _require_knowledge_entry_access(access_scope, replacement, operation=operation)
    if replacement.revision != proposal.replacement.revision:
        raise KnowledgeMaintenanceStale("replacement_revision")
    if replacement.status is not KnowledgeStatus.PENDING:
        raise KnowledgeMaintenanceStale("replacement_status")
    return replacement


def _require_knowledge_maintenance_publication_boundary(
    replacement: KnowledgeEntry,
    sources: list[KnowledgeEntry],
) -> None:
    """Prevent a generated replacement from widening any source boundary."""

    boundary = (replacement.namespace, replacement.labels, replacement.visibility)
    if any((source.namespace, source.labels, source.visibility) != boundary for source in sources):
        raise ValueError(
            "A maintenance proposal replacement and every source must have identical "
            "namespace, labels, and visibility."
        )


def _require_knowledge_maintenance_source_evidence(
    evidence: list[KnowledgeEvidence],
    sources: list[KnowledgeEntry],
) -> None:
    """Bind one immutable evidence record to every reviewed source revision.

    Records of the other roles are what is cited for and against the sources.
    """

    by_source: dict[tuple[str, int], KnowledgeEvidence] = {}
    for item in evidence:
        if item.role is not KnowledgeEvidenceRole.ORIGIN:
            continue
        if (
            item.source_type != "knowledge_revision"
            or item.source_id is None
            or item.source_revision is None
            or item.source_hash is None
            or item.chunk_id is not None
            or item.disposition is not KnowledgeEvidenceDisposition.LIVE
        ):
            raise ValueError(
                "Maintenance proposal evidence must identify one live exact knowledge revision."
            )
        try:
            source_revision = int(item.source_revision)
        except ValueError:
            raise ValueError(
                "Maintenance proposal evidence source revisions must be canonical integers."
            ) from None
        if str(source_revision) != item.source_revision:
            raise ValueError(
                "Maintenance proposal evidence source revisions must be canonical integers."
            )
        key = (item.source_id, source_revision)
        if key in by_source:
            raise ValueError("Maintenance proposal evidence cannot repeat a source revision.")
        by_source[key] = item

    expected = {(source.id, source.revision) for source in sources}
    if set(by_source) != expected:
        raise ValueError("Maintenance proposal evidence must exactly cover every source revision.")
    for source in sources:
        item = by_source[(source.id, source.revision)]
        expected_hash = _maintenance_source_sha256(source)
        if item.source_hash != expected_hash or item.locator != {
            "entry_id": source.id,
            "revision": source.revision,
        }:
            raise ValueError("Maintenance proposal evidence does not bind its source revision.")


#: Where a maintenance decision keeps what a person's review recorded beside its reason.
MERGE_REVIEW_METADATA_KEY = "cayu_knowledge_merge_review"
#: The longest reason an entry's rejection records; the decision keeps a longer one whole.
_REJECTION_REASON_MAX_CHARS = 4096


def _rejected_replacement(
    replacement: KnowledgeEntry,
    decision: KnowledgeMaintenanceDecision,
    *,
    committed_at: datetime,
) -> KnowledgeEntry:
    """The archived revision that rejecting a published proposal leaves of its replacement.

    It records the decision where a dropped proposal does, and names the maintenance
    decision, whose record is the proof of it.
    """

    recorded = decision.metadata.get(MERGE_REVIEW_METADATA_KEY)
    review = recorded if isinstance(recorded, dict) else {"reason_given": True}
    annotations = review.get("annotations")
    reason = decision.reason if review.get("reason_given") is True else None
    return replacement.model_copy(
        update={
            "revision": _next_knowledge_revision(replacement.revision),
            "status": KnowledgeStatus.ARCHIVED,
            "updated_at": max(committed_at, replacement.created_at, replacement.updated_at),
            "metadata": {
                **replacement.metadata,
                _revision_rules.REJECTION_METADATA_KEY: {
                    "reviewer_identity": decision.reviewer,
                    "reviewer_version": str(review.get("reviewer_version", "1")),
                    "reason": None if reason is None else reason[:_REJECTION_REASON_MAX_CHARS],
                    "annotations": {
                        **(annotations if isinstance(annotations, dict) else {}),
                        _revision_rules.MERGE_DECISION_ANNOTATION: decision.operation_id,
                    },
                },
            },
        }
    )


_REJECTED_REPLACEMENT_RETIREMENTS = frozenset(
    {
        (KnowledgeStatus.PENDING, KnowledgeStatus.ARCHIVED),
        (KnowledgeStatus.PENDING, KnowledgeStatus.DELETED),
        (KnowledgeStatus.ARCHIVED, KnowledgeStatus.DELETED),
    }
)


def _retires_rejected_replacement(
    current: KnowledgeEntry, successor: KnowledgeEntry, *, operation: str
) -> bool:
    """Whether a status change only takes a rejected proposal's replacement out of use."""

    return (
        operation in {"delete_entry", "transition_entry_status"}
        and (current.status, successor.status) in _REJECTED_REPLACEMENT_RETIREMENTS
    )


def _knowledge_maintenance_successors(
    proposal: KnowledgeMaintenanceProposal,
    replacement: KnowledgeEntry,
    sources: list[KnowledgeEntry],
    *,
    access_scope: KnowledgeAccessScope,
    committed_at: datetime,
    operation: str,
) -> tuple[KnowledgeEntry, list[KnowledgeEntry]]:
    active_replacement = replacement.model_copy(
        update={
            "revision": _next_knowledge_revision(replacement.revision),
            "status": KnowledgeStatus.ACTIVE,
            "updated_at": max(committed_at, replacement.created_at, replacement.updated_at),
        }
    )
    _revision_rules._validate_revision_successor(replacement, active_replacement)
    _require_knowledge_successor_access(
        access_scope,
        active_replacement,
        operation=operation,
    )
    superseded = {
        (relation.object.entry_id, relation.object.revision)
        for relation in proposal.relations
        if relation.kind is KnowledgeRelationKind.SUPERSEDES
    }
    archived_sources: list[KnowledgeEntry] = []
    for source in sources:
        if (source.id, source.revision) not in superseded:
            continue
        archived = source.model_copy(
            update={
                "revision": _next_knowledge_revision(source.revision),
                "status": KnowledgeStatus.ARCHIVED,
                "updated_at": max(committed_at, source.created_at, source.updated_at),
            }
        )
        _revision_rules._validate_revision_successor(source, archived)
        _require_knowledge_successor_access(access_scope, archived, operation=operation)
        archived_sources.append(archived)
    archived_sources.sort(key=lambda entry: entry.id)
    return active_replacement, archived_sources
