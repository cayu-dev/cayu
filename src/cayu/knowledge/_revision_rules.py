"""Shared preparation and invariants for knowledge revision successors."""

from __future__ import annotations

from hashlib import sha256

from cayu._validation import canonical_durable_json_bytes
from cayu.knowledge.records import (
    KnowledgeChunk,
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeRevisionConflict,
    KnowledgeStatus,
    _copy_entry_evidence,
    knowledge_revision_sha256,
)

#: Where an archived revision records the reviewer who turned the proposal down, and the one
#: who took a kept entry out of use.
REJECTION_METADATA_KEY = "cayu:review_rejection"
ARCHIVE_METADATA_KEY = "cayu:review_archive"
#: The source type of an entry a maintenance proposal would put in place of others.
KNOWLEDGE_MERGE_SOURCE_TYPE = "knowledge_maintenance"
#: The metadata in which such an entry names its proposal, as its source ID does too.
KNOWLEDGE_MERGE_METADATA_KEY = "cayu_knowledge_maintenance"
#: The annotation in which a dropped merge names the maintenance decision that dropped it.
MERGE_DECISION_ANNOTATION = "maintenance_operation_id"


def merges_entries(entry: KnowledgeEntry) -> bool:
    """Whether a maintenance proposal made ``entry`` out of other entries.

    The metadata tells it from an entry that only has a merge's source, as a proposed change
    of a kept one does. ``_knowledge_note_rules._merge_sql`` asks the same.
    """

    published = entry.metadata.get(KNOWLEDGE_MERGE_METADATA_KEY)
    return (
        entry.source_type == KNOWLEDGE_MERGE_SOURCE_TYPE
        and entry.source_id is not None
        and isinstance(published, dict)
        and published.get("proposal_id") == entry.source_id
    )


def dropped_by_maintenance(entry: KnowledgeEntry) -> str | None:
    """The maintenance decision ``entry`` says dropped it. A later revision copies the name,
    so the decision itself has to be read before it counts."""

    recorded = entry.metadata.get(REJECTION_METADATA_KEY)
    annotations = recorded.get("annotations") if isinstance(recorded, dict) else None
    named = annotations.get(MERGE_DECISION_ANNOTATION) if isinstance(annotations, dict) else None
    archived = entry.status is KnowledgeStatus.ARCHIVED and merges_entries(entry)
    return named if archived and type(named) is str and named.strip() else None


def _records_a_rejection(entry: KnowledgeEntry) -> bool:
    """Whether this archived revision carries a reviewer's rejection, its own or a copied one.

    Later revisions copy the metadata, so this only narrows the entries down. A proposal was
    turned down in this very revision when it was published over a pending one: the durable
    stores ask that in ``_knowledge_note_rules.rejected_sql``, the in-memory one in
    ``_turned_down``.
    """

    return (
        entry.status is KnowledgeStatus.ARCHIVED
        and entry.metadata.get(REJECTION_METADATA_KEY) is not None
    )


def _validate_revision_successor(
    current: KnowledgeEntry,
    successor: KnowledgeEntry,
) -> None:
    from cayu.knowledge.access import require_relabel

    require_relabel(current.labels, successor.labels)
    if successor.id != current.id:
        raise ValueError("Knowledge revision must preserve the logical entry id.")
    if successor.namespace != current.namespace:
        raise ValueError("Knowledge revision must preserve the logical namespace.")
    if successor.created_at != current.created_at:
        raise ValueError("Knowledge revision must preserve the logical creation time.")
    if successor.updated_at < current.updated_at:
        raise ValueError("Knowledge revision `updated_at` cannot move backwards.")
    if successor.status is KnowledgeStatus.ACTIVE:
        _refuse_active_retirement(successor)


def _require_expected_digest(current: KnowledgeEntry, expected_sha256: str | None) -> None:
    """Refuse a write meant for the revision ``expected_sha256`` names when ``current`` is
    another entry's, created under the same ID. Asked in the transaction that writes."""

    if expected_sha256 is not None and expected_sha256 != knowledge_revision_sha256(current):
        raise KnowledgeRevisionConflict(
            current.id,
            expected_revision=current.revision,
            actual_revision=current.revision,
            recreated=True,
        )


def _refuse_active_retirement(entry: KnowledgeEntry) -> None:
    """Refuse making ``entry`` active when it proposes to retire a kept entry: its text is
    that entry's own, so it would keep in use what was to go."""

    from cayu.knowledge.corrections import proposes_retirement

    if proposes_retirement(entry):
        raise ValueError(
            f"Knowledge entry {entry.id!r} proposes to retire a kept entry, so it can't become "
            "active; keep the proposal (`KnowledgeReviewWorkflow.keep`) to archive that entry."
        )


def _copy_evidence_for_revision(
    evidence: list[KnowledgeEvidence],
    *,
    entry: KnowledgeEntry,
    previous_chunks: list[KnowledgeChunk],
    chunks: list[KnowledgeChunk],
) -> list[KnowledgeEvidence]:
    previous_indexes = {chunk.id: chunk.chunk_index for chunk in previous_chunks}
    next_chunks = {chunk.chunk_index: chunk.id for chunk in chunks}
    copied: list[KnowledgeEvidence] = []
    for item in evidence:
        chunk_id: str | None = None
        if item.chunk_id is not None:
            chunk_index = previous_indexes.get(item.chunk_id)
            if chunk_index is None or chunk_index not in next_chunks:
                raise RuntimeError(
                    "Stored knowledge evidence references an unavailable source chunk."
                )
            chunk_id = next_chunks[chunk_index]
        evidence_id = (
            "ke_"
            + sha256(
                canonical_durable_json_bytes(
                    {
                        "contract": "cayu-knowledge-evidence-successor-v1",
                        "source_evidence_id": item.id,
                        "entry_id": entry.id,
                        "entry_revision": entry.revision,
                    },
                    "knowledge evidence successor identity",
                )
            ).hexdigest()
        )
        copied.append(
            KnowledgeEvidence(
                id=evidence_id,
                entry_id=entry.id,
                entry_revision=entry.revision,
                chunk_id=chunk_id,
                role=item.role,
                source_type=item.source_type,
                source_id=item.source_id,
                source_uri=item.source_uri,
                source_revision=item.source_revision,
                source_hash=item.source_hash,
                locator=item.locator,
                disposition=item.disposition,
                created_at=item.created_at,
                metadata=item.metadata,
            )
        )
    return _copy_entry_evidence(
        entry.id,
        entry.revision,
        copied,
        chunks=chunks,
    )


def _copy_chunks_for_revision(
    chunks: list[KnowledgeChunk],
    entry: KnowledgeEntry,
) -> list[KnowledgeChunk]:
    if not chunks:
        return [_default_chunk_for_entry(entry)]
    return [
        KnowledgeChunk(
            id=f"{entry.id}:r{entry.revision}:{chunk.chunk_index}",
            entry_id=entry.id,
            entry_revision=entry.revision,
            text=chunk.text,
            chunk_index=chunk.chunk_index,
            content_hash=chunk.content_hash,
            source_uri=chunk.source_uri,
            metadata=chunk.metadata,
        )
        for chunk in chunks
    ]


def _default_chunk_for_entry(entry: KnowledgeEntry) -> KnowledgeChunk:
    return KnowledgeChunk(
        id=f"{entry.id}:r{entry.revision}:0",
        entry_id=entry.id,
        entry_revision=entry.revision,
        text=entry.text,
        chunk_index=0,
        content_hash=sha256(entry.text.encode("utf-8")).hexdigest(),
        source_uri=entry.source_uri,
    )


def _has_only_default_chunk(entry: KnowledgeEntry, chunks: list[KnowledgeChunk]) -> bool:
    if len(chunks) != 1:
        return False
    default_chunk = _default_chunk_for_entry(entry)
    chunk = chunks[0]
    return (
        chunk.id == default_chunk.id
        and chunk.entry_id == default_chunk.entry_id
        and chunk.entry_revision == default_chunk.entry_revision
        and chunk.text == default_chunk.text
        and chunk.chunk_index == default_chunk.chunk_index
        and chunk.content_hash == default_chunk.content_hash
        and chunk.source_uri == default_chunk.source_uri
        and chunk.metadata == default_chunk.metadata
    )


def _complete_revision_chunks(entry: KnowledgeEntry, chunks: list[KnowledgeChunk]) -> bool:
    """Whether ``chunks``, read with the activation request's bounds
    (``MAX_KNOWLEDGE_ACTIVATION_CHUNKS``, ``MAX_KNOWLEDGE_ACTIVATION_REQUEST_BYTES``), are
    all of ``entry``'s revision. A bounded read stops at its record or byte limit without
    saying so, and cuts the last chunk it can't fit; copying a cut list to a new revision
    would silently drop the rest, so a read that reached either limit doesn't count: below
    them nothing was cut."""

    from cayu.knowledge.activation_contracts import (
        MAX_KNOWLEDGE_ACTIVATION_CHUNKS,
        MAX_KNOWLEDGE_ACTIVATION_REQUEST_BYTES,
    )

    chunk_bytes = sum(len(chunk.text.encode("utf-8")) for chunk in chunks)
    return not (
        len(chunks) >= MAX_KNOWLEDGE_ACTIVATION_CHUNKS
        or chunk_bytes > MAX_KNOWLEDGE_ACTIVATION_REQUEST_BYTES - 8
        or [chunk.chunk_index for chunk in chunks] != list(range(len(chunks)))
        or any(
            chunk.entry_id != entry.id or chunk.entry_revision != entry.revision for chunk in chunks
        )
    )


def _complete_revision_evidence(
    entry: KnowledgeEntry, evidence: object
) -> list[KnowledgeEvidence] | None:
    """All of ``entry``'s revision's evidence from one bounded read, or ``None`` when the
    read may have been cut."""

    from cayu.knowledge.records import KnowledgeEvidenceResult

    if (
        not isinstance(evidence, KnowledgeEvidenceResult)
        or evidence.truncated
        or evidence.entry_id != entry.id
        or evidence.entry_revision != entry.revision
        or evidence.total_evidence_known != len(evidence.evidence)
    ):
        return None
    return list(evidence.evidence)


def _complete_revision_material(
    entry: KnowledgeEntry, chunks: list[KnowledgeChunk], evidence: object
) -> tuple[list[KnowledgeChunk], list[KnowledgeEvidence]] | None:
    """``entry``'s chunks and evidence, or ``None`` when either read may have been cut
    (``_complete_revision_chunks``, ``_complete_revision_evidence``)."""

    if not _complete_revision_chunks(entry, chunks):
        return None
    complete = _complete_revision_evidence(entry, evidence)
    return None if complete is None else (chunks, complete)
