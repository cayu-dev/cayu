"""What the evidence for and against notes says about the note that merges them."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any, Protocol

from cayu._validation import canonical_durable_json_bytes
from cayu.knowledge._evidence_view import ALL_EVIDENCE, names_an_entry
from cayu.knowledge.evidence_confidence import (
    KNOWLEDGE_CONFIDENCE_METADATA_KEY,
    EvidenceConfidence,
    capped_confidence_metadata,
)
from cayu.knowledge.records import (
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeEvidenceResult,
    KnowledgeEvidenceRole,
    KnowledgeStatus,
)
from cayu.knowledge.relations import KnowledgeRelationKind
from cayu.knowledge.scopes import KnowledgeAccessScope

#: The proposal metadata key with the digest of the evidence that contradicts the merged
#: note. The publication digest leaves that evidence out, as an activation's does.
CONTRADICTING_EVIDENCE_KEY = "contradicting_evidence_sha256"
#: The proposal metadata key with how many records for or against the merged notes were not
#: carried over, since not every reader of the merged note may see what they name.
EVIDENCE_NOT_CARRIED_KEY = "evidence_not_carried"


class EvidenceStore(Protocol):
    async def get_entry(
        self,
        entry_id: str,
        *,
        revision: int | None = None,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeEntry | None: ...

    async def read_evidence(
        self,
        entry_id: str,
        *,
        revision: int | None = None,
        access_scope: KnowledgeAccessScope | None = None,
        max_records: int = ...,
        max_bytes: int = ...,
    ) -> KnowledgeEvidenceResult | None: ...


@dataclass(frozen=True)
class MergedEvidence:
    """``carried`` goes with the merged note, each with the source it was recorded on and in
    the role it has for the merged note. ``not_carried`` counts what that note's readers may
    not all see. ``supporting`` counts the carried ones that raise a confidence, and
    ``contradicted`` is whether anything, carried or not, contradicts."""

    carried: tuple[tuple[KnowledgeEntry, KnowledgeEvidence], ...]
    not_carried: int
    supporting: int
    contradicted: bool

    @property
    def contradicting(self) -> int:
        return sum(item.role is KnowledgeEvidenceRole.CONTRADICTING for _, item in self.carried)


def _role_for_the_merged_note(
    relation: KnowledgeRelationKind, role: KnowledgeEvidenceRole
) -> KnowledgeEvidenceRole | None:
    """What evidence recorded on a source says about a note with ``relation`` to it.

    ============  ==============================  ==========================================
    Relation      Evidence for the source         Evidence against the source
    ============  ==============================  ==========================================
    supersedes    for the merged note             against it
    derived_from  for the merged note             against it
    contradicts   against the merged note         neither: that one is wrong doesn't make
                                                  the other right
    ============  ==============================  ==========================================
    """

    if role is KnowledgeEvidenceRole.ORIGIN:
        return None
    if relation is not KnowledgeRelationKind.CONTRADICTS:
        return role
    if role is KnowledgeEvidenceRole.SUPPORTING:
        return KnowledgeEvidenceRole.CONTRADICTING
    return None


async def merged_evidence(
    store: EvidenceStore,
    sources: Sequence[tuple[KnowledgeEntry, KnowledgeRelationKind]],
    *,
    access_scope: KnowledgeAccessScope,
    counts_as_evidence: Callable[[KnowledgeEntry], bool | Awaitable[bool]] | None,
) -> MergedEvidence | None:
    """The evidence for and against the note that merges ``sources``, which all have one
    audience, each with the relation the merged note has to it. ``None`` when one of them
    can't be read any more.

    Each cited source is taken once for each side. A cited entry that the merged note's
    readers may not all see isn't carried over. One of ``sources`` itself supports nothing:
    it is a part of what is being merged.
    """

    async def load(entry_id: str, revision: int | None) -> KnowledgeEntry | None:
        try:
            return await store.get_entry(entry_id, revision=revision, access_scope=access_scope)
        except PermissionError:
            return None

    merged = {(source.id, str(source.revision)) for source, _ in sources}
    found: dict[tuple[object, ...], tuple[KnowledgeEntry, KnowledgeEvidence]] = {}
    for source, relation in sources:
        result = await store.read_evidence(
            source.id, revision=source.revision, access_scope=access_scope, **ALL_EVIDENCE
        )
        if result is None:
            return None
        if result.truncated:
            raise ValueError("The evidence of a merged note can't be read in full.")
        for item in result.evidence:
            role = _role_for_the_merged_note(relation, item.role)
            if role is None or (
                item.role is KnowledgeEvidenceRole.SUPPORTING
                and item.source_type == "knowledge_revision"
                and (item.source_id, item.source_revision) in merged
            ):
                continue
            item = item.model_copy(update={"role": role})
            found.setdefault(_cited(item), (source, item))

    async def current_if_open(
        source: KnowledgeEntry, item: KnowledgeEvidence
    ) -> KnowledgeEntry | None:
        """The cited entry as it is now, if every reader of the merged note may see it."""

        entry_id, revision = item.source_id, item.source_revision
        if entry_id is None or not names_an_entry(entry_id, revision):
            return None
        # Who may read an entry can differ between its revisions, and a reader opens the
        # one that is cited, when the current one lets them.
        current = await load(entry_id, None)
        if current is None or not _seen_by_every_reader(current, source):
            return None
        if revision is None or int(revision) == current.revision:
            return current
        cited = await load(entry_id, int(revision))
        return current if cited is not None and _seen_by_every_reader(cited, source) else None

    refused: set[tuple[object, ...]] = set()
    if counts_as_evidence is not None:
        for key, (source, item) in found.items():
            if _is_entry(item) and item.role is KnowledgeEvidenceRole.SUPPORTING:
                current = await current_if_open(source, item)
                if (
                    current is None
                    or not _is_current(item, current)
                    or not await _counts(counts_as_evidence, current)
                ):
                    refused.add(key)
    # The application's test may have taken a while, and an entry it said yes to may have
    # been revised, archived or moved meanwhile. So all are read after its last answer.
    carried: list[tuple[KnowledgeEntry, KnowledgeEvidence]] = []
    supporting = 0
    for key, (source, item) in found.items():
        if not _is_entry(item):
            # Nothing narrower than the note it is recorded on, and never counted.
            carried.append((source, item))
            continue
        current = await current_if_open(source, item)
        if current is None:
            continue
        carried.append((source, item))
        if (
            item.role is KnowledgeEvidenceRole.SUPPORTING
            and _is_current(item, current)
            and key not in refused
        ):
            supporting += 1
    return MergedEvidence(
        carried=tuple(carried),
        not_carried=len(found) - len(carried),
        supporting=supporting,
        # A kept note that says the opposite contradicts it, whatever either cites.
        contradicted=any(relation is KnowledgeRelationKind.CONTRADICTS for _, relation in sources)
        or any(item.role is KnowledgeEvidenceRole.CONTRADICTING for _, item in found.values()),
    )


def _cited(item: KnowledgeEvidence) -> tuple[object, ...]:
    if _is_entry(item):
        # One revision of an entry is one source, whatever else a record says about it.
        return item.role, item.source_type, item.source_id, item.source_revision
    return item.role, item.source_type, item.source_id, item.source_uri, item.source_revision


def _is_entry(item: KnowledgeEvidence) -> bool:
    return item.source_type == "knowledge_revision"


def _is_current(item: KnowledgeEvidence, current: KnowledgeEntry) -> bool:
    return item.source_revision == str(current.revision)


def _seen_by_every_reader(cited: KnowledgeEntry, note: KnowledgeEntry) -> bool:
    """Whether whoever may read ``note`` may read ``cited`` too, as far as the entries say.

    A label more hides an entry as well as one less does: a reader's scope can ask that a
    label is absent.
    """

    return (
        cited.status is KnowledgeStatus.ACTIVE
        and (cited.expires_at is None or cited.expires_at > datetime.now(UTC))
        and cited.namespace == note.namespace
        and cited.visibility is note.visibility
        and cited.labels == note.labels
    )


async def _counts(
    counts: Callable[[KnowledgeEntry], bool | Awaitable[bool]], entry: KnowledgeEntry
) -> bool:
    answer = counts(entry)
    if inspect.isawaitable(answer):
        answer = await answer
    if type(answer) is not bool:
        raise TypeError("counts_as_evidence must return a boolean.")
    return answer


def merged_confidence(
    sources: Sequence[tuple[KnowledgeEntry, KnowledgeRelationKind]],
    evidence: MergedEvidence,
    rule: EvidenceConfidence | None,
) -> tuple[float | None, dict[str, Any]]:
    """The merged note's confidence and what its metadata says about it.

    It is the lowest among the ``sources`` its text comes from, and none when one of them
    has none, since nobody said how sure they were of all of the text. How sure someone was
    of a source it contradicts says nothing about it. ``rule`` lowers it further.
    """

    merged = [
        source.confidence
        for source, relation in sources
        if relation is not KnowledgeRelationKind.CONTRADICTS
    ]
    if not merged or None in merged:
        return None, {}
    lowest = min(merged)
    if rule is None:
        return lowest, {}
    highest = rule.highest(
        supporting=evidence.supporting, contradicting=1 if evidence.contradicted else 0
    )
    return min(lowest, highest), {
        # The counts are of what the note carries. That more exists is for the proposal to
        # say, which a reader of the note doesn't see.
        KNOWLEDGE_CONFIDENCE_METADATA_KEY: capped_confidence_metadata(
            lowest,
            highest=highest,
            supporting=evidence.supporting,
            contradicting=evidence.contradicting,
        )
    }


def contradicting_evidence_sha256(evidence: Sequence[KnowledgeEvidence]) -> str | None:
    """The digest of what contradicts the note among ``evidence``; ``None`` without any."""

    items = sorted(
        (item for item in evidence if item.role is KnowledgeEvidenceRole.CONTRADICTING),
        key=lambda item: item.id,
    )
    if not items:
        return None
    material = {
        "contract": "cayu.knowledge-maintenance-contradicting-evidence.v1",
        "evidence": [item.model_dump(mode="json") for item in items],
    }
    return sha256(canonical_durable_json_bytes(material, "contradicting evidence")).hexdigest()


def require_contradicting_evidence_digest(
    metadata: dict[str, Any], evidence: Sequence[KnowledgeEvidence]
) -> None:
    """The proposal's metadata must have the digest of exactly this contradicting evidence,
    and no such key without any."""

    if (CONTRADICTING_EVIDENCE_KEY in metadata) != any(
        item.role is KnowledgeEvidenceRole.CONTRADICTING for item in evidence
    ) or metadata.get(CONTRADICTING_EVIDENCE_KEY) != contradicting_evidence_sha256(evidence):
        raise ValueError("The maintenance proposal does not bind its contradicting evidence.")
