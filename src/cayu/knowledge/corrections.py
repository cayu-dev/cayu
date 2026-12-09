"""Corrections a check proposes for a revision it found wrong.

A check that finds a revision wrong often knows the fix as well: the function was renamed,
the budget code replaced. Its verdict then carries a ``KnowledgeCorrection``
(``cayu.knowledge.checks``), and with ``KnowledgeChecks(wrong="propose")``, the default,
the runner writes it as a proposal: a pending entry, in the wrong revision's namespace and
labels, that waits for review where the application's other proposals do (the inbox,
``cayu knowledge list --status pending``, ``cayu knowledge keep|drop``).

A proposal is one entry per flagged revision and reason: its id comes from the entry,
the revision and the reason (:func:`knowledge_correction_id`), so the same finding again,
at use, on the next pass or in another session, finds it there and writes nothing. That
holds whatever became of it: a dropped proposal is archived under the same id, so the
same correction is never proposed again for that revision and reason. Its metadata
(:data:`KNOWLEDGE_CORRECTION_METADATA_KEY`) says which revision it corrects, for which
reason, which check proposed it and the check's evidence.

Keeping it (``KnowledgeReviewWorkflow.approve``) is an edit of the entry it corrects: the
corrected text and basis become that entry's next revision, through the same code as
``cayu knowledge edit``, so the entry keeps its id, labels, visibility, sources, retention
and history, and the flag on the old revision is settled. The proposal is then archived
as applied (:data:`KNOWLEDGE_CORRECTION_APPLIED_ANNOTATION`). While it waits it has the
same audience and retention as the revision it corrects. A proposal is written and read
through the access scope of whoever found the revision wrong: a reader whose scope admits
no pending entries can't write one or see it.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from typing import TYPE_CHECKING, Any

from cayu.knowledge.records import (
    KnowledgeActorType,
    KnowledgeBasisItem,
    KnowledgeChunk,
    KnowledgeEntry,
    KnowledgeRevisionConflict,
    KnowledgeRevisionRef,
    KnowledgeStatus,
    validity_for_new_text,
)

if TYPE_CHECKING:
    from cayu.knowledge.checks import KnowledgeCorrection
    from cayu.knowledge.maintenance import KnowledgeContradictionEvidence

#: Where a proposed correction records what it corrects.
KNOWLEDGE_CORRECTION_METADATA_KEY = "cayu:correction"
#: The annotation on the archive of a kept correction naming the entry it was applied to.
KNOWLEDGE_CORRECTION_APPLIED_ANNOTATION = "applied_to"
#: Who a proposed correction is created by: this, then the id of the check that proposed it.
KNOWLEDGE_CORRECTION_AUTHOR_PREFIX = "knowledge-check:"

_LOG = logging.getLogger(__name__)


def knowledge_correction_id(ref: KnowledgeRevisionRef, reason: str) -> str:
    """The id of the correction proposed for ``ref`` for ``reason``: one per revision and
    reason, whoever finds it. The hash is cut as the store's other derived entry ids are."""

    material = json.dumps(
        ["correction", ref.entry_id, ref.revision, reason],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"knowledge_{hashlib.sha256(material.encode('utf-8')).hexdigest()[:32]}"


def knowledge_correction_target(entry: KnowledgeEntry) -> tuple[KnowledgeRevisionRef, str] | None:
    """The revision ``entry`` proposes to correct and the flag's reason, or ``None`` when
    it is no proposed correction (or one whose id doesn't match what it says it corrects)."""

    recorded = entry.metadata.get(KNOWLEDGE_CORRECTION_METADATA_KEY)
    if not isinstance(recorded, dict):
        return None
    entry_id, revision, reason = (
        recorded.get("entry_id"),
        recorded.get("revision"),
        recorded.get("reason"),
    )
    if type(entry_id) is not str or type(revision) is not int or type(reason) is not str:
        return None
    try:
        ref = KnowledgeRevisionRef(entry_id=entry_id, revision=revision)
    except ValueError:
        return None
    if knowledge_correction_id(ref, reason) != entry.id:
        return None
    return ref, reason


def build_knowledge_correction(
    entry: KnowledgeEntry,
    correction: KnowledgeCorrection,
    *,
    reason: str,
    check_id: str,
    evidence: KnowledgeContradictionEvidence,
    at: datetime,
) -> tuple[KnowledgeEntry, list[KnowledgeChunk]]:
    """The pending entry that proposes ``correction`` for ``entry``'s revision, and its
    chunks. Raises ``ValueError`` when the corrected text doesn't fit one entry."""

    from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest

    ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
    if correction.basis is None:
        basis = list(validity_for_new_text(entry)["basis"])
    else:
        # Dated by the runner, as a confirmation's refreshed items are; the check never says when.
        basis = [
            KnowledgeBasisItem(
                kind=item.kind,
                reference=item.reference,
                fingerprint=item.fingerprint,
                observed_at=at,
            )
            for item in correction.basis
        ]
    built = KnowledgeIndexer().build(
        KnowledgeIndexRequest(
            text=correction.text,
            entry_id=knowledge_correction_id(ref, reason),
            namespace=entry.namespace,
            labels=dict(entry.labels),
            kind=entry.kind,
            visibility=entry.visibility,
            status=KnowledgeStatus.PENDING,
            created_by_type=KnowledgeActorType.APP,
            created_by=f"{KNOWLEDGE_CORRECTION_AUTHOR_PREFIX}{check_id}",
            # Who may see an entry, and until when it is kept, decide who may see the
            # proposal too.
            source_type=entry.source_type,
            source_uri=entry.source_uri,
            source_id=entry.source_id,
            expires_at=entry.expires_at,
            title=entry.title if correction.title is None else correction.title,
            metadata={
                KNOWLEDGE_CORRECTION_METADATA_KEY: {
                    "entry_id": entry.id,
                    "revision": entry.revision,
                    "reason": reason,
                    "check_id": check_id,
                    "evidence": evidence.model_dump(mode="json"),
                    "proposed_at": at.isoformat(),
                }
            },
            basis=basis,
            valid_until=entry.valid_until,
        )
    )
    if built.truncated or built.entry_text_truncated:
        raise ValueError("The corrected text is too long for one knowledge entry.")
    return built.entry, list(built.chunks)


async def propose_knowledge_correction(
    knowledge: Any,
    entry: KnowledgeEntry,
    correction: KnowledgeCorrection,
    *,
    reason: str,
    check_id: str,
    evidence: KnowledgeContradictionEvidence,
    at: datetime,
) -> bool:
    """Write ``correction`` of ``entry``'s revision as a proposal, through ``knowledge``
    (a store bound to the finder's scope). True when it is there now: written, or already
    proposed for this revision and reason, waiting, kept or dropped. Never raises but for
    cancellation: a proposal that can't be written is logged and the flag stands alone.
    """

    from cayu.knowledge.publication_contracts import KnowledgePublicationConflict

    try:
        proposal, chunks = build_knowledge_correction(
            entry, correction, reason=reason, check_id=check_id, evidence=evidence, at=at
        )
        await knowledge.create_entry(proposal, chunks)
    except (KnowledgeRevisionConflict, KnowledgePublicationConflict):
        # Proposed before for this revision and reason: one waits, or was kept or dropped.
        return True
    except Exception as error:
        # Out of the finder's scope (one that admits no pending entries), a store that
        # requires a basis the correction and the revision lack, a text too long, or a store
        # that writes no entries: the flag is raised all the same.
        _LOG.info(
            "Knowledge check %r found %s@%d wrong with a correction it couldn't propose: %s",
            check_id,
            entry.id,
            entry.revision,
            type(error).__name__,
        )
        return False
    return True


async def pending_knowledge_correction(
    knowledge: Any, ref: KnowledgeRevisionRef, reason: str
) -> KnowledgeEntry | None:
    """The correction proposed for ``ref`` for ``reason`` while it waits for review, read
    through ``knowledge`` in the reader's scope; ``None`` when there is none, it was kept or
    dropped, or the reader can't see it."""

    found = await knowledge.get_entry(knowledge_correction_id(ref, reason))
    if not isinstance(found, KnowledgeEntry) or found.status is not KnowledgeStatus.PENDING:
        return None
    if knowledge_correction_target(found) != (ref, reason):
        return None
    return found


__all__ = [
    "KNOWLEDGE_CORRECTION_APPLIED_ANNOTATION",
    "KNOWLEDGE_CORRECTION_AUTHOR_PREFIX",
    "KNOWLEDGE_CORRECTION_METADATA_KEY",
    "build_knowledge_correction",
    "knowledge_correction_id",
    "knowledge_correction_target",
    "pending_knowledge_correction",
    "propose_knowledge_correction",
]
