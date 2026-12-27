"""What a proposal needs so that the person asked about it can decide it either way.

Keeping a proposal carries its text and every chunk in one activation request; dropping it
writes the decision into its metadata. A proposal past either bound would wait for good, so
whatever writes one (an added proposal, a check's or a model's correction, an application's
edit) checks it here first.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from cayu.knowledge.activation_contracts import (
    MAX_KNOWLEDGE_ACTIVATION_CHUNKS,
    KnowledgeActivationSource,
    KnowledgeGovernanceMode,
    prepare_knowledge_activation_request,
)
from cayu.knowledge.records import KnowledgeChunk, KnowledgeEntry, KnowledgeEvidence

if TYPE_CHECKING:
    from cayu.knowledge.scopes import KnowledgeAccessScope

#: As long as the operation id a decision may name (``KnowledgePublicationReceipt``).
LONGEST_REVIEW_OPERATION_ID = "o" * 256


def require_reviewable(
    proposal: KnowledgeEntry,
    chunks: Sequence[KnowledgeChunk],
    access_scope: KnowledgeAccessScope,
    *,
    evidence: Sequence[KnowledgeEvidence] = (),
) -> None:
    """Raise ``ValueError`` for a proposal that couldn't be kept or dropped."""

    from cayu.storage._knowledge_rejection import (
        REJECTION_METADATA_KEY,
        KnowledgeRejectionDecision,
    )

    if len(chunks) > MAX_KNOWLEDGE_ACTIVATION_CHUNKS:
        raise ValueError("The proposal has more chunks than one review carries.")
    prepare_knowledge_activation_request(
        proposal,
        list(chunks),
        evidence=list(evidence),
        access_scope=access_scope,
        operation_id=LONGEST_REVIEW_OPERATION_ID,
        governance_mode=KnowledgeGovernanceMode.REVIEWED,
        source=KnowledgeActivationSource.REVIEW_APPROVAL,
        expected_revision=proposal.revision,
        forbidden_authority_identities=(proposal.created_by,),
    )
    # The longest identities and reason a drop may record, in the widest characters.
    widest = "\U0001f5d1"
    decision = KnowledgeRejectionDecision(
        reviewer_identity=widest * 256, reviewer_version=widest * 256, reason=widest * 4096
    )
    KnowledgeEntry.model_validate(
        {
            **proposal.model_dump(),
            "metadata": {
                **proposal.metadata,
                REJECTION_METADATA_KEY: decision.model_dump(mode="json"),
            },
        }
    )


__all__ = ["LONGEST_REVIEW_OPERATION_ID", "require_reviewable"]
