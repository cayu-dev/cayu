"""What a store keeps of a maintenance proposal whose replacement note was erased.

A proposal holds its note's text several times: in the accepted plan, and often in the
rationale, the evidence summary and the reviewer's reason. Its checks compare fingerprints
over those texts, so they can't be blanked in place, and the fingerprint of a short text can
be guessed from. Erasing the note therefore removes the proposal, its plan, its governance
route and its decision, and keeps this record: identifiers and times, nothing anyone wrote.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict

from cayu.knowledge._access_rules import (
    _knowledge_scope_allows_maintenance_access_snapshot,
    _KnowledgeMaintenanceAccessSnapshot,
)
from cayu.knowledge.maintenance_contracts import (
    KnowledgeMaintenanceConflict,
    KnowledgeMaintenanceDecision,
    KnowledgeMaintenanceDecisionKind,
    KnowledgeMaintenanceDecisionReceipt,
    KnowledgeMaintenanceProposal,
    _knowledge_maintenance_identity,
)
from cayu.knowledge.records import (
    KnowledgeActorType,
    KnowledgeRevisionConflict,
    KnowledgeRevisionRef,
    _knowledge_entry_id,
)
from cayu.knowledge.scopes import KnowledgeAccessDenied, KnowledgeAccessScope

#: Why a retry of an erased proposal, its routing or its decision is refused.
PROPOSAL_ERASED = "proposal_erased"


class KnowledgeMaintenanceErasure(BaseModel):
    """That a proposal existed, who made and decided it and when, and that it was erased."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    proposal_id: str
    #: The erased note, as the proposal named it.
    replacement: KnowledgeRevisionRef
    #: The entries it was made from. They are not erased, and may hold the same text.
    sources: tuple[KnowledgeRevisionRef, ...]
    proposed_by_type: KnowledgeActorType
    proposed_by: str
    proposed_at: datetime
    #: ``None``, like the fields after it, when nobody had decided.
    decision: KnowledgeMaintenanceDecisionKind | None = None
    decision_operation_id: str | None = None
    reviewer_type: KnowledgeActorType | None = None
    reviewer: str | None = None
    decided_at: datetime | None = None
    #: The sources that the approval archived, at their archived revision. They stay archived.
    archived_sources: tuple[KnowledgeRevisionRef, ...] = ()
    erased_at: datetime


def erased_maintenance_proposal(
    proposal: KnowledgeMaintenanceProposal,
    decided: tuple[KnowledgeMaintenanceDecision, KnowledgeMaintenanceDecisionReceipt] | None,
    *,
    erased_at: datetime,
) -> KnowledgeMaintenanceErasure:
    """The record that replaces ``proposal`` and what was decided about it."""

    decision, receipt = (None, None) if decided is None else decided
    return KnowledgeMaintenanceErasure(
        proposal_id=proposal.id,
        replacement=proposal.replacement,
        sources=tuple(proposal.sources),
        proposed_by_type=proposal.proposed_by_type,
        proposed_by=proposal.proposed_by,
        proposed_at=proposal.created_at,
        decision=None if decision is None else decision.kind,
        decision_operation_id=None if decision is None else decision.operation_id,
        reviewer_type=None if decision is None else decision.reviewer_type,
        reviewer=None if decision is None else decision.reviewer,
        decided_at=None if decision is None else decision.decided_at,
        archived_sources=() if receipt is None else tuple(receipt.archived_revisions),
        erased_at=erased_at,
    )


def erased_maintenance_proposal_from_json(
    proposal: str, decision: str | None, receipt: str | None, *, erased_at: datetime
) -> KnowledgeMaintenanceErasure:
    """The same from a store's stored records, or a conflict when they can't be read."""

    try:
        return erased_maintenance_proposal(
            KnowledgeMaintenanceProposal.model_validate_json(proposal),
            None
            if decision is None or receipt is None
            else (
                KnowledgeMaintenanceDecision.model_validate_json(decision),
                KnowledgeMaintenanceDecisionReceipt.model_validate_json(receipt),
            ),
            erased_at=erased_at,
        )
    except ValueError:
        raise KnowledgeMaintenanceConflict("malformed_proposal_publication") from None


class LatestRemoval(NamedTuple):
    """The last time an entry under some ID was erased or pruned."""

    #: Its place in the store's change feed, which no other removal has.
    sequence: int
    revision: int
    #: It was pruned as expired; nobody erased it.
    pruned: bool
    #: Whether the scope of the call may see it.
    visible: bool


def removal_token(sequence: int) -> str:
    """What stands in ``expected_sha256`` for an entry that is gone: that removal of it."""

    return f"gone-{sequence}"


def require_shown_removal(
    entry_id: str, removed: LatestRemoval, expected_sha256: str | None, *, left: bool
) -> None:
    """Refuse to erase what is ``left`` of an entry when the caller was shown another one:
    a later removal under the same ID, or the entry while it was still there.

    The digest of an entry that was there is still taken when the latest removal is an
    erasure and nothing is ``left`` here: that finishes the erasure, whose flags go after it.
    A prune is no erasure to finish, so its flags stay until somebody is shown them.
    """

    if expected_sha256 is None or expected_sha256 == removal_token(removed.sequence):
        return
    if left or removed.pruned or expected_sha256.startswith("gone-"):
        raise KnowledgeRevisionConflict(
            entry_id,
            expected_revision=removed.revision,
            actual_revision=removed.revision,
            recreated=True,
        )


def may_erase_left_proposals(
    entry_id: str,
    snapshots: Iterable[_KnowledgeMaintenanceAccessSnapshot],
    *,
    removed: LatestRemoval | None,
    expected_revision: int | None,
    scope: KnowledgeAccessScope,
) -> bool:
    """Whether a hard delete of an entry that is already gone erases its proposals now.

    They outlive an entry that was pruned as expired. The caller needs a scope that sees
    them and the entry as it was when it was removed, which may have changed since they were
    recorded, and the revision that was removed. ``None`` only looks, at any revision.
    """

    snapshots = tuple(snapshots)
    if not snapshots or removed is None:
        return False
    if not removed.visible or not all(
        _knowledge_scope_allows_maintenance_access_snapshot(scope, snapshot)
        for snapshot in snapshots
    ):
        raise KnowledgeAccessDenied("delete_entry")
    if expected_revision is not None and removed.revision != expected_revision:
        raise KnowledgeRevisionConflict(
            entry_id, expected_revision=expected_revision, actual_revision=removed.revision
        )
    return True


def erasures_in_order(
    erasures: Iterable[KnowledgeMaintenanceErasure],
) -> list[KnowledgeMaintenanceErasure]:
    return sorted(erasures, key=lambda erasure: (erasure.erased_at, erasure.proposal_id))


def require_one_erasure_key(*, entry_id: str | None, proposal_id: str | None) -> tuple[str, str]:
    """The column a read of erased proposals goes by, and its value."""

    if (entry_id is None) == (proposal_id is None):
        raise ValueError("Give either `entry_id` or `proposal_id`.")
    if entry_id is not None:
        return "replacement_entry_id", _knowledge_entry_id(entry_id)
    assert proposal_id is not None
    return "proposal_id", _knowledge_maintenance_identity(proposal_id, "proposal_id")


async def require_maintenance_proposal_not_erased(
    store: object, proposal_id: str, *, access_scope: KnowledgeAccessScope | None
) -> None:
    """Raise ``proposal_erased`` for a missing proposal whose erasure the scope can see."""

    read = getattr(store, "read_maintenance_erasures", None)
    if not callable(read):
        return
    try:
        erased = await read(proposal_id=proposal_id, access_scope=access_scope)
    except NotImplementedError:
        return
    if erased:
        raise KnowledgeMaintenanceConflict(PROPOSAL_ERASED)


__all__ = [
    "PROPOSAL_ERASED",
    "KnowledgeMaintenanceErasure",
    "erased_maintenance_proposal",
    "erased_maintenance_proposal_from_json",
    "erasures_in_order",
    "may_erase_left_proposals",
    "require_maintenance_proposal_not_erased",
    "require_one_erasure_key",
]
