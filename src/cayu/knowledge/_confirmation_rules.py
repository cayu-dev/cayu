"""Backend-independent rules for confirming that a knowledge revision still holds."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime

from cayu.knowledge._access_rules import _require_knowledge_entry_access
from cayu.knowledge.records import (
    KnowledgeBasisItem,
    KnowledgeConfirmation,
    KnowledgeConfirmer,
    KnowledgeEntry,
    KnowledgeRevisionConflict,
    KnowledgeStatus,
    _aware_utc,
    _knowledge_entry_id,
    _knowledge_renewals,
    _require_not_future,
    _require_validity_not_future,
    _validate_knowledge_revision,
    copy_knowledge_basis,
    refreshed_knowledge_basis,
)
from cayu.knowledge.scopes import KnowledgeAccessScope

_CONFIRMABLE_STATUSES = frozenset({KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING})


def _confirmation_arguments(
    entry_id: str,
    *,
    expected_revision: int,
    confirmed_at: datetime | None,
    basis: Sequence[KnowledgeBasisItem] | None,
    confirmed_by: KnowledgeConfirmer | None = None,
) -> tuple[str, datetime | None, list[KnowledgeBasisItem] | None]:
    """Validate a confirmation's arguments before the store opens a transaction."""

    clean_id = _knowledge_entry_id(entry_id)
    _validate_knowledge_revision(expected_revision, "expected_revision")
    if confirmed_by is not None and not isinstance(confirmed_by, KnowledgeConfirmer):
        raise TypeError("`confirmed_by` must be a KnowledgeConfirmer or None.")
    if confirmed_at is not None and not isinstance(confirmed_at, datetime):
        raise ValueError("`confirmed_at` must be a datetime.")
    copied = None if basis is None else copy_knowledge_basis(basis)
    clean_confirmed_at = _aware_utc(confirmed_at, "confirmed_at")
    # A time in the future would outrank every real recheck until it passed.
    _require_not_future(clean_confirmed_at, "confirmed_at")
    _require_validity_not_future(copied or [])
    return clean_id, clean_confirmed_at, copied


def _knowledge_confirmation(
    scope: KnowledgeAccessScope,
    entry_id: str,
    current: KnowledgeEntry | None,
    *,
    expected_revision: int,
    confirmed_at: datetime,
    basis: list[KnowledgeBasisItem] | None,
    previous: KnowledgeConfirmation | None,
    confirmed_by: KnowledgeConfirmer | None = None,
) -> KnowledgeConfirmation:
    """The confirmation to store for ``current``, or the refusal every store raises."""

    if current is None:
        raise KeyError(f"Knowledge entry {entry_id!r} does not exist.")
    _require_knowledge_entry_access(scope, current, operation="confirm_entry")
    if current.revision != expected_revision:
        raise KnowledgeRevisionConflict(
            entry_id,
            expected_revision=expected_revision,
            actual_revision=current.revision,
        )
    if current.status not in _CONFIRMABLE_STATUSES:
        raise ValueError(
            f"Knowledge entry {entry_id!r} is {current.status.value}; only active or "
            "pending entries can be confirmed."
        )
    if previous is not None and previous.entry_revision != current.revision:
        raise ValueError("The previous confirmation belongs to another revision.")
    known = current.basis if previous is None else previous.basis
    if previous is not None and previous.confirmed_at > confirmed_at:
        # A late or racing confirmation never moves the time back.
        confirmed_at = previous.confirmed_at
        # The time stays the newer confirmation's, and so does who made it.
        confirmed_by = previous.confirmed_by
    return KnowledgeConfirmation(
        entry_id=current.id,
        entry_revision=current.revision,
        confirmed_at=confirmed_at,
        basis=refreshed_knowledge_basis(known, _newer_items(known, basis)),
        confirmed_by=confirmed_by,
    )


def _knowledge_check_renewals(
    scope: KnowledgeAccessScope,
    entry_id: str,
    current: KnowledgeEntry | None,
    *,
    expected_revision: int,
    renewed: Mapping[str, datetime],
    previous: Mapping[str, datetime],
) -> dict[str, datetime]:
    """The check renewals to store for ``current``: ``renewed`` (check id to time) merged
    into ``previous``, the later time winning for each check and the newest kept up to
    ``MAX_CONFIRMATION_RENEWALS``; or the refusal every store raises. A renewal is no
    confirmation, so the same entry, access, revision and status rules apply."""

    if current is None:
        raise KeyError(f"Knowledge entry {entry_id!r} does not exist.")
    _require_knowledge_entry_access(scope, current, operation="confirm_entry")
    if current.revision != expected_revision:
        raise KnowledgeRevisionConflict(
            entry_id,
            expected_revision=expected_revision,
            actual_revision=current.revision,
        )
    if current.status not in _CONFIRMABLE_STATUSES:
        raise ValueError(
            f"Knowledge entry {entry_id!r} is {current.status.value}; only active or "
            "pending entries can be renewed."
        )
    renewals = _knowledge_renewals(renewed)
    for at in renewals.values():
        _require_not_future(at, "renewed")
    merged = dict(previous)
    for check_id, at in renewals.items():
        if check_id not in merged or at > merged[check_id]:
            merged[check_id] = at
    return _knowledge_renewals(merged)


def _newer_items(
    known: Sequence[KnowledgeBasisItem],
    refreshed: list[KnowledgeBasisItem] | None,
) -> list[KnowledgeBasisItem] | None:
    """``refreshed`` without the items observed before what is already recorded for them.

    An item ``known`` doesn't have stays, so the caller still refuses it.
    """

    if not refreshed:
        return refreshed
    observed = {(item.kind, item.reference): item.observed_at for item in known}
    return [
        item
        for item in refreshed
        if (item.kind, item.reference) not in observed
        or item.observed_at >= observed[(item.kind, item.reference)]
    ]
