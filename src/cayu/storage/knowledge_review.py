"""Reviewing knowledge that waits for a person: list it, keep it, drop it, archive it.

The knowledge store keeps each decision with the revision it made, until the entry is
deleted; ``KnowledgeReviewWorkflow`` says how to read it back.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Protocol, cast

from cayu._validation import (
    copy_label_map,
)
from cayu._validation import (
    require_durable_clean_nonblank as require_clean_nonblank,
)
from cayu.knowledge._activation_rules import _replay_review_approval_from_receipts
from cayu.knowledge._change_evidence import carries_evidence, evidence_of
from cayu.knowledge._flag_settlement import (
    KNOWLEDGE_EDIT_METADATA_KEY,
    KnowledgeSettlementRefused,
    revise_knowledge_entry,
)
from cayu.knowledge._revision_rules import merges_entries
from cayu.knowledge.activation_contracts import (
    MAX_KNOWLEDGE_ACTIVATION_CHUNKS,
    MAX_KNOWLEDGE_ACTIVATION_EVIDENCE_RECORDS,
    MAX_KNOWLEDGE_ACTIVATION_REQUEST_BYTES,
    KnowledgeActivationAuthority,
    KnowledgeActivationConflict,
    KnowledgeActivationReceipt,
    KnowledgeActivationSource,
    KnowledgeGovernanceMode,
    KnowledgeReviewApproval,
    copy_knowledge_activation_authority,
    copy_knowledge_activation_receipt,
    prepare_knowledge_activation_request,
)
from cayu.knowledge.corrections import (
    KNOWLEDGE_CORRECTION_APPLIED_ANNOTATION,
    kept_revision,
    knowledge_correction_target,
    proposed_revision_sha256,
    proposes_retirement,
    require_publishable,
    still_proposed_revision,
)
from cayu.knowledge.maintenance_contracts import (
    KnowledgeMaintenanceDecision,
    KnowledgeMaintenanceDecisionKind,
    KnowledgeMaintenanceDecisionReceipt,
    KnowledgeMaintenanceProposal,
)
from cayu.knowledge.maintenance_erasure import require_maintenance_proposal_not_erased
from cayu.knowledge.publication_contracts import (
    KnowledgePublicationReceipt,
)
from cayu.knowledge.records import (
    DEFAULT_KNOWLEDGE_LIMIT,
    DEFAULT_KNOWLEDGE_MAX_BYTES,
    KnowledgeChunk,
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeEvidenceResult,
    KnowledgeRevisionConflict,
    KnowledgeRevisionRef,
    KnowledgeStatus,
    KnowledgeVisibility,
    knowledge_entry_without_validity,
)
from cayu.knowledge.review_clusters import (
    KnowledgeProposalCluster,
    cluster_knowledge_proposals,
)
from cayu.knowledge.scopes import (
    KnowledgeAccessDenied,
    KnowledgeAccessScope,
    copy_knowledge_access_scope,
    knowledge_review_scope,
)
from cayu.knowledge.search import (
    KnowledgeListQuery,
    KnowledgeListResult,
    encode_knowledge_list_cursor,
)
from cayu.knowledge.similarity import KnowledgeSimilarity
from cayu.storage._knowledge_merge import (
    KnowledgeMergeKept,
    KnowledgeMergeNote,
    KnowledgeMergeReview,
    drop_merge,
    keep_merge,
    kept_merge,
    merge_waits,
    merged_notes,
    review_merges,
)
from cayu.storage._knowledge_rejection import (
    ARCHIVE_METADATA_KEY,
    KnowledgeRejectionDecision,
    KnowledgeReviewRejection,
    archive_reviewed,
    earlier_rejection,
    load_review_archive,
    load_review_rejection,
    own_review_metadata,
    reject,
    verified_review_decision,
)
from cayu.storage._knowledge_retirement import (
    APPLIED_REVISION_ANNOTATION,
    KeptRetirement,
    created_again,
    keep_retirement,
    kept_retirement,
    refuse_drop_of_kept,
)

if TYPE_CHECKING:
    from cayu.knowledge.base import KnowledgeStore

_LOG = logging.getLogger(__name__)
_CORRECTED_MEANWHILE = (
    "Kept correction %s, but %s changed before the correction was applied; the change "
    "stands and the correction stays as its own entry."
)


def _applies(current: KnowledgeEntry | None, ref: KnowledgeRevisionRef, correction: str) -> bool:
    """Whether ``current`` is the revision that applied ``correction`` to ``ref``."""

    edit = None if current is None else current.metadata.get(KNOWLEDGE_EDIT_METADATA_KEY)
    return (
        current is not None
        and current.revision == ref.revision + 1
        and isinstance(edit, dict)
        and isinstance(edit.get("correction"), dict)
        and edit["correction"].get("entry_id") == correction
    )


_KNOWLEDGE_REVIEW_STORE_METHODS = (
    "approve_pending_entry",
    "get_entry",
    "read_chunks",
    "read_evidence",
    "transition_entry_status",
    "list_entries",
    "load_entry_publication_receipt",
    "load_activation_receipt",
)
#: How many pending proposals, and as many kept entries, one grouped review reads at most.
DEFAULT_KNOWLEDGE_CLUSTER_ENTRIES = 200
MAX_KNOWLEDGE_CLUSTER_ENTRIES = 1_000
_CLUSTER_PAGE_SIZE = 100
#: Entries one grouped read lists at most, as a multiple of ``max_entries``, counting
#: those ``admit`` leaves out.
_CLUSTER_SCAN_FACTOR = 4
_CLUSTER_PAGE_MAX_BYTES = 1_048_576
_CURATOR_FORBIDDEN_REVIEW_IDENTITY_FIELDS = (
    "candidate_generator_identity",
    "evaluator_identity",
    "policy_identity",
)


def _review_forbidden_activation_identities(entry: KnowledgeEntry) -> tuple[str, ...]:
    identities = [entry.created_by]
    curator_audit = entry.metadata.get("cayu_curator")
    if type(curator_audit) is dict:
        for field_name in _CURATOR_FORBIDDEN_REVIEW_IDENTITY_FIELDS:
            value = curator_audit.get(field_name)
            if type(value) is str and value.strip() and value not in identities:
                identities.append(value)
    return tuple(identities)


@dataclass(frozen=True)
class KnowledgeCorrectionKept:
    """A kept correction: the revision it became of the entry it corrects (the archived one,
    when it proposed to retire the entry), the reason the
    keep recorded, and whether this keep repeated an earlier one; with the proposal, the
    keep's operation id, the reviewer, the decision's annotations and when it was kept."""

    entry: KnowledgeEntry
    reason: str | None
    replayed: bool
    proposal_id: str
    operation_id: str
    reviewer_identity: str
    annotations: dict[str, object]
    kept_at: datetime


def _correction_kept(
    proposal: KnowledgeEntry, retirement: KeptRetirement, *, replayed: bool = False
) -> KnowledgeCorrectionKept:
    reason = retirement.annotations.get("reason")
    return KnowledgeCorrectionKept(
        entry=retirement.entry,
        reason=reason if type(reason) is str else None,
        replayed=replayed,
        proposal_id=proposal.id,
        operation_id=retirement.operation_id,
        reviewer_identity=retirement.reviewer_identity,
        annotations=retirement.annotations,
        kept_at=retirement.entry.updated_at,
    )


@dataclass(frozen=True)
class KnowledgeProposalClusters:
    """A grouped review queue: ``clusters`` most corroborated first, how many pending and
    kept entries were compared, and whether more pending ones existed than were read."""

    clusters: list[KnowledgeProposalCluster]
    pending_compared: int
    kept_compared: int
    truncated: bool


class _KnowledgeReviewStore(Protocol):
    async def get_entry(
        self,
        entry_id: str,
        *,
        revision: int | None = None,
        max_bytes: int | None = None,
        access_scope: KnowledgeAccessScope,
    ) -> KnowledgeEntry | None: ...

    async def get_entries(
        self,
        entry_ids: Sequence[str],
        *,
        access_scope: KnowledgeAccessScope,
    ) -> dict[str, KnowledgeEntry]: ...

    async def transition_entry_status(
        self,
        entry_id: str,
        *,
        expected_revision: int,
        access_scope: KnowledgeAccessScope,
        from_status: KnowledgeStatus,
        to_status: KnowledgeStatus,
        expected_namespace: str | None = None,
        expected_labels: dict[str, str] | None = None,
    ) -> KnowledgeEntry: ...

    async def read_chunks(
        self,
        entry_id: str,
        *,
        revision: int | None = None,
        access_scope: KnowledgeAccessScope,
        max_chunks: int,
        max_bytes: int,
    ) -> list[KnowledgeChunk]: ...

    async def read_evidence(
        self,
        entry_id: str,
        *,
        revision: int | None = None,
        access_scope: KnowledgeAccessScope,
        max_records: int,
        max_bytes: int,
    ) -> KnowledgeEvidenceResult | None: ...

    async def approve_pending_entry(
        self,
        authority: KnowledgeActivationAuthority,
        *,
        access_scope: KnowledgeAccessScope,
        expected_namespace: str | None = None,
        expected_labels: dict[str, str] | None = None,
    ) -> KnowledgeReviewApproval: ...

    async def load_activation_receipt(
        self,
        operation_id: str,
        *,
        access_scope: KnowledgeAccessScope,
    ) -> KnowledgeActivationReceipt | None: ...

    async def load_entry_publication_receipt(
        self,
        operation_id: str,
        *,
        access_scope: KnowledgeAccessScope,
    ) -> KnowledgePublicationReceipt | None: ...

    async def publish_entry_revision(
        self,
        entry: KnowledgeEntry,
        chunks: list[KnowledgeChunk],
        *,
        evidence: list[KnowledgeEvidence] | None = None,
        access_scope: KnowledgeAccessScope,
        operation_id: str,
        expected_revision: int | None = None,
        expected_sha256: str | None = None,
    ) -> KnowledgePublicationReceipt: ...

    async def list_entries(
        self,
        query: KnowledgeListQuery,
        *,
        access_scope: KnowledgeAccessScope,
    ) -> KnowledgeListResult: ...

    async def apply_maintenance_decision(
        self,
        proposal: KnowledgeMaintenanceProposal,
        decision: KnowledgeMaintenanceDecision,
        *,
        access_scope: KnowledgeAccessScope,
    ) -> KnowledgeMaintenanceDecisionReceipt: ...


class KnowledgeReviewWorkflow:
    """App-side workflow for reviewing model-authored pending knowledge.

    Decisions are written through ``access_scope``. Review reads (archived entries, and
    the revisions a recorded decision replays from) go through ``review_access_scope``,
    by default ``knowledge_review_scope(access_scope)``: the same entries plus their
    archived revisions. So a workflow on an agent's recall scope (active and pending
    entries) can show what it archived and replay its decisions, while the agent's
    search and recall still see no archived entry. Pass ``review_access_scope`` to read
    through another scope, such as ``access_scope`` itself to show no archived entries.

    Cayu keeps who decided and the ``annotations`` given: ``load_review_approval`` reads an
    approval by its ``operation_id``, and ``archived_decision`` who dropped or archived an
    entry and why. So store no copy of the decision. The workflow calls no check of yours:
    run one on what ``get_pending`` returns before ``approve``, or before the note is
    stored, with a ``KnowledgeActivationPolicy`` (``cayu.knowledge.governance``).
    """

    def __init__(
        self,
        store: _KnowledgeReviewStore,
        *,
        access_scope: KnowledgeAccessScope | None = None,
        review_access_scope: KnowledgeAccessScope | None = None,
        namespace: str | None = None,
        labels: dict[str, str] | None = None,
        default_limit: int = DEFAULT_KNOWLEDGE_LIMIT,
        default_max_bytes: int = DEFAULT_KNOWLEDGE_MAX_BYTES,
    ) -> None:
        _validate_review_store(store)
        self.store = store
        if access_scope is None:
            bound_scope = getattr(store, "bound_access_scope", None)
            if callable(bound_scope):
                access_scope = bound_scope()
        if access_scope is None:
            raise ValueError("KnowledgeReviewWorkflow requires an access scope.")
        self.access_scope = copy_knowledge_access_scope(access_scope)
        self.review_access_scope = (
            knowledge_review_scope(self.access_scope)
            if review_access_scope is None
            else copy_knowledge_access_scope(review_access_scope)
        )
        self.namespace = (
            require_clean_nonblank(namespace, "namespace") if namespace is not None else None
        )
        self.labels = copy_label_map(labels or {}, "labels")
        self.default_limit = _positive_int(default_limit, "default_limit")
        self.default_max_bytes = _positive_int(default_max_bytes, "default_max_bytes")

    async def list_pending(
        self,
        *,
        namespace: str | None = None,
        labels: dict[str, str] | None = None,
        kinds: Iterable[str] | None = None,
        visibilities: Iterable[KnowledgeVisibility] | None = None,
        aspects: Iterable[str] | None = None,
        source_type: str | None = None,
        source_id: str | None = None,
        include_expired: bool = False,
        cursor: str | None = None,
        limit: int | None = None,
        max_bytes: int | None = None,
        count_total: bool = True,
    ) -> KnowledgeListResult:
        """List pending entries within the workflow scope.

        ``count_total=False`` reads one entry past the page instead of counting
        every pending entry (``KnowledgeListQuery.count_total``).
        """

        query = KnowledgeListQuery(
            namespace=self._scoped_namespace(namespace),
            labels=self._scoped_labels(labels),
            kinds=_string_list(kinds, "kinds") if kinds is not None else None,
            statuses=[KnowledgeStatus.PENDING],
            visibilities=list(visibilities) if visibilities is not None else None,
            aspects=_string_list(aspects, "aspects"),
            source_type=source_type,
            source_id=source_id,
            include_expired=include_expired,
            cursor=cursor,
            limit=self.default_limit if limit is None else limit,
            max_bytes=self.default_max_bytes if max_bytes is None else max_bytes,
            count_total=count_total,
        )
        return await self.store.list_entries(query, access_scope=self.access_scope)

    async def list_pending_clusters(
        self,
        *,
        similarity: KnowledgeSimilarity,
        namespace: str | None = None,
        labels: dict[str, str] | None = None,
        kinds: Iterable[str] | None = None,
        max_entries: int = DEFAULT_KNOWLEDGE_CLUSTER_ENTRIES,
        admit: Callable[[KnowledgeEntry], Awaitable[bool]] | None = None,
    ) -> KnowledgeProposalClusters:
        """Group pending entries in the workflow scope by similarity, most corroborated
        first (``cluster_knowledge_proposals``), with the kept entries each group resembles.

        Reads at most ``max_entries`` pending entries and as many kept ones, in list order.
        ``admit`` leaves out entries the caller may not see before anything is compared;
        entries it leaves out still count toward a read budget of
        ``_CLUSTER_SCAN_FACTOR`` times ``max_entries``, after which the result is truncated.
        """

        max_entries = _positive_int(max_entries, "max_entries")
        if max_entries > MAX_KNOWLEDGE_CLUSTER_ENTRIES:
            raise ValueError(f"`max_entries` must be at most {MAX_KNOWLEDGE_CLUSTER_ENTRIES}.")
        query = KnowledgeListQuery(
            namespace=self._scoped_namespace(namespace),
            labels=self._scoped_labels(labels),
            kinds=_string_list(kinds, "kinds") if kinds is not None else None,
            statuses=[KnowledgeStatus.PENDING],
            limit=_CLUSTER_PAGE_SIZE,
            max_bytes=_CLUSTER_PAGE_MAX_BYTES,
            count_total=False,
        )

        async def waits(entry: KnowledgeEntry) -> bool:
            return await self.waits_for_review(entry) and (admit is None or await admit(entry))

        pending, truncated = await self._read_for_clusters(query, max_entries, waits)
        kept: list[KnowledgeEntry] = []
        if pending and KnowledgeStatus.ACTIVE in self.access_scope.allowed_statuses:
            kept, _ = await self._read_for_clusters(
                query.model_copy(update={"statuses": [KnowledgeStatus.ACTIVE]}),
                max_entries,
                admit,
            )
        clusters = await cluster_knowledge_proposals(pending, similarity=similarity, kept=kept)
        return KnowledgeProposalClusters(
            clusters=clusters,
            pending_compared=len(pending),
            kept_compared=len(kept),
            truncated=truncated,
        )

    async def _read_for_clusters(
        self,
        query: KnowledgeListQuery,
        max_entries: int,
        admit: Callable[[KnowledgeEntry], Awaitable[bool]] | None,
    ) -> tuple[list[KnowledgeEntry], bool]:
        entries: list[KnowledgeEntry] = []
        seen: set[str] = set()
        scanned = 0
        while True:
            result = await self.store.list_entries(query, access_scope=self.access_scope)
            scanned += len(result.entries)
            for item in result.entries:
                entry = item.entry
                if entry.id in seen or entry.status not in query.statuses:
                    continue
                seen.add(entry.id)
                if admit is None or await admit(entry):
                    entries.append(entry)
            more = result.truncated and bool(result.entries)
            if len(entries) >= max_entries:
                return entries[:max_entries], more or len(entries) > max_entries
            if not more:
                return entries, result.truncated
            if scanned >= max_entries * _CLUSTER_SCAN_FACTOR:
                return entries, True
            query = query.model_copy(
                update={"cursor": encode_knowledge_list_cursor(result.entries[-1].entry)}
            )

    async def get_pending(self, entry_id: str) -> KnowledgeEntry:
        """Load one pending entry after status and scope checks."""

        return await self._require_pending_entry(entry_id)

    async def get_entry(
        self, entry_id: str, *, revision: int | None = None
    ) -> KnowledgeEntry | None:
        """Load one entry, or one exact revision of it, in the workflow scope."""

        entry = await self.store.get_entry(
            require_clean_nonblank(entry_id, "entry_id"),
            revision=revision,
            access_scope=self.access_scope,
        )
        if entry is not None:
            self._require_entry_in_scope(entry)
        return entry

    async def get_review_entry(
        self, entry_id: str, *, revision: int | None = None
    ) -> KnowledgeEntry | None:
        """Load one entry, or one exact revision of it, as a reviewer reads it: through the
        access scope, then, when that finds nothing, through the review scope."""

        entry, _ = await self._review_read(entry_id, revision=revision)
        return entry

    async def get_review_entries(self, entry_ids: Sequence[str]) -> dict[str, KnowledgeEntry]:
        """The current revisions of several entries, each as ``get_review_entry`` reads it.
        One that isn't there or isn't this workflow's to review is left out."""

        wanted = list(dict.fromkeys(entry_ids))
        if not wanted:
            return {}
        found = await self.store.get_entries(wanted, access_scope=self.access_scope)
        missing = [entry_id for entry_id in wanted if entry_id not in found]
        if missing and self.review_access_scope != self.access_scope:
            try:
                found |= await self.store.get_entries(
                    missing, access_scope=self.review_access_scope
                )
            except KnowledgeAccessDenied as exc:
                if exc.operation != "access_scope_override":
                    raise
        reviewed = {}
        for entry_id, entry in found.items():
            try:
                self._require_entry_in_scope(entry)
            except PermissionError:
                continue
            reviewed[entry_id] = entry
        return reviewed

    async def _review_read(
        self, entry_id: str, *, revision: int | None = None
    ) -> tuple[KnowledgeEntry | None, KnowledgeAccessScope]:
        """``get_review_entry``, with the scope that read the entry, for its chunks."""

        entry_id = require_clean_nonblank(entry_id, "entry_id")
        entry = await self.store.get_entry(
            entry_id, revision=revision, access_scope=self.access_scope
        )
        scope = self.access_scope
        if entry is None and self.review_access_scope != self.access_scope:
            try:
                entry = await self.store.get_entry(
                    entry_id, revision=revision, access_scope=self.review_access_scope
                )
            except KnowledgeAccessDenied as exc:
                # A bound store that predates review reads: what the access scope read.
                if exc.operation != "access_scope_override":
                    raise
            else:
                scope = self.review_access_scope
        if entry is not None:
            self._require_entry_in_scope(entry)
        return entry, scope

    async def load_review_activation(self, operation_id: str) -> KnowledgeActivationReceipt | None:
        """The activation receipt ``operation_id`` recorded, as a reviewer reads it: through
        the access scope, then, when that finds none, through the review scope."""

        clean_operation_id = require_clean_nonblank(operation_id, "operation_id")
        raw = await self.store.load_activation_receipt(
            clean_operation_id, access_scope=self.access_scope
        )
        if raw is None and self.review_access_scope != self.access_scope:
            try:
                raw = await self.store.load_activation_receipt(
                    clean_operation_id, access_scope=self.review_access_scope
                )
            except KnowledgeAccessDenied as exc:
                if exc.operation != "access_scope_override":
                    raise
        return raw

    async def load_review_publication(
        self, operation_id: str
    ) -> KnowledgePublicationReceipt | None:
        """The publication receipt ``operation_id`` recorded, as a reviewer reads it: through
        the access scope, then, when that finds none, through the review scope."""

        raw = await self.store.load_entry_publication_receipt(
            operation_id, access_scope=self.access_scope
        )
        if raw is None and self.review_access_scope != self.access_scope:
            try:
                raw = await self.store.load_entry_publication_receipt(
                    operation_id, access_scope=self.review_access_scope
                )
            except KnowledgeAccessDenied as exc:
                if exc.operation != "access_scope_override":
                    raise
        return raw

    async def get_archived(self, entry_id: str) -> KnowledgeEntry | None:
        """The entry, when its current revision is archived and in the review scope."""

        entry = await self.get_review_entry(entry_id)
        return entry if entry is not None and entry.status is KnowledgeStatus.ARCHIVED else None

    async def archived_decision(self, entry: KnowledgeEntry) -> dict[str, Any]:
        """The reviewed archive or drop that published archived revision ``entry``:
        ``decision``, ``decided_by`` and ``reason``, each ``None`` when no verified reviewed
        decision did (``verified_review_decision``)."""

        return await verified_review_decision(self, entry)

    async def earlier_rejection(self, entry: KnowledgeEntry) -> KnowledgeReviewRejection | None:
        """The drop pending ``entry`` brings back, or ``None``: who turned the same entry
        down before (``decision``) and when (``entry.updated_at`` of the revision that did)."""

        return await earlier_rejection(self, entry)

    async def own_review_metadata(self, entry: KnowledgeEntry) -> dict[str, Any]:
        """``entry.metadata`` to show a person, without a reviewer's decision that a later
        revision copied: it says who dropped or archived the entry only on the revision that
        did, and ``earlier_rejection`` says who dropped a proposal before."""

        return await own_review_metadata(self, entry)

    async def list_archived(
        self,
        *,
        dropped: bool = False,
        namespace: str | None = None,
        labels: dict[str, str] | None = None,
        kinds: Iterable[str] | None = None,
        cursor: str | None = None,
        limit: int | None = None,
        max_bytes: int | None = None,
    ) -> KnowledgeListResult:
        """List archived entries (archived kept entries and dropped proposals) in the review
        scope; with ``dropped`` only the proposals a reviewer dropped."""

        query = KnowledgeListQuery(
            namespace=self._scoped_namespace(namespace),
            labels=self._scoped_labels(labels),
            kinds=_string_list(kinds, "kinds") if kinds is not None else None,
            statuses=[KnowledgeStatus.ARCHIVED],
            rejected=dropped,
            cursor=cursor,
            limit=self.default_limit if limit is None else limit,
            max_bytes=self.default_max_bytes if max_bytes is None else max_bytes,
        )
        return await self.store.list_entries(query, access_scope=self.review_access_scope)

    async def load_review_approval(self, operation_id: str) -> KnowledgeActivationReceipt | None:
        """Load the activation receipt one reviewed approval operation recorded."""

        raw = await self.store.load_activation_receipt(
            require_clean_nonblank(operation_id, "operation_id"),
            access_scope=self.access_scope,
        )
        return None if raw is None else copy_knowledge_activation_receipt(raw)

    async def approve(
        self,
        entry_id: str,
        *,
        operation_id: str,
        reviewer_identity: str,
        reviewer_version: str,
        code: str = "approved",
        annotations: dict[str, object] | None = None,
        expected_revision: int | None = None,
    ) -> KnowledgeReviewApproval:
        """Approve one exact pending revision with durable reviewer attribution.

        ``expected_revision`` refuses the approval with ``KnowledgeRevisionConflict``
        when the entry has moved on from the revision the reviewer saw.

        A correction a knowledge check proposed (``cayu.knowledge.corrections``) is an edit
        of the entry it corrects: that revision must still be the entry's current, kept
        one, or keeping is refused (``ValueError``) and the proposal can only be dropped.
        Once kept, its text and basis are published as the entry's next revision in the
        reviewer's name, which settles the flag, and the proposal is archived as applied.
        A retry under the same ``operation_id`` finishes what an interrupted keep left
        undone. Whoever may keep it must be allowed to edit that entry. A proposed
        retirement is refused: it never becomes an entry of its own, so :meth:`keep` it.
        """

        from cayu.knowledge.governance import reviewed_approval_authority

        clean_entry_id = require_clean_nonblank(entry_id, "entry_id")
        raw_prior = await self.store.load_activation_receipt(
            operation_id,
            access_scope=self.access_scope,
        )
        if raw_prior is not None:
            try:
                prior = copy_knowledge_activation_receipt(raw_prior)
                prior_request = prior.authority.request
                if (
                    prior.entry_id != clean_entry_id
                    or (
                        expected_revision is not None
                        and prior_request.candidate_entry.revision != expected_revision
                    )
                    or prior_request.mode is not KnowledgeGovernanceMode.REVIEWED
                    or prior_request.source is not KnowledgeActivationSource.REVIEW_APPROVAL
                    or prior_request.forbidden_authority_identities
                    != _review_forbidden_activation_identities(prior_request.candidate_entry)
                ):
                    raise ValueError("Operation is not the requested reviewed approval.")
                self._require_entry_in_scope(prior_request.candidate_entry)
                replay_authority = reviewed_approval_authority(
                    prior_request,
                    reviewer_identity=reviewer_identity,
                    reviewer_version=reviewer_version,
                    code=code,
                    annotations=annotations,
                )
            except (TypeError, ValueError):
                raise KnowledgeActivationConflict("operation_mismatch") from None
            if replay_authority != prior.authority:
                raise KnowledgeActivationConflict("operation_mismatch")
            replayed = await self._approve_with_exact_authority(replay_authority)
            await self._apply_correction(
                replayed.entry, operation_id, reviewer_identity, reviewer_version, annotations
            )
            return replayed
        entry = await self._require_pending_entry(
            clean_entry_id, expected_revision=expected_revision
        )
        if proposes_retirement(entry):
            raise ValueError(
                f"Knowledge entry {entry.id!r} proposes to retire a kept entry, so it can't be "
                "approved as knowledge of its own; keep it (`keep`) to archive that entry."
            )
        if merges_entries(entry) and await merged_notes(self, entry) is not None:
            raise ValueError(
                f"Knowledge entry {entry.id!r} merges other entries, so it can't be approved on "
                "its own; keep it (`keep`) to archive the ones it replaces."
            )
        await self._require_correctable(
            entry, operation_id, reviewer_identity, reviewer_version, annotations
        )
        chunks = await self.store.read_chunks(
            entry.id,
            revision=entry.revision,
            access_scope=self.access_scope,
            max_chunks=MAX_KNOWLEDGE_ACTIVATION_CHUNKS,
            max_bytes=MAX_KNOWLEDGE_ACTIVATION_REQUEST_BYTES,
        )
        evidence_result = await self.store.read_evidence(
            entry.id,
            revision=entry.revision,
            access_scope=self.access_scope,
            max_records=MAX_KNOWLEDGE_ACTIVATION_EVIDENCE_RECORDS,
            max_bytes=MAX_KNOWLEDGE_ACTIVATION_REQUEST_BYTES,
        )
        if evidence_result is None:
            raise RuntimeError("Pending knowledge evidence disappeared during review.")
        if evidence_result.truncated:
            raise ValueError("Pending knowledge evidence exceeds the activation request bound.")
        request = prepare_knowledge_activation_request(
            entry,
            chunks,
            evidence=evidence_result.evidence,
            access_scope=self.access_scope,
            operation_id=operation_id,
            governance_mode=KnowledgeGovernanceMode.REVIEWED,
            source=KnowledgeActivationSource.REVIEW_APPROVAL,
            expected_revision=entry.revision,
            forbidden_authority_identities=_review_forbidden_activation_identities(entry),
        )
        authority = reviewed_approval_authority(
            request,
            reviewer_identity=reviewer_identity,
            reviewer_version=reviewer_version,
            code=code,
            annotations=annotations,
        )
        approval = await self._approve_with_exact_authority(authority)
        await self._apply_correction(
            approval.entry, operation_id, reviewer_identity, reviewer_version, annotations
        )
        return approval

    async def _corrected_revision(
        self, proposal: KnowledgeEntry
    ) -> tuple[KnowledgeRevisionRef, KnowledgeEntry | None, KnowledgeEntry | None] | None:
        """For a proposed correction: the revision it corrects, that revision when it is
        still the entry's current, kept one (else ``None``), and the entry's current
        revision (``None`` alike when it is gone or not this reviewer's to read any more).
        ``None`` when ``proposal`` is no proposed correction."""

        target = knowledge_correction_target(proposal)
        if target is None:
            return None
        ref = target[0]
        try:
            current = await self.get_review_entry(ref.entry_id)
        except PermissionError:
            current = None
        still = (
            current if current is not None and still_proposed_revision(proposal, current) else None
        )
        return ref, still, current

    async def _require_correctable(
        self,
        proposal: KnowledgeEntry,
        operation_id: str,
        reviewer_identity: str,
        reviewer_version: str,
        annotations: dict[str, object] | None,
    ) -> None:
        """Refuse a keep whose edit couldn't be published, before the decision is recorded:
        the corrected revision is no longer current, or the next one, with what the keep
        records on it, isn't a valid entry (metadata past its bound, say)."""

        corrected = await self._corrected_revision(proposal)
        if corrected is None:
            return
        if corrected[1] is None:
            ref = corrected[0]
            if corrected[2] is None:
                # Moved, narrowed or deleted: which one isn't for this reviewer to learn.
                raise ValueError(
                    f"{ref.entry_id!r}, which {proposal.id!r} corrects, isn't among the notes "
                    "you review any more, so nothing was corrected; drop the proposal."
                )
            if (corrected[2].revision, corrected[2].status) == (
                ref.revision,
                KnowledgeStatus.ACTIVE,
            ):
                raise ValueError(created_again(proposal, ref, "correct"))
            raise ValueError(
                f"Knowledge entry {proposal.id!r} corrects revision {ref.revision} of "
                f"{ref.entry_id!r}, which is no longer its current, kept revision; drop the "
                "proposal. A check that still finds the current revision wrong proposes again."
            )
        try:
            require_publishable(
                corrected[1],
                kept_revision(
                    proposal,
                    operation_id=operation_id,
                    reviewer_version=reviewer_version,
                    annotations=annotations,
                ),
                by=reviewer_identity,
            )
        except ValueError as exc:
            raise ValueError(
                f"Knowledge entry {proposal.id!r} can't be kept: the revision it would become "
                f"isn't valid ({exc}). Keep it with shorter notes, or drop the proposal."
            ) from None

    async def _apply_correction(
        self,
        kept: KnowledgeEntry,
        operation_id: str,
        reviewer_identity: str,
        reviewer_version: str,
        annotations: dict[str, object] | None,
    ) -> None:
        """Publish a kept correction as the next revision of the entry it corrects, in the
        reviewer's name, then archive the proposal as applied. Each step checks what is
        there first, so a retry finishes what an interrupted keep left undone. An entry
        edited or archived meanwhile is left as the person left it, and the kept proposal
        stays as its own entry.

        The new revision records the keep (the proposal, the operation id, the reviewer
        and the decision's annotations, its reason among them): that active revision,
        readable wherever the entry is, is where the keep is read back from."""

        corrected = await self._corrected_revision(kept)
        if corrected is None:
            return
        ref, still, _ = corrected
        if still is not None:
            try:
                await revise_knowledge_entry(
                    cast("KnowledgeStore", self.store),
                    still,
                    expected_revision=ref.revision,
                    expected_sha256=proposed_revision_sha256(kept),
                    by=reviewer_identity,
                    access_scope=self.access_scope,
                    evidence=await evidence_of(self.store, kept, access_scope=self.access_scope)
                    if carries_evidence(kept)
                    else (),
                    **kept_revision(
                        kept,
                        operation_id=operation_id,
                        reviewer_version=reviewer_version,
                        annotations=annotations,
                    ),
                )
            except KnowledgeSettlementRefused as exc:
                if exc.kind == "forbidden":
                    # Moved between the read and the write, or refused for good.
                    again = await self._corrected_revision(kept)
                    if again is not None and again[1] is not None:
                        raise
                elif exc.kind != "conflict":
                    raise
                _LOG.warning(_CORRECTED_MEANWHILE, kept.id, ref.entry_id)
                return
        elif not await self._was_applied(kept, ref):
            _LOG.warning(_CORRECTED_MEANWHILE, kept.id, ref.entry_id)
            return
        latest = await self.get_review_entry(kept.id)
        if latest is None or latest.status is not KnowledgeStatus.ACTIVE:
            return
        await self.archive_reviewed(
            kept.id,
            expected_revision=latest.revision,
            operation_id="correction-applied-" + sha256(operation_id.encode("utf-8")).hexdigest(),
            reviewer_identity=reviewer_identity,
            reviewer_version=reviewer_version,
            reason=f"Applied to {ref.entry_id} as revision {ref.revision + 1}.",
            annotations={
                KNOWLEDGE_CORRECTION_APPLIED_ANNOTATION: ref.entry_id,
                APPLIED_REVISION_ANNOTATION: ref.revision + 1,
            },
        )

    async def _was_applied(self, kept: KnowledgeEntry, ref: KnowledgeRevisionRef) -> bool:
        """Whether the revision after ``ref`` applied ``kept``, also when the entry was
        edited since or moved to other labels: only the answer leaves this method."""

        for scope in (self.access_scope, self.review_access_scope):
            try:
                applied = await self.store.get_entry(
                    ref.entry_id, revision=ref.revision + 1, access_scope=scope
                )
            except PermissionError:
                continue
            if _applies(applied, ref, kept.id):
                return True
        return False

    async def keep(
        self,
        entry_id: str,
        *,
        operation_id: str,
        reviewer_identity: str,
        reviewer_version: str,
        code: str = "approved",
        annotations: dict[str, object] | None = None,
        expected_revision: int | None = None,
    ) -> KnowledgeReviewApproval | KnowledgeCorrectionKept | KnowledgeMergeKept:
        """Keep one pending proposal: :meth:`approve`, answered for its caller.

        A proposed correction answers with the revision it published of the entry it
        corrects (:class:`KnowledgeCorrectionKept`), which a caller that can't read
        archived entries can still read; the proposal itself is archived as applied. The
        same keep again (same ``operation_id`` and reviewer) answers the same, read from
        that revision; a keep of a correction someone else kept is refused
        (``ValueError``), naming the revision it became.

        A proposed retirement archives the entry it names, with the reason it was proposed
        for, and answers with that archived revision. The proposal never becomes active:
        when the entry changed first the keep is refused (``ValueError``) and the proposal
        can only be dropped, and a keep that stopped after the entry was archived is
        finished by the next decision on the proposal.

        A merge that a maintenance proposal asks for is kept by its maintenance decision: the
        replacement becomes active and the entries it supersedes are archived, together
        (:class:`KnowledgeMergeKept`). When one of them changed first, nothing is merged, the
        proposal is closed and the keep is refused (``KnowledgeMergeOutOfDate``, a
        ``ValueError``).
        """

        kept = await self.kept_correction(entry_id)
        if kept is not None:
            if kept.operation_id != operation_id or kept.reviewer_identity != reviewer_identity:
                became = (
                    f"it retired {kept.entry.id!r}"
                    if kept.entry.status is KnowledgeStatus.ARCHIVED
                    else f"it is revision {kept.entry.revision} of {kept.entry.id!r}"
                )
                raise ValueError(
                    f"Knowledge entry {kept.proposal_id!r} was already kept: {became}."
                )
            if expected_revision is not None:
                raw_prior = await self.load_review_activation(operation_id)
                if raw_prior is not None:
                    kept_rev = raw_prior.authority.request.candidate_entry.revision
                else:
                    archived = await self.get_review_entry(entry_id)
                    if archived is None:
                        kept_rev = None
                    elif proposes_retirement(archived):
                        kept_rev = archived.revision - 1
                    else:
                        kept_rev = archived.revision - 2 if archived.revision >= 3 else None
                if kept_rev is not None and kept_rev != expected_revision:
                    raise KnowledgeActivationConflict("operation_mismatch")
            return replace(kept, replayed=True)
        proposal = await self.get_review_entry(entry_id)
        if proposal is not None and merges_entries(proposal):
            merged = await keep_merge(
                self,
                proposal,
                operation_id=operation_id,
                reviewer_identity=reviewer_identity,
                reviewer_version=reviewer_version,
                annotations=annotations,
                expected_revision=expected_revision,
            )
            if merged is not None:
                return merged
        if proposal is not None and proposes_retirement(proposal):
            retirement, replayed = await keep_retirement(
                self,
                proposal,
                operation_id=operation_id,
                reviewer_identity=reviewer_identity,
                reviewer_version=reviewer_version,
                annotations=annotations,
                expected_revision=expected_revision,
            )
            return _correction_kept(proposal, retirement, replayed=replayed)
        approval = await self.approve(
            entry_id,
            operation_id=operation_id,
            reviewer_identity=reviewer_identity,
            reviewer_version=reviewer_version,
            code=code,
            annotations=annotations,
            expected_revision=expected_revision,
        )
        if knowledge_correction_target(approval.entry) is None:
            return approval
        kept = await self.kept_correction(approval.entry.id)
        if kept is None:
            # The entry changed meanwhile, and the kept proposal stands alone; or it was
            # applied, and the entry moved out of this reviewer's labels since.
            return approval
        return replace(kept, replayed=approval.receipt.replayed)

    async def waits_for_review(self, entry: KnowledgeEntry) -> bool:
        """Whether pending ``entry`` still waits for this reviewer's decision.

        ``False`` only for a merge that a maintenance proposal asks for: one that was turned
        down and still pending, as releases before this one left it, and one made from an
        entry that this reviewer may not read. Such a merge can't be kept or dropped here, and
        both answer as if it didn't exist.
        """

        return await merge_waits(self, entry)

    async def review_merges(
        self, entries: Sequence[KnowledgeEntry]
    ) -> dict[str, KnowledgeMergeReview | None]:
        """The merges among ``entries``, by entry ID, each with its notes as they are now and
        whether it still waits; ``None`` for one made from an entry this reviewer may not
        read. The notes of all of them are read together."""

        return await review_merges(self, entries)

    async def merged_notes(self, entry: KnowledgeEntry) -> tuple[KnowledgeMergeNote, ...] | None:
        """The entries that ``entry`` was merged from as they are now, and what keeping it
        does to each; ``None`` when no maintenance proposal made it. ``KeyError`` when this
        reviewer may not read one of them as it was when the merge was proposed."""

        return await merged_notes(self, entry)

    async def kept_merge(self, entry: KnowledgeEntry) -> KnowledgeMergeKept | None:
        """How a reviewer kept the merge ``entry`` was, or ``None``."""

        return await kept_merge(self, entry)

    async def kept_correction(self, entry_id: str) -> KnowledgeCorrectionKept | None:
        """How a proposed correction was kept, once it was applied: read from the revision
        it became, which records the keep. The proposal itself (archived as applied) is read
        only for where it was applied, through the review read. ``None`` for anything else:
        a proposal that waits, was dropped, or is being applied, and one whose entry this
        reviewer can't read any more. A retirement is read from the revision it archived."""

        proposal = await self.get_review_entry(require_clean_nonblank(entry_id, "entry_id"))
        if (
            proposal is None
            or proposal.status is not KnowledgeStatus.ARCHIVED
            or knowledge_correction_target(proposal) is None
        ):
            return None
        if proposes_retirement(proposal):
            retirement = await kept_retirement(self, proposal)
            return None if retirement is None else _correction_kept(proposal, retirement)
        archive = proposal.metadata.get(ARCHIVE_METADATA_KEY)
        recorded = archive.get("annotations") if isinstance(archive, dict) else None
        if not isinstance(recorded, dict):
            return None
        corrected_id = recorded.get(KNOWLEDGE_CORRECTION_APPLIED_ANNOTATION)
        revision = recorded.get(APPLIED_REVISION_ANNOTATION)
        if type(corrected_id) is not str or type(revision) is not int:
            return None
        try:
            entry = await self.get_review_entry(corrected_id, revision=revision)
        except PermissionError:
            return None
        edit = None if entry is None else entry.metadata.get(KNOWLEDGE_EDIT_METADATA_KEY)
        keep = edit.get("correction") if isinstance(edit, dict) else None
        reviewer = edit.get("edited_by") if isinstance(edit, dict) else None
        if entry is None or not isinstance(keep, dict) or keep.get("entry_id") != proposal.id:
            return None
        noted = keep.get("annotations")
        noted = dict(noted) if isinstance(noted, dict) else {}
        reason = noted.get("reason")
        return KnowledgeCorrectionKept(
            entry=entry,
            reason=reason if type(reason) is str else None,
            replayed=False,
            proposal_id=proposal.id,
            operation_id=str(keep.get("operation_id")),
            reviewer_identity=str(reviewer),
            annotations=noted,
            kept_at=entry.updated_at,
        )

    async def _approve_with_exact_authority(
        self,
        authority: KnowledgeActivationAuthority,
    ) -> KnowledgeReviewApproval:
        """Keep extension mutation from redefining reviewed attribution."""

        expected_authority = copy_knowledge_activation_authority(authority)
        raw_approval = await self.store.approve_pending_entry(
            copy_knowledge_activation_authority(expected_authority),
            access_scope=copy_knowledge_access_scope(self.access_scope),
            expected_namespace=self.namespace,
            expected_labels=dict(self.labels),
        )
        try:
            if type(raw_approval) is not KnowledgeReviewApproval:
                raise TypeError("Review store returned an invalid approval.")
            approval = KnowledgeReviewApproval.model_validate(
                raw_approval.model_dump(mode="python")
            )
            if approval.receipt.authority != expected_authority:
                raise ValueError("Review store changed activation authority.")
        except (TypeError, ValueError):
            raise KnowledgeActivationConflict("operation_mismatch") from None
        self._require_entry_in_scope(approval.entry)

        try:
            durable_activation = await self.store.load_activation_receipt(
                expected_authority.request.operation_id,
                access_scope=copy_knowledge_access_scope(self.access_scope),
            )
            durable_publication = await self.store.load_entry_publication_receipt(
                expected_authority.request.operation_id,
                access_scope=copy_knowledge_access_scope(self.access_scope),
            )
            if durable_activation is None or durable_publication is None:
                raise ValueError("Review activation receipt is missing.")
            expected_approval = _replay_review_approval_from_receipts(
                durable_publication,
                durable_activation,
                authority=expected_authority,
            )
            if expected_approval is None:
                raise ValueError("Review receipts do not bind the requested approval.")
            durable_receipt = copy_knowledge_activation_receipt(
                expected_approval.receipt,
                replayed=False,
            )
            returned_receipt = copy_knowledge_activation_receipt(
                approval.receipt,
                replayed=False,
            )
        except (TypeError, ValueError):
            raise KnowledgeActivationConflict("operation_mismatch") from None
        # Receipts rebuild the entry without its validity, which the store keeps with the
        # revision; the rest of the entry must match exactly.
        if durable_receipt != returned_receipt or knowledge_entry_without_validity(
            expected_approval.entry
        ) != knowledge_entry_without_validity(approval.entry):
            raise KnowledgeActivationConflict("operation_mismatch")
        return approval

    async def reject(
        self,
        entry_id: str,
        *,
        expected_revision: int,
        operation_id: str,
        reviewer_identity: str,
        reviewer_version: str,
        reason: str | None = None,
        annotations: dict[str, object] | None = None,
    ) -> KnowledgeReviewRejection:
        """Archive one exact pending proposal with the reviewer's decision bound to it.

        ``reviewer_identity`` is who decided: a person, or the name of the rule or pass that
        did. The archived successor keeps the entry's content, chunks and evidence, and
        records the reviewer, the reason and the annotations, authenticated by the
        publication receipt ``operation_id`` names. Repeating the same decision under the
        same ``operation_id`` replays it; a different decision under it conflicts. A proposed
        retirement whose entry a keep retired already is refused (``ValueError``).

        A merge that a maintenance proposal asks for is dropped by its maintenance decision,
        whose receipt the answer carries. The entries it would have replaced stay as they are.
        """
        decision = KnowledgeRejectionDecision(
            reviewer_identity=reviewer_identity,
            reviewer_version=reviewer_version,
            reason=reason,
            annotations={} if annotations is None else annotations,
        )
        proposal = await self.get_review_entry(entry_id)
        if proposal is not None and merges_entries(proposal):
            merge = await drop_merge(self, proposal, expected_revision, operation_id, decision)
            if merge is not None:
                return merge
        if proposal is None or not proposes_retirement(proposal):
            return await reject(self, entry_id, expected_revision, operation_id, decision)
        await refuse_drop_of_kept(self, proposal)
        dropped = await reject(self, entry_id, expected_revision, operation_id, decision)
        # No store writes the entry and the proposal in one transaction, so a keep can have
        # retired the entry since it was read: then this drop turned nothing down.
        await refuse_drop_of_kept(self, proposal)
        return dropped

    async def load_review_rejection(
        self,
        entry_id: str,
        *,
        expected_revision: int,
        operation_id: str,
    ) -> KnowledgeReviewRejection | None:
        """Read only rejection annotations authenticated by exact publication evidence."""
        return await load_review_rejection(self, entry_id, expected_revision, operation_id)

    async def archive_reviewed(
        self,
        entry_id: str,
        *,
        expected_revision: int,
        operation_id: str,
        reviewer_identity: str,
        reviewer_version: str,
        reason: str | None = None,
        annotations: dict[str, object] | None = None,
        expected_sha256: str | None = None,
    ) -> KnowledgeReviewRejection:
        """Archive one exact kept (active) revision with the reviewer's decision bound to it.

        The archived successor keeps the entry's content, chunks and evidence, and records
        the reviewer, the reason and the annotations in its metadata, authenticated by the
        publication receipt ``operation_id`` names. Repeating the same decision under the
        same ``operation_id`` replays it; a different decision under it conflicts.

        ``expected_sha256`` (``cayu.knowledge.records.knowledge_revision_sha256``) is the digest
        of the revision that was judged: with it, another entry created since under the same ID
        isn't archived (``KnowledgeRevisionConflict``).
        """
        decision = KnowledgeRejectionDecision(
            reviewer_identity=reviewer_identity,
            reviewer_version=reviewer_version,
            reason=reason,
            annotations={} if annotations is None else annotations,
        )
        return await archive_reviewed(
            self, entry_id, expected_revision, operation_id, decision, expected_sha256
        )

    async def load_review_archive(
        self,
        entry_id: str,
        *,
        expected_revision: int,
        operation_id: str,
    ) -> KnowledgeReviewRejection | None:
        """Read a reviewed archive authenticated by its exact publication evidence."""
        return await load_review_archive(self, entry_id, expected_revision, operation_id)

    async def decide_maintenance(
        self,
        proposal: KnowledgeMaintenanceProposal,
        decision: KnowledgeMaintenanceDecision,
    ) -> KnowledgeMaintenanceDecisionReceipt:
        """Apply one exact multi-entry review through the store transaction."""

        apply = getattr(self.store, "apply_maintenance_decision", None)
        if not callable(apply):
            raise TypeError("store must implement reviewed knowledge maintenance.")
        if type(proposal) is not KnowledgeMaintenanceProposal:
            raise TypeError("proposal must be a KnowledgeMaintenanceProposal.")
        if type(decision) is not KnowledgeMaintenanceDecision:
            raise TypeError("decision must be a KnowledgeMaintenanceDecision.")
        references = [proposal.replacement]
        if decision.kind is KnowledgeMaintenanceDecisionKind.APPROVE:
            references.extend(proposal.sources)
        for reference in references:
            # As a reviewer: a repeated decision finds what the first one archived. The store
            # holds the decision itself to the access scope.
            entry = await self.get_review_entry(reference.entry_id, revision=reference.revision)
            if entry is None:
                await require_maintenance_proposal_not_erased(
                    self.store, proposal.id, access_scope=self.access_scope
                )
                raise KeyError("A reviewed maintenance entry revision is unavailable.")
            self._require_entry_in_scope(entry)
        return await apply(
            proposal,
            decision,
            access_scope=self.access_scope,
        )

    async def _require_pending_entry(
        self,
        entry_id: str,
        *,
        expected_revision: int | None = None,
    ) -> KnowledgeEntry:
        clean_id = require_clean_nonblank(entry_id, "entry_id")
        entry = await self.store.get_entry(clean_id, access_scope=self.access_scope)
        if entry is None:
            raise KeyError(f"Knowledge entry {clean_id!r} does not exist.")
        self._require_entry_in_scope(entry)
        if entry.status is not KnowledgeStatus.PENDING:
            raise ValueError(
                f"Knowledge entry {clean_id!r} is {entry.status.value!r}, not 'pending'."
            )
        if expected_revision is not None and entry.revision != expected_revision:
            raise KnowledgeRevisionConflict(
                entry.id,
                expected_revision=expected_revision,
                actual_revision=entry.revision,
            )
        return entry

    def _may_not_keep(self, entry: KnowledgeEntry) -> tuple[str, ...]:
        """Who proposed ``entry``, and so can't be the one who keeps it."""

        return _review_forbidden_activation_identities(entry)

    def _require_entry_in_scope(self, entry: KnowledgeEntry) -> None:
        if self.namespace is not None and entry.namespace != self.namespace:
            raise PermissionError(
                f"Knowledge entry {entry.id!r} is outside review namespace {self.namespace!r}."
            )
        for key, value in self.labels.items():
            if entry.labels.get(key) != value:
                raise PermissionError(
                    f"Knowledge entry {entry.id!r} is outside review label {key}={value!r}."
                )

    def _scoped_namespace(self, namespace: str | None) -> str | None:
        if namespace is None:
            return self.namespace
        clean_namespace = require_clean_nonblank(namespace, "namespace")
        if self.namespace is not None and clean_namespace != self.namespace:
            raise ValueError(
                f"namespace {clean_namespace!r} conflicts with review namespace {self.namespace!r}."
            )
        return clean_namespace

    def _scoped_labels(self, labels: dict[str, str] | None) -> dict[str, str]:
        scoped = dict(self.labels)
        extra = copy_label_map(labels or {}, "labels")
        for key, value in extra.items():
            if key in scoped and scoped[key] != value:
                raise ValueError(
                    f"label {key}={value!r} conflicts with review label {key}={scoped[key]!r}."
                )
            scoped[key] = value
        return scoped


def _validate_review_store(store: Any) -> None:
    for method_name in _KNOWLEDGE_REVIEW_STORE_METHODS:
        if not callable(getattr(store, method_name, None)):
            raise TypeError("store must implement the knowledge review store methods.")


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise ValueError(f"`{name}` must be an integer.")
    if value <= 0:
        raise ValueError(f"`{name}` must be greater than 0.")
    return value


def _string_list(value: Iterable[str] | None, name: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str | bytes):
        raise ValueError(f"`{name}` must be an iterable of strings.")
    result: list[str] = []
    for index, item in enumerate(value):
        if type(item) is not str:
            raise ValueError(f"`{name}[{index}]` must be a string.")
        result.append(require_clean_nonblank(item, f"{name}[{index}]"))
    return list(dict.fromkeys(result))
