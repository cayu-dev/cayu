"""Backend-independent knowledge store interface and shared access-scope defaults."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, ClassVar

from cayu.knowledge.activation_contracts import (
    KnowledgeActivationAuthority,
    KnowledgeActivationReceipt,
    KnowledgeReviewApproval,
)
from cayu.knowledge.changes import (
    KnowledgeChangeBatch,
    KnowledgeChangeClaim,
    KnowledgeChangeConsumerState,
    KnowledgeErasureFootprint,
    KnowledgeRemoval,
)
from cayu.knowledge.indexing import (
    DEFAULT_KNOWLEDGE_EMBEDDING_WORK_RECORD_LIMIT,
    KnowledgeEmbeddingBackfillResult,
    KnowledgeEmbeddingIdentity,
    KnowledgeEmbeddingProjection,
    KnowledgeEmbeddingProjectionWriteResult,
    KnowledgeIndexReadiness,
    KnowledgeIndexReadinessBatch,
    KnowledgeIndexReadinessUpdate,
)
from cayu.knowledge.maintenance_contracts import (
    KnowledgeMaintenanceDecision,
    KnowledgeMaintenanceDecisionReceipt,
    KnowledgeMaintenanceProposal,
)
from cayu.knowledge.maintenance_erasure import KnowledgeMaintenanceErasure
from cayu.knowledge.note_rules import KnowledgeNoteRules
from cayu.knowledge.publication_contracts import KnowledgePublicationReceipt
from cayu.knowledge.records import (
    DEFAULT_KNOWLEDGE_LIMIT,
    DEFAULT_KNOWLEDGE_MAX_BYTES,
    KnowledgeBasisItem,
    KnowledgeBasisRequirement,
    KnowledgeChunk,
    KnowledgeConfirmation,
    KnowledgeConfirmer,
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeEvidenceResult,
    KnowledgeRevisionRef,
    KnowledgeStatus,
    require_knowledge_basis,
)
from cayu.knowledge.relations import (
    KnowledgeLineageQuery,
    KnowledgeLineageResult,
    KnowledgeRelation,
    KnowledgeRelationPublicationReceipt,
    KnowledgeRelationQuery,
    KnowledgeRelationResult,
)
from cayu.knowledge.scopes import (
    KnowledgeAccessDenied,
    KnowledgeAccessScope,
    _narrowed_scope,
    copy_knowledge_access_scope,
    knowledge_review_scope,
)
from cayu.knowledge.search import (
    KnowledgeListQuery,
    KnowledgeListResult,
    KnowledgeQuery,
    KnowledgeSearchMode,
    KnowledgeSearchResult,
)
from cayu.storage._knowledge_closure import KnowledgeClosureQuery

if TYPE_CHECKING:
    from cayu.knowledge.maintenance_governance import (
        KnowledgeMaintenanceGovernanceAuthority,
        KnowledgeMaintenanceGovernanceReceipt,
    )
    from cayu.knowledge.maintenance_persistence import (
        KnowledgeMaintenanceAcceptedPlan,
        KnowledgeMaintenanceProposalPublication,
        KnowledgeMaintenanceProposalPublicationReceipt,
    )
    from cayu.knowledge.semantic_watch import (
        KnowledgeSemanticWatchAuthority,
        KnowledgeSemanticWatchReceipt,
    )


def _intersect_resource_knowledge_scope(scope):
    from cayu.knowledge.access import intersect_scope

    return intersect_scope(scope)


def _entry_existence_hidden() -> bool:
    """Whether ``entry_exists`` must not answer: inside a member's run."""

    from cayu.resource_access import current_binding

    return current_binding() is not None


async def _entries_one_by_one(
    reader: Any, entry_ids: Sequence[str], **scope: Any
) -> dict[str, KnowledgeEntry]:
    found: dict[str, KnowledgeEntry] = {}
    for entry_id in dict.fromkeys(entry_ids):
        entry = await reader.get_entry(entry_id, **scope)
        if entry is not None:
            found[entry_id] = entry
    return found


async def current_knowledge_entries(
    reader: Any, entry_ids: Sequence[str], **scope: Any
) -> dict[str, KnowledgeEntry]:
    """``KnowledgeStore.get_entries`` of a store or a reader bound to a scope. One that has
    only ``get_entry`` is read one at a time."""

    batched = getattr(reader, "get_entries", None)
    if callable(batched):
        return await batched(entry_ids, **scope)
    return await _entries_one_by_one(reader, entry_ids, **scope)


class KnowledgeStore(ABC):
    """Searchable knowledge contract."""

    #: Whether the bytes of a hard-deleted entry can outlive it outside the store's rows: in
    #: freed space of a database file, or in its log.
    leaves_erased_bytes: ClassVar[bool] = True

    async def inspect_closure_sources(self, query: KnowledgeClosureQuery) -> dict[str, object]:
        """Inventory retained evidence and projections for exact source identities.

        This administrative seam does not expose source payloads, knowledge
        content, metadata, or vectors. Unsupported stores must refuse rather
        than acknowledge an empty inventory.
        """
        raise NotImplementedError("Knowledge store does not support closure source inventory.")

    _default_access_scope: KnowledgeAccessScope | None = None
    _basis_requirement: KnowledgeBasisRequirement | None = None

    @property
    def basis_requirement(self) -> KnowledgeBasisRequirement | None:
        """The application's rule that entries say what they rest on, if it set one."""

        return self._basis_requirement

    def _set_basis_requirement(self, requirement: KnowledgeBasisRequirement | None) -> None:
        if requirement is not None and type(requirement) is not KnowledgeBasisRequirement:
            raise TypeError("basis_requirement must be a KnowledgeBasisRequirement or None.")
        self._basis_requirement = requirement

    def _require_basis(self, entry: KnowledgeEntry, previous: KnowledgeEntry | None = None) -> None:
        """Refuse writing ``entry`` over ``previous`` when the basis requirement says so.

        Stores call it where a revision starts an entry and where one replaces another,
        so every write path (the model's notes, the indexer, the server's routes, a
        direct write) answers to the one rule."""

        require_knowledge_basis(self._basis_requirement, entry, previous=previous)

    #: Whether ``publish_entry_revision`` checks ``note_rules`` in the transaction that
    #: writes. A caller with rules writes nothing through a store that doesn't say so. A
    #: subclass that overrides ``publish_entry_revision`` says so again itself: the value it
    #: inherits is about the method it replaced.
    enforces_note_rules: ClassVar[bool] = False

    async def _note_rules_scope(
        self, access_scope: KnowledgeAccessScope | None
    ) -> KnowledgeAccessScope:
        """What the caller of a write may read, which its note is measured against: the
        scope a read with ``access_scope`` gets here, wider than what it may change."""

        from cayu.knowledge.access import resolve_read_scope

        scope = await resolve_read_scope(self._presented_access_scope(access_scope))
        if scope is None:
            raise KnowledgeAccessDenied("publish_entry_revision")
        return scope

    async def read_store_identity(self) -> str:
        """This store's identity: 32 lowercase hex digits, chosen once when its storage was
        created.

        A durable store keeps it in its database, so another process that opens the same
        database reads the same identity, a restart reads it again, and a different
        database has another. The knowledge store and the session store over one
        database share it. A copy of the database, or one restored from a backup, keeps
        the identity it had when it was copied. A ``knowledge.lookup`` names the store it
        read by it (``store_id``), so a reader can tell which store a revision came from.
        """
        raise NotImplementedError("This KnowledgeStore has no store identity.")

    def bound_access_scope(self) -> KnowledgeAccessScope | None:
        """Return the explicitly bound single-principal scope, if configured."""

        if self._default_access_scope is None:
            return None
        return copy_knowledge_access_scope(self._default_access_scope)

    def _operation_access_scope(
        self,
        access_scope: KnowledgeAccessScope | None,
    ) -> KnowledgeAccessScope:
        default_scope = self._default_access_scope
        if access_scope is None:
            if default_scope is None:
                raise TypeError(
                    "knowledge operation requires `access_scope`: pass "
                    "access_scope=KnowledgeAccessScope(...) to this call, or construct the "
                    "store with access_scope=... to bind one for every call."
                )
            return _intersect_resource_knowledge_scope(copy_knowledge_access_scope(default_scope))
        explicit_scope = copy_knowledge_access_scope(access_scope)
        if default_scope is not None and explicit_scope != default_scope:
            raise KnowledgeAccessDenied("access_scope_override")
        return _intersect_resource_knowledge_scope(explicit_scope)

    def _expiry_access_scope(
        self,
        access_scope: KnowledgeAccessScope | None,
        *,
        admit_expired: bool,
    ) -> KnowledgeAccessScope:
        """The scope ``prune_expired`` selects through.

        It is the operation scope. With ``admit_expired`` it also admits the expired
        entries that scope hides from reads, and nothing else: namespaces, labels,
        visibility, sources and statuses stay the operation scope's. That is a host's
        maintenance act, so inside an agent run it is refused.
        """

        if admit_expired:
            from cayu.resource_access import _active

            if _active.get() is not None:
                raise KnowledgeAccessDenied(
                    "prune_expired",
                    reason="admit_expired is for host maintenance, not agent runs.",
                )
        scope = self._operation_access_scope(access_scope)
        if not admit_expired or scope.include_expired:
            return scope
        return scope.model_copy(update={"include_expired": True})

    def _erasure_access_scope(
        self,
        access_scope: KnowledgeAccessScope | None,
        *,
        every_status: bool,
        namespace: str | None = None,
        labels: Mapping[str, str] | None = None,
    ) -> KnowledgeAccessScope:
        """The scope an erasure and what is read around it take (``delete_entry``)."""

        scope = _narrowed_scope(self._operation_access_scope(access_scope), namespace, labels)
        if not every_status:
            return scope
        from cayu.resource_access import _active

        if _active.get() is not None:
            raise KnowledgeAccessDenied(
                "delete_entry", reason="every_status is for host maintenance, not agent runs."
            )
        return scope.model_copy(
            update={"include_expired": True, "allowed_statuses": list(KnowledgeStatus)}
        )

    def _presented_access_scope(
        self,
        access_scope: KnowledgeAccessScope | None,
    ) -> KnowledgeAccessScope:
        """The scope the caller presented, before resource access narrows it.

        Activation authority binds this scope, the one its caller saw; the narrowed scope from
        ``_operation_access_scope`` still decides what the operation may touch. Call it only
        after ``_operation_access_scope`` accepted ``access_scope``.
        """

        scope = self._default_access_scope if access_scope is None else access_scope
        if scope is None:
            raise TypeError("knowledge operation requires `access_scope`.")
        return copy_knowledge_access_scope(scope)

    def _review_read_access_scope(
        self,
        access_scope: KnowledgeAccessScope | None,
    ) -> KnowledgeAccessScope:
        """The scope of a review read: one entry, its chunks, evidence or publication
        receipts, or a listing.
        An activation receipt read by its operation is one as well.

        A bound store also takes the review scope of its bound scope
        (``knowledge_review_scope``) here, so a reviewer can read back the archived
        entries the bound scope may archive. Search, recall, change feeds and every
        write still take the bound scope alone.
        """

        default_scope = self._default_access_scope
        if access_scope is not None and default_scope is not None:
            review_scope = knowledge_review_scope(default_scope)
            if copy_knowledge_access_scope(access_scope) == review_scope:
                return _intersect_resource_knowledge_scope(review_scope)
        return self._operation_access_scope(access_scope)

    def supported_search_modes(self) -> tuple[KnowledgeSearchMode, ...]:
        """Return search modes this store can execute directly."""

        return (KnowledgeSearchMode.AUTO, KnowledgeSearchMode.KEYWORD)

    @abstractmethod
    async def create_entry(
        self,
        entry: KnowledgeEntry,
        chunks: list[KnowledgeChunk] | None = None,
        *,
        evidence: list[KnowledgeEvidence] | None = None,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeEntry:
        """Create revision 1 of a previously unoccupied logical entry id."""

    @abstractmethod
    async def append_entry_revision(
        self,
        entry: KnowledgeEntry,
        chunks: list[KnowledgeChunk] | None = None,
        *,
        expected_revision: int,
        expected_sha256: str | None = None,
        evidence: list[KnowledgeEvidence] | None = None,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeEntry:
        """Append exactly one revision using compare-and-swap.

        ``expected_sha256`` (:func:`cayu.knowledge.records.knowledge_revision_sha256`) says
        which entry ``expected_revision`` is of, since an ID that was deleted for good can be
        used again. When the current revision has another digest, the write is refused with
        ``KnowledgeRevisionConflict`` (``recreated``), in the transaction that writes.
        """

    @abstractmethod
    async def get_entry(
        self,
        entry_id: str,
        *,
        revision: int | None = None,
        max_bytes: int | None = None,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeEntry | None:
        """Load one revision, optionally refusing its content before copying it."""

    async def get_entries(
        self,
        entry_ids: Sequence[str],
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> dict[str, KnowledgeEntry]:
        """The current revisions of ``entry_ids``, by ID, each read as ``get_entry`` reads it.

        One that doesn't exist or is out of scope is left out. This default reads them one at
        a time; a native store answers in a bounded number of reads.
        """

        return await _entries_one_by_one(self, entry_ids, access_scope=access_scope)

    async def load_revision_before_proposal(
        self,
        proposal: KnowledgeEntry,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeEntry | None:
        """The newest revision before ``proposal`` that wasn't pending: what the entry was
        when this proposal of it began, however often the proposal changed since.

        None when every earlier revision was pending, or it is out of scope. Read as
        ``get_entry`` reads an exact revision. Unsupported stores raise NotImplementedError.
        """

        raise NotImplementedError("This KnowledgeStore does not look up a proposal's origin.")

    async def search_revisions(
        self,
        query: KnowledgeQuery,
        revision_refs: Sequence[KnowledgeRevisionRef],
        *,
        knowledge_sequence: int | None = None,
        index_readiness_sequence: int | None = None,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeSearchResult:
        """Search referenced current revisions, optionally at one captured frontier.

        This narrow operation exists for delta retrieval. Implementations must apply
        revision eligibility before ranking; searching globally and filtering the
        returned top-k candidates is not conformant. When frontier sequences are
        supplied, both must be supplied and neither authoritative materialization nor
        semantic readiness may cross them.
        """

        raise NotImplementedError("This KnowledgeStore does not support exact-revision search.")

    async def search_at_frontier(
        self,
        query: KnowledgeQuery,
        *,
        knowledge_sequence: int,
        index_readiness_sequence: int,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeSearchResult:
        """Search current records whose authoritative inputs existed at a captured frontier.

        This narrow operation exists for full-index checkpoint recall. Implementations must
        exclude current revisions materialized after ``knowledge_sequence`` and semantic
        readiness published after ``index_readiness_sequence``. Falling back to an ordinary
        current search is not conformant because it can cross the captured processing frontier.
        """

        raise NotImplementedError("This KnowledgeStore does not support frontier-bounded search.")

    async def _inspect_lineage_at_change_sequence(
        self,
        query: KnowledgeLineageQuery,
        *,
        through_sequence: int,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeLineageResult | None:
        """Inspect lineage without crossing one captured knowledge-change sequence."""

        raise NotImplementedError(
            "This KnowledgeStore does not support frontier-bounded lineage inspection."
        )

    @abstractmethod
    async def transition_entry_status(
        self,
        entry_id: str,
        *,
        expected_revision: int,
        access_scope: KnowledgeAccessScope | None = None,
        from_status: KnowledgeStatus,
        to_status: KnowledgeStatus,
        expected_namespace: str | None = None,
        expected_labels: dict[str, str] | None = None,
    ) -> KnowledgeEntry:
        """Append one lifecycle-only revision using compare-and-swap."""

    @abstractmethod
    async def delete_entry(
        self,
        entry_id: str,
        *,
        expected_revision: int,
        access_scope: KnowledgeAccessScope | None = None,
        hard: bool = False,
        erased_by: str | None = None,
        reason: str | None = None,
        merge_index: bool = True,
        every_status: bool = False,
        expected_sha256: str | None = None,
        namespace: str | None = None,
        labels: Mapping[str, str] | None = None,
    ) -> KnowledgeEntry | None:
        """Append a tombstone by default, or physically erase after a CAS check.

        Hard deletion also erases governed activation history retained after
        expiration pruning. In that case the canonical entry is already absent,
        so a successful, idempotent audit purge returns ``None``.

        A maintenance proposal, its plan, its governance route and its decision repeat the
        text of the replacement they are about, so hard deletion of the replacement erases
        them with it, whether it was decided or not. ``read_maintenance_erasures`` says that
        it existed, and a retry of it is refused with ``proposal_erased``. What an approval
        did to the sources stays. A decided proposal can outlive a replacement that was
        pruned as expired; hard deletion of the revision that was pruned erases it too, for
        a scope that sees both the proposal and that revision.

        ``erased_by`` and ``reason``, allowed with ``hard`` only, are kept for
        ``read_removals``; the change feed doesn't carry them. Flags about the entry are in
        the notice store: ``cayu.knowledge.erasure.erase_knowledge_entry`` erases both.

        On SQLite a hard deletion also overwrites the text in the file and merges the
        full-text index, which would otherwise keep it. The merge rewrites the index while
        other writers wait, seconds for a large one. When erasing several entries, pass
        ``merge_index=False`` for all but the last: that merge covers them all, and until
        then the index still holds their text. Other stores have nothing to merge.

        ``every_status``, allowed with ``hard`` only, also admits an entry the scope hides
        because it is archived, pending, deleted or expired, and nothing else: namespaces,
        labels, visibility and sources stay the scope's. That is a host's act, so inside an
        agent run it is refused.

        ``namespace`` and ``labels``, allowed with ``hard`` only, limit the scope further, for
        a caller that looks at less than its scope sees. The entry must be in them, or for one
        that is gone, the latest that was removed under the ID; otherwise nothing is erased and
        ``KnowledgeAccessDenied`` is raised. The scope decides the same way, in the
        transaction that deletes.

        ``expected_sha256`` (:func:`cayu.knowledge.records.knowledge_revision_sha256`) says
        which entry ``expected_revision`` is of, since an ID that was erased can be used
        again. An entry with another digest stays, and ``KnowledgeRevisionConflict``
        (``recreated``) is raised, in the transaction that deletes. For an entry that is
        gone it is ``gone-`` and that removal's sequence
        (``KnowledgeErasurePreview.sha256``), and a later removal under the ID is refused the
        same way. A revision's digest finishes an erasure of an entry that is gone since, but
        erases no activation history or proposal that a prune left: nobody was shown that.
        """

    async def read_erasure_footprint(
        self,
        entry_id: str,
        *,
        access_scope: KnowledgeAccessScope | None = None,
        every_status: bool = False,
        namespace: str | None = None,
        labels: Mapping[str, str] | None = None,
    ) -> KnowledgeErasureFootprint | None:
        """What erasing the entry would remove and which records may quote it. For an entry
        that is gone, what is left; ``None`` when the scope sees no such entry or removal.
        ``read_proposals_to_erase`` says which maintenance proposals go with it.

        ``every_status``, ``namespace`` and ``labels`` are ``delete_entry``'s, and limit the
        other entries and proposals that are named too.
        """

        raise NotImplementedError("This KnowledgeStore does not say what an erasure removes.")

    async def read_proposals_to_erase(
        self,
        entry_id: str,
        *,
        access_scope: KnowledgeAccessScope | None = None,
        every_status: bool = False,
        namespace: str | None = None,
        labels: Mapping[str, str] | None = None,
    ) -> list[KnowledgeMaintenanceErasure]:
        """What would be kept of the maintenance proposals that go when ``entry_id`` is
        erased, because it is their replacement: also of one that outlived a pruned entry.

        Changes nothing; ``erased_at`` is the time of this call. A proposal whose sources
        the scope can't see goes with the entry too, and isn't listed. For an entry that is
        gone, one that keeps the erasure from being finished raises ``KnowledgeAccessDenied``.
        ``every_status``, ``namespace`` and ``labels`` are ``delete_entry``'s.
        """

        raise NotImplementedError(
            "This KnowledgeStore does not support reviewed knowledge maintenance."
        )

    async def read_removals(
        self,
        entry_id: str,
        *,
        access_scope: KnowledgeAccessScope | None = None,
        every_status: bool = False,
        namespace: str | None = None,
        labels: Mapping[str, str] | None = None,
    ) -> list[KnowledgeRemoval]:
        """When the entry was hard deleted or pruned as expired, oldest first, with who
        erased it and why. An id can be used again, so there may be several.

        ``access_scope`` sees the removals its change feed shows. The feed leaves out who and
        why, so a caller that shows these to people decides who may read them.
        ``every_status`` is ``delete_entry``'s. ``namespace`` and ``labels`` leave out the
        removals of entries that weren't in them, for a caller that looks at less than its
        scope sees.
        """

        raise NotImplementedError("This KnowledgeStore does not record removals.")

    async def publish_entry_revision(
        self,
        entry: KnowledgeEntry,
        chunks: list[KnowledgeChunk],
        *,
        evidence: list[KnowledgeEvidence] | None = None,
        access_scope: KnowledgeAccessScope | None = None,
        operation_id: str,
        expected_revision: int | None = None,
        expected_sha256: str | None = None,
        activation_authority: KnowledgeActivationAuthority | None = None,
        note_rules: KnowledgeNoteRules | None = None,
    ) -> KnowledgePublicationReceipt:
        """Publish one create/append exactly once with immutable replay evidence.

        Implementations commit the revision, chunks, evidence, current pointer,
        metadata-only change, and receipt atomically. ``expected_revision=None``
        creates revision 1; a positive value appends exactly its successor.
        Use :func:`prepare_knowledge_publication` to copy and bind the canonical
        authority tuple before entering the store transaction.

        ``expected_sha256`` is as for :meth:`append_entry_revision`. It isn't part of what a
        receipt binds, so a replay is never refused by it.

        ``note_rules`` refuses the revision with ``KnowledgeNoteRefused``
        (``cayu.knowledge.note_rules``). A store that sets ``enforces_note_rules`` checks
        them in the same transaction, once it knows that ``operation_id`` has no receipt
        and ``expected_revision`` is current, so a replay is never refused. Two writers
        whose notes one rule groups together must not both read before either commits.
        """

        raise NotImplementedError(
            "This KnowledgeStore does not support owned revision publication."
        )

    async def approve_pending_entry(
        self,
        authority: KnowledgeActivationAuthority,
        *,
        access_scope: KnowledgeAccessScope | None = None,
        expected_namespace: str | None = None,
        expected_labels: dict[str, str] | None = None,
    ) -> KnowledgeReviewApproval:
        """Atomically append one active successor under explicit reviewed authority."""

        raise NotImplementedError(
            "This KnowledgeStore does not support attributed knowledge review approval."
        )

    async def load_entry_activation_receipt(
        self,
        entry_id: str,
        *,
        revision: int,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeActivationReceipt | None:
        """Read exact revision attribution under the existing receipt access policy.

        None means no accessible activation receipt; unsupported stores must raise
        NotImplementedError so callers can distinguish unavailable attribution.
        This read never treats caller metadata as activation evidence.
        """
        raise NotImplementedError("This KnowledgeStore cannot discover activation attribution.")

    async def load_entry_activation_receipts(
        self,
        revisions: Sequence[tuple[str, int]],
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> dict[tuple[str, int], KnowledgeActivationReceipt | None]:
        """Read the attribution of several exact revisions, keyed by ``(entry_id, revision)``.

        Each value is what ``load_entry_activation_receipt`` returns for that
        revision, under the same access policy and errors. This default reads them
        one at a time; a native store may answer a whole page in a bounded number
        of reads.
        """
        receipts: dict[tuple[str, int], KnowledgeActivationReceipt | None] = {}
        for entry_id, revision in revisions:
            if (entry_id, revision) not in receipts:
                receipts[(entry_id, revision)] = await self.load_entry_activation_receipt(
                    entry_id, revision=revision, access_scope=access_scope
                )
        return receipts

    async def load_activation_receipt(
        self,
        operation_id: str,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeActivationReceipt | None:
        """Load immutable activation attribution for one exact operation.

        A review read (``_review_read_access_scope``): a bound store also takes its bound
        scope's review scope, so the receipt of an entry archived since can be read back.
        """

        raise NotImplementedError(
            "This KnowledgeStore does not support knowledge activation receipts."
        )

    async def load_entry_publication_receipt(
        self,
        operation_id: str,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgePublicationReceipt | None:
        """Load immutable publication evidence for one operation id."""

        raise NotImplementedError(
            "This KnowledgeStore does not support knowledge publication receipts."
        )

    async def load_entry_revision_publication_receipt(
        self,
        entry: KnowledgeEntry,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgePublicationReceipt | None:
        """The publication receipt of the operation that published exactly ``entry``: its
        id and revision, and its created and updated times, which tell apart an entry id
        reused after a hard delete. Under ``load_entry_publication_receipt``'s access policy.

        None when no publication wrote that revision (a status transition or an append
        did), it is out of scope, or the receipts can't tell which one did. Unsupported
        stores raise NotImplementedError.
        """

        raise NotImplementedError(
            "This KnowledgeStore does not support knowledge publication receipts."
        )

    async def publish_relations(
        self,
        relations: list[KnowledgeRelation],
        *,
        operation_id: str,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeRelationPublicationReceipt:
        """Atomically publish one bounded immutable relation batch exactly once."""

        raise NotImplementedError(
            "This KnowledgeStore does not support revision-bound knowledge relations."
        )

    async def load_relation_publication_receipt(
        self,
        operation_id: str,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeRelationPublicationReceipt | None:
        """Load immutable replay evidence for one relation publication."""

        raise NotImplementedError(
            "This KnowledgeStore does not support knowledge relation receipts."
        )

    async def read_relations(
        self,
        query: KnowledgeRelationQuery,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeRelationResult | None:
        """Read one bounded page around an exact authorized revision."""

        raise NotImplementedError(
            "This KnowledgeStore does not support revision-bound knowledge relations."
        )

    async def inspect_lineage(
        self,
        query: KnowledgeLineageQuery,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeLineageResult | None:
        """Inspect safe lineage around one exact authorized revision."""

        raise NotImplementedError(
            "This KnowledgeStore does not support knowledge lineage inspection."
        )

    async def publish_maintenance_proposal(
        self,
        entry: KnowledgeEntry,
        chunks: list[KnowledgeChunk],
        *,
        evidence: list[KnowledgeEvidence],
        proposal: KnowledgeMaintenanceProposal,
        accepted_plan: KnowledgeMaintenanceAcceptedPlan,
        operation_id: str,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeMaintenanceProposalPublicationReceipt:
        """Atomically persist one accepted plan as a pending review artifact."""

        raise NotImplementedError(
            "This KnowledgeStore does not support maintenance proposal publication."
        )

    async def load_maintenance_proposal_publication(
        self,
        proposal_id: str,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeMaintenanceProposalPublication | None:
        """Load one exact pending or decided maintenance proposal artifact."""

        raise NotImplementedError(
            "This KnowledgeStore does not support maintenance proposal publication."
        )

    async def apply_maintenance_decision(
        self,
        proposal: KnowledgeMaintenanceProposal,
        decision: KnowledgeMaintenanceDecision,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeMaintenanceDecisionReceipt:
        """Apply one exact reviewed maintenance decision atomically."""

        raise NotImplementedError(
            "This KnowledgeStore does not support reviewed knowledge maintenance."
        )

    async def record_maintenance_governance_route(
        self,
        authority: KnowledgeMaintenanceGovernanceAuthority,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeMaintenanceGovernanceReceipt:
        """Atomically retain route-to-review authority without lifecycle changes."""

        raise NotImplementedError(
            "This KnowledgeStore does not support maintenance governance routing."
        )

    async def load_maintenance_governance_route(
        self,
        operation_id: str,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeMaintenanceGovernanceReceipt | None:
        """Load immutable route-to-review attribution in scope."""

        raise NotImplementedError(
            "This KnowledgeStore does not support maintenance governance routing."
        )

    async def record_semantic_watch_outcome(
        self,
        authority: KnowledgeSemanticWatchAuthority,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeSemanticWatchReceipt:
        """Atomically retain one exact policy-governed semantic-watch outcome."""

        raise NotImplementedError("This KnowledgeStore does not support semantic-watch outcomes.")

    async def load_semantic_watch_receipt(
        self,
        operation_id: str,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeSemanticWatchReceipt | None:
        """Load immutable semantic-watch attribution for one scoped operation."""

        raise NotImplementedError("This KnowledgeStore does not support semantic-watch outcomes.")

    async def load_maintenance_proposal(
        self,
        proposal_id: str,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeMaintenanceProposal | None:
        """Load one durably published or decided maintenance proposal in scope."""

        raise NotImplementedError(
            "This KnowledgeStore does not support reviewed knowledge maintenance."
        )

    async def load_maintenance_decision(
        self,
        operation_id: str,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeMaintenanceDecision | None:
        """Load one durable maintenance decision in scope."""

        raise NotImplementedError(
            "This KnowledgeStore does not support reviewed knowledge maintenance."
        )

    async def load_maintenance_decision_receipt(
        self,
        operation_id: str,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeMaintenanceDecisionReceipt | None:
        """Load immutable maintenance application evidence in scope."""

        raise NotImplementedError(
            "This KnowledgeStore does not support reviewed knowledge maintenance."
        )

    async def read_maintenance_erasures(
        self,
        *,
        entry_id: str | None = None,
        proposal_id: str | None = None,
        access_scope: KnowledgeAccessScope | None = None,
        every_status: bool = False,
        namespace: str | None = None,
        labels: Mapping[str, str] | None = None,
    ) -> list[KnowledgeMaintenanceErasure]:
        """What is kept of the maintenance proposals that were erased with their
        replacement ``entry_id``, or of the one that was ``proposal_id``, oldest first.

        ``access_scope`` sees those whose replacement and sources it could see.
        ``every_status``, ``namespace`` and ``labels`` are ``delete_entry``'s.
        """

        raise NotImplementedError(
            "This KnowledgeStore does not support reviewed knowledge maintenance."
        )

    @abstractmethod
    async def read_evidence(
        self,
        entry_id: str,
        *,
        revision: int | None = None,
        access_scope: KnowledgeAccessScope | None = None,
        max_records: int = DEFAULT_KNOWLEDGE_LIMIT,
        max_bytes: int = DEFAULT_KNOWLEDGE_MAX_BYTES,
    ) -> KnowledgeEvidenceResult | None:
        """Read evidence for the current or one exact authorized revision."""

    async def confirm_entry(
        self,
        entry_id: str,
        *,
        expected_revision: int,
        confirmed_at: datetime | None = None,
        basis: Sequence[KnowledgeBasisItem] | None = None,
        access_scope: KnowledgeAccessScope | None = None,
        confirmed_by: KnowledgeConfirmer | None = None,
    ) -> KnowledgeConfirmation:
        """Record that the current revision still holds, without writing a revision.

        ``expected_revision`` must be the current revision (compare-and-swap), and the
        entry active or pending. ``confirmed_at`` defaults to the store's clock. ``basis``
        refreshes fingerprints and observed times of items the revision already rests
        on, by ``kind`` and ``reference``; the rest keep their last confirmed values.
        The confirmation replaces the revision's previous one.
        ``confirmed_by`` records who or what confirmed it, with the time; a confirmation
        older than the one it meets keeps that one's time and confirmer.
        """

        raise NotImplementedError("This KnowledgeStore does not record confirmations.")

    async def _entry_exists_for_maintenance(self, entry_id: str) -> bool | None:
        """For knowledge maintenance only: whether any entry has ``entry_id``, in any scope
        and status; ``None`` when the store can't say, and always inside a member's run.

        It ignores access scopes on purpose, so it is not part of the store's public
        surface and no scoped handle offers it. A flag pass uses it to tell an entry that
        is gone (erased, hard deleted or pruned) from one outside its scope, and resolves
        flags only on the former. An id erased and then reused by a new entry exists
        again, so flags on the erased entry's revisions stay until a person settles them.
        """

        return None

    async def read_confirmation(
        self,
        entry_id: str,
        *,
        revision: int | None = None,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeConfirmation | None:
        """The latest confirmation of the current or one exact authorized revision.

        ``None`` when the revision was never confirmed, isn't visible, or the store
        doesn't record confirmations.
        """

        return None

    async def record_check_renewals(
        self,
        entry_id: str,
        *,
        expected_revision: int,
        renewed: Mapping[str, datetime],
        access_scope: KnowledgeAccessScope | None = None,
    ) -> dict[str, datetime]:
        """Record, by check id, when registered checks found the current revision still
        correct on their own, and return all of them for it.

        A renewal is not a confirmation: it never sets or moves the revision's
        confirmation, so ``last_confirmed_at`` and what the model is told come only from
        a real one. They merge with the ones recorded, the later time winning for each
        check, the newest ``MAX_CONFIRMATION_RENEWALS`` kept. ``expected_revision`` and
        the entry's status are checked as ``confirm_entry`` checks them.
        """

        raise NotImplementedError("This KnowledgeStore does not record check renewals.")

    async def read_check_renewals(
        self,
        entry_id: str,
        *,
        revision: int | None = None,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> dict[str, datetime]:
        """The check renewals of the current or one exact authorized revision; empty when
        there are none, it isn't visible, or the store doesn't record them."""

        return {}

    @abstractmethod
    async def read_chunks(
        self,
        entry_id: str,
        *,
        revision: int | None = None,
        access_scope: KnowledgeAccessScope | None = None,
        chunk_index: int | None = None,
        around: int = 0,
        max_chunks: int = DEFAULT_KNOWLEDGE_LIMIT,
        max_bytes: int = DEFAULT_KNOWLEDGE_MAX_BYTES,
    ) -> list[KnowledgeChunk]:
        """Read bounded chunks for the current or one exact historical revision."""

    @abstractmethod
    async def search(
        self,
        query: KnowledgeQuery,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeSearchResult:
        """Search knowledge and return a bounded result envelope."""

    @abstractmethod
    async def list_entries(
        self,
        query: KnowledgeListQuery,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeListResult:
        """List entries/facets for discovery without requiring a lexical search term."""

    async def newest_change_sequence(self) -> int:
        """A sequence that grows whenever a change this store can read is committed.

        A cheap check that something may have changed, never what: the built-in stores
        answer their change log's newest sequence, whatever scope wrote it, in one indexed
        read. This default reads the newest change under the store's scope.
        """
        return (await self.read_changes(limit=1)).high_water_sequence

    @abstractmethod
    async def read_changes(
        self,
        *,
        after_sequence: int = 0,
        limit: int = DEFAULT_KNOWLEDGE_LIMIT,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeChangeBatch:
        """Read one bounded ordered page of accessible canonical changes."""

    @abstractmethod
    async def initialize_change_consumer(
        self,
        consumer_id: str,
        *,
        baseline_sequence: int,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeChangeConsumerState:
        """Bind a consumer and its cursor to a captured full-scan high-water mark."""

    @abstractmethod
    async def claim_change(
        self,
        consumer_id: str,
        worker_id: str,
        *,
        lease_seconds: float = 300.0,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeChangeClaim | None:
        """Lease the consumer's next accessible change with at-least-once semantics."""

    @abstractmethod
    async def acknowledge_change(
        self,
        claim: KnowledgeChangeClaim,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeChangeConsumerState:
        """Fenced acknowledgement that advances one consumer cursor."""

    @abstractmethod
    async def release_change(
        self,
        claim: KnowledgeChangeClaim,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeChangeConsumerState:
        """Release a live claim without advancing its consumer cursor."""

    @abstractmethod
    async def load_change_consumer_state(
        self,
        consumer_id: str,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeChangeConsumerState | None:
        """Load one scope-bound consumer cursor and lease state."""

    async def publish_index_readiness(
        self,
        update: KnowledgeIndexReadinessUpdate,
        *,
        expected_sequence: int | None,
        operation_id: str,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeIndexReadiness:
        """Publish one fenced derived-index state transition.

        This hook is intentionally optional so lexical-only custom stores do not
        have to pretend they own derived indexes. Implementations that advertise
        semantic retrieval must provide equivalent durable semantics.
        """

        raise NotImplementedError(
            "This KnowledgeStore does not support index readiness publication."
        )

    async def load_index_readiness(
        self,
        identity: KnowledgeEmbeddingIdentity,
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeIndexReadiness | None:
        """Load the latest accessible readiness for one exact identity."""

        raise NotImplementedError("This KnowledgeStore does not support index readiness reads.")

    async def store_embedding_projections(
        self,
        projections: list[KnowledgeEmbeddingProjection],
        *,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeEmbeddingProjectionWriteResult:
        """Persist already-computed vectors for exact current pending attempts.

        Stale, superseded, and unauthorized projections are omitted from the
        returned accepted identities. Readiness remains a separate fenced
        publication step so a vector cannot become searchable prematurely.
        """

        raise NotImplementedError(
            "This KnowledgeStore does not support embedding projection persistence."
        )

    async def backfill_embeddings(
        self,
        query: KnowledgeListQuery | None = None,
        *,
        access_scope: KnowledgeAccessScope | None = None,
        limit: int = DEFAULT_KNOWLEDGE_EMBEDDING_WORK_RECORD_LIMIT,
        refresh_existing: bool = False,
        cursor: str | None = None,
    ) -> KnowledgeEmbeddingBackfillResult:
        """Repair one bounded page of current embedding projections.

        Pass the previous result's ``next_cursor`` to continue the exact same
        query, scope, projection configuration, and refresh mode.
        """

        raise NotImplementedError("This KnowledgeStore does not support embedding backfill.")

    async def read_index_readiness(
        self,
        *,
        after_sequence: int = 0,
        limit: int = DEFAULT_KNOWLEDGE_LIMIT,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> KnowledgeIndexReadinessBatch:
        """Read accessible readiness events through a captured high-water mark."""

        raise NotImplementedError("This KnowledgeStore does not support index readiness reads.")

    async def prune_expired(
        self,
        *,
        access_scope: KnowledgeAccessScope | None = None,
        now: datetime | None = None,
        dry_run: bool = False,
        admit_expired: bool = False,
    ) -> int:
        """Hard-delete entries whose ``expires_at`` is at or before ``now`` (default: current UTC).

        Returns the count removed. Read-time expiry filtering only *hides* expired entries;
        this reclaims their storage. Hosts call it on a schedule or opportunistically.
        ``now`` is injectable for deterministic tests. With ``dry_run`` nothing changes and
        the count is how many entries a prune with the same scope and ``now`` would remove.
        The scope selects as it does for reads, so a scope without ``include_expired``
        prunes nothing. A host's maintenance (storage retention, the server's prune route)
        passes ``admit_expired`` to prune through such a scope with only its expired
        entries admitted; agent runs can't.

        Default raises ``NotImplementedError`` so out-of-tree stores keep working.
        """
        raise NotImplementedError("This KnowledgeStore does not support prune_expired.")
