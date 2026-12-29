from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any, Literal, cast
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

from cayu._exception_groups import exception_group_children
from cayu._validation import (
    canonical_durable_json_bytes,
    copy_json_value,
    copy_label_map,
    parse_iso_time,
    require_clean_nonblank,
    require_durable_clean_nonblank,
    require_finite,
    require_nonblank,
    require_unicode_scalar_text,
)
from cayu.knowledge._evidence_view import ALL_EVIDENCE, visible_evidence
from cayu.knowledge._publication import (
    KnowledgePublicationCapacityExhausted,
    KnowledgePublicationOperationConflict,
    KnowledgePublicationOwnerClosed,
    KnowledgePublicationScope,
    RetainedKnowledgePublicationOwner,
)
from cayu.knowledge._revision_rules import _complete_revision_material
from cayu.knowledge.access import (
    KNOWLEDGE_NOT_ADMITTED_MESSAGE,
    knowledge_not_admitted,
    running_agent_knowledge_lineage,
)
from cayu.knowledge.activation_contracts import (
    MAX_KNOWLEDGE_ACTIVATION_CHUNKS,
    MAX_KNOWLEDGE_ACTIVATION_EVIDENCE_RECORDS,
    MAX_KNOWLEDGE_ACTIVATION_REQUEST_BYTES,
    KnowledgeActivationAuthority,
    KnowledgeActivationDisposition,
    KnowledgeActivationReceipt,
    KnowledgeActivationSource,
    KnowledgeGovernanceConfig,
    KnowledgeGovernanceMode,
    copy_knowledge_activation_authority,
    copy_knowledge_activation_receipt,
    prepare_knowledge_activation_request,
)
from cayu.knowledge.at_use import (
    # Re-exported: the note's wording is shared with automatic recall.
    KNOWLEDGE_FLAG_NOTE as KNOWLEDGE_FLAG_NOTE,
)
from cayu.knowledge.at_use import (
    # Re-exported: every path that marks an entry not recheckable says it this way.
    KNOWLEDGE_UNRECHECKABLE_NOTE as KNOWLEDGE_UNRECHECKABLE_NOTE,
)
from cayu.knowledge.at_use import (
    KnowledgeUseNotes,
    _withholding_hidden_check_proposals,
    _withholding_unverified_read,
    current_knowledge_flag_store,
    knowledge_flag_lines,
    knowledge_use_notes,
)
from cayu.knowledge.base import KnowledgeStore, current_knowledge_entries
from cayu.knowledge.checks import KnowledgeCheckSubject, current_knowledge_checks
from cayu.knowledge.corroboration import (
    MAX_KNOWLEDGE_CORROBORATION_REASON_CHARS,
    MAX_KNOWLEDGE_CORROBORATIONS,
    KnowledgeCorroboration,
    corroborated_knowledge_revision,
    knowledge_corroborations,
    knowledge_entry_has_source_session,
    knowledge_source_count,
)
from cayu.knowledge.evidence_confidence import (
    EvidenceConfidence,
    requested_confidence,
    unit_confidence,
)
from cayu.knowledge.flags import KnowledgeFlag
from cayu.knowledge.governance import (
    REVIEWED_ROUTING_POLICY_IDENTITY,
    REVIEWED_ROUTING_POLICY_VERSION,
    KnowledgeActivationPolicy,
    KnowledgeActivationPolicyError,
    decide_knowledge_activation,
)
from cayu.knowledge.maintenance_contracts import KnowledgeMaintenanceConflict
from cayu.knowledge.note_rules import (
    KnowledgeNoteRefused,
    KnowledgeNoteRules,
    PendingNoteCap,
    SimilarNoteRule,
)
from cayu.knowledge.publication_contracts import (
    KnowledgePublicationConflict,
    KnowledgePublicationReceipt,
    copy_knowledge_publication_receipt,
    prepare_knowledge_publication,
)
from cayu.knowledge.records import (
    DEFAULT_KNOWLEDGE_LIMIT,
    DEFAULT_KNOWLEDGE_MAX_BYTES,
    DEFAULT_KNOWLEDGE_NAMESPACE,
    KNOWLEDGE_BASIS_REQUIRED_NOTE,
    MAX_KNOWLEDGE_ACTIVATION_IDENTITY_BYTES,
    MAX_KNOWLEDGE_BASIS_ITEMS,
    MAX_KNOWLEDGE_REVISION,
    KnowledgeActorType,
    KnowledgeBasisRequired,
    KnowledgeChunk,
    KnowledgeChunkConflict,
    KnowledgeConfirmation,
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeEvidenceRole,
    KnowledgeRevisionConflict,
    KnowledgeRevisionRef,
    KnowledgeStatus,
    KnowledgeValidity,
    KnowledgeVisibility,
    _knowledge_entry_id,
    _knowledge_publication_operation_id,
    _next_knowledge_revision,
    copy_knowledge_basis,
    copy_knowledge_chunk,
    copy_knowledge_entry,
    current_knowledge_validity,
    knowledge_validity_json,
)
from cayu.knowledge.scopes import (
    KnowledgeAccessDenied,
    KnowledgeAccessScope,
    copy_knowledge_access_scope,
    knowledge_access_scope_sha256,
)
from cayu.knowledge.search import (
    KnowledgeFacet,
    KnowledgeHit,
    KnowledgeListGroup,
    KnowledgeListItem,
    KnowledgeListQuery,
    KnowledgeQuery,
    KnowledgeSearchMode,
)
from cayu.knowledge.usage import KnowledgeShown, KnowledgeShownAs, record_knowledge_lookup
from cayu.notices import NoticeStore
from cayu.storage.knowledge_indexer import (
    DEFAULT_KNOWLEDGE_CHUNK_OVERLAP_BYTES,
    KnowledgeIndexer,
    KnowledgeIndexRequest,
    content_knowledge_entry_id,
    copy_knowledge_index_result,
    knowledge_source_hash,
)
from cayu.tools._cited_evidence import (
    CITED_SOURCE_SCHEMA,
    CitedEntryUnreadable,
    CitedSource,
    CountsAsEvidence,
    cited_evidence,
    cited_sources,
    confidence_note,
    entry_with_confidence,
    entry_with_recorded_confidence,
    supporting_sources_that_count,
)
from cayu.tools._errors import structured_invalid_arguments, tool_argument_validation
from cayu.tools._operation_boundary import (
    BoundedInvocationOperationRegistry,
    _InvocationOperationRegistry,
    await_invocation_operation,
)
from cayu.tools._redaction import (
    await_revision_stable_secret_output,
    record_ambiguous_secret_output,
    unstable_secret_redaction_result,
)
from cayu.tools._terminal_bounds import (
    DEFAULT_RECORD_TOOL_TERMINAL_PAYLOAD_BYTES,
    DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES,
    bounded_terminal_result,
    spec_with_terminal_payload_bound,
)
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.display import ToolDisplay
from cayu.vaults.redaction import SecretRedactor

DEFAULT_KNOWLEDGE_TOOL_LIMIT = DEFAULT_KNOWLEDGE_LIMIT
MAX_KNOWLEDGE_TOOL_LIMIT = 25
DEFAULT_KNOWLEDGE_TOOL_MAX_BYTES = DEFAULT_KNOWLEDGE_MAX_BYTES
MAX_KNOWLEDGE_TOOL_MAX_BYTES = 128 * 1024
DEFAULT_SEARCH_KNOWLEDGE_PREVIEW_BYTES = 320
DEFAULT_LIST_KNOWLEDGE_PREVIEW_BYTES = 240
MAX_KNOWLEDGE_TOOL_PREVIEW_BYTES = 4 * 1024
DEFAULT_AUTO_SEMANTIC_MIN_SCORE = 0.75
_MIN_SCORE_INPUT_SCHEMA = {
    "type": "number",
    "minimum": 0.0,
    "maximum": 1.0,
    "description": (
        "Optional normalized relevance threshold for scored semantic hits. "
        "This is an application-owned retrieval policy override; set 0 to "
        "inspect all returned hits."
    ),
}
DEFAULT_READ_KNOWLEDGE_MAX_CHUNKS = 5
MAX_READ_KNOWLEDGE_MAX_CHUNKS = 50
DEFAULT_READ_KNOWLEDGE_AROUND = 0
MAX_READ_KNOWLEDGE_AROUND = 10
DEFAULT_REMEMBER_KNOWLEDGE_MAX_BYTES = 64 * 1024
MAX_REMEMBER_KNOWLEDGE_MAX_BYTES = 512 * 1024
DEFAULT_REMEMBER_KNOWLEDGE_CHUNK_TARGET_BYTES = 4_000
MAX_REMEMBER_KNOWLEDGE_CHUNK_TARGET_BYTES = 32 * 1024
DEFAULT_REMEMBER_KNOWLEDGE_MAX_CHUNKS = 100
MAX_REMEMBER_KNOWLEDGE_MAX_CHUNKS = 1_000
MAX_RETAINED_REMEMBER_KNOWLEDGE_PUBLICATIONS = 64
MAX_RETAINED_REMEMBER_KNOWLEDGE_READS = 64
# Each knowledge tool only requires the store methods it actually calls, so
# read-only stores can back the read tools without implementing the write API.
_SEARCH_KNOWLEDGE_STORE_METHODS = ("search",)
_LIST_KNOWLEDGE_STORE_METHODS = ("list_entries",)
_READ_KNOWLEDGE_STORE_METHODS = ("read_chunks",)
_REMEMBER_KNOWLEDGE_STORE_METHODS = (
    "get_entry",
    "load_activation_receipt",
    "publish_entry_revision",
    "load_entry_publication_receipt",
)


#: An application's own refusal of a note ``remember_knowledge`` is about to store: why it
#: isn't stored, in words for the model, or ``None`` to go on.
ApplicationNoteRefusal = Callable[[KnowledgeEntry], str | None | Awaitable[str | None]]


class _ScopedReadOperations:
    """Retain reads in the tool's registry while the calling application waits for them."""

    def __init__(
        self, registry: BoundedInvocationOperationRegistry, scope: KnowledgePublicationScope
    ) -> None:
        self._registry = registry
        self._scope = scope

    def reserve(self) -> bool:
        return self._registry.reserve()

    def release_reservation(self) -> None:
        self._registry.release_reservation()

    def track(self, operation: asyncio.Future[Any]) -> None:
        self._registry.track(operation)
        self._scope.track(operation)

    def release(self, operation: asyncio.Future[Any]) -> None:
        self._registry.release(operation)


class _RememberKnowledgePublicationLifecycle:
    """Close publication ownership and its retained reconciliation reads together."""

    def __init__(
        self,
        publication_owner: RetainedKnowledgePublicationOwner[ToolResult],
        read_operations: BoundedInvocationOperationRegistry,
    ) -> None:
        self._publication_owner = publication_owner
        self._read_operations = read_operations
        self._close_task: asyncio.Task[bool] | None = None
        self._close_result: bool | None = None

    def seal(self) -> None:
        """Stop new writes while allowing already-owned receipt work during grace."""

        self._publication_owner.seal()

    async def aclose(self, *, timeout_s: float = 10.0) -> bool:
        """Drain publications and reconciliation reads under one shared deadline."""

        timeout = _remember_lifecycle_timeout(timeout_s)
        self.seal()
        if self._close_result is not None:
            return self._close_result
        close_task = self._close_task
        if close_task is None:
            close_task = asyncio.create_task(self._close_started(timeout))
            close_task.add_done_callback(_observe_remember_lifecycle_close)
            self._close_task = close_task
        return await asyncio.shield(close_task)

    async def _close_started(self, timeout_s: float) -> bool:
        deadline = asyncio.get_running_loop().time() + timeout_s
        drained = False
        try:
            try:
                publication_drained = await self._publication_owner.aclose(timeout_s=timeout_s)
            finally:
                remaining = max(deadline - asyncio.get_running_loop().time(), 0.0)
                reads_drained = await self._read_operations.aclose(timeout_s=remaining)
            drained = publication_drained and reads_drained
            return drained
        finally:
            self._close_result = drained


def _observe_remember_lifecycle_close(task: asyncio.Task[bool]) -> None:
    if task.cancelled():
        return
    try:
        task.exception()
    except BaseException:
        return


def _remember_lifecycle_timeout(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        raise ValueError("timeout_s must be a finite positive number.")
    timeout = require_finite(float(value), "timeout_s")
    if timeout <= 0:
        raise ValueError("timeout_s must be a finite positive number.")
    return timeout


class RememberKnowledgePolicy(BaseModel):
    """Application policy for model-authored knowledge writes.

    ``RememberKnowledgeTool`` stores the note, its session, ``basis`` and review status in the
    knowledge store, so an application needs no notes table and no structured output to save
    notes from. By default a note waits for a person: list, keep and drop those with
    ``cayu.storage.KnowledgeReviewWorkflow``.

    To run your own check first, such as whether a quote is in its source, set
    ``governance`` to a ``KnowledgeGovernanceConfig`` with ``mode="policy_automatic"``, a
    ``policy_identity`` and a ``policy_version``. Pass this policy as the tool's ``policy``
    and your check as its ``activation_policy``
    (``cayu.knowledge.governance.KnowledgeActivationPolicy``, which says what it is shown and
    what is kept). It is asked about notes that would be written, not about a ``same_as``
    source or a note already known. It runs before the store checks ``refuse_similar`` and
    ``pending_caps``, so it can be asked about a note the store then refuses.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    governance: KnowledgeGovernanceConfig = Field(default_factory=KnowledgeGovernanceConfig)
    default_namespace: str = DEFAULT_KNOWLEDGE_NAMESPACE
    default_visibility: KnowledgeVisibility = KnowledgeVisibility.GLOBAL
    allowed_kinds: tuple[str, ...] | None = None
    default_kind: str = "fact"
    default_created_by: str = "model"
    require_labels: dict[str, str] = Field(default_factory=dict)
    #: Labels each note copies from the calling session (``ToolContext.session_labels``),
    #: such as ``("module", "repository")``. The runtime sets them and the model can't; a
    #: label the session doesn't carry is left off. Notes that differ only in these labels
    #: are separate entries.
    copy_session_labels: tuple[str, ...] = ()
    #: Refuse all writes, including corroborations, in sessions matching every
    #: supplied label. An empty mapping leaves remembering enabled everywhere.
    refuse_session_labels: dict[str, str] = Field(default_factory=dict)
    #: Whether ``same_as`` may name a kept (active) entry. A pending entry can always be
    #: corroborated; a kept one only when this is set, since recording a source appends a
    #: revision to kept knowledge (with the same text and status). It also decides whether
    #: remembering a kept entry's text over the same ``basis`` records a confirmation.
    corroborate_kept: StrictBool = False
    #: Whether every new note the model writes must say what it rests on (``basis``), so
    #: it can be rechecked later. Corroborating an entry with ``same_as`` writes no new
    #: note. This covers the model's notes only; to require a basis on every write path,
    #: build the knowledge store with a ``KnowledgeBasisRequirement``, which this tool
    #: answers to as well. A call with neither ``basis`` nor ``same_as`` is refused before
    #: the tool policy sees it, so nobody is asked to approve it.
    require_basis: StrictBool = False
    #: Refuse a new note that repeats a kept or pending entry its session may read, and name
    #: that entry. The store checks this and ``pending_caps`` as it writes the note
    #: (``cayu.knowledge.note_rules``), so of two calls at once only one can pass.
    refuse_similar: SimilarNoteRule | None = None
    #: How many notes may wait for review, per value of the labels each cap names. A note
    #: past one is refused until a person keeps or drops some.
    pending_caps: tuple[PendingNoteCap, ...] = ()
    #: The highest ``confidence`` a note may have, by the evidence the model cites for and
    #: against it (``cayu.knowledge.evidence_confidence``). A higher one is lowered to it,
    #: and the entry keeps both. ``None``: the tool takes no ``confidence``, and ignores one.
    evidence_confidence: EvidenceConfidence | None = None
    #: Whether ``revise_knowledge`` and ``retire_knowledge`` refuse a change that cites no
    #: source for or against it. New notes aren't covered.
    require_change_evidence: StrictBool = False

    @field_validator("default_namespace", "default_kind")
    @classmethod
    def validate_clean_nonblank_fields(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("default_created_by", mode="before")
    @classmethod
    def validate_default_created_by(cls, value: object) -> str:
        if type(value) is not str:
            raise ValueError("`default_created_by` must be a string.")
        value = require_durable_clean_nonblank(value, "default_created_by")
        if len(value.encode("utf-8")) > MAX_KNOWLEDGE_ACTIVATION_IDENTITY_BYTES:
            raise ValueError(
                "`default_created_by` must be at most "
                f"{MAX_KNOWLEDGE_ACTIVATION_IDENTITY_BYTES} UTF-8 bytes."
            )
        return value

    @field_validator("allowed_kinds", mode="before")
    @classmethod
    def validate_allowed_kinds(cls, value) -> tuple[str, ...] | None:
        if value is None:
            return None
        if isinstance(value, str | bytes):
            raise TypeError("allowed_kinds must be an iterable of strings.")
        kinds: list[str] = []
        try:
            items = list(value)
        except TypeError as exc:
            raise TypeError("allowed_kinds must be an iterable of strings.") from exc
        for index, item in enumerate(items):
            if type(item) is not str:
                raise ValueError(f"`allowed_kinds[{index}]` must be a string.")
            kinds.append(require_clean_nonblank(item, f"allowed_kinds[{index}]"))
        if not kinds:
            raise ValueError("allowed_kinds cannot be empty.")
        return tuple(dict.fromkeys(kinds))

    @field_validator("require_labels", mode="before")
    @classmethod
    def copy_required_labels(cls, value) -> dict[str, str]:
        return copy_label_map(value, "require_labels")

    @field_validator("refuse_session_labels", mode="before")
    @classmethod
    def copy_refused_labels(cls, value) -> dict[str, str]:
        return copy_label_map(value, "refuse_session_labels")

    @field_validator("copy_session_labels", mode="before")
    @classmethod
    def validate_copied_label_keys(cls, value) -> tuple[str, ...]:
        if isinstance(value, str | bytes):
            raise ValueError("copy_session_labels must be an iterable of label keys.")
        try:
            items = list(value)
        except TypeError as exc:
            raise ValueError("copy_session_labels must be an iterable of label keys.") from exc
        keys: list[str] = []
        for index, item in enumerate(items):
            if type(item) is not str:
                raise ValueError(f"`copy_session_labels[{index}]` must be a string.")
            keys.append(require_clean_nonblank(item, f"copy_session_labels[{index}]"))
        return tuple(dict.fromkeys(keys))

    @field_validator("governance", mode="before")
    @classmethod
    def copy_governance(cls, value: object) -> object:
        if type(value) is KnowledgeGovernanceConfig:
            return value.model_copy(deep=True)
        return value

    @model_validator(mode="after")
    def validate_status_policy(self) -> RememberKnowledgePolicy:
        if self.governance.policy_identity == self.default_created_by:
            raise ValueError("Model attribution cannot also be activation policy authority.")
        if self.allowed_kinds is not None and self.default_kind not in self.allowed_kinds:
            raise ValueError("default_kind must be included in allowed_kinds.")
        fixed = sorted(set(self.copy_session_labels) & set(self.require_labels))
        if fixed:
            raise ValueError(
                f"Labels {fixed} are both required and copied from the session; choose one."
            )
        return self

    def labels_for(
        self, session_labels: Mapping[str, str]
    ) -> tuple[dict[str, str], dict[str, str]]:
        """A note's labels for a session: all of them, and those copied from the session."""

        copied = {
            key: session_labels[key] for key in self.copy_session_labels if key in session_labels
        }
        return {**copied, **self.require_labels}, copied


def _session_write_refusal(policy: RememberKnowledgePolicy, ctx: ToolContext) -> ToolResult | None:
    refused = policy.refuse_session_labels
    if refused and all(ctx.session_labels.get(k) == v for k, v in refused.items()):
        return ToolResult(
            content="This conversation cannot contribute to shared knowledge.",
            is_error=True,
        )
    return None


def _policy_for_running_agent(policy: RememberKnowledgePolicy) -> RememberKnowledgePolicy:
    """``policy`` writing where the running agent's knowledge scope says writes land.

    In an agent with an ``AgentKnowledgeScope``, notes go to its namespace and carry the
    labels its scope and the scopes of the agents that started its session require (in
    place of copying those keys from the session).
    """

    lineage = running_agent_knowledge_lineage()
    home = None if lineage is None else lineage.home
    if lineage is None or home is None:
        return policy
    required = lineage.required_labels
    return policy.model_copy(
        update={
            "default_namespace": home.namespace,
            "require_labels": {**policy.require_labels, **required},
            "copy_session_labels": tuple(
                key for key in policy.copy_session_labels if key not in required
            ),
        }
    )


def _identity_labels_for_running_agent(copied_labels: Mapping[str, str]) -> dict[str, str]:
    """The labels that tell one note's entry from the same text remembered elsewhere.

    Those copied from the session, and the labels the running agent's knowledge scopes
    require: agents sharing a namespace with different required labels keep separate
    entries, as sessions copying different labels do.
    """

    lineage = running_agent_knowledge_lineage()
    if lineage is None:
        return dict(copied_labels)
    return {**copied_labels, **lineage.required_labels}


def _default_namespace_for_running_agent(default_namespace: str) -> str:
    """The namespace a read without one names: the running agent's own, if it has one."""

    lineage = running_agent_knowledge_lineage()
    home = None if lineage is None else lineage.home
    return default_namespace if home is None else home.namespace


def _remember_entry_id(content_entry_id: str, copied_labels: Mapping[str, str]) -> str:
    """The entry a note is remembered as: its content's id, scoped to its session labels.

    A policy that copies no labels keeps the content-derived id, so the same text is one
    entry. With copied labels, the same note from sessions labelled differently (another
    module, say) is a separate entry instead of a conflict with the first one's labels.
    """

    if not copied_labels:
        return content_entry_id
    basis = json.dumps([content_entry_id, sorted(copied_labels.items())], ensure_ascii=False)
    return f"knowledge_{sha256(basis.encode('utf-8')).hexdigest()[:32]}"


def _copy_remember_knowledge_policy(
    policy: RememberKnowledgePolicy | dict[str, Any],
) -> RememberKnowledgePolicy:
    """Revalidate and detach application-owned publication authority."""

    if type(policy) is RememberKnowledgePolicy:
        return RememberKnowledgePolicy(
            governance=policy.governance,
            default_namespace=policy.default_namespace,
            default_visibility=policy.default_visibility,
            allowed_kinds=policy.allowed_kinds,
            default_kind=policy.default_kind,
            default_created_by=policy.default_created_by,
            # Let the model's field validator perform the defensive copy so
            # malformed forged instances retain the public ValidationError
            # contract instead of leaking a helper-level ValueError.
            require_labels=policy.require_labels,
            copy_session_labels=policy.copy_session_labels,
            refuse_session_labels=policy.refuse_session_labels,
            corroborate_kept=policy.corroborate_kept,
            require_basis=policy.require_basis,
            refuse_similar=policy.refuse_similar,
            pending_caps=policy.pending_caps,
            evidence_confidence=policy.evidence_confidence,
            require_change_evidence=policy.require_change_evidence,
        )
    if type(policy) is not dict:
        raise TypeError("policy must be a RememberKnowledgePolicy or dictionary.")
    return RememberKnowledgePolicy.model_validate(policy)


class SearchKnowledgeTool(Tool):
    spec = ToolSpec(
        display=ToolDisplay(verb="Searched knowledge"),
        name="search_knowledge",
        effect=ToolEffect.NONE,
        description=(
            "Search the active knowledge store for reusable facts, procedures, skills, "
            "documents, warnings, decisions, or other durable context. Use this when "
            "relevant information may exist outside the current conversation. Prefer a "
            "broad keyword query before applying exact facet filters such as aspects, "
            "labels, kinds, or source fields. Do not use a truncated facet value as a "
            "hard filter unless it is clearly relevant; over-filtering can hide the "
            "right knowledge."
        ),
        input_schema={
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": "Simple search query. Tokenized as broad any-term keyword search.",
                },
                "any": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1, "pattern": "\\S"},
                    "minItems": 1,
                    "description": "Optional terms where at least one should match.",
                },
                "all": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1, "pattern": "\\S"},
                    "minItems": 1,
                    "description": "Optional terms that must all match.",
                },
                "none": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1, "pattern": "\\S"},
                    "minItems": 1,
                    "description": (
                        "Optional terms that must not match. Use only after prior "
                        "results show those terms are irrelevant; this can hide "
                        "otherwise relevant knowledge."
                    ),
                },
                "phrases": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1, "pattern": "\\S"},
                    "minItems": 1,
                    "description": "Optional exact phrases where at least one should match.",
                },
                "namespace": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": "Optional knowledge namespace. Defaults to `default`.",
                },
                "labels": {
                    "type": "object",
                    "additionalProperties": {
                        "type": "string",
                        "minLength": 1,
                        "pattern": "\\S",
                    },
                    "description": "Optional exact-match labels such as project or user scope.",
                },
                "kinds": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1, "pattern": "\\S"},
                    "description": "Optional entry kinds to include.",
                },
                "visibilities": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [visibility.value for visibility in KnowledgeVisibility],
                    },
                    "description": "Optional visibility scopes to include.",
                },
                "aspects": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1, "pattern": "\\S"},
                    "description": (
                        "Optional exact-match aspect filters. Use only when a prior "
                        "untruncated discovery result or app context shows the aspect is "
                        "clearly relevant; otherwise search without this filter first."
                    ),
                },
                "impact_targets": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1, "pattern": "\\S"},
                    "description": "Optional exact-match impact target filters.",
                },
                "source_type": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": "Optional exact source type filter.",
                },
                "source_id": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": "Optional exact source id filter.",
                },
                "include_expired": {
                    "type": "boolean",
                    "description": "Include expired entries when true.",
                },
                "mode": {
                    "type": "string",
                    "enum": [mode.value for mode in KnowledgeSearchMode],
                    "description": (
                        "Search mode. Use auto by default. If the active store "
                        "supports semantic search, auto may use embedding-backed hybrid "
                        "recall. Use semantic or hybrid, or keyword, only when app "
                        "instructions or prior tool results indicate the active store "
                        "supports that mode or a specific mode is required."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_KNOWLEDGE_TOOL_LIMIT,
                    "description": "Maximum number of hits to return.",
                },
                "max_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_KNOWLEDGE_TOOL_MAX_BYTES,
                    "description": "Maximum total preview bytes to return.",
                },
                "preview_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_KNOWLEDGE_TOOL_PREVIEW_BYTES,
                    "description": (
                        "Maximum bytes of preview text per hit. Use read_knowledge "
                        "to expand a hit instead of raising this for broad searches."
                    ),
                },
            },
        },
    )

    def _execution_profile_material(self) -> dict[str, Any]:
        """Return the bounded configuration that governs knowledge search."""

        material: dict[str, Any] = {
            "allow_score_override": self._allow_score_override,
            "auto_min_score": self._auto_min_score,
            "default_namespace": self._default_namespace,
        }
        if isinstance(self._flags, NoticeStore):
            material["knowledge_flags"] = True
        if not self._run_checks:
            material["knowledge_checks"] = False
        if self._mark_unrecheckable:
            material["mark_unrecheckable"] = True
        return material

    def __init__(
        self,
        spec: ToolSpec | None = None,
        *,
        allow_score_override: bool = False,
        auto_min_score: float | None = DEFAULT_AUTO_SEMANTIC_MIN_SCORE,
        default_namespace: str = DEFAULT_KNOWLEDGE_NAMESPACE,
        max_terminal_payload_bytes: int | None = None,
        flags: NoticeStore | Literal[False] | None = None,
        checks: bool = True,
        mark_unrecheckable: bool = False,
    ) -> None:
        """``flags`` is where knowledge flags are kept (``cayu.knowledge.flags``): each hit
        on a flagged revision then says so, with the flag, and the model is told to check
        it before relying on it. ``None`` uses the application's notice store when the
        runtime binds one (``cayu.knowledge.at_use``); ``False`` shows no flags;
        ``checks=False`` runs none of the application's knowledge checks on what it shows.
        ``mark_unrecheckable`` marks each hit that doesn't say what it rests on (no
        ``basis``) "Not recheckable" (``cayu.knowledge.at_use``)."""

        self._flags = _checked_flag_store(flags)
        # The application's checks run on what this tool shows unless ``checks=False``;
        # independent of ``flags`` (``cayu.knowledge.checks``).
        self._run_checks = _require_bool(checks, "checks")
        self._mark_unrecheckable = _require_bool(mark_unrecheckable, "mark_unrecheckable")
        super().__init__(
            spec=spec_with_terminal_payload_bound(
                type(self).spec if spec is None else spec,
                max_terminal_payload_bytes,
                default=DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES,
            )
        )
        self._default_namespace = require_clean_nonblank(default_namespace, "default_namespace")
        schema = self.spec.input_schema
        namespace_schema = schema.get("properties", {}).get("namespace")
        if isinstance(namespace_schema, dict):
            namespace_schema["description"] = (
                f"Optional knowledge namespace. Defaults to `{self._default_namespace}`."
            )
            self.spec = self.spec.model_copy(update={"input_schema": schema})
        self._allow_score_override = allow_score_override
        self._auto_min_score = _validate_optional_unit_float(
            auto_min_score,
            "auto_min_score",
        )
        if allow_score_override:
            schema = self.spec.input_schema
            schema.setdefault("properties", {})["min_score"] = dict(_MIN_SCORE_INPUT_SCHEMA)
            self.spec = self.spec.model_copy(update={"input_schema": schema})
            self._validate_spec()

    @bounded_terminal_result
    @structured_invalid_arguments
    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        store = _require_knowledge_store(
            ctx,
            methods=_SEARCH_KNOWLEDGE_STORE_METHODS,
            tool_name=self.spec.name,
        )
        if store is None:
            return _missing_knowledge_store_result()
        if await knowledge_not_admitted("read"):
            return _knowledge_not_admitted_result()
        search_modes = _knowledge_search_modes_payload(store)
        with tool_argument_validation():
            if "min_score" in args and not self._allow_score_override:
                raise ValueError(
                    "Tool argument `min_score` is not enabled for this search_knowledge tool."
                )
            mode = _optional_search_mode(args, "mode")
            min_score = (
                _optional_unit_float(args, "min_score") if self._allow_score_override else None
            )
            effective_min_score = _effective_search_min_score(
                mode=mode,
                search_modes=search_modes,
                min_score=min_score,
                auto_min_score=self._auto_min_score,
            )
            query = KnowledgeQuery(
                text=_optional_nonblank_string(args, "query"),
                any_terms=_optional_string_list(args, "any") or [],
                all_terms=_optional_string_list(args, "all") or [],
                none_terms=_optional_string_list(args, "none") or [],
                phrases=_optional_string_list(args, "phrases") or [],
                namespace=_optional_arg_string(args, "namespace")
                or _default_namespace_for_running_agent(self._default_namespace),
                labels=_optional_labels(args, "labels"),
                kinds=_optional_string_list(args, "kinds"),
                visibilities=_optional_visibilities(args, "visibilities"),
                aspects=_optional_string_list(args, "aspects") or [],
                impact_targets=_optional_string_list(args, "impact_targets") or [],
                source_type=_optional_arg_string(args, "source_type"),
                source_id=_optional_arg_string(args, "source_id"),
                include_expired=_optional_bool(args, "include_expired", default=False),
                mode=mode,
                min_score=effective_min_score,
                limit=_optional_positive_int(
                    args,
                    "limit",
                    default=DEFAULT_KNOWLEDGE_TOOL_LIMIT,
                    maximum=MAX_KNOWLEDGE_TOOL_LIMIT,
                ),
                max_bytes=_optional_positive_int(
                    args,
                    "max_bytes",
                    default=DEFAULT_KNOWLEDGE_TOOL_MAX_BYTES,
                    maximum=MAX_KNOWLEDGE_TOOL_MAX_BYTES,
                ),
            )
            preview_bytes = _optional_positive_int(
                args,
                "preview_bytes",
                default=DEFAULT_SEARCH_KNOWLEDGE_PREVIEW_BYTES,
                maximum=MAX_KNOWLEDGE_TOOL_PREVIEW_BYTES,
            )

        async def search(_redactor: SecretRedactor):
            return await store.search(query)

        captured = await await_revision_stable_secret_output(ctx, search)
        if captured is None:
            return unstable_secret_redaction_result()
        result, capture_snapshot = captured
        redactor = capture_snapshot.redactor
        filtered_hits = _filter_search_hits(result.hits, min_score=effective_min_score)
        refs = [
            KnowledgeRevisionRef(entry_id=hit.entry.id, revision=hit.entry.revision)
            for hit in filtered_hits
        ]
        notes = await knowledge_use_notes(
            refs,
            flags=_flag_store(self._flags),
            **_check_arguments(self._run_checks, self._flags, store, ctx),
        )
        if self._run_checks:
            notes = _withholding_hidden_check_proposals(notes, [hit.entry for hit in filtered_hits])
        hits = [
            _knowledge_hit_payload(
                hit,
                preview_bytes=preview_bytes,
                redactor=redactor,
            )
            for hit in filtered_hits
        ]
        notes = _marking_unrecheckable(
            notes, [hit.entry for hit in filtered_hits], hits, enabled=self._mark_unrecheckable
        )
        for ref, payload in zip(refs, hits, strict=True):
            _attach_flag_payloads(payload, notes, ref, self._flags, redactor)
            _attach_check_payload(payload, notes, ref)
        await record_knowledge_lookup(
            query.namespace,
            tuple(ref.entry_id for ref in refs),
            revisions=tuple(ref.revision for ref in refs),
            shown=_shown(refs, notes, "preview"),
            store=store,
        )
        filtered_count = len(result.hits) - len(filtered_hits)
        min_score_applied = _min_score_applied(
            result.hits,
            min_score=effective_min_score,
            store_can_apply=_search_can_apply_min_score(search_modes, result.query.mode),
        )
        content = (
            "No knowledge results found."
            if not hits
            else _format_search_hits(
                filtered_hits,
                preview_bytes=preview_bytes,
                redactor=redactor,
                notes=notes,
            )
        )
        if min_score_applied is False:
            content += (
                f"\nNote: min_score {effective_min_score} was not applied because the "
                "store returned no normalized-scored hits."
            )
        if any(
            source.text_preview is not None
            and (not source.text_preview_complete or payload["text_preview_truncated"])
            for source, payload in zip(filtered_hits, hits, strict=True)
        ):
            record_ambiguous_secret_output(ctx, capture_snapshot)
        return ToolResult(
            content=content,
            structured={
                "query": _search_query_payload(result.query),
                "hits": hits,
                "truncated": result.truncated,
                "limit": result.limit,
                "max_bytes": result.max_bytes,
                "preview_bytes": preview_bytes,
                "total_hits_known": result.total_hits_known,
                "index_coverage": [
                    coverage.model_dump(mode="json") for coverage in result.index_coverage
                ],
                "search_modes": search_modes,
                "min_score": effective_min_score,
                "min_score_applied": min_score_applied,
                "filtered_hits": filtered_count,
                **_flags_unavailable_payload(notes),
            },
        )


class RememberKnowledgeTool(Tool):
    spec = ToolSpec(
        display=ToolDisplay(verb="Proposed", noun="memory", plural="memories"),
        name="remember_knowledge",
        # Writes to the knowledge store; never overlaps other tools in a round.
        parallel_safe=False,
        effect=ToolEffect.EXTERNAL,
        description=(
            "Propose new durable knowledge for the active knowledge store. Use this only "
            "for stable facts, preferences, procedures, warnings, decisions, or lessons "
            "that should be reusable beyond the current turn. Model-authored knowledge "
            "is policy-controlled and defaults to pending review unless the application "
            "supplies explicit activation authority. This tool creates logical entries and never "
            "mutates a stored revision; it cannot edit, archive, or delete one. If identical "
            "archived, deleted, or expired knowledge already owns the logical id, it appends "
            "a reviewed successor revision. "
            "Remembering identical live text with the same kind returns the existing entry "
            "instead of writing a duplicate. When an entry found by a knowledge lookup "
            "already states the fact, pass its id as `same_as`: this session is then "
            "recorded as another source of that entry and no new entry is written."
        ),
        input_schema={
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "text": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": (
                        "Concise knowledge text to remember. Store one stable fact, "
                        "preference, procedure, warning, decision, or lesson per call; "
                        "do not paste large documents, transcripts, or raw tool output."
                    ),
                },
                "title": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": "Optional short title for human review and list previews.",
                },
                "kind": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": (
                        "Optional knowledge kind such as fact, preference, procedure, "
                        "instruction, skill, document, example, warning, decision, event, "
                        "or summary. Policy may restrict accepted kinds."
                    ),
                },
                "aspects": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1, "pattern": "\\S"},
                    "description": "Optional controlled aspects for retrieval routing.",
                },
                "same_as": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": (
                        "Optional id of an existing pending (or, when allowed, kept) entry "
                        "that already states this fact. This session is recorded as another "
                        "source of that entry instead of proposing a new one; `text` is not "
                        "stored or merged into it."
                    ),
                },
                "reason": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_KNOWLEDGE_CORROBORATION_REASON_CHARS,
                    "pattern": "\\S",
                    "description": (
                        "Optional short reason this session corroborates the `same_as` "
                        "entry, such as what it checked. Only with `same_as`."
                    ),
                },
                "basis": {
                    "type": "array",
                    "maxItems": MAX_KNOWLEDGE_BASIS_ITEMS,
                    "description": (
                        "Optional list of what this knowledge rests on, so it can be "
                        "rechecked when those change: the files, symbols, records or "
                        "documents you checked it against. Not with `same_as`."
                    ),
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "kind": {
                                "type": "string",
                                "minLength": 1,
                                "pattern": "\\S",
                                "description": (
                                    "What sort of source: such as repository, file, symbol, "
                                    "reference_row, api_record or document."
                                ),
                            },
                            "reference": {
                                "type": "string",
                                "minLength": 1,
                                "pattern": "\\S",
                                "description": "Which one: a path, a name, a key or a URL.",
                            },
                            "fingerprint": {
                                "type": "string",
                                "minLength": 1,
                                "pattern": "\\S",
                                "description": (
                                    "Optional version you saw: a commit, content hash, ETag "
                                    "or updated-at value. Leave it out when there is none."
                                ),
                            },
                        },
                        "required": ["kind", "reference"],
                    },
                },
                "valid_until": {
                    "type": "string",
                    "format": "date-time",
                    "description": (
                        "Optional time, with a timezone, until which this is expected to "
                        "hold, such as the end date of a rule. It isn't hidden after it; it "
                        "is rechecked. Not with `same_as`."
                    ),
                },
                "supporting": {
                    "type": "array",
                    "description": (
                        "Optional list of sources you saw that support this knowledge. Not "
                        "with `same_as`."
                    ),
                    "items": CITED_SOURCE_SCHEMA,
                },
                "contradicting": {
                    "type": "array",
                    "description": (
                        "Optional list of sources you saw that speak against this knowledge. "
                        "Cite them even when you still think it holds. Not with `same_as`."
                    ),
                    "items": CITED_SOURCE_SCHEMA,
                },
            },
            "required": ["text"],
        },
    )

    def _execution_profile_material(self) -> dict[str, Any] | None:
        """Return material only when the write policy is Cayu's public default."""

        policy = self._policy
        if policy != RememberKnowledgePolicy() or self._note_refusal is not None:
            # Application policy contains exact storage scope and attribution
            # values. Even an unkeyed hash of that low-entropy material would
            # provide a durable offline guessing oracle. Callers that need
            # cross-process portability must explicitly version the behavior
            # through ToolSpec.execution_profile_identity.
            return None
        return {
            "policy": "cayu_default",
            "max_text_bytes": self._max_text_bytes,
            "chunk_target_bytes": self._chunk_target_bytes,
            "max_chunks": self._max_chunks,
        }

    def __init__(
        self,
        spec: ToolSpec | None = None,
        *,
        policy: RememberKnowledgePolicy | dict[str, Any] | None = None,
        activation_policy: KnowledgeActivationPolicy | None = None,
        note_refusal: ApplicationNoteRefusal | None = None,
        counts_as_evidence: CountsAsEvidence | None = None,
        max_text_bytes: int = DEFAULT_REMEMBER_KNOWLEDGE_MAX_BYTES,
        chunk_target_bytes: int = DEFAULT_REMEMBER_KNOWLEDGE_CHUNK_TARGET_BYTES,
        max_chunks: int = DEFAULT_REMEMBER_KNOWLEDGE_MAX_CHUNKS,
        max_terminal_payload_bytes: int | None = None,
    ) -> None:
        """``note_refusal`` is a rule of the application's own, given each note about to be
        stored (its title, text, kind, labels and basis; ``source_id`` is its session). The
        reason it returns goes to the model and nothing is stored; ``None`` goes on. If it
        fails, nothing is stored either. It runs before the store's transaction, so a rule
        that reads the store can let two notes written at once both pass; the policy's
        ``refuse_similar`` and ``pending_caps`` can't. It isn't asked about a ``same_as``
        source, a note already known, or a repeat of a call whose note was stored. Cayu sets
        it no deadline, so a rule that calls out should bound its own wait.

        ``counts_as_evidence`` says which kept entries a note cites as ``supporting`` count
        toward its confidence, such as only those your own code confirmed. It is given each
        one, needs the policy's ``evidence_confidence``, and has no deadline either. Without
        it each kept entry counts, one this same model wrote and nobody reviewed included.
        If it fails, nothing is stored."""

        if note_refusal is not None and not callable(note_refusal):
            raise TypeError("note_refusal must be callable.")
        if counts_as_evidence is not None and not callable(counts_as_evidence):
            raise TypeError("counts_as_evidence must be callable.")
        self._note_refusal = note_refusal
        self._counts_as_evidence = counts_as_evidence
        super().__init__(
            spec=spec_with_terminal_payload_bound(
                type(self).spec if spec is None else spec,
                max_terminal_payload_bytes,
                default=DEFAULT_RECORD_TOOL_TERMINAL_PAYLOAD_BYTES,
            )
        )
        self._policy = (
            RememberKnowledgePolicy() if policy is None else _copy_remember_knowledge_policy(policy)
        )
        if counts_as_evidence is not None and self._policy.evidence_confidence is None:
            raise ValueError("counts_as_evidence requires the policy's evidence_confidence.")
        decide_activation = getattr(activation_policy, "decide_activation", None)
        if activation_policy is not None and not callable(decide_activation):
            raise TypeError("activation_policy must implement `decide_activation`.")
        if self._policy.governance.mode is KnowledgeGovernanceMode.REVIEWED:
            if activation_policy is not None:
                raise ValueError("Reviewed governance cannot configure an activation policy.")
        elif activation_policy is None:
            raise ValueError("Automatic and autonomous governance require activation_policy.")
        self._activation_policy = activation_policy
        if self._policy.require_basis and isinstance(
            self.spec.input_schema.get("properties", {}).get("basis"), dict
        ):
            schema = copy_json_value(self.spec.input_schema, "input_schema")
            schema["properties"]["basis"] = {
                **schema["properties"]["basis"],
                "description": (
                    "List of what this knowledge rests on, so it can be rechecked when those "
                    "change: the files, symbols, records or documents you checked it against. "
                    "Required for new knowledge; leave it out only with `same_as`."
                ),
            }
            self.spec = self.spec.model_copy(update={"input_schema": schema})
            self._validate_spec()
        if self._policy.evidence_confidence is not None:
            schema = copy_json_value(self.spec.input_schema, "input_schema")
            schema.setdefault("properties", {})["confidence"] = {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": (
                    "Optional: how sure you are that this holds, from 0 to 1. It is lowered "
                    "to what the cited evidence supports. Not with `same_as`."
                ),
            }
            self.spec = self.spec.model_copy(update={"input_schema": schema})
            self._validate_spec()
        if self._policy.allowed_kinds is not None:
            schema = copy_json_value(self.spec.input_schema, "input_schema")
            schema["properties"]["kind"] = {
                **schema["properties"]["kind"],
                "enum": list(self._policy.allowed_kinds),
                "description": (
                    "Optional knowledge kind. Choose one of: "
                    f"{', '.join(self._policy.allowed_kinds)}. If omitted, policy "
                    f"uses {self._policy.default_kind}."
                ),
            }
            self.spec = self.spec.model_copy(update={"input_schema": schema})
            self._validate_spec()
        self._max_text_bytes = _validate_bounded_positive_int(
            max_text_bytes,
            "max_text_bytes",
            maximum=MAX_REMEMBER_KNOWLEDGE_MAX_BYTES,
        )
        self._chunk_target_bytes = _validate_bounded_positive_int(
            chunk_target_bytes,
            "chunk_target_bytes",
            minimum=DEFAULT_KNOWLEDGE_CHUNK_OVERLAP_BYTES * 2,
            maximum=MAX_REMEMBER_KNOWLEDGE_CHUNK_TARGET_BYTES,
        )
        self._max_chunks = _validate_bounded_positive_int(
            max_chunks,
            "max_chunks",
            maximum=MAX_REMEMBER_KNOWLEDGE_MAX_CHUNKS,
        )
        # Opaque stores are not required to abort a dispatched mutation when
        # their awaiting task is cancelled. Retain those exact operations so a
        # caller timeout/cancellation can finish without abandoning ownership,
        # and so an identical retry joins the original mutation instead of
        # dispatching a competing write.
        self._publication_owner = RetainedKnowledgePublicationOwner[ToolResult](
            max_publications=MAX_RETAINED_REMEMBER_KNOWLEDGE_PUBLICATIONS
        )
        # Read-only receipt and entry lookups may be abandoned after authentic
        # caller cancellation even when an opaque adapter ignores cancellation.
        # Retain every dispatched lookup in a bounded registry until it settles.
        self._read_operations = BoundedInvocationOperationRegistry(
            max_operations=MAX_RETAINED_REMEMBER_KNOWLEDGE_READS
        )
        self._knowledge_publication_lifecycle = _RememberKnowledgePublicationLifecycle(
            self._publication_owner,
            self._read_operations,
        )

    @property
    def _publish_arguments(self) -> bool:
        """Keep knowledge material out of terminal audit/transcript projections."""

        return False

    def _argument_error(self, arguments: dict[str, Any]) -> str | None:
        if (
            self._policy.require_basis
            and arguments.get("same_as") is None
            and not arguments.get("basis")
        ):
            return (
                f"Tool argument `basis` is missing. {KNOWLEDGE_BASIS_REQUIRED_NOTE} "
                "Correct the call; approval cannot repair invalid arguments."
            )
        try:
            cited_sources(arguments)
        except ValueError as exc:
            return f"{exc} Correct the call; approval cannot repair invalid arguments."
        return None

    @property
    def retain_arguments_for_model(self) -> bool:
        return True

    @bounded_terminal_result
    @structured_invalid_arguments
    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        store = _require_knowledge_store(
            ctx,
            methods=_REMEMBER_KNOWLEDGE_STORE_METHODS,
            tool_name=self.spec.name,
        )
        if store is None:
            return _missing_knowledge_store_result()
        # Corroboration appends a revision to an existing entry instead of creating one.
        if await knowledge_not_admitted("modify" if args.get("same_as") is not None else "create"):
            return _knowledge_not_admitted_result()
        with tool_argument_validation():
            policy = _policy_for_running_agent(_copy_remember_knowledge_policy(self._policy))
            if (refusal := _session_write_refusal(policy, ctx)) is not None:
                return refusal
            same_as = _optional_entry_id(args, "same_as")
            reason = _optional_arg_string(args, "reason")
            if reason is not None and same_as is None:
                raise ValueError("Tool argument `reason` requires `same_as`.")
            text = _require_arg_string(args, "text")
            if len(text.encode("utf-8")) > self._max_text_bytes:
                raise ValueError(f"`text` must be at most {self._max_text_bytes} bytes.")
            kind = _optional_arg_string(args, "kind") or policy.default_kind
            self._validate_kind(kind, policy=policy)
            aspects = _optional_string_list(args, "aspects") or []
            title = _optional_arg_string(args, "title")
            metadata = _remember_metadata(ctx)
            labels, copied_labels = policy.labels_for(ctx.session_labels)
            basis = _optional_basis_args(args, "basis")
            valid_until = _optional_datetime_arg(args, "valid_until")
            cited = cited_sources(args)
            confidence = (
                None
                if self._policy.evidence_confidence is None or args.get("confidence") is None
                else unit_confidence(args["confidence"], "confidence")
            )
            if same_as is not None and (
                basis or valid_until is not None or cited or confidence is not None
            ):
                raise ValueError(
                    "Tool arguments `basis`, `valid_until`, `supporting`, `contradicting` and "
                    "`confidence` describe a new note; leave them out with `same_as`."
                )
            if same_as is None and policy.require_basis and not basis:
                raise ValueError(
                    "Tool argument `basis` is missing. " + KNOWLEDGE_BASIS_REQUIRED_NOTE
                )
            corroboration = (
                None
                if same_as is None
                else KnowledgeCorroboration(
                    session_id=ctx.session_id,
                    recorded_at=datetime.now(UTC),
                    reason=reason,
                )
            )
        if same_as is not None:
            assert corroboration is not None
            return await self._corroborate(
                store,
                ctx,
                target_id=same_as,
                corroboration=corroboration,
                policy=policy,
                labels=labels,
            )
        source_hash = knowledge_source_hash(text)
        with tool_argument_validation():
            operation_id = _knowledge_publication_operation_id(
                ctx.idempotency_key or f"remember_{uuid4().hex}"
            )
            intent_sha256 = _remember_request_intent_sha256(
                text=text,
                namespace=policy.default_namespace,
                labels=labels,
                kind=kind,
                visibility=policy.default_visibility,
                governance=policy.governance,
                created_by=ctx.agent_name or policy.default_created_by,
                session_id=ctx.session_id,
                aspects=aspects,
                title=title,
                metadata=metadata,
                chunk_target_bytes=self._chunk_target_bytes,
                max_chunks=self._max_chunks,
                basis=basis,
                valid_until=valid_until,
                cited=cited,
                confidence=confidence,
            )
        scope = ctx._runtime_knowledge_publication_scope
        reads: _InvocationOperationRegistry = (
            self._read_operations
            if scope is None
            else _ScopedReadOperations(self._read_operations, scope)
        )
        try:
            joined = await self._publication_owner.join_existing(
                operation_id,
                intent_sha256,
            )
        except KnowledgePublicationOperationConflict:
            return _knowledge_write_failed_result(
                entry_id=None,
                outcome="operation_conflict",
            )
        except KnowledgePublicationOwnerClosed:
            return _knowledge_write_failed_result(
                entry_id=None,
                outcome="publication_owner_closed",
            )
        if joined is not None:
            return joined.value
        if scope is not None and scope.sealed:
            # The calling application is shutting down; the shared tool stays open.
            return _knowledge_write_failed_result(
                entry_id=None,
                outcome="publication_owner_closed",
            )
        if not _remember_store_supports_owned_publication(store):
            return _knowledge_write_failed_result(
                entry_id=None,
                outcome="owned_publication_unsupported",
            )
        note_rules = KnowledgeNoteRules(
            similar=policy.refuse_similar, pending_caps=policy.pending_caps
        )
        if note_rules and not store.enforces_note_rules:
            return _knowledge_write_failed_result(
                entry_id=None,
                outcome="note_rules_unsupported",
            )
        try:
            prior_receipt = await _remember_load_publication_receipt(
                store,
                operation_id,
                operation_registry=reads,
            )
        except NotImplementedError:
            return _knowledge_write_failed_result(
                entry_id=None,
                outcome="owned_publication_unsupported",
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            return _knowledge_write_failed_result(
                entry_id=None,
                outcome="receipt_read_failed",
            )
        entry_id = (
            prior_receipt.entry_id
            if prior_receipt is not None
            else _remember_entry_id(
                content_knowledge_entry_id(
                    namespace=policy.default_namespace,
                    kind=kind,
                    source_hash=source_hash,
                ),
                _identity_labels_for_running_agent(copied_labels),
            )
        )
        revision_parent: KnowledgeEntry | None = None
        if prior_receipt is None:
            # Deduplication is best-effort, but the extension read still needs
            # an owned task boundary so store-originated cancellation cannot
            # impersonate cancellation of this run.
            existing_entry = await _remember_load_entry(
                store,
                entry_id,
                operation_registry=reads,
            )
            if (
                existing_entry is not None
                and ctx.idempotency_key is not None
                and existing_entry.source_id == ctx.session_id
            ):
                # This session wrote it: maybe another delivery of this very call, since the
                # read above. Then its receipt is the answer.
                try:
                    prior_receipt = await _remember_load_publication_receipt(
                        store, operation_id, operation_registry=reads
                    )
                except Exception:
                    return _knowledge_write_failed_result(
                        entry_id=None, outcome="receipt_read_failed"
                    )
                if prior_receipt is not None:
                    entry_id = prior_receipt.entry_id
                    existing_entry = None
            if existing_entry is not None:
                if _remember_entry_matches_material_and_scope(
                    existing_entry,
                    expected_entry_id=entry_id,
                    text=text,
                    source_hash=source_hash,
                    namespace=policy.default_namespace,
                    kind=kind,
                    visibility=policy.default_visibility,
                    required_labels=labels,
                ):
                    if _remember_existing_entry_is_live(existing_entry):
                        unrecorded = await _remember_unrecorded_evidence(
                            store, existing_entry, cited, confidence, operation_registry=reads
                        )
                        if unrecorded is not None:
                            return _remember_knowledge_already_known_result(
                                existing_entry, unrecorded=unrecorded
                            )
                        if not basis and valid_until is None:
                            return _remember_knowledge_already_known_result(existing_entry)
                        if _remember_validity_matches(existing_entry, basis, valid_until):
                            return await _remember_confirm_known_entry(
                                store,
                                existing_entry,
                                basis,
                                corroborate_kept=policy.corroborate_kept,
                            )
                        if existing_entry.status is not KnowledgeStatus.PENDING:
                            return _remember_knowledge_already_known_result(
                                existing_entry,
                                basis_note=_REMEMBER_KEPT_BASIS_NOT_RECORDED,
                            )
                        if existing_entry.confidence is not None or await _remember_has_evidence(
                            store, existing_entry, operation_registry=reads
                        ):
                            return _remember_knowledge_already_known_result(
                                existing_entry,
                                basis_note=_REMEMBER_EVIDENCED_BASIS_NOT_RECORDED,
                            )
                        # A pending note may say what it rests on in its next revision,
                        # which goes through the same activation rule as a new note. The
                        # revision rests on what this call gives, nothing carried over, so
                        # a retry that replays the receipt builds the same entry.
                    revision_parent = existing_entry
                elif existing_entry.source_hash == source_hash:
                    return _knowledge_write_failed_result(
                        entry_id=entry_id,
                        outcome="publication_conflict",
                    )
                elif existing_entry.source_hash != source_hash:
                    # A different payload occupies the content-derived id (for
                    # example a truncated-hash collision). Use an operation-bound
                    # fallback so concurrent delivery of one exact operation
                    # converges instead of choosing independent random identities.
                    entry_id = _remember_operation_fallback_entry_id(
                        entry_id,
                        operation_id,
                    )
        counted = 0
        if prior_receipt is None and cited:
            if any(source.is_entry and source.reference == entry_id for source in cited):
                return _remember_note_refused_result(
                    "cited_itself",
                    f"Not stored: {entry_id} is this very note, whose earlier revisions say "
                    "nothing for or against it. Leave it out.",
                )
            try:
                counted = await self._count_supporting(
                    store, cited, weighed=confidence is not None, reads=reads
                )
            except CitedEntryUnreadable as exc:
                return _remember_note_refused_result(
                    "cited_entry",
                    f"Not stored: there is no entry {exc.source.reference} at revision "
                    f"{exc.source.version} that this session can read. Cite entries as "
                    "read_knowledge or search_knowledge shows them, or leave this one out.",
                )
            except Exception:
                return _knowledge_write_failed_result(
                    entry_id=None, outcome="cited_evidence_check_failed"
                )
        with tool_argument_validation():
            request = KnowledgeIndexRequest(
                text=text,
                entry_id=entry_id,
                namespace=policy.default_namespace,
                labels=labels,
                kind=kind,
                visibility=policy.default_visibility,
                status=KnowledgeStatus.PENDING,
                created_by_type=KnowledgeActorType.MODEL,
                created_by=ctx.agent_name or policy.default_created_by,
                source_type="tool",
                source_uri=f"cayu://sessions/{ctx.session_id}",
                source_id=ctx.session_id,
                aspects=aspects,
                title=title,
                metadata=metadata,
                chunk_metadata=metadata,
                chunk_target_bytes=self._chunk_target_bytes,
                max_chunks=self._max_chunks,
                skip_unchanged=False,
            )
            result = KnowledgeIndexer().build(request)
            if revision_parent is not None:
                result = _remember_result_for_successor(result, revision_parent)
            if result.truncated:
                raise ValueError("`text` exceeds the configured remember_knowledge chunk capacity.")
        built = result

        async def replay(prior_receipt: KnowledgePublicationReceipt) -> ToolResult:
            """The answer for a call whose note is stored, checked against its receipts."""

            result = _remember_result_with_receipt_identity(built, prior_receipt)
            with tool_argument_validation():
                result = _remember_result_with_validity(result, basis, valid_until)
            try:
                activation_receipt = await _remember_load_activation_receipt(
                    store,
                    operation_id,
                    operation_registry=reads,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                return _knowledge_write_failed_result(
                    entry_id=None,
                    outcome="activation_receipt_read_failed",
                )
            if activation_receipt is None:
                return _knowledge_write_failed_result(
                    entry_id=None,
                    outcome="activation_receipt_missing",
                )
            activation_authority = activation_receipt.authority
            result = copy_knowledge_index_result(
                result.model_copy(
                    update={
                        "entry": entry_with_recorded_confidence(
                            result.entry,
                            confidence,
                            activation_authority.request.candidate_entry,
                        )
                    }
                )
            )
            if not _remember_activation_matches_governance(
                activation_authority,
                governance=policy.governance,
                model_identity=ctx.agent_name or policy.default_created_by,
                access_scope=store.bound_access_scope(),
            ):
                return _knowledge_write_failed_result(
                    entry_id=None,
                    outcome="receipt_conflict",
                )
            status = (
                KnowledgeStatus.ACTIVE
                if activation_authority.decision.disposition
                is KnowledgeActivationDisposition.ACTIVATE
                else KnowledgeStatus.PENDING
            )
            result = copy_knowledge_index_result(
                result.model_copy(
                    update={"entry": result.entry.model_copy(update={"status": status})}
                )
            )
            observation = await _remember_observe_owned_publication(
                store,
                result=result,
                operation_id=operation_id,
                receipt=prior_receipt,
                activation_authority=activation_authority,
                operation_registry=reads,
                cited=cited,
            )
            if observation.confirmed:
                return _remember_knowledge_replayed_result(result)
            return _knowledge_write_failed_result(
                # The receipt is extension-owned and has not authenticated its
                # identity against the requested publication. Keep its entry id
                # out of model-visible failure evidence, but do not turn an
                # unavailable confirmation read into an identity conflict.
                entry_id=None,
                outcome=(
                    "receipt_conflict"
                    if observation.receipt_incompatible
                    else "receipt_read_failed"
                ),
            )

        if prior_receipt is not None:
            return await replay(prior_receipt)
        with tool_argument_validation():
            result = _remember_result_with_validity(result, basis, valid_until)
            result = copy_knowledge_index_result(
                result.model_copy(
                    update={
                        "entry": entry_with_confidence(
                            result.entry,
                            confidence,
                            policy.evidence_confidence,
                            cited=cited,
                            counted=counted,
                        )
                    }
                )
            )
        return await self._await_owned_publication(
            store=store,
            result=result,
            operation_id=operation_id,
            source_hash=source_hash,
            namespace=policy.default_namespace,
            kind=kind,
            visibility=policy.default_visibility,
            required_labels=labels,
            governance=policy.governance,
            activation_policy=self._activation_policy,
            access_scope=store.bound_access_scope(),
            model_identity=ctx.agent_name or policy.default_created_by,
            intent_sha256=intent_sha256,
            scope=scope,
            reads=reads,
            note_rules=note_rules or None,
            corroborate_kept=policy.corroborate_kept,
            replay=replay,
            cited=cited,
        )

    async def _count_supporting(
        self,
        store: Any,
        cited: tuple[CitedSource, ...],
        *,
        weighed: bool,
        reads: _InvocationOperationRegistry,
    ) -> int:
        """How many cited sources support the note, once every cited entry can be read.

        The application's test is asked only when a confidence is ``weighed`` by the answer.
        """

        async def load(cited_id: str, revision: int | None) -> KnowledgeEntry | None:
            async def read() -> KnowledgeEntry | None:
                entry = await store.get_entry(
                    cited_id, **({} if revision is None else {"revision": revision})
                )
                return None if entry is None else copy_knowledge_entry(entry)

            try:
                return await _corroboration_read(read, operation_registry=reads)
            except KnowledgeAccessDenied:
                return None

        return await supporting_sources_that_count(
            cited,
            load,
            is_live=_remember_existing_entry_is_live,
            counts=self._counts_as_evidence if weighed else None,
        )

    async def _await_owned_publication(
        self,
        *,
        store: Any,
        result: Any,
        operation_id: str,
        source_hash: str,
        namespace: str,
        kind: str,
        visibility: KnowledgeVisibility,
        required_labels: dict[str, str],
        governance: KnowledgeGovernanceConfig,
        activation_policy: KnowledgeActivationPolicy | None,
        access_scope: KnowledgeAccessScope,
        model_identity: str,
        intent_sha256: str,
        scope: KnowledgePublicationScope | None,
        reads: _InvocationOperationRegistry,
        note_rules: KnowledgeNoteRules | None,
        corroborate_kept: bool,
        replay: Callable[[KnowledgePublicationReceipt], Awaitable[ToolResult]],
        cited: tuple[CitedSource, ...],
    ) -> ToolResult:
        return await self._run_owned(
            operation_id,
            intent_sha256,
            lambda: _remember_publish_or_replay(
                store,
                result=result,
                operation_id=operation_id,
                source_hash=source_hash,
                namespace=namespace,
                kind=kind,
                visibility=visibility,
                required_labels=required_labels,
                governance=governance,
                activation_policy=activation_policy,
                access_scope=access_scope,
                model_identity=model_identity,
                operation_registry=reads,
                note_refusal=self._note_refusal,
                note_rules=note_rules,
                corroborate_kept=corroborate_kept,
                replay=replay,
                cited=cited,
            ),
            scope=scope,
        )

    async def _run_owned(
        self,
        operation_id: str,
        intent_sha256: str,
        operation_factory: Any,
        *,
        scope: KnowledgePublicationScope | None,
    ) -> ToolResult:
        """Run or join one retained publication and report owner failures."""

        try:
            publication = await self._publication_owner.run(
                operation_id,
                intent_sha256,
                operation_factory,
                scope=scope,
            )
        except KnowledgePublicationOperationConflict:
            return _knowledge_write_failed_result(
                entry_id=None,
                outcome="operation_conflict",
            )
        except KnowledgePublicationCapacityExhausted:
            return _knowledge_write_failed_result(
                entry_id=None,
                outcome="publication_capacity_exhausted",
            )
        except KnowledgePublicationOwnerClosed:
            return _knowledge_write_failed_result(
                entry_id=None,
                outcome="publication_owner_closed",
            )
        return publication.value

    async def _corroborate(
        self,
        store: Any,
        ctx: ToolContext,
        *,
        target_id: str,
        corroboration: KnowledgeCorroboration,
        policy: RememberKnowledgePolicy,
        labels: dict[str, str],
    ) -> ToolResult:
        """Record the calling session as another source of ``target_id``."""

        # One retained publication per session and target, whatever the call's idempotency
        # key, so concurrent deliveries of the same corroboration join one another.
        operation_id = _corroboration_operation_id(
            namespace=policy.default_namespace,
            entry_id=target_id,
            session_id=corroboration.session_id,
        )
        intent_sha256 = sha256(
            canonical_durable_json_bytes(
                {
                    "contract": "cayu.remember_knowledge.corroboration_intent.v1",
                    "entry_id": target_id,
                    "session_id": corroboration.session_id,
                    "reason": corroboration.reason,
                    "namespace": policy.default_namespace,
                    "labels": labels,
                    "corroborate_kept": policy.corroborate_kept,
                },
                "remember knowledge corroboration intent",
            )
        ).hexdigest()
        scope = ctx._runtime_knowledge_publication_scope
        reads: _InvocationOperationRegistry = (
            self._read_operations
            if scope is None
            else _ScopedReadOperations(self._read_operations, scope)
        )
        if scope is not None and scope.sealed:
            return _knowledge_write_failed_result(
                entry_id=None,
                outcome="publication_owner_closed",
            )
        if not _remember_store_supports_owned_publication(store):
            return _knowledge_write_failed_result(
                entry_id=None,
                outcome="owned_publication_unsupported",
            )
        return await self._run_owned(
            operation_id,
            intent_sha256,
            lambda: _corroborate_owned(
                store,
                target_id=target_id,
                corroboration=corroboration,
                namespace=policy.default_namespace,
                labels=labels,
                corroborate_kept=policy.corroborate_kept,
                operation_registry=reads,
            ),
            scope=scope,
        )

    async def aclose(self, *, timeout_s: float = 10.0) -> bool:
        """Seal and drain publications retained beyond their invoking callers."""

        return await self._knowledge_publication_lifecycle.aclose(timeout_s=timeout_s)

    async def __aenter__(self) -> RememberKnowledgeTool:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    def _validate_kind(self, kind: str, *, policy: RememberKnowledgePolicy) -> None:
        if policy.allowed_kinds is not None and kind not in policy.allowed_kinds:
            allowed = ", ".join(policy.allowed_kinds)
            raise ValueError(f"`kind` must be one of: {allowed}.")


@dataclass(frozen=True)
class _RememberPublicationObservation:
    confirmed: bool = False
    receipt_present: bool = False
    receipt_absent: bool = False
    receipt_incompatible: bool = False


def _remember_request_intent_sha256(
    *,
    text: str,
    namespace: str,
    labels: dict[str, str],
    kind: str,
    visibility: KnowledgeVisibility,
    governance: KnowledgeGovernanceConfig,
    created_by: str,
    session_id: str,
    aspects: list[str],
    title: str | None,
    metadata: dict[str, Any],
    chunk_target_bytes: int,
    max_chunks: int,
    basis: list[dict[str, Any]] | None = None,
    valid_until: datetime | None = None,
    cited: tuple[CitedSource, ...] = (),
    confidence: float | None = None,
) -> str:
    """Fingerprint caller authority before any retry-side store operation."""

    material: dict[str, Any] = {
        "contract": "cayu.remember_knowledge.request_intent.v1",
        "text": text,
        "namespace": namespace,
        "labels": labels,
        "kind": kind,
        "visibility": visibility.value,
        "governance": governance.model_dump(mode="json"),
        "created_by_type": KnowledgeActorType.MODEL.value,
        "created_by": created_by,
        "source_type": "tool",
        "source_uri": f"cayu://sessions/{session_id}",
        "source_id": session_id,
        "aspects": aspects,
        "title": title,
        "metadata": metadata,
        "chunk_metadata": metadata,
        "chunk_target_bytes": chunk_target_bytes,
        "max_chunks": max_chunks,
    }
    # Only when given, so a note without them keeps the intent it had before they existed.
    if basis:
        material["basis"] = basis
    if valid_until is not None:
        material["valid_until"] = valid_until.isoformat()
    if cited:
        material["cited"] = [
            [source.role.value, source.kind, source.reference, source.version] for source in cited
        ]
    if confidence is not None:
        material["confidence"] = confidence
    return sha256(
        canonical_durable_json_bytes(material, "remember knowledge publication intent")
    ).hexdigest()


async def _remember_load_publication_receipt(
    store: Any,
    operation_id: str,
    *,
    operation_registry: _InvocationOperationRegistry,
) -> KnowledgePublicationReceipt | None:
    async def operation_factory(
        store: Any = store,
        operation_id: str = operation_id,
    ) -> KnowledgePublicationReceipt | None:
        receipt = await store.load_entry_publication_receipt(operation_id)
        return None if receipt is None else copy_knowledge_publication_receipt(receipt)

    pending = await_invocation_operation(
        operation_factory,
        request_child_cancellation=False,
        abandon_on_caller_cancellation=True,
        operation_registry=operation_registry,
    )
    del operation_factory
    outcome = await pending
    del pending
    uncontainable_failure = _remember_uncontainable_store_failure(outcome.error)
    if uncontainable_failure is not None:
        raise uncontainable_failure
    if outcome.cancellation is not None:
        cause = _remember_cancellation_cause(outcome.error, settled=False)
        raise outcome.cancellation from cause
    if isinstance(outcome.error, asyncio.CancelledError):
        raise RuntimeError(
            "Knowledge receipt lookup was cancelled without caller cancellation."
        ) from None
    if isinstance(outcome.error, BaseExceptionGroup):
        raise RuntimeError("Knowledge receipt lookup reported multiple failures.") from None
    if outcome.error is not None:
        raise outcome.error
    return outcome.result


async def _remember_load_activation_receipt(
    store: Any,
    operation_id: str,
    *,
    operation_registry: _InvocationOperationRegistry,
) -> KnowledgeActivationReceipt | None:
    async def operation_factory(
        store: Any = store,
        operation_id: str = operation_id,
    ) -> KnowledgeActivationReceipt | None:
        receipt = await store.load_activation_receipt(operation_id)
        return None if receipt is None else copy_knowledge_activation_receipt(receipt)

    pending = await_invocation_operation(
        operation_factory,
        request_child_cancellation=False,
        abandon_on_caller_cancellation=True,
        operation_registry=operation_registry,
    )
    outcome = await pending
    uncontainable_failure = _remember_uncontainable_store_failure(outcome.error)
    if uncontainable_failure is not None:
        raise uncontainable_failure
    if outcome.cancellation is not None:
        raise outcome.cancellation from None
    if outcome.error is not None:
        raise outcome.error
    return outcome.result


async def _remember_load_entry(
    store: Any,
    entry_id: str,
    *,
    operation_registry: _InvocationOperationRegistry,
) -> KnowledgeEntry | None:
    """Load one entry without trusting extension-owned cancellation or output."""

    async def operation_factory(
        store: Any = store,
        entry_id: str = entry_id,
    ) -> KnowledgeEntry | None:
        entry = await store.get_entry(entry_id)
        return None if entry is None else copy_knowledge_entry(entry)

    pending = await_invocation_operation(
        operation_factory,
        request_child_cancellation=False,
        abandon_on_caller_cancellation=True,
        operation_registry=operation_registry,
    )
    del operation_factory
    outcome = await pending
    del pending
    uncontainable_failure = _remember_uncontainable_store_failure(outcome.error)
    if uncontainable_failure is not None:
        raise uncontainable_failure
    if outcome.cancellation is not None:
        raise outcome.cancellation from None
    if outcome.error is not None or outcome.result is None:
        # These reads only optimize deduplication and conflict recovery. A
        # bounded extension failure must not abort or redefine publication.
        return None
    return outcome.result


def _remember_store_supports_owned_publication(store: Any) -> bool:
    if type(store) is _ScopedKnowledgeStoreHandle:
        store = store._store
    store_type = type(store)
    return (
        getattr(store_type, "publish_entry_revision", None)
        is not KnowledgeStore.publish_entry_revision
        and getattr(store_type, "load_entry_publication_receipt", None)
        is not KnowledgeStore.load_entry_publication_receipt
        and getattr(store_type, "load_activation_receipt", None)
        is not KnowledgeStore.load_activation_receipt
    )


def _remember_publication_conflict(
    failure: BaseException | None,
) -> tuple[bool, str | None]:
    """Detach bounded conflict evidence from an extension-owned exception."""

    # Subclasses can override attribute access. Exact-type admission plus
    # object-level state lookup prevents extension code from running while the
    # runtime classifies the failure.
    if type(failure) is KnowledgeRevisionConflict:
        return True, "revision_conflict"
    if type(failure) is not KnowledgePublicationConflict:
        return False, None
    try:
        state = object.__getattribute__(failure, "__dict__")
    except BaseException:
        return False, None
    if type(state) is not dict:
        return False, None
    reason = state.get("reason")
    if type(reason) is not str:
        return False, None
    try:
        reason = require_clean_nonblank(reason, "reason")
    except (TypeError, ValueError):
        return False, None
    return True, reason


def _remember_deterministic_publication_failure(
    failure: BaseException | None,
) -> str | None:
    """Classify exact built-in failures that prove publication did not commit."""

    # Keep this exact-type boundary aligned with `_remember_publication_conflict`.
    # An extension-owned subclass can redefine exception behavior and does not
    # carry the built-in store's atomic no-commit guarantee.
    if type(failure) is KnowledgeAccessDenied:
        return "access_denied"
    if type(failure) is KnowledgeChunkConflict:
        return "publication_conflict"
    if type(failure) is KnowledgeRevisionConflict:
        return "publication_conflict"
    if type(failure) is KnowledgeBasisRequired:
        # The store's basis requirement refused the note before writing anything.
        return "basis_required"
    return None


#: Outcomes of a write that failed, given after its receipt was looked for.
_REMEMBER_SETTLED_WRITE_FAILURES = frozenset(
    {
        "access_denied",
        "ambiguous_publication",
        "basis_required",
        "invalid_publication_result",
        "publication_conflict",
        "store_cancelled",
    }
)


async def _remember_publish_or_replay(
    store: Any,
    *,
    operation_id: str,
    operation_registry: _InvocationOperationRegistry,
    replay: Callable[[KnowledgePublicationReceipt], Awaitable[ToolResult]],
    **publication: Any,
) -> ToolResult:
    """Publish a note, unless another delivery of the same call stored it meanwhile.

    That can happen at any point: while the application's rule or the activation policy is
    asked, or during the write. A failed write has looked for its receipt already; any other
    answer that says the note wasn't stored is given only after looking for it. So is an
    operation conflict: the other delivery dated its ``basis`` itself, which only a note
    built from its receipt matches.
    """

    result = await _remember_publish_owned(
        store, operation_id=operation_id, operation_registry=operation_registry, **publication
    )
    answer = result.structured or {}
    if (
        answer.get("written")
        or answer.get("publication_replayed")
        or answer.get("outcome") in _REMEMBER_SETTLED_WRITE_FAILURES
    ):
        return result
    try:
        receipt = await _remember_load_publication_receipt(
            store, operation_id, operation_registry=operation_registry
        )
    except Exception:
        # A failure stands as it is; a refusal can't be given without knowing.
        if result.is_error:
            return result
        return _knowledge_write_failed_result(entry_id=None, outcome="receipt_read_failed")
    if receipt is None:
        return result
    replayed = await replay(receipt)
    # What the receipts don't bear out (another call's operation id) keeps its own error.
    return result if result.is_error and replayed.is_error else replayed


async def _remember_publish_owned(
    store: Any,
    *,
    result: Any,
    operation_id: str,
    source_hash: str,
    namespace: str,
    kind: str,
    visibility: KnowledgeVisibility,
    required_labels: dict[str, str],
    governance: KnowledgeGovernanceConfig,
    activation_policy: KnowledgeActivationPolicy | None,
    access_scope: KnowledgeAccessScope,
    model_identity: str,
    operation_registry: _InvocationOperationRegistry,
    note_refusal: ApplicationNoteRefusal | None = None,
    note_rules: KnowledgeNoteRules | None = None,
    corroborate_kept: bool = False,
    cited: tuple[CitedSource, ...] = (),
) -> ToolResult:
    if note_refusal is not None:
        refused = await _remember_application_refusal(
            copy_knowledge_entry(result.entry), note_refusal
        )
        if refused is not None:
            return refused
    # Keep reconciliation authority detached from mutable objects handed to an
    # extension store. The public store hook receives its own normalized copies,
    # so in-place adapter normalization cannot redefine the operation Cayu later
    # authenticates from the receipt.
    result = copy_knowledge_index_result(result)
    try:
        activation_request = prepare_knowledge_activation_request(
            result.entry,
            result.chunks,
            evidence=cited_evidence(cited, result.entry),
            access_scope=access_scope,
            operation_id=operation_id,
            governance_mode=governance.mode,
            source=KnowledgeActivationSource.MODEL_TOOL,
            expected_revision=_remember_expected_revision(result.entry),
            forbidden_authority_identities=(model_identity,),
        )
        activation_authority = await decide_knowledge_activation(
            activation_request,
            config=governance,
            policy=activation_policy,
        )
    except asyncio.CancelledError:
        raise
    except KnowledgeActivationPolicyError as exc:
        return _knowledge_write_failed_result(entry_id=None, outcome=exc.code)
    except (TypeError, ValueError):
        return _knowledge_write_failed_result(
            entry_id=None,
            outcome="activation_request_invalid",
        )
    if activation_authority.decision.disposition is KnowledgeActivationDisposition.REJECT:
        return _remember_knowledge_rejected_result(
            result,
            code=activation_authority.decision.code,
        )
    status = (
        KnowledgeStatus.ACTIVE
        if activation_authority.decision.disposition is KnowledgeActivationDisposition.ACTIVATE
        else KnowledgeStatus.PENDING
    )
    result = copy_knowledge_index_result(
        result.model_copy(update={"entry": result.entry.model_copy(update={"status": status})})
    )
    try:
        publication = prepare_knowledge_publication(
            result.entry,
            result.chunks,
            evidence=cited_evidence(cited, result.entry),
            operation_id=operation_id,
            expected_revision=_remember_expected_revision(result.entry),
            activation_authority=activation_authority,
        )
    except ValueError:
        # A reviewer couldn't read this much evidence, so the note can't wait for one.
        return _knowledge_write_failed_result(entry_id=None, outcome="publication_invalid")
    _, publication_entry, publication_chunks, publication_evidence, _ = publication
    store_entry = copy_knowledge_entry(publication_entry)
    store_chunks = [copy_knowledge_chunk(chunk) for chunk in publication_chunks]
    store_activation_authority = copy_knowledge_activation_authority(activation_authority)

    async def operation_factory(
        store: Any = store,
        entry: KnowledgeEntry = store_entry,
        chunks: list[KnowledgeChunk] = store_chunks,
        evidence: list[KnowledgeEvidence] = publication_evidence,
        operation_id: str = operation_id,
        activation_authority: KnowledgeActivationAuthority = store_activation_authority,
    ) -> KnowledgePublicationReceipt:
        return copy_knowledge_publication_receipt(
            await store.publish_entry_revision(
                entry,
                chunks,
                # Only when there is some, for a store of an application's own that takes none.
                **({"evidence": evidence} if evidence else {}),
                operation_id=operation_id,
                expected_revision=_remember_expected_revision(entry),
                activation_authority=activation_authority,
                note_rules=note_rules,
            )
        )

    pending = await_invocation_operation(
        operation_factory,
        # Invoking callers only await the outer retained publication through a
        # shield. Cancellation reaching this owner is therefore lifecycle
        # shutdown, where its exact extension child must receive the same stop
        # request so cooperative adapters cannot outlive the event loop.
        request_child_cancellation=True,
    )
    del operation_factory
    outcome = await pending
    del pending
    uncontainable_failure = _remember_uncontainable_store_failure(outcome.error)
    if uncontainable_failure is not None:
        raise uncontainable_failure
    if outcome.cancellation is not None:
        # Invoking callers cannot cancel this retained owner through its shield.
        # Cancellation here is lifecycle shutdown: do not dispatch fresh reads
        # after the event loop has begun cancelling its task snapshot. A later
        # process reconciles any remote commit through the durable receipt.
        cause = _remember_cancellation_cause(outcome.error, settled=False)
        raise outcome.cancellation from cause

    failure = (
        RuntimeError("Knowledge publication reported multiple failures.")
        if isinstance(outcome.error, BaseExceptionGroup)
        else outcome.error
    )
    failure_is_conflict, conflict_reason = _remember_publication_conflict(failure)
    deterministic_failure_outcome = _remember_deterministic_publication_failure(failure)
    returned_receipt: KnowledgePublicationReceipt | None = None
    if failure is None:
        try:
            if not isinstance(outcome.result, KnowledgePublicationReceipt):
                raise TypeError("Publication result is not a knowledge receipt.")
            returned_receipt = copy_knowledge_publication_receipt(outcome.result)
        except (TypeError, ValueError):
            failure = RuntimeError("Knowledge store returned an invalid publication receipt.")
    confirmed = False
    operation_receipt_present = False
    operation_receipt_absent = False
    operation_receipt_conflict = False
    try:
        observation = await _remember_observe_owned_publication(
            store,
            result=result,
            operation_id=operation_id,
            receipt=returned_receipt,
            activation_authority=activation_authority,
            operation_registry=operation_registry,
            cited=cited,
        )
        confirmed = observation.confirmed
        operation_receipt_present = observation.receipt_present
        operation_receipt_absent = observation.receipt_absent
        if not confirmed:
            try:
                durable_receipt = await _remember_load_publication_receipt(
                    store,
                    operation_id,
                    operation_registry=operation_registry,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                durable_receipt = None
            else:
                if durable_receipt is None:
                    operation_receipt_absent = True
                else:
                    operation_receipt_present = True
            if durable_receipt is not None:
                reconciled_result = _remember_result_with_receipt_identity(
                    result,
                    durable_receipt,
                )
                reconciled_authority = activation_authority
                try:
                    durable_activation = await _remember_load_activation_receipt(
                        store,
                        operation_id,
                        operation_registry=operation_registry,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    durable_activation = None
                if durable_activation is not None:
                    durable_authority = durable_activation.authority
                    if _remember_activation_authorities_equivalent(
                        activation_authority,
                        durable_authority,
                    ):
                        reconciled_authority = durable_authority
                        durable_status = (
                            KnowledgeStatus.ACTIVE
                            if durable_authority.decision.disposition
                            is KnowledgeActivationDisposition.ACTIVATE
                            else KnowledgeStatus.PENDING
                        )
                        reconciled_result = copy_knowledge_index_result(
                            reconciled_result.model_copy(
                                update={
                                    "entry": reconciled_result.entry.model_copy(
                                        update={"status": durable_status}
                                    )
                                }
                            )
                        )
                observation = await _remember_observe_owned_publication(
                    store,
                    result=reconciled_result,
                    operation_id=operation_id,
                    receipt=durable_receipt,
                    activation_authority=reconciled_authority,
                    operation_registry=operation_registry,
                    cited=cited,
                )
                confirmed = observation.confirmed
                operation_receipt_present |= observation.receipt_present
                operation_receipt_absent |= observation.receipt_absent
                # The first pass may differ only because a concurrent exact
                # publication supplied the durable entry identity. Only this
                # receipt-reconstructed pass can prove an operation conflict.
                operation_receipt_conflict = observation.receipt_incompatible
                if confirmed:
                    result = reconciled_result
    except asyncio.CancelledError as cancellation:
        # This task is the retained owner, so only lifecycle shutdown can
        # cancel it. Leave acknowledgement-loss reconciliation to the durable
        # operation identity instead of starting another shutdown-time read.
        cause = _remember_cancellation_cause(failure, settled=False)
        raise cancellation from cause
    if confirmed:
        replayed_publication = (returned_receipt is not None and returned_receipt.replayed) or (
            failure_is_conflict and conflict_reason == "operation_mismatch"
        )
        if replayed_publication:
            return _remember_knowledge_replayed_result(result)
        return _remember_knowledge_success_result(
            result.model_copy(update={"written": True}),
            post_write_error=(
                None
                if failure is None or failure_is_conflict
                else "publication_acknowledgement_lost"
            ),
        )
    publication_absence_confirmed = operation_receipt_absent and not operation_receipt_present
    if type(failure) is KnowledgeNoteRefused and publication_absence_confirmed:
        return _remember_note_rule_refused_result(failure, corroborate_kept=corroborate_kept)
    if failure_is_conflict and operation_receipt_conflict:
        outcome_code = "operation_conflict"
    elif failure_is_conflict and conflict_reason in {
        "entry_occupied",
        "concurrent_occupancy",
        "revision_conflict",
    }:
        winner = await _remember_live_matching_entry(
            store,
            entry_id=result.entry.id,
            text=result.entry.text,
            source_hash=source_hash,
            namespace=namespace,
            kind=kind,
            visibility=visibility,
            required_labels=required_labels,
            operation_registry=operation_registry,
        )
        if winner is not None:
            return _remember_knowledge_already_known_result(
                winner,
                unrecorded=await _remember_unrecorded_evidence(
                    store,
                    winner,
                    cited,
                    requested_confidence(result.entry),
                    operation_registry=operation_registry,
                ),
            )
        outcome_code = (
            "publication_conflict" if publication_absence_confirmed else "ambiguous_publication"
        )
    elif failure_is_conflict and publication_absence_confirmed:
        outcome_code = "publication_conflict"
    elif failure_is_conflict:
        outcome_code = "ambiguous_publication"
    elif deterministic_failure_outcome is not None and publication_absence_confirmed:
        outcome_code = deterministic_failure_outcome
    elif isinstance(failure, asyncio.CancelledError):
        outcome_code = "store_cancelled"
    elif failure is None and (operation_receipt_conflict or publication_absence_confirmed):
        outcome_code = "invalid_publication_result"
    else:
        outcome_code = "ambiguous_publication"
    return _knowledge_write_failed_result(
        entry_id=result.entry.id,
        outcome=outcome_code,
    )


async def _remember_application_refusal(
    note: KnowledgeEntry, note_refusal: ApplicationNoteRefusal
) -> ToolResult | None:
    """The result for a note the application's own rule refuses; ``None`` when it may go on."""

    try:
        reason = note_refusal(note)
        if inspect.isawaitable(reason):
            reason = await reason
        if reason is None:
            return None
        if type(reason) is not str or not reason.strip():
            raise TypeError("note_refusal must return a reason or None.")
    except Exception:
        return _knowledge_write_failed_result(entry_id=None, outcome="note_refusal_failed")
    return _remember_note_refused_result("application", f"Not stored: {reason}")


def _remember_note_rule_refused_result(
    refused: KnowledgeNoteRefused, *, corroborate_kept: bool
) -> ToolResult:
    """Tell the model which rule refused its note and what it can do instead.

    A similar entry is named by its id and status alone. A pending one's title and text are
    unreviewed, and a check at use may be withholding a kept one's. How close the note came
    isn't said either: repeated tries could home in on a text the model isn't shown.
    """

    if refused.cap is not None:
        keys = ", ".join(f"`{key}`" for key in refused.cap.labels)
        group = f" with the same {keys}" if keys else ""
        return _remember_note_refused_result(
            "pending_cap",
            f"Not stored: {refused.cap.most} or more notes{group} already wait for a person's "
            "review, as many as this application lets wait. Don't propose another until some "
            "are reviewed. If a pending entry you know of states this fact, pass its id as "
            "`same_as` instead.",
            pending_cap={"labels": list(refused.cap.labels), "most": refused.cap.most},
        )
    assert refused.entry_id is not None and refused.status is not None
    if refused.status is KnowledgeStatus.ARCHIVED:
        # The reviewer's reason was written for people and isn't passed on.
        return _remember_note_refused_result(
            "similar",
            f"Not stored: a reviewer already turned down much the same note (entry "
            f"{refused.entry_id}). Don't propose it again in other words. If you found "
            "something that note didn't say, propose only that.",
            similar_to={"entry_id": refused.entry_id, "status": refused.status.value},
        )
    # Whether that entry takes another source is the call's to say, as it is written: its
    # sources, the session's grant and a review in progress decide. Only what this policy
    # never allows is left out.
    advice = (
        f'If this session checked the same fact, try same_as="{refused.entry_id}" to record it '
        "as another source of that entry."
        if _corroboration_takes_status(refused.status, corroborate_kept=corroborate_kept)
        else "There is nothing more to record for the same fact."
    )
    return _remember_note_refused_result(
        "similar",
        f"Not stored: {refused.status.value} entry {refused.entry_id} already says much the "
        f"same. {advice} If you found something that entry doesn't say, propose only that.",
        similar_to={"entry_id": refused.entry_id, "status": refused.status.value},
    )


def _remember_note_refused_result(reason: str, content: str, **details: Any) -> ToolResult:
    """An intended refusal, like an activation policy's: not a failed write."""

    return ToolResult(
        content=content,
        structured={
            "entry": None,
            "written": False,
            "already_known": False,
            "status": None,
            "refused": reason,
            **details,
        },
    )


async def _remember_confirm_owned_publication(
    store: Any,
    *,
    result: Any,
    operation_id: str,
    activation_authority: KnowledgeActivationAuthority,
    receipt: KnowledgePublicationReceipt | None = None,
    operation_registry: _InvocationOperationRegistry,
) -> bool:
    observation = await _remember_observe_owned_publication(
        store,
        result=result,
        operation_id=operation_id,
        receipt=receipt,
        activation_authority=activation_authority,
        operation_registry=operation_registry,
    )
    return observation.confirmed


async def _remember_observe_owned_publication(
    store: Any,
    *,
    result: Any,
    operation_id: str,
    activation_authority: KnowledgeActivationAuthority,
    receipt: KnowledgePublicationReceipt | None = None,
    operation_registry: _InvocationOperationRegistry,
    cited: tuple[CitedSource, ...] = (),
) -> _RememberPublicationObservation:
    try:
        durable_receipt = await _remember_load_publication_receipt(
            store,
            operation_id,
            operation_registry=operation_registry,
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        return _RememberPublicationObservation()
    if durable_receipt is None:
        return _RememberPublicationObservation(receipt_absent=True)
    try:
        activation_receipt = await _remember_load_activation_receipt(
            store,
            operation_id,
            operation_registry=operation_registry,
        )
        if (
            activation_receipt is None
            or activation_receipt.authority != activation_authority
            or activation_receipt.publication_request_sha256 != durable_receipt.request_sha256
            or activation_receipt.committed_at != durable_receipt.committed_at
        ):
            return _RememberPublicationObservation(
                receipt_present=True,
                receipt_incompatible=True,
            )
        if receipt is not None and _remember_receipt_identity(
            receipt
        ) != _remember_receipt_identity(durable_receipt):
            return _RememberPublicationObservation(
                receipt_present=True,
                receipt_incompatible=True,
            )
        _, expected_entry, _, _, request_sha256 = prepare_knowledge_publication(
            result.entry,
            result.chunks,
            evidence=cited_evidence(cited, result.entry),
            operation_id=operation_id,
            expected_revision=_remember_expected_revision(result.entry),
            activation_authority=activation_authority,
        )
        confirmed = (
            durable_receipt.operation_id == operation_id
            and durable_receipt.entry_id == expected_entry.id
            and durable_receipt.entry_revision == expected_entry.revision
            and durable_receipt.expected_revision == _remember_expected_revision(expected_entry)
            and durable_receipt.request_sha256 == request_sha256
            and durable_receipt.entry_created_at == expected_entry.created_at
            and durable_receipt.entry_updated_at == expected_entry.updated_at
        )
        return _RememberPublicationObservation(
            confirmed=confirmed,
            receipt_present=True,
            receipt_incompatible=not confirmed,
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        return _RememberPublicationObservation(
            receipt_present=True,
            receipt_incompatible=True,
        )


def _remember_uncontainable_store_failure(
    error: BaseException | None,
) -> BaseException | None:
    """Return a fatal/unclassifiable extension signal, if one is present."""

    if error is None:
        return None
    pending = [error]
    visited: set[int] = set()
    while pending:
        candidate = pending.pop()
        if id(candidate) in visited:
            continue
        visited.add(id(candidate))
        if isinstance(candidate, (GeneratorExit, KeyboardInterrupt, SystemExit)):
            return error
        if isinstance(candidate, BaseExceptionGroup):
            children = exception_group_children(candidate)
            if children is None:
                return error
            pending.extend(children)
        elif not isinstance(candidate, Exception | asyncio.CancelledError):
            return error
    return None


def _remember_receipt_identity(receipt: KnowledgePublicationReceipt) -> tuple[object, ...]:
    copied = copy_knowledge_publication_receipt(receipt)
    return (
        copied.operation_id,
        copied.entry_id,
        copied.entry_revision,
        copied.expected_revision,
        copied.request_sha256,
        copied.entry_created_at,
        copied.entry_updated_at,
        copied.committed_at,
    )


def _remember_activation_authorities_equivalent(
    left: KnowledgeActivationAuthority,
    right: KnowledgeActivationAuthority,
) -> bool:
    """Compare exact intent while allowing one operation-bound fallback entry id."""

    left = copy_knowledge_activation_authority(left)
    right = copy_knowledge_activation_authority(right)
    left_decision = left.decision.model_dump(mode="json")
    right_decision = right.decision.model_dump(mode="json")
    left_decision.pop("request_sha256")
    right_decision.pop("request_sha256")
    if left_decision != right_decision:
        return False

    def request_material(authority: KnowledgeActivationAuthority) -> dict[str, Any]:
        material = authority.request.model_dump(mode="json")
        entry = material["candidate_entry"]
        for key in ("id", "revision", "created_at", "updated_at"):
            entry.pop(key)
        for chunk in material["chunks"]:
            for key in ("id", "entry_id", "entry_revision"):
                chunk.pop(key)
        for evidence in material["evidence"]:
            for key in ("id", "entry_id", "entry_revision", "chunk_id", "created_at"):
                evidence.pop(key)
        material.pop("target_revision")
        return material

    return request_material(left) == request_material(right)


def _remember_activation_matches_governance(
    authority: KnowledgeActivationAuthority,
    *,
    governance: KnowledgeGovernanceConfig,
    model_identity: str,
    access_scope: KnowledgeAccessScope,
) -> bool:
    authority = copy_knowledge_activation_authority(authority)
    request = authority.request
    decision = authority.decision
    if (
        request.source is not KnowledgeActivationSource.MODEL_TOOL
        or request.mode is not governance.mode
        or request.access_scope_sha256 != knowledge_access_scope_sha256(access_scope)
        or request.evaluator_identity is not None
        or request.evaluator_result is not None
        or request.evaluator_decision_sha256 is not None
        or request.forbidden_authority_identities != (model_identity,)
        or decision.disposition is KnowledgeActivationDisposition.REJECT
    ):
        return False
    if governance.mode is KnowledgeGovernanceMode.REVIEWED:
        return (
            decision.disposition is KnowledgeActivationDisposition.ROUTE_TO_REVIEW
            and decision.policy_identity == REVIEWED_ROUTING_POLICY_IDENTITY
            and decision.policy_version == REVIEWED_ROUTING_POLICY_VERSION
        )
    return (
        decision.policy_identity == governance.policy_identity
        and decision.policy_version == governance.policy_version
    )


def _remember_result_with_receipt_identity(
    result: Any,
    receipt: KnowledgePublicationReceipt,
) -> Any:
    replay_entry = copy_knowledge_entry(
        result.entry.model_copy(
            update={
                "id": receipt.entry_id,
                "revision": receipt.entry_revision,
                "created_at": receipt.entry_created_at,
                "updated_at": receipt.entry_updated_at,
            }
        )
    )
    replay_chunks = [
        chunk.model_copy(
            update={
                "id": (f"{receipt.entry_id}:r{receipt.entry_revision}:{chunk.chunk_index}"),
                "entry_id": receipt.entry_id,
                "entry_revision": receipt.entry_revision,
            }
        )
        for chunk in result.chunks
    ]
    return copy_knowledge_index_result(
        result.model_copy(
            update={
                "entry": replay_entry,
                "chunks": replay_chunks,
            }
        )
    )


def _remember_result_with_validity(
    result: Any,
    basis: list[dict[str, Any]],
    valid_until: datetime | None,
) -> Any:
    """``result`` whose entry rests on ``basis`` and holds until ``valid_until``.

    Every item was observed when the revision is written: its ``updated_at``, which a
    replay takes from the receipt, so a retry builds the same entry.
    """

    if not basis and valid_until is None:
        return result
    entry = result.entry
    items = [{"observed_at": entry.updated_at, **item} for item in basis]
    return copy_knowledge_index_result(
        result.model_copy(
            update={"entry": entry.model_copy(update={"basis": items, "valid_until": valid_until})}
        )
    )


def _remember_result_for_successor(result: Any, parent: KnowledgeEntry) -> Any:
    result = copy_knowledge_index_result(result)
    if result.entry.id != parent.id or result.entry.namespace != parent.namespace:
        raise ValueError("Remembered revision must preserve logical identity and namespace.")
    revision = _next_knowledge_revision(parent.revision)
    entry = result.entry.model_copy(
        update={
            "revision": revision,
            "created_at": parent.created_at,
            "updated_at": max(datetime.now(UTC), parent.updated_at),
        }
    )
    chunks = [
        chunk.model_copy(
            update={
                "id": f"{entry.id}:r{revision}:{chunk.chunk_index}",
                "entry_revision": revision,
            }
        )
        for chunk in result.chunks
    ]
    return copy_knowledge_index_result(
        result.model_copy(
            update={
                "entry": entry,
                "chunks": chunks,
                "chunk_count": len(chunks),
            }
        )
    )


def _remember_expected_revision(entry: KnowledgeEntry) -> int | None:
    return None if entry.revision == 1 else entry.revision - 1


async def _remember_live_matching_entry(
    store: Any,
    *,
    entry_id: str,
    text: str,
    source_hash: str,
    namespace: str,
    kind: str,
    visibility: KnowledgeVisibility,
    required_labels: dict[str, str],
    operation_registry: _InvocationOperationRegistry,
) -> KnowledgeEntry | None:
    entry = await _remember_load_entry(
        store,
        entry_id,
        operation_registry=operation_registry,
    )
    if (
        entry is not None
        and _remember_entry_matches_material_and_scope(
            entry,
            expected_entry_id=entry_id,
            text=text,
            source_hash=source_hash,
            namespace=namespace,
            kind=kind,
            visibility=visibility,
            required_labels=required_labels,
        )
        and _remember_existing_entry_is_live(entry)
    ):
        return copy_knowledge_entry(entry)
    return None


def _remember_cancellation_cause(
    failure: BaseException | None,
    *,
    settled: bool,
) -> RuntimeError | None:
    if failure is None:
        return None
    if settled and isinstance(failure, asyncio.CancelledError):
        return None
    if settled:
        return RuntimeError("Knowledge publication committed before cancellation settled.")
    return RuntimeError("Knowledge publication outcome remained ambiguous after cancellation.")


def _remember_knowledge_success_result(
    result: Any,
    *,
    post_write_error: str | None = None,
) -> ToolResult:
    entry = result.entry
    status_note = (
        "It is active for normal retrieval."
        if entry.status is KnowledgeStatus.ACTIVE
        else "It is pending review and normal searches exclude it by default."
    )
    content = f"Knowledge stored as {entry.status.value}: {entry.id}. {status_note}"
    structured: dict[str, Any] = {
        "entry": _remembered_entry_payload(entry),
        "chunk_count": result.chunk_count,
        "written": result.written,
        "already_known": False,
        "source_hash": result.source_hash,
        "status": entry.status.value,
    }
    if post_write_error is not None:
        structured["post_write_error"] = post_write_error
    lowered = confidence_note(entry)
    if lowered is not None:
        content += f" {lowered[0]}"
        structured["confidence"] = lowered[1]
    return ToolResult(
        content=content,
        structured=structured,
    )


def _remember_knowledge_rejected_result(result: Any, *, code: str) -> ToolResult:
    """Report an intentional policy rejection without claiming a write failure."""

    code = require_clean_nonblank(code, "code")
    return ToolResult(
        content=(
            "Knowledge was not stored because application activation policy rejected it. "
            f"Its code: {code}."
        ),
        structured={
            "entry": None,
            "chunk_count": result.chunk_count,
            "written": False,
            "already_known": False,
            "source_hash": result.source_hash,
            "status": None,
            "activation_disposition": KnowledgeActivationDisposition.REJECT.value,
            "activation_code": code,
        },
    )


def _remember_knowledge_replayed_result(result: Any) -> ToolResult:
    entry = result.entry
    content = (
        f"Knowledge publication previously committed: {entry.id}. "
        "Its current lifecycle state was not checked."
    )
    structured: dict[str, Any] = {
        "entry": {"entry_id": entry.id, "revision": entry.revision},
        "chunk_count": result.chunk_count,
        "written": False,
        "already_known": None,
        "source_hash": result.source_hash,
        "status": None,
        "publication_replayed": True,
    }
    # The first answer may never have reached the model.
    lowered = confidence_note(entry)
    if lowered is not None:
        content += f" {lowered[0]}"
        structured["confidence"] = lowered[1]
    return ToolResult(content=content, structured=structured)


def _remember_existing_entry_is_live(entry: KnowledgeEntry) -> bool:
    if entry.status not in {KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING}:
        return False
    return entry.expires_at is None or entry.expires_at > datetime.now(UTC)


def _remember_operation_fallback_entry_id(entry_id: str, operation_id: str) -> str:
    material = f"cayu-remember-operation-entry-v1\0{entry_id}\0{operation_id}".encode()
    return f"knowledge_{sha256(material).hexdigest()}"


def _remember_entry_matches_material_and_scope(
    entry: KnowledgeEntry,
    *,
    expected_entry_id: str,
    text: str,
    source_hash: str,
    namespace: str,
    kind: str,
    visibility: KnowledgeVisibility,
    required_labels: dict[str, str],
) -> bool:
    return (
        entry.id == expected_entry_id
        and entry.text == text
        and entry.source_hash == source_hash
        and knowledge_source_hash(entry.text) == source_hash
        and entry.namespace == namespace
        and entry.kind == kind
        and entry.visibility is visibility
        and all(entry.labels.get(key) == value for key, value in required_labels.items())
    )


def _remember_knowledge_already_known_result(
    entry: KnowledgeEntry,
    *,
    basis_note: str | None = None,
    unrecorded: Sequence[str] | None = None,
    confirmation: KnowledgeConfirmation | None = None,
    recorded: bool = True,
) -> ToolResult:
    status_note = (
        "It is active for normal retrieval."
        if entry.status is KnowledgeStatus.ACTIVE
        else f"Its status is {entry.status.value}."
    )
    content = (
        f"Knowledge already known as {entry.status.value}: {entry.id}. "
        f"{status_note} No new entry was written."
    )
    structured: dict[str, Any] = {
        "entry": _remembered_entry_payload(entry),
        "written": False,
        "already_known": True,
        "source_hash": entry.source_hash,
        "status": entry.status.value,
    }
    if confirmation is not None and not recorded:
        content += (
            " It was already confirmed with the basis you gave; this application's "
            "knowledge checks decide whether it still holds, so nothing new was recorded."
        )
        structured["confirmed"] = True
        structured["confirmation_recorded"] = False
        structured["confirmed_at"] = confirmation.confirmed_at.isoformat()
    elif confirmation is not None:
        content += (
            " Its basis matched what you gave, so this was recorded as a confirmation "
            "that it still holds."
        )
        structured["confirmed"] = True
        structured["confirmed_at"] = confirmation.confirmed_at.isoformat()
    elif basis_note is not None:
        content += f" {basis_note}"
        structured["confirmed"] = False
        structured["basis_recorded"] = False
    elif unrecorded is not None:
        content += " " + (
            _remember_contradiction_not_recorded(entry, unrecorded)
            if unrecorded
            else _REMEMBER_KNOWN_EVIDENCE_NOT_RECORDED
        )
        structured["evidence_recorded"] = False
        if unrecorded:
            structured["contradiction_not_recorded"] = list(unrecorded)
    return ToolResult(content=content, structured=structured)


_REMEMBER_KEPT_BASIS_NOT_RECORDED = (
    "The basis and end date you gave were NOT recorded: they differ from what this kept "
    "entry rests on, and changing that is a new revision, which this tool doesn't write "
    "for kept knowledge. Use the entry as it stands, and tell the user if it should be "
    "revised to rest on these sources."
)


_REMEMBER_EVIDENCED_BASIS_NOT_RECORDED = (
    "The basis and end date you gave were NOT recorded: this entry has evidence or a "
    "confidence of its own, which a new revision from this tool wouldn't keep."
)

_REMEMBER_KNOWN_EVIDENCE_NOT_RECORDED = (
    "The evidence, confidence, basis and end date you gave were NOT recorded: this tool "
    "gives them to a new note only. Tell the user if the entry should be revised with them."
)


def _remember_contradiction_not_recorded(
    entry: KnowledgeEntry, contradicting: Sequence[str]
) -> str:
    """Tell the model that what speaks against a live entry was dropped, and what to do."""

    sources = ", ".join(f"`{name}`" for name in contradicting)
    what_now = (
        f"Read {entry.id} with read_knowledge, then use the tool you have for it: "
        "`revise_knowledge` if you know what it should say, `retire_knowledge` if it no longer "
        "holds, `flag_knowledge` if you aren't sure. With none of them, tell the user."
        if entry.status is KnowledgeStatus.ACTIVE
        else "It still waits for a person's review: tell the user, so that whoever reviews "
        "it knows."
    )
    return (
        f"WARNING: {sources} in your call speaks against {entry.id} at revision "
        f"{entry.revision}, and NOTHING of that was recorded: the entry stands as if nobody "
        f"had contradicted it. {what_now} The rest of what you gave with it wasn't recorded "
        "either."
    )


async def _remember_stored_evidence(
    store: Any, entry: KnowledgeEntry, *, operation_registry: _InvocationOperationRegistry
) -> tuple[KnowledgeEvidence, ...] | None:
    """All evidence of ``entry``'s revision; ``None`` when it can't be told."""

    async def read() -> Any:
        return await store.read_evidence(entry.id, revision=entry.revision, **ALL_EVIDENCE)

    try:
        found = await _corroboration_read(read, operation_registry=operation_registry)
    except NotImplementedError:
        # A store that keeps none.
        return ()
    except Exception:
        return None
    return None if found is None or found.truncated else tuple(found.evidence)


async def _remember_has_evidence(
    store: Any, entry: KnowledgeEntry, *, operation_registry: _InvocationOperationRegistry
) -> bool:
    """Whether a revision of ``entry`` might drop evidence it has."""

    return (
        await _remember_stored_evidence(store, entry, operation_registry=operation_registry) != ()
    )


async def _remember_unrecorded_evidence(
    store: Any,
    entry: KnowledgeEntry,
    cited: tuple[CitedSource, ...],
    confidence: float | None,
    *,
    operation_registry: _InvocationOperationRegistry,
) -> tuple[str, ...] | None:
    """What a call says against the known ``entry`` that isn't recorded with it, by argument.

    ``None`` when the entry already has all the evidence, and the confidence if any, that the
    call gives; empty when only something else is missing.
    """

    if not cited and confidence is None:
        return None
    stored = await _remember_stored_evidence(store, entry, operation_registry=operation_registry)
    known = {
        (item.role, item.source_type, item.source_id or item.source_uri, item.source_revision)
        for item in stored or ()
    }
    missing = [
        source
        for source in cited
        if (source.role, source.kind, source.reference, source.version) not in known
    ]
    if not missing and (confidence is None or requested_confidence(entry) == confidence):
        return None
    against = [source for source in cited if source.role is KnowledgeEvidenceRole.CONTRADICTING]
    return tuple(
        f"contradicting[{index}]" for index, source in enumerate(against) if source in missing
    )


def _remember_validity_matches(
    entry: KnowledgeEntry,
    basis: list[dict[str, Any]],
    valid_until: datetime | None,
) -> bool:
    """Whether ``basis`` and ``valid_until`` restate what ``entry`` already rests on."""

    if not basis or (valid_until is not None and valid_until != entry.valid_until):
        return False
    given = {(item["kind"], item["reference"]) for item in basis}
    return given == {(item.kind, item.reference) for item in entry.basis}


def _checks_decide(entry: KnowledgeEntry) -> bool:
    """Whether the bound knowledge checks judge ``entry`` (``cayu.knowledge.checks``)."""

    binding = current_knowledge_checks()
    if binding is None or not binding.checks.checks or binding.checks.is_exempt(entry):
        return False
    subject = KnowledgeCheckSubject(
        entry=entry,
        validity=current_knowledge_validity(entry),
        trigger="at_use",
        checked_at=binding.checks.now(),
    )
    # A check that can't say whether it applies counts as one that does.
    return any(check.applies_to(subject) is not False for check in binding.checks.checks)


async def _stored_confirmation_of(
    store: Any, entry: KnowledgeEntry, basis: list[dict[str, Any]]
) -> KnowledgeConfirmation | None:
    """The revision's stored confirmation when it already records every fingerprint in
    ``basis``, or ``None``."""

    read = getattr(store, "read_confirmation", None)
    if not callable(read):
        return None
    try:
        confirmation = await read(entry.id, revision=entry.revision)
    except asyncio.CancelledError:
        raise
    except Exception:
        return None
    if type(confirmation) is not KnowledgeConfirmation:
        return None
    recorded = {(item.kind, item.reference): item.fingerprint for item in confirmation.basis}
    for item in basis:
        key = (item["kind"], item["reference"])
        if key not in recorded or (
            item.get("fingerprint") is not None and recorded[key] != item["fingerprint"]
        ):
            return None
    return confirmation


async def _remember_confirm_known_entry(
    store: Any,
    entry: KnowledgeEntry,
    basis: list[dict[str, Any]],
    *,
    corroborate_kept: bool,
) -> ToolResult:
    """Record a remember of known text over the same sources as a confirmation.

    A kept entry is confirmed only where the policy lets the tool corroborate kept
    knowledge (``corroborate_kept``), the same rule as ``same_as``.
    """

    def refused(reason: str) -> ToolResult:
        return _remember_knowledge_already_known_result(
            entry,
            basis_note=(
                f"The basis you gave was NOT recorded as a confirmation: {reason} The "
                "entry rests on the same sources as before."
            ),
        )

    if entry.status is KnowledgeStatus.ACTIVE and not corroborate_kept:
        return refused("this application doesn't let notes confirm kept knowledge.")
    if _checks_decide(entry):
        # A confirmation spares the application's checks for a while, so only they may
        # record one for an entry they judge. A retry whose first attempt landed before
        # the checks were registered reads what is stored rather than denying it.
        stored = await _stored_confirmation_of(store, entry, basis)
        if stored is not None:
            return _remember_knowledge_already_known_result(
                entry, confirmation=stored, recorded=False
            )
        return refused("this application's knowledge checks decide whether it still holds.")
    if await knowledge_not_admitted("modify"):
        return refused("this run may not change knowledge.")
    observed_at = datetime.now(UTC)
    items = copy_knowledge_basis([{"observed_at": observed_at, **item} for item in basis])

    async def confirm() -> KnowledgeConfirmation:
        return await store.confirm_entry(
            entry.id,
            expected_revision=entry.revision,
            confirmed_at=observed_at,
            basis=items,
        )

    outcome = await await_invocation_operation(confirm, request_child_cancellation=True)
    uncontainable_failure = _remember_uncontainable_store_failure(outcome.error)
    if uncontainable_failure is not None:
        raise uncontainable_failure
    if outcome.cancellation is not None:
        raise outcome.cancellation from _remember_cancellation_cause(outcome.error, settled=False)
    failure = outcome.error
    if failure is None and type(outcome.result) is KnowledgeConfirmation:
        return _remember_knowledge_already_known_result(entry, confirmation=outcome.result)
    if type(failure) is NotImplementedError:
        return refused("this application's knowledge store doesn't keep confirmations.")
    if type(failure) is KnowledgeAccessDenied:
        return refused("this run may not confirm that entry.")
    if type(failure) is KnowledgeRevisionConflict:
        return refused("the entry changed meanwhile; read it again before relying on it.")
    return refused("the store refused it.")


# A corroboration that keeps losing its compare-and-swap to concurrent writers gives up
# after this many attempts and says the entry is busy.
_CORROBORATION_ATTEMPTS = 3
_CORROBORATION_REFUSALS = {
    "target_not_found": "no entry with that id is in your scope",
    "target_out_of_scope": (
        "the entry is outside the namespace and labels this tool writes knowledge to"
    ),
    "target_not_pending": "only a pending proposal can be corroborated",
    "target_not_live": "the entry is archived, deleted or expired",
    "source_limit_reached": "the entry already records the most sources it can",
    "target_unreadable": "the entry's chunks, evidence or sources could not be read whole",
    "target_busy": "the entry kept changing while this session was being recorded",
    "target_locked": "the entry is the replacement in a pending maintenance review",
}


def _corroboration_operation_id(
    *,
    namespace: str,
    entry_id: str,
    session_id: str,
    revision: int | None = None,
) -> str:
    """The session's corroboration of one entry, or of one exact revision of it.

    Without ``revision`` it keys the tool's retained publication, so concurrent calls for
    the same session and entry join one another. With it, it is the store operation that
    appends the successor of that revision, so a retry after a lost acknowledgement finds
    its receipt.
    """

    material = canonical_durable_json_bytes(
        {
            "contract": "cayu.remember_knowledge.corroboration_operation.v1",
            "namespace": namespace,
            "entry_id": entry_id,
            "session_id": session_id,
            "revision": revision,
        },
        "remember knowledge corroboration operation",
    )
    return f"corroborate_{sha256(material).hexdigest()}"


async def _corroboration_read(
    operation_factory: Any,
    *,
    operation_registry: _InvocationOperationRegistry,
) -> Any:
    """Run one read-only store call in an owned task; store failures propagate."""

    pending = await_invocation_operation(
        operation_factory,
        request_child_cancellation=False,
        abandon_on_caller_cancellation=True,
        operation_registry=operation_registry,
    )
    outcome = await pending
    uncontainable_failure = _remember_uncontainable_store_failure(outcome.error)
    if uncontainable_failure is not None:
        raise uncontainable_failure
    if outcome.cancellation is not None:
        raise outcome.cancellation from None
    if isinstance(outcome.error, asyncio.CancelledError | BaseExceptionGroup):
        raise RuntimeError("Knowledge read failed.") from None
    if outcome.error is not None:
        raise outcome.error
    return outcome.result


async def _corroborate_owned(
    store: Any,
    *,
    target_id: str,
    corroboration: KnowledgeCorroboration,
    namespace: str,
    labels: dict[str, str],
    corroborate_kept: bool,
    operation_registry: _InvocationOperationRegistry,
) -> ToolResult:
    """Append the corroborated revision of ``target_id`` unless it already names the session.

    The entry's own sources are the record of who corroborated it: every attempt rereads
    the entry, and one that already names the session reports it instead of writing.
    """

    async def load_entry() -> KnowledgeEntry | None:
        entry = await store.get_entry(target_id)
        return None if entry is None else copy_knowledge_entry(entry)

    for _attempt in range(_CORROBORATION_ATTEMPTS):
        try:
            entry = await _corroboration_read(load_entry, operation_registry=operation_registry)
        except asyncio.CancelledError:
            raise
        except KnowledgeAccessDenied:
            return _corroboration_refused_result(target_id, "target_not_found")
        except Exception:
            return _knowledge_write_failed_result(entry_id=None, outcome="entry_read_failed")
        refusal = _corroboration_target_refusal(
            entry,
            target_id=target_id,
            namespace=namespace,
            labels=labels,
            corroborate_kept=corroborate_kept,
        )
        if refusal is not None:
            return _corroboration_refused_result(target_id, refusal)
        assert entry is not None
        if knowledge_entry_has_source_session(entry, corroboration.session_id):
            return _corroboration_recorded_result(entry, already_recorded=True)
        if len(knowledge_corroborations(entry)) >= MAX_KNOWLEDGE_CORROBORATIONS:
            return _corroboration_refused_result(target_id, "source_limit_reached")
        try:
            material = await _corroboration_material(
                store,
                entry,
                operation_registry=operation_registry,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            return _knowledge_write_failed_result(entry_id=None, outcome="entry_read_failed")
        if material is None:
            return _corroboration_refused_result(target_id, "target_unreadable")
        chunks, evidence = material
        operation_id = _corroboration_operation_id(
            namespace=namespace,
            entry_id=target_id,
            session_id=corroboration.session_id,
            revision=entry.revision,
        )
        try:
            successor, successor_chunks, successor_evidence = corroborated_knowledge_revision(
                entry,
                chunks,
                evidence,
                corroboration=corroboration,
            )
            _, store_entry, store_chunks, store_evidence, request_sha256 = (
                prepare_knowledge_publication(
                    successor,
                    successor_chunks,
                    evidence=successor_evidence,
                    operation_id=operation_id,
                    expected_revision=entry.revision,
                )
            )
        except ValueError:
            # The session and the source limit were checked above for this same entry, so
            # this is a summary Cayu did not write (`KnowledgeCorroborationRefused`) or
            # material the store would not accept.
            return _corroboration_refused_result(target_id, "target_unreadable")

        async def publish(
            publication_entry: KnowledgeEntry = store_entry,
            publication_chunks: list[KnowledgeChunk] = store_chunks,
            publication_evidence: list[Any] = store_evidence,
            publication_operation_id: str = operation_id,
            expected_revision: int = entry.revision,
        ) -> KnowledgePublicationReceipt:
            return copy_knowledge_publication_receipt(
                await store.publish_entry_revision(
                    publication_entry,
                    publication_chunks,
                    evidence=publication_evidence,
                    operation_id=publication_operation_id,
                    expected_revision=expected_revision,
                )
            )

        # Cancellation reaching this retained owner is lifecycle shutdown; pass it on.
        outcome = await await_invocation_operation(publish, request_child_cancellation=True)
        uncontainable_failure = _remember_uncontainable_store_failure(outcome.error)
        if uncontainable_failure is not None:
            raise uncontainable_failure
        if outcome.cancellation is not None:
            raise outcome.cancellation from _remember_cancellation_cause(
                outcome.error, settled=False
            )
        receipt = outcome.result if outcome.error is None else None
        if isinstance(receipt, KnowledgePublicationReceipt) and _corroboration_receipt_matches(
            receipt, successor=successor, request_sha256=request_sha256
        ):
            return _corroboration_recorded_result(successor, already_recorded=False)
        # The store failed, or returned something that is not this publication's receipt:
        # its durable receipt says whether the revision committed.
        try:
            durable = await _remember_load_publication_receipt(
                store,
                operation_id,
                operation_registry=operation_registry,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            durable = None
        if durable is not None:
            if _corroboration_receipt_matches(
                durable, successor=successor, request_sha256=request_sha256
            ):
                return _corroboration_recorded_result(
                    successor,
                    already_recorded=False,
                    post_write_error="publication_acknowledgement_lost",
                )
            # Another delivery of this session's corroboration committed first; the
            # reread entry names the session.
            continue
        failure = outcome.error
        if type(failure) is KnowledgeRevisionConflict:
            continue
        if type(failure) is KnowledgeAccessDenied:
            return _corroboration_refused_result(target_id, "target_not_found")
        if type(failure) is KnowledgeMaintenanceConflict:
            return _corroboration_refused_result(target_id, "target_locked")
        conflict, _reason = _remember_publication_conflict(failure)
        return _knowledge_write_failed_result(
            entry_id=target_id,
            outcome="publication_conflict" if conflict else "ambiguous_publication",
        )
    return _corroboration_refused_result(target_id, "target_busy")


def _corroboration_takes_status(status: KnowledgeStatus, *, corroborate_kept: bool) -> bool:
    return status is not KnowledgeStatus.ACTIVE or corroborate_kept


def _corroboration_target_refusal(
    entry: KnowledgeEntry | None,
    *,
    target_id: str,
    namespace: str,
    labels: dict[str, str],
    corroborate_kept: bool,
) -> str | None:
    if entry is None or entry.id != target_id:
        return "target_not_found"
    if entry.namespace != namespace or any(
        entry.labels.get(key) != value for key, value in labels.items()
    ):
        return "target_out_of_scope"
    if not _remember_existing_entry_is_live(entry):
        return "target_not_live"
    if not _corroboration_takes_status(entry.status, corroborate_kept=corroborate_kept):
        return "target_not_pending"
    return None


async def _corroboration_material(
    store: Any,
    entry: KnowledgeEntry,
    *,
    operation_registry: _InvocationOperationRegistry,
) -> tuple[list[KnowledgeChunk], list[Any]] | None:
    """The complete chunks and evidence of ``entry``'s revision, or ``None`` if cut short."""

    async def chunks_factory() -> list[KnowledgeChunk]:
        chunks = await store.read_chunks(
            entry.id,
            revision=entry.revision,
            max_chunks=MAX_KNOWLEDGE_ACTIVATION_CHUNKS,
            max_bytes=MAX_KNOWLEDGE_ACTIVATION_REQUEST_BYTES,
        )
        return [copy_knowledge_chunk(chunk) for chunk in chunks]

    async def evidence_factory() -> Any:
        return await store.read_evidence(
            entry.id,
            revision=entry.revision,
            max_records=MAX_KNOWLEDGE_ACTIVATION_EVIDENCE_RECORDS,
            max_bytes=MAX_KNOWLEDGE_ACTIVATION_REQUEST_BYTES,
        )

    chunks = await _corroboration_read(chunks_factory, operation_registry=operation_registry)
    evidence_result = await _corroboration_read(
        evidence_factory, operation_registry=operation_registry
    )
    return _complete_revision_material(entry, chunks, evidence_result)


def _corroboration_receipt_matches(
    receipt: KnowledgePublicationReceipt,
    *,
    successor: KnowledgeEntry,
    request_sha256: str,
) -> bool:
    return (
        receipt.entry_id == successor.id
        and receipt.entry_revision == successor.revision
        and receipt.request_sha256 == request_sha256
    )


def _corroboration_recorded_result(
    entry: KnowledgeEntry,
    *,
    already_recorded: bool,
    post_write_error: str | None = None,
) -> ToolResult:
    count = knowledge_source_count(entry)
    if already_recorded:
        content = (
            f"This session is already a source of {entry.id} ({entry.status.value}, "
            f"{count} sources). No new entry was written."
        )
    else:
        content = (
            f"Recorded this session as another source of {entry.id} ({entry.status.value}); "
            f"it now has {count} sources. No new entry was written."
        )
    structured: dict[str, Any] = {
        "entry": _remembered_entry_payload(entry),
        "same_as": entry.id,
        "corroborated": True,
        "already_recorded": already_recorded,
        "source_count": count,
        "written": not already_recorded,
        "status": entry.status.value,
    }
    if post_write_error is not None:
        structured["post_write_error"] = post_write_error
    return ToolResult(content=content, structured=structured)


def _corroboration_refused_result(target_id: str, code: str) -> ToolResult:
    return ToolResult(
        content=(
            f"Not recorded as a source of {target_id}: {_CORROBORATION_REFUSALS[code]}. "
            "Nothing was written."
        ),
        structured={
            "error": "corroboration_refused",
            "reason": code,
            "same_as": target_id,
            "written": False,
        },
        is_error=True,
    )


def _optional_entry_id(args: dict, key: str) -> str | None:
    value = _optional_arg_string(args, key)
    if value is None:
        return None
    return _knowledge_entry_id(value, key)


class ListKnowledgeTool(Tool):
    spec = ToolSpec(
        display=ToolDisplay(verb="Listed knowledge"),
        name="list_knowledge",
        effect=ToolEffect.NONE,
        description=(
            "Discover what active knowledge exists without guessing exact search terms. "
            "Use this to list entries or facets such as kinds, labels, aspects, namespaces, "
            "or source types before calling search_knowledge/read_knowledge. For large "
            "stores, call group_by first and leave include_entries false; request entry "
            "previews only for small or already-filtered result sets. If the result says "
            "facets were truncated, increase limit or narrow filters before relying on "
            "a missing or low-ranked facet value; otherwise use broad search_knowledge "
            "without that exact facet filter."
        ),
        input_schema={
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "namespace": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": "Optional namespace filter. Omit to list across namespaces.",
                },
                "labels": {
                    "type": "object",
                    "additionalProperties": {
                        "type": "string",
                        "minLength": 1,
                        "pattern": "\\S",
                    },
                    "description": "Optional exact-match labels such as project or user scope.",
                },
                "kinds": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1, "pattern": "\\S"},
                    "description": "Optional entry kinds to include.",
                },
                "visibilities": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [visibility.value for visibility in KnowledgeVisibility],
                    },
                    "description": "Optional visibility scopes to include.",
                },
                "aspects": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1, "pattern": "\\S"},
                    "description": (
                        "Optional exact-match aspect filters. Use only for already-known "
                        "aspects; broad discovery with group_by can reveal available "
                        "aspect values."
                    ),
                },
                "impact_targets": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1, "pattern": "\\S"},
                    "description": "Optional exact-match impact target filters.",
                },
                "source_type": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": "Optional exact source type filter.",
                },
                "source_id": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": "Optional exact source id filter.",
                },
                "include_expired": {
                    "type": "boolean",
                    "description": "Include expired entries when true.",
                },
                "group_by": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [group.value for group in KnowledgeListGroup],
                    },
                    "minItems": 1,
                    "maxItems": len(KnowledgeListGroup),
                    "description": (
                        "Optional facet fields to count instead of relying on entry "
                        "previews. Use this first for large knowledge stores. If facets "
                        "are truncated, raise limit or narrow filters before choosing a "
                        "facet value as a hard search filter."
                    ),
                },
                "include_entries": {
                    "type": "boolean",
                    "description": (
                        "Whether to include entry previews along with facets. Defaults "
                        "to false when group_by is set, true otherwise. Keep false for "
                        "broad discovery; use true only for small or filtered lists."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_KNOWLEDGE_TOOL_LIMIT,
                    "description": (
                        "Maximum number of entries or facet values to return per facet "
                        "group. Use a higher value for broad facet discovery."
                    ),
                },
                "max_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_KNOWLEDGE_TOOL_MAX_BYTES,
                    "description": "Maximum total preview bytes to return.",
                },
                "preview_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_KNOWLEDGE_TOOL_PREVIEW_BYTES,
                    "description": (
                        "Maximum bytes of preview text per listed entry. Use "
                        "search_knowledge/read_knowledge to inspect content."
                    ),
                },
            },
        },
    )

    def _execution_profile_material(self) -> dict[str, object]:
        material: dict[str, object] = (
            {"knowledge_flags": True} if isinstance(self._flags, NoticeStore) else {}
        )
        if not self._run_checks:
            material["knowledge_checks"] = False
        if self._mark_unrecheckable:
            material["mark_unrecheckable"] = True
        return material

    def __init__(
        self,
        spec: ToolSpec | None = None,
        *,
        max_terminal_payload_bytes: int | None = None,
        flags: NoticeStore | Literal[False] | None = None,
        checks: bool = True,
        mark_unrecheckable: bool = False,
    ) -> None:
        """``flags`` is where knowledge flags are kept (``cayu.knowledge.flags``): each
        listed entry whose revision is flagged then says so. ``None`` uses the
        application's notice store when the runtime binds one; ``False`` shows no flags. ``checks=False``
        runs none of the application's knowledge checks (``cayu.knowledge.checks``) on
        what it shows; ``flags`` doesn't affect them. ``mark_unrecheckable`` marks each
        listed entry that doesn't say what it rests on "Not recheckable"."""

        self._flags = _checked_flag_store(flags)
        # The application's checks run on what this tool shows unless ``checks=False``;
        # independent of ``flags`` (``cayu.knowledge.checks``).
        self._run_checks = _require_bool(checks, "checks")
        self._mark_unrecheckable = _require_bool(mark_unrecheckable, "mark_unrecheckable")
        super().__init__(
            spec_with_terminal_payload_bound(
                type(self).spec if spec is None else spec,
                max_terminal_payload_bytes,
                default=DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES,
            )
        )

    @bounded_terminal_result
    @structured_invalid_arguments
    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        store = _require_knowledge_store(
            ctx,
            methods=_LIST_KNOWLEDGE_STORE_METHODS,
            tool_name=self.spec.name,
        )
        if store is None:
            return _missing_knowledge_store_result()
        if await knowledge_not_admitted("read"):
            return _knowledge_not_admitted_result()
        with tool_argument_validation():
            query = KnowledgeListQuery(
                namespace=_optional_arg_string(args, "namespace"),
                labels=_optional_labels(args, "labels"),
                kinds=_optional_string_list(args, "kinds"),
                visibilities=_optional_visibilities(args, "visibilities"),
                aspects=_optional_string_list(args, "aspects") or [],
                impact_targets=_optional_string_list(args, "impact_targets") or [],
                source_type=_optional_arg_string(args, "source_type"),
                source_id=_optional_arg_string(args, "source_id"),
                include_expired=_optional_bool(args, "include_expired", default=False),
                group_by=None,
                limit=_optional_positive_int(
                    args,
                    "limit",
                    default=DEFAULT_KNOWLEDGE_TOOL_LIMIT,
                    maximum=MAX_KNOWLEDGE_TOOL_LIMIT,
                ),
                max_bytes=_optional_positive_int(
                    args,
                    "max_bytes",
                    default=DEFAULT_KNOWLEDGE_TOOL_MAX_BYTES,
                    maximum=MAX_KNOWLEDGE_TOOL_MAX_BYTES,
                ),
            )
            group_by = _optional_list_groups(args, "group_by")
            preview_bytes = _optional_positive_int(
                args,
                "preview_bytes",
                default=DEFAULT_LIST_KNOWLEDGE_PREVIEW_BYTES,
                maximum=MAX_KNOWLEDGE_TOOL_PREVIEW_BYTES,
            )
            include_entries = _optional_bool(
                args,
                "include_entries",
                default=not group_by,
            )

        async def list_entries(_redactor: SecretRedactor):
            result = await store.list_entries(
                _list_query_with_group(query, group_by[0] if group_by else None)
            )
            all_facets = list(result.facets)
            facets_truncated = bool(getattr(result, "facets_truncated", False))
            for group in group_by[1:]:
                grouped_result = await store.list_entries(_list_query_with_group(query, group))
                all_facets.extend(grouped_result.facets)
                facets_truncated = facets_truncated or bool(
                    getattr(grouped_result, "facets_truncated", False)
                )
            return result, all_facets, facets_truncated

        captured = await await_revision_stable_secret_output(ctx, list_entries)
        if captured is None:
            return unstable_secret_redaction_result()
        (result, all_facets, facets_truncated), capture_snapshot = captured
        redactor = capture_snapshot.redactor
        exposed_entries = result.entries if include_entries else []
        refs = [
            KnowledgeRevisionRef(entry_id=item.entry.id, revision=item.entry.revision)
            for item in exposed_entries
        ]
        notes = await knowledge_use_notes(
            refs,
            flags=_flag_store(self._flags),
            **_check_arguments(self._run_checks, self._flags, store, ctx),
        )
        if self._run_checks:
            notes = _withholding_hidden_check_proposals(
                notes, [item.entry for item in exposed_entries]
            )
        entries = [
            _knowledge_list_item_payload(
                item,
                preview_bytes=preview_bytes,
                redactor=redactor,
            )
            for item in exposed_entries
        ]
        notes = _marking_unrecheckable(
            notes,
            [item.entry for item in exposed_entries],
            entries,
            enabled=self._mark_unrecheckable,
        )
        for ref, payload in zip(refs, entries, strict=True):
            _attach_flag_payloads(payload, notes, ref, self._flags, redactor)
            _attach_check_payload(payload, notes, ref)
        # A listing returns no search result, so it adds to no lookup count. Its rows carry
        # a preview of each entry's text, as a search's hits do.
        await record_knowledge_lookup(
            query.namespace, shown=_shown(refs, notes, "preview"), store=store
        )
        facets = [_knowledge_facet_payload(facet) for facet in all_facets]
        search_modes = _knowledge_search_modes_payload(store)
        content = _format_knowledge_list(
            exposed_entries,
            all_facets,
            total_entries_known=result.total_entries_known,
            include_entries=include_entries,
            preview_bytes=preview_bytes,
            redactor=redactor,
            facets_truncated=facets_truncated,
            search_modes=search_modes,
            notes=notes,
        )
        if any(
            source.text_preview is not None
            and (not source.text_preview_complete or payload["text_preview_truncated"])
            for source, payload in zip(exposed_entries, entries, strict=True)
        ):
            record_ambiguous_secret_output(ctx, capture_snapshot)
        return ToolResult(
            content=content,
            structured={
                "query": _list_query_payload(query, group_by),
                "entries": entries,
                "facets": facets,
                "facet_groups": _knowledge_facet_groups_payload(all_facets),
                "facets_truncated": facets_truncated,
                "truncated": result.truncated or facets_truncated,
                "limit": result.limit,
                "max_bytes": result.max_bytes,
                "preview_bytes": preview_bytes,
                "include_entries": include_entries,
                "total_entries_known": result.total_entries_known,
                "search_modes": search_modes,
                **_flags_unavailable_payload(notes),
            },
        )


class ReadKnowledgeTool(Tool):
    spec = ToolSpec(
        display=ToolDisplay(verb="Read knowledge"),
        name="read_knowledge",
        effect=ToolEffect.NONE,
        description=(
            "Read bounded chunks from any knowledge entry returned by automatic "
            "knowledge candidates, search_knowledge, or list_knowledge. Use entry_id "
            "with an optional revision, chunk_index, and around window to expand context."
        ),
        input_schema={
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "entry_id": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": "Knowledge entry id to read.",
                },
                "revision": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_KNOWLEDGE_REVISION,
                    "description": (
                        "Optional exact historical revision. Defaults to the current revision."
                    ),
                },
                "chunk_index": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional chunk index to center the read around.",
                },
                "around": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": MAX_READ_KNOWLEDGE_AROUND,
                    "description": "Number of neighboring chunks to include around chunk_index.",
                },
                "max_chunks": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_READ_KNOWLEDGE_MAX_CHUNKS,
                    "description": "Maximum chunks to return.",
                },
                "max_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_KNOWLEDGE_TOOL_MAX_BYTES,
                    "description": "Maximum bytes of chunk text to return.",
                },
            },
            "required": ["entry_id"],
        },
    )

    def _execution_profile_material(self) -> dict[str, object]:
        material: dict[str, object] = (
            {"knowledge_flags": True} if isinstance(self._flags, NoticeStore) else {}
        )
        if not self._run_checks:
            material["knowledge_checks"] = False
        if self._mark_unrecheckable:
            material["mark_unrecheckable"] = True
        return material

    def __init__(
        self,
        spec: ToolSpec | None = None,
        *,
        max_terminal_payload_bytes: int | None = None,
        flags: NoticeStore | Literal[False] | None = None,
        checks: bool = True,
        mark_unrecheckable: bool = False,
    ) -> None:
        """``flags`` is where knowledge flags are kept (``cayu.knowledge.flags``): reading
        a flagged revision then says so, with the flag. ``None`` uses the application's
        notice store when the runtime binds one; ``False`` shows no flags;
        ``checks=False`` runs none of the application's knowledge checks on what it shows. The entry's
        basis, ``valid_until`` and last confirmation are shown when it has them;
        ``mark_unrecheckable`` also marks it "Not recheckable" when it has no basis."""

        self._flags = _checked_flag_store(flags)
        # The application's checks run on what this tool shows unless ``checks=False``;
        # independent of ``flags`` (``cayu.knowledge.checks``).
        self._run_checks = _require_bool(checks, "checks")
        self._mark_unrecheckable = _require_bool(mark_unrecheckable, "mark_unrecheckable")
        super().__init__(
            spec_with_terminal_payload_bound(
                type(self).spec if spec is None else spec,
                max_terminal_payload_bytes,
                default=DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES,
            )
        )

    @bounded_terminal_result
    @structured_invalid_arguments
    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        store = _require_knowledge_store(
            ctx,
            methods=_READ_KNOWLEDGE_STORE_METHODS,
            tool_name=self.spec.name,
        )
        if store is None:
            return _missing_knowledge_store_result()
        if await knowledge_not_admitted("read"):
            return _knowledge_not_admitted_result()
        with tool_argument_validation():
            entry_id = require_unicode_scalar_text(
                require_clean_nonblank(_require_arg_string(args, "entry_id"), "entry_id"),
                "entry_id",
            )
            revision = _optional_nonnegative_int(
                args,
                "revision",
                maximum=MAX_KNOWLEDGE_REVISION,
            )
            if revision == 0:
                raise ValueError("Tool argument `revision` must be greater than zero.")
            chunk_index = _optional_nonnegative_int(args, "chunk_index")
            around = _optional_nonnegative_int(
                args,
                "around",
                default=DEFAULT_READ_KNOWLEDGE_AROUND,
                maximum=MAX_READ_KNOWLEDGE_AROUND,
            )
            if chunk_index is None and around != 0:
                raise ValueError("`around` requires `chunk_index`.")
            max_chunks = _optional_positive_int(
                args,
                "max_chunks",
                default=DEFAULT_READ_KNOWLEDGE_MAX_CHUNKS,
                maximum=MAX_READ_KNOWLEDGE_MAX_CHUNKS,
            )
            max_bytes = _optional_positive_int(
                args,
                "max_bytes",
                default=DEFAULT_KNOWLEDGE_TOOL_MAX_BYTES,
                maximum=MAX_KNOWLEDGE_TOOL_MAX_BYTES,
            )
        chunks = await store.read_chunks(
            entry_id,
            revision=revision,
            chunk_index=chunk_index,
            around=around,
            max_chunks=max_chunks,
            max_bytes=max_bytes,
        )
        chunk_payloads = [_knowledge_chunk_payload(chunk) for chunk in chunks]
        read_ref = (
            KnowledgeRevisionRef(entry_id=entry_id, revision=chunks[0].entry_revision)
            if chunks
            else None
        )
        notes = await knowledge_use_notes(
            [] if read_ref is None else [read_ref],
            flags=_flag_store(self._flags),
            **_check_arguments(self._run_checks, self._flags, store, ctx),
        )
        flags = [] if read_ref is None else list(notes.flags_for(read_ref))
        check = None if read_ref is None else notes.check_state(read_ref)
        redactor = SecretRedactor()
        read = (
            None
            if read_ref is None or check == "withheld"
            else await _read_validity(store, read_ref)
        )
        if self._run_checks and read_ref is not None and check != "withheld":
            if read is not None:
                notes = _withholding_hidden_check_proposals(notes, [read[0]])
            elif (
                (binding := current_knowledge_checks()) is not None
                and binding.checks.checks
                and not binding.checks.show_proposed
            ):
                notes = _withholding_unverified_read(notes, read_ref)
            check = notes.check_state(read_ref)
            if check == "withheld":
                read = None
        validity = None if read is None else read[1]
        evidence = (
            None
            if read_ref is None or check == "withheld"
            else await _read_evidence(store, read_ref)
        )
        if self._mark_unrecheckable and read is not None:
            notes = notes.marking_unrecheckable([read[0]])
        marks = [] if read_ref is None else notes.check_lines(read_ref, redactor.redact_text)
        if check == "withheld" and read_ref is not None:
            # Couldn't be checked, and the application withholds what it can't check.
            chunk_payloads = []
            content = "\n".join(
                [
                    *_flag_lines(flags, redactor),
                    f"Knowledge entry {entry_id!r} revision {chunks[0].entry_revision}:",
                    *marks,
                    *([] if notes.note is None else [notes.note]),
                ]
            )
        elif not chunk_payloads:
            content = f"No knowledge chunks found for entry_id {entry_id!r}."
        else:
            content = _format_chunks(entry_id, chunks)
            if notes.note is not None or marks:
                content = "\n".join(
                    [
                        *_flag_lines(flags, redactor),
                        *marks,
                        content,
                        *([] if notes.note is None else [notes.note]),
                    ]
                )
        if read_ref is not None:
            # A read returns no search result, so it adds to no lookup count.
            await record_knowledge_lookup(
                None, shown=_shown([read_ref], notes, "text"), store=store
            )
        structured: dict[str, Any] = {
            "entry_id": entry_id,
            "revision": chunks[0].entry_revision if chunks else revision,
            "chunk_index": chunk_index,
            "around": around,
            "max_chunks": max_chunks,
            "max_bytes": max_bytes,
            "chunks": chunk_payloads,
        }
        if isinstance(self._flags, NoticeStore) or flags:
            structured["flags"] = _flag_payloads(flags, redactor)
        if check is not None:
            structured["check"] = check
        structured.update(_flags_unavailable_payload(notes))
        if validity is not None and (
            self._mark_unrecheckable
            or validity.recheckable
            or validity.valid_until is not None
            or validity.last_confirmed_at is not None
        ):
            structured["validity"] = _validity_payload(validity, redactor)
            content = "\n".join([content, *_validity_lines(validity, redactor)])
        if evidence is not None:
            # As many bytes as the caller takes of text, what contradicts the entry first.
            shown = _evidence_within(evidence, max_bytes, redactor)
            structured["evidence"] = shown
            if len(shown) < len(evidence):
                structured["evidence_truncated"] = True
            content = "\n".join([content, *_evidence_lines(shown, len(evidence))])
        return ToolResult(content=content, structured=structured)


def _require_knowledge_store(
    ctx: ToolContext,
    *,
    methods: tuple[str, ...],
    tool_name: str,
) -> Any:
    # Through the reported accessor: these tools record every kept revision they show.
    store = ctx.reported_knowledge_store()
    if store is None:
        return None
    missing = [
        method_name for method_name in methods if not callable(getattr(store, method_name, None))
    ]
    if missing:
        raise TypeError(
            f"Tool context knowledge_store is missing methods required by "
            f"{tool_name}: {', '.join(missing)}."
        )
    access_scope = ctx.knowledge_access_scope
    if access_scope is None:
        bound_scope = getattr(store, "bound_access_scope", None)
        if callable(bound_scope):
            access_scope = bound_scope()
    if access_scope is None:
        raise PermissionError(
            f"Tool context knowledge_store for {tool_name} is missing an access scope."
        )
    return _ScopedKnowledgeStoreHandle(
        store,
        copy_knowledge_access_scope(access_scope),
    )


class _ScopedKnowledgeStoreHandle:
    """Bind one trusted ToolContext scope without exposing it to model arguments."""

    def __init__(self, store: Any, access_scope: KnowledgeAccessScope) -> None:
        self._store = store
        self._access_scope = copy_knowledge_access_scope(access_scope)
        bound_scope = getattr(store, "bound_access_scope", None)
        self._scope_is_store_bound = callable(bound_scope) and bound_scope() == self._access_scope

    def bound_access_scope(self) -> KnowledgeAccessScope:
        return copy_knowledge_access_scope(self._access_scope)

    @property
    def enforces_note_rules(self) -> bool:
        # From the class that defines the method in use, or one below it: an override that
        # drops the rules must not pass for checking them on its parent's word.
        if "publish_entry_revision" in getattr(self._store, "__dict__", {}):
            return False
        for cls in type(self._store).__mro__:
            if "enforces_note_rules" in cls.__dict__:
                return cls.__dict__["enforces_note_rules"] is True
            if "publish_entry_revision" in cls.__dict__:
                return False
        return False

    async def read_store_identity(self) -> str:
        read = getattr(self._store, "read_store_identity", None)
        if not callable(read):
            raise NotImplementedError("This knowledge store has no store identity.")
        return await read()

    def knowledge_check_identity(self) -> tuple[Any, KnowledgeAccessScope]:
        """The store and scope a knowledge check run reads and records through."""

        return self._store, self._access_scope

    def supported_search_modes(self):
        supported = getattr(self._store, "supported_search_modes", None)
        if not callable(supported):
            return (KnowledgeSearchMode.AUTO, KnowledgeSearchMode.KEYWORD)
        return supported()

    async def search(self, query):
        if self._scope_is_store_bound:
            return await self._store.search(query)
        return await self._store.search(query, access_scope=self._access_scope)

    async def list_entries(self, query):
        if self._scope_is_store_bound:
            return await self._store.list_entries(query)
        return await self._store.list_entries(query, access_scope=self._access_scope)

    async def read_chunks(self, entry_id, **kwargs):
        if self._scope_is_store_bound:
            return await self._store.read_chunks(entry_id, **kwargs)
        return await self._store.read_chunks(
            entry_id,
            access_scope=self._access_scope,
            **kwargs,
        )

    async def get_entry(self, entry_id, **kwargs):
        if self._scope_is_store_bound:
            return await self._store.get_entry(entry_id, **kwargs)
        return await self._store.get_entry(
            entry_id,
            access_scope=self._access_scope,
            **kwargs,
        )

    async def get_entries(self, entry_ids):
        scope = {} if self._scope_is_store_bound else {"access_scope": self._access_scope}
        return await current_knowledge_entries(self._store, entry_ids, **scope)

    async def confirm_entry(self, entry_id, **kwargs):
        confirm = getattr(self._store, "confirm_entry", None)
        if not callable(confirm):
            raise NotImplementedError("This knowledge store doesn't record confirmations.")
        if self._scope_is_store_bound:
            return await confirm(entry_id, **kwargs)
        return await confirm(entry_id, access_scope=self._access_scope, **kwargs)

    async def read_confirmation(self, entry_id, **kwargs):
        read = getattr(self._store, "read_confirmation", None)
        if not callable(read):
            return None
        if self._scope_is_store_bound:
            return await read(entry_id, **kwargs)
        return await read(entry_id, access_scope=self._access_scope, **kwargs)

    async def read_check_renewals(self, entry_id, **kwargs):
        read = getattr(self._store, "read_check_renewals", None)
        if not callable(read):
            return {}
        if self._scope_is_store_bound:
            return await read(entry_id, **kwargs)
        return await read(entry_id, access_scope=self._access_scope, **kwargs)

    async def record_check_renewals(self, entry_id, **kwargs):
        record = getattr(self._store, "record_check_renewals", None)
        if not callable(record):
            raise NotImplementedError("This knowledge store doesn't record check renewals.")
        if self._scope_is_store_bound:
            return await record(entry_id, **kwargs)
        return await record(entry_id, access_scope=self._access_scope, **kwargs)

    async def create_entry(self, entry, chunks=None, *, evidence=None):
        # Only a proposed correction or change is written this way.
        extra = {} if evidence is None else {"evidence": evidence}
        if not self._scope_is_store_bound:
            extra["access_scope"] = self._access_scope
        return await self._store.create_entry(entry, chunks, **extra)

    async def append_entry_revision(
        self,
        entry,
        chunks=None,
        *,
        expected_revision,
        expected_sha256=None,
        evidence=None,
        access_scope=None,
    ):
        # Only a correction or change is written this way, and always in the tool's own
        # scope, whatever ``access_scope`` says.
        extra = {} if evidence is None else {"evidence": evidence}
        if expected_sha256 is not None:
            extra["expected_sha256"] = expected_sha256
        if not self._scope_is_store_bound:
            extra["access_scope"] = self._access_scope
        return await self._store.append_entry_revision(
            entry, chunks, expected_revision=expected_revision, **extra
        )

    async def get_review_entry(self, entry_id):
        # Only whether a person dropped a knowledge check's correction is read this way: the
        # scope plus its archived entries, as a reviewer of it reads them.
        from cayu.knowledge.scopes import knowledge_review_scope

        return await self._store.get_entry(
            entry_id, access_scope=knowledge_review_scope(self._access_scope)
        )

    async def read_evidence(self, entry_id, **kwargs):
        if self._scope_is_store_bound:
            return await self._store.read_evidence(entry_id, **kwargs)
        return await self._store.read_evidence(
            entry_id,
            access_scope=self._access_scope,
            **kwargs,
        )

    async def publish_entry_revision(
        self,
        entry,
        chunks,
        *,
        operation_id,
        expected_revision=None,
        activation_authority=None,
        evidence=None,
        note_rules=None,
    ):
        # Only a corroboration passes evidence; other writes keep the call they always made.
        extra = {} if evidence is None else {"evidence": evidence}
        if note_rules is not None:
            extra["note_rules"] = note_rules
        if self._scope_is_store_bound:
            return await self._store.publish_entry_revision(
                entry,
                chunks,
                operation_id=operation_id,
                expected_revision=expected_revision,
                activation_authority=activation_authority,
                **extra,
            )
        return await self._store.publish_entry_revision(
            entry,
            chunks,
            access_scope=self._access_scope,
            operation_id=operation_id,
            expected_revision=expected_revision,
            activation_authority=activation_authority,
            **extra,
        )

    async def load_entry_publication_receipt(self, operation_id):
        if self._scope_is_store_bound:
            return await self._store.load_entry_publication_receipt(operation_id)
        return await self._store.load_entry_publication_receipt(
            operation_id,
            access_scope=self._access_scope,
        )

    async def load_activation_receipt(self, operation_id):
        if self._scope_is_store_bound:
            return await self._store.load_activation_receipt(operation_id)
        return await self._store.load_activation_receipt(
            operation_id,
            access_scope=self._access_scope,
        )


def _knowledge_not_admitted_result() -> ToolResult:
    return ToolResult(
        content=KNOWLEDGE_NOT_ADMITTED_MESSAGE,
        structured={"error": "knowledge_not_admitted"},
        is_error=True,
    )


def _missing_knowledge_store_result() -> ToolResult:
    return ToolResult(
        content="No knowledge store configured for this tool call.",
        structured={"error": "missing_knowledge_store"},
        is_error=True,
    )


def _knowledge_write_failed_result(
    *,
    entry_id: str | None,
    outcome: str,
) -> ToolResult:
    structured: dict[str, Any] = {
        "error": "knowledge_write_failed",
        "outcome": require_clean_nonblank(outcome, "outcome"),
        "cleanup": "not_attempted_unowned",
    }
    if entry_id is not None:
        structured["entry_id"] = require_clean_nonblank(entry_id, "entry_id")
    if outcome == "note_rules_unsupported":
        return ToolResult(
            content=(
                "Not stored: this application limits which notes may be stored, and its "
                "knowledge store can't check that. Go on without storing it."
            ),
            structured=structured,
            is_error=True,
        )
    if outcome == "basis_required":
        return ToolResult(
            content="Not stored. " + KNOWLEDGE_BASIS_REQUIRED_NOTE + " Remember it with `basis`.",
            structured=structured,
            is_error=True,
        )
    return ToolResult(
        content="Failed to store knowledge safely. No unowned cleanup was attempted.",
        structured=structured,
        is_error=True,
    )


def _require_arg_string(args: dict, key: str) -> str:
    value = args.get(key)
    if type(value) is not str:
        raise ValueError(f"Tool argument `{key}` must be a string.")
    return require_nonblank(value, key)


def _optional_nonblank_string(args: dict, key: str) -> str | None:
    value = args.get(key)
    if value is None:
        return None
    if type(value) is not str:
        raise ValueError(f"Tool argument `{key}` must be a string.")
    return require_nonblank(value, key)


def _optional_arg_string(args: dict, key: str) -> str | None:
    value = args.get(key)
    if value is None:
        return None
    if type(value) is not str:
        raise ValueError(f"Tool argument `{key}` must be a string.")
    return require_clean_nonblank(value, key)


def _optional_datetime_arg(args: dict, key: str) -> datetime | None:
    value = args.get(key)
    if value is None:
        return None
    if type(value) is not str:
        raise ValueError(f"Tool argument `{key}` must be a date-time string.")
    try:
        parsed = parse_iso_time(value)
    except ValueError:
        raise ValueError(f"Tool argument `{key}` must be an ISO 8601 date-time.") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"Tool argument `{key}` must include a timezone.")
    try:
        return parsed.astimezone(UTC)
    except OverflowError:
        raise ValueError(
            f"Tool argument `{key}` is out of range: in UTC it must be in years 1 to 9999."
        ) from None


def _optional_basis_args(args: dict, key: str) -> list[dict[str, Any]]:
    """The model's basis items, checked.

    The model doesn't say when it looked: the tool dates every item itself (when the note
    is written, or when a confirmation is recorded), so no item carries a time the model
    chose, such as one in the future that would outrank every later recheck.
    """

    value = args.get(key)
    if value is None:
        return []
    if type(value) is not list:
        raise ValueError(f"Tool argument `{key}` must be a list.")
    items: list[dict[str, Any]] = []
    for index, raw in enumerate(value):
        if not isinstance(raw, dict):
            raise ValueError(f"Tool argument `{key}[{index}]` must be an object.")
        raw = cast("dict[str, Any]", raw)
        unknown = set(raw) - {"kind", "reference", "fingerprint"}
        if unknown:
            raise ValueError(f"Tool argument `{key}[{index}]` has unknown field {min(unknown)!r}.")
        items.append(
            {name: raw[name] for name in ("kind", "reference", "fingerprint") if name in raw}
        )
    # Check every bound now, with a placeholder time for items that leave it out.
    copy_knowledge_basis(
        [{"observed_at": datetime(2000, 1, 1, tzinfo=UTC), **item} for item in items], key
    )
    return items


def _optional_labels(args: dict, key: str) -> dict[str, str]:
    value = args.get(key)
    if value is None:
        return {}
    return copy_label_map(value, key)


def _optional_string_list(args: dict, key: str) -> list[str] | None:
    value = args.get(key)
    if value is None:
        return None
    if type(value) is not list:
        raise ValueError(f"Tool argument `{key}` must be a list.")
    result: list[str] = []
    for index, item in enumerate(value):
        if type(item) is not str:
            raise ValueError(f"Tool argument `{key}[{index}]` must be a string.")
        result.append(require_clean_nonblank(item, f"{key}[{index}]"))
    return list(dict.fromkeys(result))


def _optional_visibilities(args: dict, key: str) -> list[KnowledgeVisibility] | None:
    value = args.get(key)
    if value is None:
        return None
    if type(value) is not list:
        raise ValueError(f"Tool argument `{key}` must be a list.")
    visibilities: list[KnowledgeVisibility] = []
    for index, item in enumerate(value):
        if type(item) is not str:
            raise ValueError(f"Tool argument `{key}[{index}]` must be a string.")
        try:
            visibilities.append(KnowledgeVisibility(item))
        except ValueError as exc:
            raise ValueError(f"Tool argument `{key}[{index}]` is not a valid visibility.") from exc
    if not visibilities:
        raise ValueError(f"Tool argument `{key}` cannot be empty.")
    return list(dict.fromkeys(visibilities))


def _optional_search_mode(args: dict, key: str) -> KnowledgeSearchMode:
    value = args.get(key, KnowledgeSearchMode.AUTO.value)
    if isinstance(value, KnowledgeSearchMode):
        return value
    else:
        if type(value) is not str:
            raise ValueError(f"Tool argument `{key}` must be a string.")
        try:
            return KnowledgeSearchMode(value)
        except ValueError as exc:
            raise ValueError(f"Tool argument `{key}` is not a valid search mode.") from exc


def _optional_list_groups(args: dict, key: str) -> list[KnowledgeListGroup]:
    value = args.get(key)
    if value is None:
        return []
    if isinstance(value, KnowledgeListGroup):
        return [value]
    raw_groups: list[str]
    if type(value) is str:
        raw_groups = [value]
    elif type(value) is list:
        raw_groups = []
        for index, item in enumerate(value):
            if type(item) is not str:
                raise ValueError(f"Tool argument `{key}[{index}]` must be a string.")
            raw_groups.append(item)
        if not raw_groups:
            raise ValueError(f"Tool argument `{key}` cannot be empty.")
    else:
        raise ValueError(f"Tool argument `{key}` must be a string or list of strings.")

    groups: list[KnowledgeListGroup] = []
    for index, raw_group in enumerate(raw_groups):
        try:
            groups.append(KnowledgeListGroup(raw_group))
        except ValueError as exc:
            raise ValueError(
                f"Tool argument `{key}[{index}]` is not a valid knowledge list group."
            ) from exc
    return list(dict.fromkeys(groups))


def _optional_bool(args: dict, key: str, *, default: bool) -> bool:
    value = args.get(key, default)
    if type(value) is not bool:
        raise ValueError(f"Tool argument `{key}` must be a boolean.")
    return value


def _optional_positive_int(
    args: dict,
    key: str,
    *,
    default: int,
    maximum: int,
) -> int:
    value = args.get(key, default)
    if type(value) is not int:
        raise ValueError(f"Tool argument `{key}` must be an integer.")
    if value <= 0:
        raise ValueError(f"Tool argument `{key}` must be greater than zero.")
    if value > maximum:
        raise ValueError(f"Tool argument `{key}` must be at most {maximum}.")
    return value


def _validate_bounded_positive_int(
    value: int,
    key: str,
    *,
    minimum: int = 1,
    maximum: int,
) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise ValueError(f"`{key}` must be an integer.")
    if value < minimum:
        raise ValueError(f"`{key}` must be at least {minimum}.")
    if value > maximum:
        raise ValueError(f"`{key}` must be at most {maximum}.")
    return value


def _optional_unit_float(args: dict, key: str) -> float | None:
    value = args.get(key)
    if value is None:
        return None
    return _validate_optional_unit_float(value, key)


def _validate_optional_unit_float(value: float | None, key: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"`{key}` must be a number.")
    value = require_finite(float(value), key)
    if value < 0.0 or value > 1.0:
        raise ValueError(f"`{key}` must be between 0.0 and 1.0.")
    return value


def _optional_nonnegative_int(
    args: dict,
    key: str,
    *,
    default: int | None = None,
    maximum: int | None = None,
) -> int | None:
    value = args.get(key, default)
    if value is None:
        return None
    if type(value) is not int:
        raise ValueError(f"Tool argument `{key}` must be an integer.")
    if value < 0:
        raise ValueError(f"Tool argument `{key}` must be greater than or equal to zero.")
    if maximum is not None and value > maximum:
        raise ValueError(f"Tool argument `{key}` must be at most {maximum}.")
    return value


def _knowledge_hit_payload(
    hit: KnowledgeHit,
    *,
    preview_bytes: int,
    redactor: SecretRedactor,
) -> dict[str, Any]:
    entry = hit.entry
    text_preview, preview_truncated = _bounded_preview(
        hit.text_preview,
        preview_bytes,
        redactor=redactor,
        source_complete=hit.text_preview_complete,
    )
    return {
        "entry_id": entry.id,
        "revision": entry.revision,
        "namespace": entry.namespace,
        "kind": entry.kind,
        "visibility": entry.visibility.value,
        "status": entry.status.value,
        "title": entry.title,
        "labels": dict(entry.labels),
        "aspects": list(entry.aspects),
        "impact_targets": list(entry.impact_targets),
        "source_type": entry.source_type,
        "source_uri": entry.source_uri,
        "source_id": entry.source_id,
        "importance": entry.importance,
        "confidence": entry.confidence,
        "chunk_id": hit.chunk.id if hit.chunk is not None else None,
        "chunk_index": hit.chunk.chunk_index if hit.chunk is not None else None,
        "score": hit.score,
        "rank": hit.rank,
        "score_kind": hit.score_kind,
        "score_normalized": hit.score_normalized,
        "reason": hit.reason,
        "text_preview": text_preview,
        "text_preview_truncated": preview_truncated,
    }


def _remembered_entry_payload(entry: KnowledgeEntry) -> dict[str, Any]:
    """Project only operational entry identity/status into the model-visible result."""

    return {
        "entry_id": entry.id,
        "revision": entry.revision,
        "status": entry.status.value,
    }


def _knowledge_list_item_payload(
    item: KnowledgeListItem,
    *,
    preview_bytes: int,
    redactor: SecretRedactor,
) -> dict[str, Any]:
    entry = item.entry
    text_preview, preview_truncated = _bounded_preview(
        item.text_preview,
        preview_bytes,
        redactor=redactor,
        source_complete=item.text_preview_complete,
    )
    return {
        "entry_id": entry.id,
        "revision": entry.revision,
        "namespace": entry.namespace,
        "kind": entry.kind,
        "visibility": entry.visibility.value,
        "status": entry.status.value,
        "title": entry.title,
        "labels": dict(entry.labels),
        "aspects": list(entry.aspects),
        "impact_targets": list(entry.impact_targets),
        "source_type": entry.source_type,
        "source_uri": entry.source_uri,
        "source_id": entry.source_id,
        "importance": entry.importance,
        "confidence": entry.confidence,
        "chunk_count": item.chunk_count,
        "text_preview": text_preview,
        "text_preview_truncated": preview_truncated,
    }


def _knowledge_facet_payload(facet: KnowledgeFacet) -> dict[str, Any]:
    return {
        "field": facet.field.value,
        "key": facet.key,
        "value": facet.value,
        "count": facet.count,
    }


def _knowledge_facet_groups_payload(
    facets: list[KnowledgeFacet],
) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for facet in facets:
        groups.setdefault(facet.field.value, []).append(_knowledge_facet_payload(facet))
    return groups


def _knowledge_search_modes_payload(store: Any) -> list[str]:
    supported = getattr(store, "supported_search_modes", None)
    if callable(supported):
        modes = supported()
    else:
        modes = (KnowledgeSearchMode.AUTO, KnowledgeSearchMode.KEYWORD)
    return [KnowledgeSearchMode(mode).value for mode in modes]


def _effective_search_min_score(
    *,
    mode: KnowledgeSearchMode,
    search_modes: list[str],
    min_score: float | None,
    auto_min_score: float | None,
) -> float | None:
    if min_score is not None:
        return min_score
    if auto_min_score is None:
        return None
    if mode is not KnowledgeSearchMode.AUTO:
        return None
    if (
        KnowledgeSearchMode.SEMANTIC.value not in search_modes
        and KnowledgeSearchMode.HYBRID.value not in search_modes
    ):
        return None
    return auto_min_score


def _min_score_applied(
    hits: list[KnowledgeHit],
    *,
    min_score: float | None,
    store_can_apply: bool,
) -> bool | None:
    """Whether the requested score threshold could actually take effect.

    Returns None when no threshold was in force, True when the active store can
    apply scored semantic thresholds, and False when a threshold was requested
    against an unscored keyword-only result shape.
    """

    if min_score is None or min_score <= 0:
        return None
    if store_can_apply:
        return True
    return not hits or any(hit.score_normalized is not None for hit in hits)


def _filter_search_hits(hits: list[KnowledgeHit], *, min_score: float | None) -> list[KnowledgeHit]:
    if min_score is None or min_score <= 0:
        return list(hits)
    semantic_scored_hits = [hit for hit in hits if hit.score_normalized is not None]
    if not semantic_scored_hits:
        return list(hits)
    return [
        hit for hit in hits if hit.score_normalized is None or hit.score_normalized >= min_score
    ]


def _search_can_apply_min_score(
    search_modes: list[str],
    mode: KnowledgeSearchMode,
) -> bool:
    if mode is KnowledgeSearchMode.SEMANTIC:
        return KnowledgeSearchMode.SEMANTIC.value in search_modes
    if mode in {KnowledgeSearchMode.AUTO, KnowledgeSearchMode.HYBRID}:
        return (
            KnowledgeSearchMode.SEMANTIC.value in search_modes
            or KnowledgeSearchMode.HYBRID.value in search_modes
        )
    return False


def _remember_metadata(ctx: ToolContext) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "tool_name": RememberKnowledgeTool.spec.name,
        "session_id": ctx.session_id,
    }
    if ctx.agent_name is not None:
        metadata["agent_name"] = ctx.agent_name
    if ctx.environment_name is not None:
        metadata["environment_name"] = ctx.environment_name
    if ctx.workspace_id is not None:
        metadata["workspace_id"] = ctx.workspace_id
    return metadata


def _knowledge_chunk_payload(chunk: KnowledgeChunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.id,
        "entry_id": chunk.entry_id,
        "entry_revision": chunk.entry_revision,
        "chunk_index": chunk.chunk_index,
        "text": chunk.text,
        "content_hash": chunk.content_hash,
        "source_uri": chunk.source_uri,
        "metadata": dict(chunk.metadata),
    }


def _list_query_with_group(
    query: KnowledgeListQuery,
    group_by: KnowledgeListGroup | None,
) -> KnowledgeListQuery:
    return KnowledgeListQuery(
        namespace=query.namespace,
        labels=query.labels,
        kinds=query.kinds,
        statuses=query.statuses,
        visibilities=query.visibilities,
        aspects=query.aspects,
        impact_targets=query.impact_targets,
        source_type=query.source_type,
        source_id=query.source_id,
        include_expired=query.include_expired,
        group_by=group_by,
        limit=query.limit,
        max_bytes=query.max_bytes,
    )


def _list_query_payload(
    query: KnowledgeListQuery,
    group_by: list[KnowledgeListGroup],
) -> dict[str, Any]:
    return {
        "namespace": query.namespace,
        "labels": dict(query.labels),
        "kinds": list(query.kinds) if query.kinds is not None else None,
        "visibilities": (
            [visibility.value for visibility in query.visibilities]
            if query.visibilities is not None
            else None
        ),
        "aspects": list(query.aspects),
        "impact_targets": list(query.impact_targets),
        "source_type": query.source_type,
        "source_id": query.source_id,
        "include_expired": query.include_expired,
        "group_by": [group.value for group in group_by] if group_by else None,
        "limit": query.limit,
        "max_bytes": query.max_bytes,
    }


def _search_query_payload(query: KnowledgeQuery) -> dict[str, Any]:
    return {
        "query": query.text,
        "any": list(query.any_terms),
        "all": list(query.all_terms),
        "none": list(query.none_terms),
        "phrases": list(query.phrases),
        "namespace": query.namespace,
        "labels": dict(query.labels),
        "kinds": list(query.kinds) if query.kinds is not None else None,
        "visibilities": (
            [visibility.value for visibility in query.visibilities]
            if query.visibilities is not None
            else None
        ),
        "aspects": list(query.aspects),
        "aspect_groups": [list(group) for group in query.aspect_groups],
        "impact_targets": list(query.impact_targets),
        "source_type": query.source_type,
        "source_id": query.source_id,
        "include_expired": query.include_expired,
        "mode": query.mode.value,
        "min_score": query.min_score,
        "limit": query.limit,
        "max_bytes": query.max_bytes,
    }


def _format_search_hits(
    hits: list[KnowledgeHit],
    *,
    preview_bytes: int,
    redactor: SecretRedactor,
    notes: KnowledgeUseNotes,
) -> str:
    lines = ["Knowledge results:"]
    for index, hit in enumerate(hits, start=1):
        entry = hit.entry
        ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
        title = f" title={entry.title!r}" if entry.title and ref not in notes.withheld else ""
        chunk = ""
        if hit.chunk is not None:
            chunk = f" chunk_index={hit.chunk.chunk_index}"
        score = (
            f" score={hit.score:.4f}" if hit.score is not None and ref not in notes.withheld else ""
        )
        lines.append(
            f"{index}. entry_id={entry.id!r} revision={entry.revision} "
            f"kind={entry.kind!r}{title}{chunk}{score}"
        )
        lines.extend(_flag_lines(notes.flags_for(ref), redactor))
        lines.extend(notes.check_lines(ref, redactor.redact_text))
        if ref in notes.withheld:
            continue
        text_preview, preview_truncated = _bounded_preview(
            hit.text_preview,
            preview_bytes,
            redactor=redactor,
            source_complete=hit.text_preview_complete,
        )
        if text_preview:
            suffix = " [preview truncated]" if preview_truncated else ""
            lines.append(f"{text_preview}{suffix}")
    lines.append(
        "Expand a hit with read_knowledge using its entry_id, revision and optional chunk_index. "
        "Omit revision to read the current entry; never guess a revision."
    )
    if notes.note is not None:
        lines.append(notes.note)
    return "\n".join(lines)


def _checked_flag_store(
    flags: NoticeStore | Literal[False] | None,
) -> NoticeStore | Literal[False] | None:
    if flags is None or flags is False or isinstance(flags, NoticeStore):
        return flags
    raise TypeError("flags must be a NoticeStore, False or None.")


def _flag_store(configured: NoticeStore | Literal[False] | None) -> NoticeStore | None:
    """The store a knowledge tool reads flags from: its own, none, or the bound one."""

    if configured is False:
        return None
    return configured if configured is not None else current_knowledge_flag_store()


def _attach_flag_payloads(
    payload: dict[str, Any],
    notes: KnowledgeUseNotes,
    ref: KnowledgeRevisionRef,
    configured: NoticeStore | Literal[False] | None,
    redactor: SecretRedactor,
) -> None:
    # A tool given its own store lists `flags` on every item, as it always has; with the
    # bound store only a flagged item gains the key, so unflagged output is unchanged.
    flagged = list(notes.flags_for(ref))
    if isinstance(configured, NoticeStore) or flagged:
        payload["flags"] = _flag_payloads(flagged, redactor)


def _check_arguments(
    enabled: bool,
    flags: NoticeStore | Literal[False] | None,
    store: Any,
    ctx: ToolContext,
) -> dict[str, Any]:
    """What a knowledge tool gives ``knowledge_use_notes`` so the application's checks run
    on what it is about to show: the store it read with, bound to its scope, and the
    session. A tool built with ``checks=False`` runs none; one built with ``flags=False``
    shows no flag a check raises."""

    # The scope the tool reads with, for whom a flag's evidence may be shown to.
    bound = getattr(store, "bound_access_scope", None)
    scope = {"reader_scope": bound() if callable(bound) else None}
    if not enabled:
        return scope
    return {
        "knowledge": store,
        "session_id": ctx.session_id,
        "show_flags": flags is not False,
        **scope,
    }


# What a withheld item keeps of the entry's content: nothing. Its identity (id, revision,
# namespace, kind, visibility, status) stays, so the model can refer to it. Scores and match
# reasons are computed from the text against what the model asked, so repeated searches
# could home in on it: they go too. Where it falls in the order remains.
_WITHHELD_FIELDS: dict[str, Any] = {
    "score": None,
    "rank": None,
    "score_kind": None,
    "score_normalized": None,
    "reason": None,
    "title": None,
    "labels": {},
    "aspects": [],
    "impact_targets": [],
    "source_type": None,
    "source_uri": None,
    "source_id": None,
    "text_preview": None,
    "text_preview_truncated": False,
}


def _attach_check_payload(
    payload: dict[str, Any], notes: KnowledgeUseNotes, ref: KnowledgeRevisionRef
) -> None:
    # Only an item a check left a mark on gains `check`, so output is otherwise unchanged.
    state = notes.check_state(ref)
    if state is None:
        return
    payload["check"] = state
    if state == "withheld":
        for key, value in _WITHHELD_FIELDS.items():
            if key in payload:
                payload[key] = type(value)() if value is not None else None


def _flags_unavailable_payload(notes: KnowledgeUseNotes) -> dict[str, Any]:
    return {"flags_unavailable": True} if notes.flags_unavailable else {}


def _shown(
    refs: Iterable[KnowledgeRevisionRef], notes: KnowledgeUseNotes, shown_as: KnowledgeShownAs
) -> list[KnowledgeShown]:
    """The revisions a tool put in front of the model: those a check didn't withhold, and
    for one withheld as wrong, the proposed correction shown in its place.

    A correction is shown as its own text on every path, so where the path lists titles
    only the correction still counts as a ``preview``.
    """

    shown = []
    for ref in refs:
        if ref not in notes.withheld:
            shown.append(KnowledgeShown(ref.entry_id, ref.revision, shown_as))
        elif (correction := notes.correction_shown(ref)) is not None:
            way: KnowledgeShownAs = "preview" if shown_as == "listed" else shown_as
            shown.append(KnowledgeShown(correction.entry_id, correction.revision, way))
    return shown


def _flag_text(flag: KnowledgeFlag, redactor: SecretRedactor) -> tuple[str, str | None]:
    text = None if flag.text is None else redactor.redact_text(flag.text)
    return redactor.redact_text(flag.title), text


def _flag_payloads(
    flags: Sequence[KnowledgeFlag], redactor: SecretRedactor
) -> list[dict[str, Any]]:
    payloads = []
    for flag in flags:
        title, text = _flag_text(flag, redactor)
        payloads.append({"reason": flag.reason, "title": title, "text": text})
    return payloads


def _flag_lines(flags: Sequence[KnowledgeFlag], redactor: SecretRedactor) -> list[str]:
    return knowledge_flag_lines(_flag_text(flag, redactor) for flag in flags)


def _format_knowledge_list(
    entries: list[KnowledgeListItem],
    facets: list[KnowledgeFacet],
    *,
    total_entries_known: int | None,
    include_entries: bool,
    preview_bytes: int,
    redactor: SecretRedactor,
    facets_truncated: bool,
    search_modes: list[str],
    notes: KnowledgeUseNotes,
) -> str:
    header = [
        "Knowledge discovery:",
        "Search modes: " + ", ".join(search_modes),
    ]
    if not entries and not facets:
        if not include_entries and total_entries_known:
            return "\n".join(
                [
                    *header,
                    (
                        "Knowledge discovery found matching entries, but no entry previews were "
                        "requested and no facets matched the selected group. Use include_entries=true "
                        "for a bounded entry sample, or choose a different group_by field."
                    ),
                ]
            )
        return "\n".join([*header, "No knowledge entries found."])
    lines = list(header)
    if facets:
        lines.append("Facets:")
        for facet in facets:
            key = f"{facet.key}=" if facet.key is not None else ""
            lines.append(f"- {facet.field.value}: {key}{facet.value} ({facet.count})")
        if facets_truncated:
            lines.append(
                "Facet list truncated. Increase limit or narrow filters before choosing "
                "a facet value that may be hidden."
            )
    if entries:
        lines.append("Entries:")
        for index, item in enumerate(entries, start=1):
            entry = item.entry
            ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
            title = f" title={entry.title!r}" if entry.title and ref not in notes.withheld else ""
            lines.append(
                f"{index}. entry_id={entry.id!r} namespace={entry.namespace!r} "
                f"kind={entry.kind!r}{title} chunks={item.chunk_count}"
            )
            lines.extend(_flag_lines(notes.flags_for(ref), redactor))
            lines.extend(notes.check_lines(ref, redactor.redact_text))
            if ref in notes.withheld:
                continue
            text_preview, preview_truncated = _bounded_preview(
                item.text_preview,
                preview_bytes,
                redactor=redactor,
                source_complete=item.text_preview_complete,
            )
            if text_preview:
                suffix = " [preview truncated]" if preview_truncated else ""
                lines.append(f"{text_preview}{suffix}")
    lines.append("Use search_knowledge for targeted recall, then read_knowledge to expand a hit.")
    if notes.note is not None:
        lines.append(notes.note)
    return "\n".join(lines)


def _format_chunks(entry_id: str, chunks: list[KnowledgeChunk]) -> str:
    lines = [f"Knowledge chunks for entry_id {entry_id!r}:"]
    for chunk in chunks:
        lines.append(f"[chunk_index={chunk.chunk_index} revision={chunk.entry_revision}]")
        lines.append(chunk.text)
    return "\n".join(lines)


def _bounded_preview(
    text: str | None,
    max_bytes: int,
    *,
    redactor: SecretRedactor,
    source_complete: bool,
) -> tuple[str | None, bool]:
    if text is None:
        return None, False
    preview, truncated = redactor.redact_utf8_head(
        text.encode("utf-8"),
        max_bytes=max_bytes,
        source_complete=source_complete,
    )
    return (preview.rstrip() if truncated else preview), truncated


def _require_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool.")
    return value


def _marking_unrecheckable(
    notes: KnowledgeUseNotes,
    entries: Sequence[KnowledgeEntry],
    payloads: Sequence[dict[str, Any]],
    *,
    enabled: bool,
) -> KnowledgeUseNotes:
    """With ``enabled``, ``notes`` marking each of ``entries`` that says nothing it rests
    on, and each payload saying whether its entry is ``recheckable``."""

    if not enabled:
        return notes
    for entry, payload in zip(entries, payloads, strict=True):
        payload["recheckable"] = bool(entry.basis)
    return notes.marking_unrecheckable(entries)


async def _read_validity(
    store: Any, ref: KnowledgeRevisionRef
) -> tuple[KnowledgeEntry, KnowledgeValidity] | None:
    """``ref``'s revision with its basis, end date and latest confirmation, or ``None``
    when unreadable."""

    get_entry = getattr(store, "get_entry", None)
    if not callable(get_entry):
        return None
    try:
        entry = await get_entry(ref.entry_id, revision=ref.revision)
        if entry is None:
            return None
        read = getattr(store, "read_confirmation", None)
        confirmation = await read(ref.entry_id, revision=ref.revision) if callable(read) else None
        return entry, current_knowledge_validity(entry, confirmation)
    except asyncio.CancelledError:
        raise
    except Exception:
        # The chunks were read; what they rest on is extra and never fails the read.
        return None


async def _read_evidence(store: Any, ref: KnowledgeRevisionRef) -> list[dict[str, Any]] | None:
    """``ref``'s evidence the scope may see, or ``None`` when the store can't say."""

    try:
        return await visible_evidence(
            await store.read_evidence(ref.entry_id, revision=ref.revision, **ALL_EVIDENCE),
            lambda entry_id, revision: store.get_entry(entry_id, revision=revision),
            sessions=False,
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        # Like the validity: extra, and never fails the read.
        return None


def _evidence_within(
    evidence: list[dict[str, Any]], max_bytes: int, redactor: SecretRedactor
) -> list[dict[str, Any]]:
    shown: list[dict[str, Any]] = []
    for item in evidence:
        item = {
            key: value if value is None else redactor.redact_text(value)
            for key, value in item.items()
        }
        max_bytes -= len(canonical_durable_json_bytes(item, "knowledge evidence"))
        if max_bytes < 0:
            break
        shown.append(item)
    return shown


_EVIDENCE_HEADINGS = {
    "contradicting": "Evidence against it:",
    "supporting": "Evidence for it:",
    "origin": "Comes from:",
}


def _evidence_lines(shown: list[dict[str, Any]], total: int) -> list[str]:
    lines: list[str] = []
    for role, heading in _EVIDENCE_HEADINGS.items():
        items = [item for item in shown if item["role"] == role]
        if items:
            lines.append(heading)
        for item in items:
            name = item["source_id"] or item["source_uri"]
            revision = item["source_revision"]
            lines.append(
                f"- {item['source_type']}"
                + ("" if name is None else f" {name}")
                + ("" if revision is None else f" at {revision}")
                + f" (recorded {item['created_at']})"
            )
    if len(shown) < total:
        lines.append(f"{total - len(shown)} more evidence records not shown.")
    return lines


def _validity_payload(validity: KnowledgeValidity, redactor: SecretRedactor) -> dict[str, Any]:
    payload = knowledge_validity_json(validity)
    for item in payload["basis"]:
        item["reference"] = redactor.redact_text(item["reference"])
        if item["fingerprint"] is not None:
            item["fingerprint"] = redactor.redact_text(item["fingerprint"])
    return {"recheckable": validity.recheckable, **payload}


def _validity_lines(validity: KnowledgeValidity, redactor: SecretRedactor) -> list[str]:
    lines = []
    if validity.basis:
        lines.append("Rests on:")
        for item in validity.basis:
            version = (
                "" if item.fingerprint is None else f" at {redactor.redact_text(item.fingerprint)}"
            )
            lines.append(
                f"- {item.kind} {redactor.redact_text(item.reference)}{version} "
                f"(observed {item.observed_at.isoformat()})"
            )
    if validity.valid_until is not None:
        lines.append(f"Expected to hold until {validity.valid_until.isoformat()}.")
    if validity.last_confirmed_at is not None:
        lines.append(f"Last confirmed {validity.last_confirmed_at.isoformat()}.")
    return lines
