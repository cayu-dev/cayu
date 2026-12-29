"""Principal-derived knowledge access constraints and detached scope copies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cayu._validation import canonical_durable_json_bytes, copy_json_value, copy_label_map
from cayu._validation import require_durable_clean_nonblank as require_clean_nonblank
from cayu.knowledge.records import (
    KnowledgeEntry,
    KnowledgeStatus,
    KnowledgeVisibility,
    _dedupe_strings,
)


def _clean_name_tuple(value, field: str, noun: str) -> tuple[str, ...]:
    """A sorted, deduplicated tuple of clean non-blank names from an iterable of strings."""

    if isinstance(value, str) or value is None:
        raise ValueError(f"`{field}` must be an iterable of {noun}.")
    try:
        items = list(value)
    except TypeError as exc:
        raise ValueError(f"`{field}` must be an iterable of {noun}.") from exc
    names: list[str] = []
    for index, item in enumerate(items):
        if type(item) is not str:
            raise ValueError(f"`{field}[{index}]` must be a string.")
        names.append(require_clean_nonblank(item, f"{field}[{index}]"))
    return tuple(sorted(dict.fromkeys(names)))


class KnowledgeAccessDenied(PermissionError):
    """Raised when a knowledge mutation falls outside its explicit access scope."""

    def __init__(self, operation: str, *, reason: str | None = None) -> None:
        self.operation = require_clean_nonblank(operation, "operation")
        message = f"Knowledge access denied for {self.operation}."
        super().__init__(message if reason is None else f"{message} {reason}")


class KnowledgeAccessScope(BaseModel):
    """Principal-derived constraints enforced inside every knowledge operation.

    Cayu deliberately does not model tenants, organizations, users, or RBAC. The
    hosting application maps those concepts into namespaces, labels, visibility,
    source identity, lifecycle state, and expiration eligibility. Namespace-wide
    access must be explicit; constructing a scope with no namespace is invalid.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    resource_constraints: tuple[str, ...] = Field(default=(), exclude_if=lambda v: not v)

    @field_validator("resource_constraints")
    @classmethod
    def validate_resource_constraints(cls, values):
        from cayu.knowledge.access import validate_constraints

        return validate_constraints(values)

    #: Labels pinned to the session a knowledge operation runs in. Inside a session under a
    #: resource-access binding, an entry is read or written only when its value for each key
    #: equals the session's verified label, so a person in several organizations sees only
    #: the current conversation's organization's knowledge, and a note can't be written into
    #: another one. A binding whose session lacks one of these labels is refused. A session
    #: without a binding (an `app.run` session, a schedule, an operator task) is pinned the
    #: same way for each key it carries, in its tool calls and automatic recall; one that
    #: carries none of them, like operator code outside any session, curation and
    #: maintenance, isn't narrowed. An active or pending entry written outside a binding must
    #: still carry every key, since no conversation could ever read it otherwise.
    session_label_keys: tuple[str, ...] = Field(default=(), exclude_if=lambda v: not v)

    @field_validator("session_label_keys", mode="before")
    @classmethod
    def validate_session_label_keys(cls, value) -> tuple[str, ...]:
        return _clean_name_tuple(value, "session_label_keys", "label keys")

    allowed_namespaces: list[str] = Field(default_factory=list)
    allow_all_namespaces: bool = False
    required_labels: dict[str, str] = Field(default_factory=dict)
    allowed_visibilities: list[KnowledgeVisibility] = Field(
        default_factory=lambda: [KnowledgeVisibility.GLOBAL]
    )
    allowed_source_types: list[str] | None = None
    allowed_source_ids: list[str] | None = None
    allowed_statuses: list[KnowledgeStatus] = Field(
        default_factory=lambda: [KnowledgeStatus.ACTIVE]
    )
    include_expired: bool = False

    @field_validator(
        "allowed_namespaces", "allowed_source_types", "allowed_source_ids", mode="before"
    )
    @classmethod
    def copy_string_lists(cls, value, info) -> list[str] | None:
        if value is None and info.field_name in {"allowed_source_types", "allowed_source_ids"}:
            return None
        if value is None:
            return []
        copied = copy_json_value(value, info.field_name)
        if type(copied) is not list:
            raise ValueError(f"`{info.field_name}` must be a list.")
        result: list[str] = []
        for index, item in enumerate(copied):
            if type(item) is not str:
                raise ValueError(f"`{info.field_name}[{index}]` must be a string.")
            result.append(require_clean_nonblank(item, f"{info.field_name}[{index}]"))
        return sorted(_dedupe_strings(result))

    @field_validator("required_labels", mode="before")
    @classmethod
    def copy_required_labels(cls, value) -> dict[str, str]:
        return copy_label_map(value, "required_labels")

    @field_validator("allowed_visibilities", "allowed_statuses")
    @classmethod
    def validate_nonempty_enum_lists(cls, value: list[Any], info) -> list[Any]:
        if not value:
            raise ValueError(f"`{info.field_name}` cannot be empty.")
        return sorted(dict.fromkeys(value), key=str)

    @field_validator("allow_all_namespaces", "include_expired", mode="before")
    @classmethod
    def validate_boolean_fields(cls, value, info) -> bool:
        if type(value) is not bool:
            raise ValueError(f"`{info.field_name}` must be a boolean.")
        return value

    @model_validator(mode="after")
    def validate_namespace_boundary(self) -> KnowledgeAccessScope:
        if self.allow_all_namespaces and self.allowed_namespaces:
            raise ValueError(
                "`allowed_namespaces` must be empty when `allow_all_namespaces` is true."
            )
        if not self.allow_all_namespaces and not self.allowed_namespaces:
            raise ValueError(
                "Knowledge access requires `allowed_namespaces` or explicit "
                "`allow_all_namespaces=True`."
            )
        return self

    @classmethod
    def for_namespace(
        cls,
        namespace: str,
        *,
        required_labels: dict[str, str] | None = None,
        allowed_visibilities: list[KnowledgeVisibility] | None = None,
        allowed_source_types: list[str] | None = None,
        allowed_source_ids: list[str] | None = None,
        allowed_statuses: list[KnowledgeStatus] | None = None,
        include_expired: bool = False,
    ) -> KnowledgeAccessScope:
        """Create an explicit single-namespace application scope."""

        values: dict[str, Any] = {
            "allowed_namespaces": [namespace],
            "required_labels": required_labels or {},
            "allowed_source_types": allowed_source_types,
            "allowed_source_ids": allowed_source_ids,
            "include_expired": include_expired,
        }
        if allowed_visibilities is not None:
            values["allowed_visibilities"] = allowed_visibilities
        if allowed_statuses is not None:
            values["allowed_statuses"] = allowed_statuses
        return cls(**values)

    @classmethod
    def privileged(cls) -> KnowledgeAccessScope:
        """Create an explicit all-knowledge scope for trusted host maintenance."""

        return cls(
            allow_all_namespaces=True,
            allowed_visibilities=list(KnowledgeVisibility),
            allowed_statuses=list(KnowledgeStatus),
            include_expired=True,
        )


class AgentKnowledgeScope(BaseModel):
    """The part of the application's knowledge one agent works in.

    Passed to ``CayuApp.register_agent(knowledge_scope=...)``, it narrows every knowledge
    operation the agent's sessions make in their tool calls and context building
    (automatic recall included), whatever scope or store the operation was given. The
    agent reads only ``namespace`` and ``read_namespaces``, only entries carrying every
    ``required_labels`` label, and writes only into ``namespace``; ``remember_knowledge``
    writes there with those labels. Visibility, status, source and expiry stay the
    application's. A subagent's session works under its coordinator's scope as well as
    its own agent's (``AgentKnowledgeLineage``), so it can only narrow it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    #: The agent's own namespace: where its writes land, and what it reads by default.
    namespace: str
    #: Further namespaces it may read but not write.
    read_namespaces: tuple[str, ...] = ()
    #: Labels every entry it reads or writes carries.
    required_labels: dict[str, str] = Field(default_factory=dict)

    @field_validator("namespace")
    @classmethod
    def validate_namespace(cls, value: str) -> str:
        return require_clean_nonblank(value, "namespace")

    @field_validator("read_namespaces", mode="before")
    @classmethod
    def validate_read_namespaces(cls, value) -> tuple[str, ...]:
        return _clean_name_tuple(value, "read_namespaces", "namespaces")

    @field_validator("required_labels", mode="before")
    @classmethod
    def copy_required_labels(cls, value) -> dict[str, str]:
        return copy_label_map(value, "required_labels")

    @property
    def readable_namespaces(self) -> tuple[str, ...]:
        """Every namespace the agent reads: its own and ``read_namespaces``."""

        return tuple(sorted({self.namespace, *self.read_namespaces}))

    def require_within(self, scope: KnowledgeAccessScope, *, owner: str) -> None:
        """Refuse this scope when it reaches past ``scope``, the application's.

        A namespace ``scope`` doesn't allow, or a required label whose value differs from
        one ``scope`` requires, is wider than the application's knowledge.
        """

        if not scope.allow_all_namespaces:
            outside = [
                name for name in self.readable_namespaces if name not in scope.allowed_namespaces
            ]
            if outside:
                raise ValueError(
                    f"{owner}'s knowledge scope names namespaces outside the application's "
                    f"knowledge scope: {', '.join(repr(name) for name in outside)}."
                )
        conflicting = sorted(
            key
            for key, value in self.required_labels.items()
            if scope.required_labels.get(key, value) != value
        )
        if conflicting:
            raise ValueError(
                f"{owner}'s knowledge scope requires labels the application's knowledge scope "
                f"sets otherwise: {', '.join(repr(key) for key in conflicting)}."
            )

    def narrow(self, scope: KnowledgeAccessScope, *, write: bool) -> KnowledgeAccessScope:
        """``scope`` limited to this agent: its namespaces (only its own to write) and labels.

        Raises ``KnowledgeAccessDenied`` when nothing of ``scope`` is left.
        """

        operation = "agent_knowledge_scope"
        wanted = (self.namespace,) if write else self.readable_namespaces
        namespaces = (
            list(wanted)
            if scope.allow_all_namespaces
            else [name for name in wanted if name in scope.allowed_namespaces]
        )
        if not namespaces:
            raise KnowledgeAccessDenied(
                operation,
                reason=(
                    "The agent's knowledge scope shares no namespace with this operation's "
                    "access scope."
                ),
            )
        required = dict(scope.required_labels)
        for key, value in self.required_labels.items():
            if required.setdefault(key, value) != value:
                raise KnowledgeAccessDenied(
                    operation,
                    reason=(
                        f"The agent's knowledge scope requires label {key!r} with a value "
                        "this operation's access scope excludes."
                    ),
                )
        return scope.model_copy(
            update={
                "allowed_namespaces": namespaces,
                "allow_all_namespaces": False,
                "required_labels": required,
            }
        )


@dataclass(frozen=True)
class AgentKnowledgeLineage:
    """The agent knowledge scopes one session works under, outermost first.

    A session's effective lineage is the one stored on it when it was created (what it
    inherited and its own agent's scope then, see ``inherited_agent_knowledge_lineage``)
    followed by its own agent's currently registered scope. Every scope narrows in turn, so a child session never reaches past the
    session that started it, and an unscoped agent adds none. ``unresolved`` marks a
    lineage that couldn't be read; its knowledge operations are refused.
    """

    scopes: tuple[AgentKnowledgeScope, ...] = ()
    unresolved: bool = False

    def __bool__(self) -> bool:
        return self.unresolved or bool(self.scopes)

    def within(self, inner: AgentKnowledgeLineage) -> AgentKnowledgeLineage:
        """This lineage with ``inner``'s scopes added after its own."""

        return AgentKnowledgeLineage(
            scopes=(*self.scopes, *(scope for scope in inner.scopes if scope not in self.scopes)),
            unresolved=self.unresolved or inner.unresolved,
        )

    @property
    def home(self) -> AgentKnowledgeScope | None:
        """The innermost scope: where the session's writes land."""

        return self.scopes[-1] if self.scopes else None

    @property
    def required_labels(self) -> dict[str, str]:
        """Every label the lineage's scopes require, an inner scope's over an outer's."""

        labels: dict[str, str] = {}
        for scope in self.scopes:
            labels.update(scope.required_labels)
        return labels

    def narrow(self, scope: KnowledgeAccessScope, *, write: bool) -> KnowledgeAccessScope:
        """``scope`` narrowed by every scope in the lineage."""

        if self.unresolved:
            raise KnowledgeAccessDenied(
                "agent_knowledge_scope",
                reason=(
                    "The knowledge scopes of the agents that started this session could not "
                    "be established."
                ),
            )
        for agent in self.scopes:
            scope = agent.narrow(scope, write=write)
        return scope


_LINEAGE_METADATA_VERSION = 1


def agent_knowledge_lineage_metadata(lineage: AgentKnowledgeLineage) -> dict[str, Any]:
    """``lineage`` as the durable JSON stored under the session's metadata key."""

    if lineage.unresolved:
        return {"version": _LINEAGE_METADATA_VERSION, "unresolved": True}
    return {
        "version": _LINEAGE_METADATA_VERSION,
        "scopes": [scope.model_dump(mode="json") for scope in lineage.scopes],
    }


def inherited_agent_knowledge_lineage(metadata: Any) -> AgentKnowledgeLineage:
    """The lineage a session inherited, read from its metadata.

    No entry means none. An entry that isn't a valid lineage is unresolved, so the
    session's knowledge operations are refused rather than left unrestricted.
    """

    from cayu.session_metadata import AGENT_KNOWLEDGE_SCOPE_METADATA_KEY

    if not isinstance(metadata, dict) or AGENT_KNOWLEDGE_SCOPE_METADATA_KEY not in metadata:
        return AgentKnowledgeLineage()
    return _parse_lineage_metadata(metadata[AGENT_KNOWLEDGE_SCOPE_METADATA_KEY])


def _parse_lineage_metadata(value: Any) -> AgentKnowledgeLineage:
    unresolved = AgentKnowledgeLineage(unresolved=True)
    if type(value) is not dict or value.get("version") != _LINEAGE_METADATA_VERSION:
        return unresolved
    if set(value) == {"version", "unresolved"} and value["unresolved"] is True:
        return unresolved
    scopes = value.get("scopes")
    if set(value) != {"version", "scopes"} or type(scopes) is not list:
        return unresolved
    try:
        parsed = tuple(AgentKnowledgeScope.model_validate(scope) for scope in scopes)
    except ValueError:
        return unresolved
    return AgentKnowledgeLineage().within(AgentKnowledgeLineage(scopes=parsed))


def agent_knowledge_lineage_for_session(
    metadata: Any, own_scope: AgentKnowledgeScope | None
) -> AgentKnowledgeLineage:
    """A session's effective lineage: what it inherited, then its own agent's scope."""

    inherited = inherited_agent_knowledge_lineage(metadata)
    if own_scope is None:
        return inherited
    return inherited.within(AgentKnowledgeLineage(scopes=(own_scope,)))


def metadata_with_agent_knowledge_lineage(
    metadata: dict[str, Any], lineage: AgentKnowledgeLineage
) -> dict[str, Any]:
    """``metadata`` (a request's or a fork's) that also carries ``lineage``.

    Anything it already carries is kept: each only narrows. Session creation merges it
    into the entry it stores.
    """

    from cayu.session_metadata import AGENT_KNOWLEDGE_SCOPE_METADATA_KEY

    if not lineage:
        return metadata
    copied = dict(metadata)
    if AGENT_KNOWLEDGE_SCOPE_METADATA_KEY in copied:
        lineage = _parse_lineage_metadata(copied[AGENT_KNOWLEDGE_SCOPE_METADATA_KEY]).within(
            lineage
        )
    copied[AGENT_KNOWLEDGE_SCOPE_METADATA_KEY] = agent_knowledge_lineage_metadata(lineage)
    return copied


def metadata_with_parent_agent_knowledge_scope(
    metadata: dict[str, Any], parent_metadata: Any, parent_scope: AgentKnowledgeScope | None
) -> dict[str, Any]:
    """Request ``metadata`` for a child of a session, carrying that session's lineage.

    Set where the child is admitted, by the process that knows the parent's agent, so a
    child created later (by a worker, or on recovery) still inherits the parent's own
    agent's scope.
    """

    return metadata_with_agent_knowledge_lineage(
        metadata, agent_knowledge_lineage_for_session(parent_metadata, parent_scope)
    )


def metadata_with_own_agent_knowledge_scope(
    metadata: dict[str, Any], own_scope: AgentKnowledgeScope | None
) -> dict[str, Any]:
    """Request ``metadata`` for a new session of an agent with ``own_scope``.

    The session's stored entry is then its whole effective scope at creation, so what is
    created from it (a fork, a rollover successor, a child, a workflow step) copies the
    full restriction without looking its agent up.
    """

    if own_scope is None:
        return metadata
    return metadata_with_agent_knowledge_lineage(
        metadata, AgentKnowledgeLineage(scopes=(own_scope,))
    )


def copy_agent_knowledge_scope(scope: AgentKnowledgeScope) -> AgentKnowledgeScope:
    if type(scope) is not AgentKnowledgeScope:
        raise TypeError("knowledge_scope must be an AgentKnowledgeScope.")
    return AgentKnowledgeScope(
        namespace=scope.namespace,
        read_namespaces=scope.read_namespaces,
        required_labels=scope.required_labels,
    )


def copy_knowledge_access_scope(scope: KnowledgeAccessScope) -> KnowledgeAccessScope:
    if type(scope) is not KnowledgeAccessScope:
        raise TypeError("KnowledgeAccessScope instances must not be subclasses.")
    return KnowledgeAccessScope(
        resource_constraints=scope.resource_constraints,
        session_label_keys=scope.session_label_keys,
        allowed_namespaces=list(scope.allowed_namespaces),
        allow_all_namespaces=scope.allow_all_namespaces,
        required_labels=copy_label_map(scope.required_labels, "required_labels"),
        allowed_visibilities=list(scope.allowed_visibilities),
        allowed_source_types=(
            None if scope.allowed_source_types is None else list(scope.allowed_source_types)
        ),
        allowed_source_ids=(
            None if scope.allowed_source_ids is None else list(scope.allowed_source_ids)
        ),
        allowed_statuses=list(scope.allowed_statuses),
        include_expired=scope.include_expired,
    )


def knowledge_review_scope(scope: KnowledgeAccessScope) -> KnowledgeAccessScope:
    """The scope a reviewer reads ``scope``'s knowledge through: it, plus archived entries.

    Every other dimension (namespaces, labels, visibility, sources, expiry) stays
    ``scope``'s, so it adds only the archived revisions of entries ``scope`` admits, which
    is what ``scope`` may itself archive. A scope that already admits archived entries is
    returned unchanged. Deleted entries stay out.
    """

    scope = copy_knowledge_access_scope(scope)
    if KnowledgeStatus.ARCHIVED in scope.allowed_statuses:
        return scope
    return KnowledgeAccessScope.model_validate(
        {
            **scope.model_dump(),
            "allowed_statuses": [*scope.allowed_statuses, KnowledgeStatus.ARCHIVED],
        }
    )


def _knowledge_access_scope_sha256(scope: KnowledgeAccessScope) -> str:
    scope = copy_knowledge_access_scope(scope)
    return sha256(
        canonical_durable_json_bytes(
            scope.model_dump(mode="json"),
            "knowledge change access scope",
        )
    ).hexdigest()


def knowledge_access_scope_sha256(scope: KnowledgeAccessScope) -> str:
    """Return the canonical public identity of one enforced knowledge access scope."""

    return _knowledge_access_scope_sha256(scope)


class _KnowledgeAccessSnapshot(BaseModel):
    """Immutable authorization projection retained beside publication receipts."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    namespace: str
    labels: dict[str, str]
    visibility: KnowledgeVisibility
    source_type: str | None
    source_id: str | None
    status: KnowledgeStatus
    expires_at: datetime | None

    @field_validator("namespace")
    @classmethod
    def validate_namespace(cls, value: str) -> str:
        return require_clean_nonblank(value, "namespace")

    @field_validator("source_type", "source_id")
    @classmethod
    def validate_optional_identity(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, info.field_name)

    @field_validator("labels", mode="before")
    @classmethod
    def copy_labels(cls, value) -> dict[str, str]:
        return copy_label_map(value, "labels")


def _knowledge_access_snapshot(entry: KnowledgeEntry) -> _KnowledgeAccessSnapshot:
    return _KnowledgeAccessSnapshot(
        namespace=entry.namespace,
        labels=entry.labels,
        visibility=entry.visibility,
        source_type=entry.source_type,
        source_id=entry.source_id,
        status=entry.status,
        expires_at=entry.expires_at,
    )


def _knowledge_access_snapshot_json(snapshot: _KnowledgeAccessSnapshot) -> str:
    if type(snapshot) is not _KnowledgeAccessSnapshot:
        raise TypeError("snapshot must be a _KnowledgeAccessSnapshot.")
    return canonical_durable_json_bytes(
        snapshot.model_dump(mode="json"),
        "knowledge access snapshot",
    ).decode("utf-8")


def _parse_knowledge_access_snapshot_json(value: str) -> _KnowledgeAccessSnapshot:
    if type(value) is not str:
        raise TypeError("Knowledge access snapshot must be JSON text.")
    return _KnowledgeAccessSnapshot.model_validate_json(value)


def _narrowed_scope(
    scope: KnowledgeAccessScope, namespace: str | None, labels: Mapping[str, str] | None
) -> KnowledgeAccessScope:
    """``scope`` limited further to one namespace and these labels."""

    update: dict[str, Any] = {}
    if namespace is not None:
        if not scope.allow_all_namespaces and namespace not in scope.allowed_namespaces:
            raise KnowledgeAccessDenied("namespace")
        update = {"allow_all_namespaces": False, "allowed_namespaces": [namespace]}
    if labels:
        for key, value in labels.items():
            if scope.required_labels.get(key, value) != value:
                raise KnowledgeAccessDenied("labels")
        update["required_labels"] = {**scope.required_labels, **labels}
    return scope.model_copy(update=update) if update else scope
