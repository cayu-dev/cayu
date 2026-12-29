"""Backend-independent knowledge records, identities, and detached copies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from hashlib import sha256
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cayu._validation import (
    canonical_durable_json_bytes,
    copy_durable_json_object,
    copy_durable_json_value,
    copy_durable_metadata,
    copy_label_map,
    require_finite,
)
from cayu._validation import require_durable_clean_nonblank as require_clean_nonblank
from cayu._validation import require_durable_nonblank as require_nonblank

DEFAULT_KNOWLEDGE_NAMESPACE = "default"
DEFAULT_KNOWLEDGE_KIND = "fact"
DEFAULT_KNOWLEDGE_LIMIT = 10
DEFAULT_KNOWLEDGE_MAX_BYTES = 20_000
MAX_KNOWLEDGE_CHUNK_ID_BYTES = 512
MAX_KNOWLEDGE_CHUNK_INDEX = 2**31 - 1
MAX_KNOWLEDGE_ENTRY_ID_BYTES = 256
MAX_KNOWLEDGE_ENTRY_PAYLOAD_BYTES = 2**31 - 1
MAX_KNOWLEDGE_REVISION = 2**31 - 1
MAX_KNOWLEDGE_REVISION_SEARCH_REFS = 250
MAX_KNOWLEDGE_EVIDENCE_BYTES = DEFAULT_KNOWLEDGE_MAX_BYTES
MAX_KNOWLEDGE_EVIDENCE_JSON_BYTES = 16_384
MAX_KNOWLEDGE_ACTIVATION_IDENTITY_BYTES = 256
#: Bounds on what one revision says it rests on (its ``basis``).
MAX_KNOWLEDGE_BASIS_ITEMS = 64
MAX_KNOWLEDGE_BASIS_KIND_BYTES = 128
MAX_KNOWLEDGE_BASIS_REFERENCE_BYTES = 2048
MAX_KNOWLEDGE_BASIS_FINGERPRINT_BYTES = 512
MAX_KNOWLEDGE_BASIS_JSON_BYTES = 16_384
#: How far ahead of this host's clock an observation or confirmation time may be, for
#: clocks that differ a little between hosts. Anything later is refused: a time in the
#: future would outrank every real recheck until it passes.
KNOWLEDGE_CLOCK_SKEW_TOLERANCE = timedelta(minutes=5)
#: Entry fields that say when an entry can be rechecked. They are left out of the
#: entry's serialized form while unset, so entries written without them keep the
#: canonical bytes and digests they had before these fields existed, and they are
#: never counted in the entry's payload size.
KNOWLEDGE_VALIDITY_FIELDS = frozenset({"basis", "valid_until", "last_confirmed_at"})
BUILTIN_KNOWLEDGE_KINDS = (
    "fact",
    "preference",
    "procedure",
    "instruction",
    "skill",
    "document",
    "example",
    "warning",
    "decision",
    "event",
    "summary",
)


class KnowledgeStatus(StrEnum):
    ACTIVE = "active"
    PENDING = "pending"
    ARCHIVED = "archived"
    DELETED = "deleted"


class KnowledgeVisibility(StrEnum):
    GLOBAL = "global"
    ORGANIZATION = "organization"
    PROJECT = "project"
    WORKSPACE = "workspace"
    USER = "user"
    SESSION = "session"
    TASK = "task"


class KnowledgeActorType(StrEnum):
    APP = "app"
    USER = "user"
    MODEL = "model"
    SYSTEM = "system"


def _knowledge_activation_identity(value: object, field_name: str) -> str:
    if type(value) is not str:
        raise ValueError(f"`{field_name}` must be a string.")
    value = require_clean_nonblank(value, field_name)
    if len(value.encode("utf-8")) > MAX_KNOWLEDGE_ACTIVATION_IDENTITY_BYTES:
        raise ValueError(
            f"`{field_name}` must be at most {MAX_KNOWLEDGE_ACTIVATION_IDENTITY_BYTES} UTF-8 bytes."
        )
    return value


class KnowledgeEvidenceRole(StrEnum):
    ORIGIN = "origin"
    SUPPORTING = "supporting"
    CONTRADICTING = "contradicting"


class KnowledgeEvidenceDisposition(StrEnum):
    LIVE = "live"
    DETACHED = "detached"
    RETAINED = "retained"


class KnowledgeEntryReadLimitExceeded(ValueError):
    """An authorized entry exceeds a caller-owned read byte ceiling."""

    def __init__(
        self,
        entry_id: str,
        *,
        revision: int,
        payload_bytes: int,
        max_bytes: int,
    ) -> None:
        self.entry_id = _knowledge_entry_id(entry_id)
        _validate_knowledge_revision(revision, "revision")
        _validate_positive_int(payload_bytes, "payload_bytes")
        _validate_positive_int(max_bytes, "max_bytes")
        if payload_bytes <= max_bytes:
            raise ValueError("payload_bytes must exceed max_bytes.")
        self.revision = revision
        self.payload_bytes = payload_bytes
        self.max_bytes = max_bytes
        super().__init__("Knowledge entry exceeds the configured read byte limit.")


class KnowledgeChunkConflict(RuntimeError):
    """A knowledge write conflicts with an occupied global chunk identity."""

    def __init__(self, operation: str) -> None:
        self.operation = require_clean_nonblank(operation, "operation")
        super().__init__("Knowledge chunk identity conflicts with durable state.")


class KnowledgeEvidenceConflict(RuntimeError):
    """A knowledge write conflicts with an occupied global evidence identity."""

    def __init__(self, operation: str) -> None:
        self.operation = require_clean_nonblank(operation, "operation")
        super().__init__("Knowledge evidence identity conflicts with durable state.")


class KnowledgeRevisionConflict(RuntimeError):
    """A canonical write lost a compare-and-swap race."""

    def __init__(
        self,
        entry_id: str,
        *,
        expected_revision: int | None,
        actual_revision: int | None,
        recreated: bool = False,
    ) -> None:
        self.entry_id = _knowledge_entry_id(entry_id)
        if expected_revision is not None:
            _validate_knowledge_revision(expected_revision, "expected_revision")
        if actual_revision is not None:
            _validate_knowledge_revision(actual_revision, "actual_revision")
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision
        #: The revision has the expected number, but isn't the one that was read: the entry
        #: was deleted for good and another was created under its ID.
        self.recreated = recreated
        super().__init__(
            f"Knowledge entry {self.entry_id!r} revision conflict: revision "
            f"{self.actual_revision!r} isn't the one that was read."
            if recreated
            else f"Knowledge entry {self.entry_id!r} revision conflict: expected "
            f"{self.expected_revision!r}, found {self.actual_revision!r}."
        )


def _aware_utc(value: datetime | None, field_name: str) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"`{field_name}` must be timezone-aware.")
    try:
        return value.astimezone(UTC)
    except OverflowError:
        raise ValueError(
            f"`{field_name}` is out of range: in UTC it must be in years 1 to 9999."
        ) from None


def _require_not_future(value: datetime | None, field_name: str) -> None:
    """Refuse a time later than now, beyond ``KNOWLEDGE_CLOCK_SKEW_TOLERANCE``."""

    if value is not None and value > datetime.now(UTC) + KNOWLEDGE_CLOCK_SKEW_TOLERANCE:
        raise ValueError(f"`{field_name}` must not be in the future.")


def _require_validity_not_future(
    basis: Sequence[KnowledgeBasisItem],
    *,
    last_confirmed_at: datetime | None = None,
    field_name: str = "basis",
) -> None:
    """Refuse future observation and confirmation times where they are written.

    Only ``valid_until`` may be in the future. Reads don't check this, so a stored time
    stays readable whatever the reader's clock says.
    """

    for index, item in enumerate(basis):
        _require_not_future(item.observed_at, f"{field_name}[{index}].observed_at")
    _require_not_future(last_confirmed_at, "last_confirmed_at")


def _require_entry_validity_not_future(entry: KnowledgeEntry) -> None:
    """Refuse an entry being written with a future observation or confirmation time."""

    _require_validity_not_future(entry.basis, last_confirmed_at=entry.last_confirmed_at)


# Digests over these records are stored (publications, activations, proposed merges), and a
# later release takes them again from what it reads. So a field added to one of them, or to a
# record nested in one, gets a default that means "not set" and is left out while it has it:
#     new_field: str | None = Field(default=None, exclude_if=lambda value: value is None)
# The release before can then also read a row that doesn't set it.


class KnowledgeBasisItem(BaseModel):
    """One thing a knowledge revision rests on, as it was when observed.

    ``kind`` is the application's own word for the source (``file``, ``symbol``,
    ``reference_row``, ``api_record``, ``document``); ``reference`` names it within that
    kind (a path, ``path::name``, a table and key, a URL). ``fingerprint`` is the version
    observed (a commit, content hash, ETag or updated-at value), when the source has one;
    without one, a check looks at the source again instead of comparing.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    kind: str
    reference: str
    fingerprint: str | None = None
    observed_at: datetime

    @field_validator("kind", "reference", "fingerprint")
    @classmethod
    def validate_bounded_text(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        if type(value) is not str:
            raise ValueError(f"`{info.field_name}` must be a string.")
        value = require_clean_nonblank(value, info.field_name)
        limit = {
            "kind": MAX_KNOWLEDGE_BASIS_KIND_BYTES,
            "reference": MAX_KNOWLEDGE_BASIS_REFERENCE_BYTES,
            "fingerprint": MAX_KNOWLEDGE_BASIS_FINGERPRINT_BYTES,
        }[info.field_name]
        if len(value.encode("utf-8")) > limit:
            raise ValueError(f"`{info.field_name}` must be at most {limit} UTF-8 bytes.")
        return value

    @field_validator("observed_at")
    @classmethod
    def validate_observed_at(cls, value: datetime) -> datetime:
        result = _aware_utc(value, "observed_at")
        assert result is not None
        return result


def copy_knowledge_basis(value: object, field_name: str = "basis") -> list[KnowledgeBasisItem]:
    """Validate, copy and bound one revision's basis, keeping its order.

    Items are ``KnowledgeBasisItem`` instances or mappings of their fields. Two items
    with the same ``kind`` and ``reference`` are refused.
    """

    if value is None:
        return []
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise ValueError(f"`{field_name}` must be a list.")
    if len(value) > MAX_KNOWLEDGE_BASIS_ITEMS:
        raise ValueError(f"`{field_name}` must have at most {MAX_KNOWLEDGE_BASIS_ITEMS} items.")
    items: list[KnowledgeBasisItem] = []
    seen: set[tuple[str, str]] = set()
    for index, item in enumerate(value):
        if type(item) is KnowledgeBasisItem:
            copied = KnowledgeBasisItem.model_validate(item.model_dump())
        elif isinstance(item, dict):
            copied = KnowledgeBasisItem.model_validate(item)
        else:
            raise ValueError(f"`{field_name}[{index}]` must be a KnowledgeBasisItem.")
        key = (copied.kind, copied.reference)
        if key in seen:
            raise ValueError(
                f"`{field_name}` names {copied.kind} {copied.reference!r} more than once."
            )
        seen.add(key)
        items.append(copied)
    if (
        len(
            canonical_durable_json_bytes(
                [item.model_dump(mode="json") for item in items], field_name
            )
        )
        > MAX_KNOWLEDGE_BASIS_JSON_BYTES
    ):
        raise ValueError(
            f"`{field_name}` must be at most {MAX_KNOWLEDGE_BASIS_JSON_BYTES} canonical "
            "UTF-8 bytes."
        )
    return items


#: What a write refused for a missing basis says a basis is.
KNOWLEDGE_BASIS_REQUIRED_NOTE = (
    "This application requires knowledge to say what it rests on (its basis): one item "
    "for each source it was checked against, with a kind such as file, record or "
    "document, a reference to it, and the version seen when there is one, so it can be "
    "rechecked later."
)


class KnowledgeBasisRequirement(BaseModel):
    """An application's rule that knowledge says what it rests on when it is written.

    A store built with one refuses, on every write path, a revision without a ``basis``
    when it starts an entry, or when the revision it replaces had one (an edit can't
    drop it). Entries kept before the rule, with no basis, stay readable and editable
    as they are. Kinds in ``exempt_kinds`` (a preference, say, which rests on nothing
    outside the conversation) never need one.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    exempt_kinds: tuple[str, ...] = ()

    @field_validator("exempt_kinds", mode="before")
    @classmethod
    def validate_exempt_kinds(cls, value: object) -> tuple[str, ...]:
        if isinstance(value, str | bytes) or not isinstance(value, Sequence):
            raise ValueError("`exempt_kinds` must be a list of kinds.")
        kinds = []
        for index, kind in enumerate(value):
            if type(kind) is not str:
                raise ValueError(f"`exempt_kinds[{index}]` must be a string.")
            kinds.append(require_clean_nonblank(kind, f"exempt_kinds[{index}]"))
        return tuple(dict.fromkeys(kinds))

    def needs_basis(self, entry: KnowledgeEntry, previous: KnowledgeEntry | None) -> bool:
        """Whether writing ``entry`` over ``previous`` (``None`` for a new entry) needs
        a basis it doesn't give."""

        if entry.basis or entry.kind in self.exempt_kinds:
            return False
        # An entry kept before the rule, with no basis, may be edited and kept as it is.
        return previous is None or bool(previous.basis) or previous.kind in self.exempt_kinds


class KnowledgeBasisRequired(ValueError):
    """A write refused because the store requires a basis and the entry gives none."""

    def __init__(self, entry_id: str, kind: str) -> None:
        self.entry_id = entry_id
        self.kind = kind
        super().__init__(
            f"Knowledge entry {entry_id!r} ({kind}) says nothing it rests on. "
            + KNOWLEDGE_BASIS_REQUIRED_NOTE
        )


def require_knowledge_basis(
    requirement: KnowledgeBasisRequirement | None,
    entry: KnowledgeEntry,
    *,
    previous: KnowledgeEntry | None = None,
) -> None:
    """Raise :class:`KnowledgeBasisRequired` when ``requirement`` refuses ``entry``."""

    if requirement is not None and requirement.needs_basis(entry, previous):
        raise KnowledgeBasisRequired(entry.id, entry.kind)


class KnowledgeEntry(BaseModel):
    """Immutable snapshot of one exact logical knowledge revision."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    id: str
    revision: int = 1
    text: str
    namespace: str = DEFAULT_KNOWLEDGE_NAMESPACE
    labels: dict[str, str] = Field(default_factory=dict)
    kind: str = DEFAULT_KNOWLEDGE_KIND
    visibility: KnowledgeVisibility = KnowledgeVisibility.GLOBAL
    status: KnowledgeStatus = KnowledgeStatus.ACTIVE
    created_by_type: KnowledgeActorType = KnowledgeActorType.APP
    created_by: str = "app"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    source_type: str | None = None
    source_uri: str | None = None
    source_id: str | None = None
    source_hash: str | None = None
    aspects: list[str] = Field(default_factory=list)
    impact_targets: list[str] = Field(default_factory=list)
    importance: float | None = None
    importance_source: str | None = None
    confidence: float | None = None
    last_used_at: datetime | None = None
    expires_at: datetime | None = None
    title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    #: What this revision rests on; empty when it doesn't say. Not a retrieval filter
    #: (``impact_targets`` is that).
    basis: list[KnowledgeBasisItem] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: Until when the writer expects this to hold. Past it the entry is still used and
    #: shown; it is only data for a later check. ``expires_at`` is retention.
    valid_until: datetime | None = Field(default=None, exclude_if=lambda value: value is None)
    #: When the writer last checked this against its basis, as written with the
    #: revision. Later confirmations are ``KnowledgeConfirmation`` records.
    last_confirmed_at: datetime | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return copy_durable_metadata(value, "metadata")

    @field_validator("labels", mode="before")
    @classmethod
    def copy_labels(cls, value) -> dict[str, str]:
        return copy_label_map(value, "labels")

    @field_validator("basis", mode="before")
    @classmethod
    def copy_basis(cls, value) -> list[KnowledgeBasisItem]:
        return copy_knowledge_basis(value)

    @field_validator(
        "created_at",
        "updated_at",
        "last_used_at",
        "expires_at",
        "valid_until",
        "last_confirmed_at",
    )
    @classmethod
    def validate_timezone_aware_datetime(cls, value: datetime | None, info) -> datetime | None:
        return _aware_utc(value, info.field_name)

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        return _knowledge_entry_id(value, "id")

    @field_validator("namespace", "kind")
    @classmethod
    def validate_clean_nonblank_fields(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("created_by", mode="before")
    @classmethod
    def validate_created_by(cls, value: object) -> str:
        return _knowledge_activation_identity(value, "created_by")

    @field_validator("revision")
    @classmethod
    def validate_revision(cls, value: int) -> int:
        _validate_knowledge_revision(value, "revision")
        return value

    @field_validator("text")
    @classmethod
    def validate_nonblank_text(cls, value: str, info) -> str:
        return require_nonblank(value, info.field_name)

    @field_validator(
        "source_type",
        "source_uri",
        "source_id",
        "source_hash",
        "importance_source",
        "title",
    )
    @classmethod
    def validate_optional_clean_nonblank_fields(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, info.field_name)

    @field_validator("aspects", "impact_targets", mode="before")
    @classmethod
    def copy_string_list(cls, value, info) -> list[str]:
        if value is None:
            return []
        copied = copy_durable_json_value(value, info.field_name)
        if type(copied) is not list:
            raise ValueError(f"`{info.field_name}` must be a list.")
        result: list[str] = []
        for index, item in enumerate(copied):
            if type(item) is not str:
                raise ValueError(f"`{info.field_name}[{index}]` must be a string.")
            result.append(require_clean_nonblank(item, info.field_name))
        return _dedupe_strings(result)

    @field_validator("importance", "confidence", mode="before")
    @classmethod
    def validate_optional_unit_interval(cls, value, info) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"`{info.field_name}` must be a number.")
        value = require_finite(float(value), info.field_name)
        if value < 0.0 or value > 1.0:
            raise ValueError(f"`{info.field_name}` must be between 0.0 and 1.0.")
        return value

    @model_validator(mode="after")
    def validate_timestamp_order(self) -> KnowledgeEntry:
        if self.updated_at < self.created_at:
            raise ValueError("`updated_at` must be greater than or equal to `created_at`.")
        return self


class KnowledgeChunk(BaseModel):
    """Immutable chunk belonging to one exact knowledge revision."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    id: str
    entry_id: str
    entry_revision: int = 1
    text: str
    chunk_index: int
    content_hash: str | None = None
    source_uri: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return copy_durable_metadata(value, "metadata")

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        return _knowledge_chunk_id(value, "id")

    @field_validator("entry_id")
    @classmethod
    def validate_clean_nonblank_fields(cls, value: str, info) -> str:
        return _knowledge_entry_id(value, info.field_name)

    @field_validator("text")
    @classmethod
    def validate_nonblank_text(cls, value: str, info) -> str:
        return require_nonblank(value, info.field_name)

    @field_validator("content_hash", "source_uri")
    @classmethod
    def validate_optional_clean_nonblank_fields(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, info.field_name)

    @field_validator("chunk_index")
    @classmethod
    def validate_chunk_index(cls, value: int, info) -> int:
        if isinstance(value, bool) or type(value) is not int:
            raise ValueError(f"`{info.field_name}` must be an integer.")
        if value < 0:
            raise ValueError(f"`{info.field_name}` must be greater than or equal to 0.")
        if value > MAX_KNOWLEDGE_CHUNK_INDEX:
            raise ValueError(
                f"`{info.field_name}` must be less than or equal to {MAX_KNOWLEDGE_CHUNK_INDEX}."
            )
        return value

    @field_validator("entry_revision")
    @classmethod
    def validate_entry_revision(cls, value: int) -> int:
        _validate_knowledge_revision(value, "entry_revision")
        return value


class KnowledgeEvidence(BaseModel):
    """Immutable exact source evidence for one knowledge revision."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    id: str
    entry_id: str
    entry_revision: int = 1
    chunk_id: str | None = None
    role: KnowledgeEvidenceRole = KnowledgeEvidenceRole.ORIGIN
    source_type: str
    source_id: str | None = None
    source_uri: str | None = None
    source_revision: str | None = None
    source_hash: str | None = None
    locator: dict[str, Any] = Field(default_factory=dict)
    disposition: KnowledgeEvidenceDisposition = KnowledgeEvidenceDisposition.LIVE
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id", "source_type")
    @classmethod
    def validate_required_identity(cls, value: str, info) -> str:
        value = require_clean_nonblank(value, info.field_name)
        if len(value.encode("utf-8")) > 256:
            raise ValueError(f"`{info.field_name}` must be at most 256 UTF-8 bytes.")
        return value

    @field_validator("entry_id")
    @classmethod
    def validate_entry_id(cls, value: str) -> str:
        return _knowledge_entry_id(value)

    @field_validator(
        "source_id",
        "source_uri",
        "source_revision",
        "source_hash",
    )
    @classmethod
    def validate_optional_identity(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        value = require_clean_nonblank(value, info.field_name)
        limit = 256 if info.field_name == "source_id" else 2048
        if len(value.encode("utf-8")) > limit:
            raise ValueError(f"`{info.field_name}` must be at most {limit} UTF-8 bytes.")
        return value

    @field_validator("chunk_id")
    @classmethod
    def validate_chunk_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _knowledge_chunk_id(value)

    @field_validator("entry_revision")
    @classmethod
    def validate_entry_revision(cls, value: int) -> int:
        _validate_knowledge_revision(value, "entry_revision")
        return value

    @field_validator("locator", "metadata", mode="before")
    @classmethod
    def copy_json_objects(cls, value: dict[str, Any], info) -> dict[str, Any]:
        copied = copy_durable_json_object(value, info.field_name)
        if len(canonical_durable_json_bytes(copied, info.field_name)) > (
            MAX_KNOWLEDGE_EVIDENCE_JSON_BYTES
        ):
            raise ValueError(
                f"`{info.field_name}` must be at most "
                f"{MAX_KNOWLEDGE_EVIDENCE_JSON_BYTES} canonical UTF-8 bytes."
            )
        return copied

    @field_validator("created_at")
    @classmethod
    def validate_created_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("`created_at` must be timezone-aware.")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_stable_source_identity(self) -> KnowledgeEvidence:
        if self.source_id is None and self.source_uri is None:
            raise ValueError("Knowledge evidence requires `source_id` or `source_uri`.")
        if self.source_revision is None and self.source_hash is None:
            raise ValueError("Knowledge evidence requires `source_revision` or `source_hash`.")
        if (
            len(
                canonical_durable_json_bytes(
                    self.model_dump(mode="json"),
                    "knowledge evidence",
                )
            )
            > MAX_KNOWLEDGE_EVIDENCE_BYTES
        ):
            raise ValueError(
                f"Knowledge evidence must be at most {MAX_KNOWLEDGE_EVIDENCE_BYTES} "
                "canonical UTF-8 bytes."
            )
        return self


class KnowledgeEvidenceResult(BaseModel):
    """Bounded evidence for one exact authorized knowledge revision."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    entry_id: str
    entry_revision: int
    evidence: list[KnowledgeEvidence] = Field(default_factory=list)
    truncated: bool = False
    limit: int
    max_bytes: int
    total_evidence_known: int

    @field_validator("entry_id")
    @classmethod
    def validate_entry_id(cls, value: str) -> str:
        return _knowledge_entry_id(value)

    @field_validator("entry_revision")
    @classmethod
    def validate_entry_revision(cls, value: int) -> int:
        _validate_knowledge_revision(value, "entry_revision")
        return value

    @field_validator("evidence", mode="before")
    @classmethod
    def copy_evidence(cls, value) -> list[KnowledgeEvidence]:
        return [copy_knowledge_evidence(item) for item in value]

    @field_validator("limit", "max_bytes")
    @classmethod
    def validate_limits(cls, value: int, info) -> int:
        _validate_positive_int(value, info.field_name)
        return value

    @field_validator("total_evidence_known")
    @classmethod
    def validate_total(cls, value: int) -> int:
        _validate_nonnegative_int(value, "total_evidence_known")
        return value

    @field_validator("truncated", mode="before")
    @classmethod
    def validate_truncated(cls, value) -> bool:
        if type(value) is not bool:
            raise ValueError("`truncated` must be a boolean.")
        return value

    @model_validator(mode="after")
    def validate_result(self) -> KnowledgeEvidenceResult:
        if len(self.evidence) > self.limit:
            raise ValueError("`evidence` cannot contain more records than `limit`.")
        if self.total_evidence_known < len(self.evidence):
            raise ValueError("`total_evidence_known` cannot be less than returned evidence.")
        if self.truncated != (len(self.evidence) < self.total_evidence_known):
            raise ValueError("`truncated` must reflect omitted evidence.")
        for item in self.evidence:
            if item.entry_id != self.entry_id or item.entry_revision != self.entry_revision:
                raise ValueError("Evidence result contains another entry revision.")
        return self


class KnowledgeRevisionRef(BaseModel):
    """Stable reference to one immutable revision of one logical entry."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    entry_id: str
    revision: int

    @field_validator("entry_id")
    @classmethod
    def validate_entry_id(cls, value: str) -> str:
        return _knowledge_entry_id(value)

    @field_validator("revision")
    @classmethod
    def validate_revision(cls, value: int) -> int:
        _validate_knowledge_revision(value, "revision")
        return value


#: Who a confirmation made by the registered knowledge checks names
#: (``cayu.knowledge.checks``). The checks that ran are listed beside it.
KNOWLEDGE_CHECKS_CONFIRMER = "knowledge-checks"


class KnowledgeConfirmer(BaseModel):
    """Who or what made a confirmation, in the terms an entry's ``created_by_type`` and
    ``created_by`` use.

    A person is ``user`` with the identity the server or the local command records for
    them (as on the flags they confirm). The registered checks are
    ``KNOWLEDGE_CHECKS_CONFIRMER`` with ``checks``, the ids of the checks that ran and
    found the revision still correct: ``system``, or ``model`` when an agent's recheck
    was one of them. Anything else names itself; a caller that names no one leaves the
    confirmation without a confirmer.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    type: KnowledgeActorType
    identity: str
    checks: list[str] = Field(default_factory=list)

    @field_validator("identity", mode="before")
    @classmethod
    def validate_identity(cls, value: object) -> str:
        return _knowledge_activation_identity(value, "identity")

    @field_validator("checks", mode="before")
    @classmethod
    def validate_checks(cls, value: object) -> list[str]:
        if isinstance(value, str) or not isinstance(value, Sequence):
            raise ValueError("`checks` must be a list of check ids.")
        # A check id is bounded like any identity a revision records.
        return list(dict.fromkeys(_knowledge_activation_identity(item, "checks") for item in value))


#: Most per-check renewals one revision keeps (``KnowledgeStore.record_check_renewals``).
MAX_CONFIRMATION_RENEWALS = 64


def _knowledge_renewals(value: object, field_name: str = "renewed") -> dict[str, datetime]:
    """A copy of a check-id-to-time map, each id a bounded identity and each time UTC."""

    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"`{field_name}` must map check ids to times.")
    renewals: dict[str, datetime] = {}
    for key, at in value.items():
        check_id = _knowledge_activation_identity(key, field_name)
        if isinstance(at, str):
            at = datetime.fromisoformat(at)
        if not isinstance(at, datetime):
            raise ValueError(f"`{field_name}` must map check ids to times.")
        clean = _aware_utc(at, field_name)
        assert clean is not None
        renewals[check_id] = clean
    if len(renewals) > MAX_CONFIRMATION_RENEWALS:
        # Bounded by keeping the newest, never by refusing: a refusal would lose the
        # confirmation these renewals come with.
        newest = sorted(renewals.items(), key=lambda item: item[1], reverse=True)
        renewals = dict(newest[:MAX_CONFIRMATION_RENEWALS])
    return renewals


class KnowledgeConfirmation(BaseModel):
    """The latest confirmation that one exact revision still holds.

    Revisions are immutable, so confirming an entry doesn't write a revision: the store
    keeps one confirmation per revision beside it, replaced by the next. ``basis`` is the
    revision's whole basis as of the confirmation, with the fingerprints and observed
    times the confirmation refreshed. A new revision starts without one.
    ``confirmed_by`` says who or what made it; ``None`` when the caller didn't say.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    entry_id: str
    entry_revision: int
    confirmed_at: datetime
    basis: list[KnowledgeBasisItem] = Field(default_factory=list)
    confirmed_by: KnowledgeConfirmer | None = None

    @field_validator("entry_id")
    @classmethod
    def validate_entry_id(cls, value: str) -> str:
        return _knowledge_entry_id(value)

    @field_validator("entry_revision")
    @classmethod
    def validate_entry_revision(cls, value: int) -> int:
        _validate_knowledge_revision(value, "entry_revision")
        return value

    @field_validator("confirmed_at")
    @classmethod
    def validate_confirmed_at(cls, value: datetime) -> datetime:
        result = _aware_utc(value, "confirmed_at")
        assert result is not None
        return result

    @field_validator("basis", mode="before")
    @classmethod
    def copy_basis(cls, value) -> list[KnowledgeBasisItem]:
        return copy_knowledge_basis(value)


class KnowledgeValidity(BaseModel):
    """What one revision rests on and until when it holds, with its latest confirmation."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    entry_id: str
    entry_revision: int
    basis: list[KnowledgeBasisItem] = Field(default_factory=list)
    valid_until: datetime | None = None
    last_confirmed_at: datetime | None = None
    #: Who or what made the confirmation ``last_confirmed_at`` comes from; ``None`` when
    #: that time was written with the revision or the confirmation names no one. For
    #: people only: the model is never shown it.
    last_confirmed_by: KnowledgeConfirmer | None = None
    #: By check id, when a registered check last found the revision still correct on its
    #: own (``KnowledgeStore.read_check_renewals``), kept apart from confirmations: no
    #: renewal is a confirmation. For the checks only, never serialized.
    renewed: dict[str, datetime] = Field(default_factory=dict, exclude=True)

    @field_validator("renewed", mode="before")
    @classmethod
    def validate_renewed(cls, value: object) -> dict[str, datetime]:
        return _knowledge_renewals(value)

    @property
    def recheckable(self) -> bool:
        """Whether the revision says what it rests on, so a check can look at it again."""

        return bool(self.basis)


def current_knowledge_validity(
    entry: KnowledgeEntry,
    confirmation: KnowledgeConfirmation | None = None,
    renewed: Mapping[str, datetime] | None = None,
) -> KnowledgeValidity:
    """``entry``'s basis, end date and last confirmation, counting ``confirmation``.

    ``confirmation`` must belong to the same revision; when it does, its basis and time
    replace the ones written with the revision.
    """

    if confirmation is not None and (
        confirmation.entry_id != entry.id or confirmation.entry_revision != entry.revision
    ):
        raise ValueError("The confirmation belongs to another entry revision.")
    basis = entry.basis
    last_confirmed_at = entry.last_confirmed_at
    last_confirmed_by = None
    if confirmation is not None:
        basis = confirmation.basis
        if last_confirmed_at is None or confirmation.confirmed_at > last_confirmed_at:
            last_confirmed_at = confirmation.confirmed_at
            last_confirmed_by = confirmation.confirmed_by
    return KnowledgeValidity(
        entry_id=entry.id,
        entry_revision=entry.revision,
        basis=list(basis),
        valid_until=entry.valid_until,
        last_confirmed_at=last_confirmed_at,
        last_confirmed_by=last_confirmed_by,
        renewed=dict(renewed or {}),
    )


def knowledge_validity_json(validity: KnowledgeValidity) -> dict[str, Any]:
    """``validity``'s basis, ``valid_until`` and ``last_confirmed_at`` as JSON values."""

    return {
        "basis": [item.model_dump(mode="json") for item in validity.basis],
        "valid_until": None if validity.valid_until is None else validity.valid_until.isoformat(),
        "last_confirmed_at": (
            None if validity.last_confirmed_at is None else validity.last_confirmed_at.isoformat()
        ),
    }


def knowledge_confirmer_json(validity: KnowledgeValidity) -> dict[str, Any]:
    """Who or what made ``validity``'s latest confirmation, as JSON, for people: a read
    the model is shown uses :func:`knowledge_validity_json` alone."""

    confirmer = validity.last_confirmed_by
    return {"last_confirmed_by": None if confirmer is None else confirmer.model_dump(mode="json")}


def refreshed_knowledge_basis(
    current: Sequence[KnowledgeBasisItem],
    refreshed: Sequence[KnowledgeBasisItem] | None,
) -> list[KnowledgeBasisItem]:
    """``current`` with the fingerprints and observed times ``refreshed`` gives.

    Each refreshed item must name a ``kind`` and ``reference`` already in ``current``: a
    confirmation refreshes what the revision rests on, it doesn't add to it (that is a
    new revision).
    """

    items = copy_knowledge_basis(list(current))
    if not refreshed:
        return items
    updates = {(item.kind, item.reference): item for item in copy_knowledge_basis(refreshed)}
    known = {(item.kind, item.reference) for item in items}
    unknown = [key for key in updates if key not in known]
    if unknown:
        kind, reference = unknown[0]
        raise ValueError(
            f"The entry's basis has no {kind} {reference!r}; a confirmation can only "
            "refresh what the revision already rests on."
        )
    return [updates.get((item.kind, item.reference), item) for item in items]


def knowledge_entry_without_validity(entry: KnowledgeEntry) -> KnowledgeEntry:
    """A copy of ``entry`` without ``KNOWLEDGE_VALIDITY_FIELDS``.

    Durable records that a binary before these fields validates strictly (activation
    requests and their receipts) keep entries in this shape. The validity of a stored
    revision is kept beside it and is bound by the revision's publication digest.
    """

    copied = copy_knowledge_entry(entry)
    if not copied.basis and copied.valid_until is None and copied.last_confirmed_at is None:
        return copied
    return copied.model_copy(update={"basis": [], "valid_until": None, "last_confirmed_at": None})


def validity_for_new_text(entry: KnowledgeEntry) -> dict[str, Any]:
    """The validity fields a revision that replaces ``entry``'s text carries.

    The new text rests on the same sources until the same date, but nobody has checked
    it against the versions the old text was: every fingerprint is cleared and the
    revision starts unconfirmed, so a check looks at each source again.
    """

    return {
        "basis": [item.model_copy(update={"fingerprint": None}) for item in entry.basis],
        "valid_until": entry.valid_until,
        "last_confirmed_at": None,
    }


def validity_for_merged_text(sources: Sequence[KnowledgeEntry]) -> dict[str, Any]:
    """The validity fields of a revision whose new text merges ``sources``' text.

    The merged text rests on everything its sources rest on: one item for each ``kind``
    and ``reference`` any source names, in the order first named. As with
    :func:`validity_for_new_text`, nobody has checked the new text against any version,
    so every fingerprint is cleared and the revision starts unconfirmed; sources that
    disagree about an item's fingerprint therefore never lend the merged text the newer
    one. An item named by several sources takes the earliest ``observed_at`` among them,
    and the revision the earliest ``valid_until``: the merged text holds only while all
    of it holds. A union beyond the bounds on one basis is refused, never cut short.
    """

    items: dict[tuple[str, str], KnowledgeBasisItem] = {}
    for source in sources:
        for item in source.basis:
            key = (item.kind, item.reference)
            known = items.get(key)
            if known is None or item.observed_at < known.observed_at:
                items[key] = item.model_copy(update={"fingerprint": None})
    if len(items) > MAX_KNOWLEDGE_BASIS_ITEMS:
        raise ValueError(
            f"The merged entries rest on {len(items)} distinct items together, and a "
            f"basis holds at most {MAX_KNOWLEDGE_BASIS_ITEMS} (MAX_KNOWLEDGE_BASIS_ITEMS); "
            "merge fewer entries at once."
        )
    try:
        basis = copy_knowledge_basis(list(items.values()))
    except ValueError as error:
        raise ValueError(
            "The merged entries' basis together exceeds the bounds on one basis "
            f"({error}); merge fewer entries at once."
        ) from None
    dates = [source.valid_until for source in sources if source.valid_until is not None]
    return {
        "basis": basis,
        "valid_until": min(dates) if dates else None,
        "last_confirmed_at": None,
    }


def copy_knowledge_revision_refs(
    value: Sequence[KnowledgeRevisionRef],
) -> tuple[KnowledgeRevisionRef, ...]:
    """Copy, bound, deduplicate, and canonically order exact revision references."""

    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise TypeError("revision_refs must be a sequence of KnowledgeRevisionRef instances.")
    if len(value) > MAX_KNOWLEDGE_REVISION_SEARCH_REFS:
        raise ValueError(
            "revision_refs cannot contain more than "
            f"{MAX_KNOWLEDGE_REVISION_SEARCH_REFS} references."
        )
    copied: dict[tuple[str, int], KnowledgeRevisionRef] = {}
    for item in value:
        if type(item) is not KnowledgeRevisionRef:
            raise TypeError("revision_refs must contain KnowledgeRevisionRef instances.")
        reference = item.model_copy(deep=True)
        copied[(reference.entry_id, reference.revision)] = reference
    return tuple(copied[key] for key in sorted(copied))


def knowledge_revision_sha256(entry: KnowledgeEntry) -> str:
    """The digest of one exact revision, everything the entry holds included. An ID that was
    deleted for good can be used again, and its revisions start over, so an ID and a revision
    number alone may come to name another entry."""

    document = canonical_durable_json_bytes(entry.model_dump(mode="json"), "knowledge revision")
    return sha256(document).hexdigest()


def copy_knowledge_entry(entry: KnowledgeEntry) -> KnowledgeEntry:
    if type(entry) is not KnowledgeEntry:
        raise TypeError("KnowledgeEntry instances must not be subclasses.")
    return KnowledgeEntry(
        id=entry.id,
        revision=entry.revision,
        text=entry.text,
        namespace=entry.namespace,
        labels=copy_label_map(entry.labels, "labels"),
        kind=entry.kind,
        visibility=entry.visibility,
        status=entry.status,
        created_by_type=entry.created_by_type,
        created_by=entry.created_by,
        created_at=entry.created_at,
        updated_at=entry.updated_at,
        source_type=entry.source_type,
        source_uri=entry.source_uri,
        source_id=entry.source_id,
        source_hash=entry.source_hash,
        aspects=list(entry.aspects),
        impact_targets=list(entry.impact_targets),
        importance=entry.importance,
        importance_source=entry.importance_source,
        confidence=entry.confidence,
        last_used_at=entry.last_used_at,
        expires_at=entry.expires_at,
        title=entry.title,
        metadata=copy_durable_metadata(entry.metadata, "metadata"),
        basis=list(entry.basis),
        valid_until=entry.valid_until,
        last_confirmed_at=entry.last_confirmed_at,
    )


def knowledge_entry_payload_bytes(entry: KnowledgeEntry) -> int:
    """Return the backend-stable canonical byte size of one entry payload.

    The size leaves out ``KNOWLEDGE_VALIDITY_FIELDS``: they have their own bound, and
    a binary that predates them reads the same size for the same row.
    """

    if type(entry) is not KnowledgeEntry:
        raise TypeError("KnowledgeEntry instances must not be subclasses.")
    payload_bytes = len(
        canonical_durable_json_bytes(
            entry.model_dump(mode="json", exclude=set(KNOWLEDGE_VALIDITY_FIELDS)),
            "knowledge entry payload",
        )
    )
    if payload_bytes > MAX_KNOWLEDGE_ENTRY_PAYLOAD_BYTES:
        raise ValueError(
            "Knowledge entry payload must be at most "
            f"{MAX_KNOWLEDGE_ENTRY_PAYLOAD_BYTES} canonical UTF-8 bytes."
        )
    return payload_bytes


def copy_knowledge_chunk(chunk: KnowledgeChunk) -> KnowledgeChunk:
    if type(chunk) is not KnowledgeChunk:
        raise TypeError("KnowledgeChunk instances must not be subclasses.")
    return KnowledgeChunk(
        id=chunk.id,
        entry_id=chunk.entry_id,
        entry_revision=chunk.entry_revision,
        text=chunk.text,
        chunk_index=chunk.chunk_index,
        content_hash=chunk.content_hash,
        source_uri=chunk.source_uri,
        metadata=copy_durable_metadata(chunk.metadata, "metadata"),
    )


def copy_knowledge_evidence(evidence: KnowledgeEvidence) -> KnowledgeEvidence:
    if type(evidence) is not KnowledgeEvidence:
        raise TypeError("KnowledgeEvidence instances must not be subclasses.")
    return KnowledgeEvidence(
        id=evidence.id,
        entry_id=evidence.entry_id,
        entry_revision=evidence.entry_revision,
        chunk_id=evidence.chunk_id,
        role=evidence.role,
        source_type=evidence.source_type,
        source_id=evidence.source_id,
        source_uri=evidence.source_uri,
        source_revision=evidence.source_revision,
        source_hash=evidence.source_hash,
        locator=copy_durable_json_object(evidence.locator, "locator"),
        disposition=evidence.disposition,
        created_at=evidence.created_at,
        metadata=copy_durable_metadata(evidence.metadata, "metadata"),
    )


def copy_knowledge_revision_ref(reference: KnowledgeRevisionRef) -> KnowledgeRevisionRef:
    if type(reference) is not KnowledgeRevisionRef:
        raise TypeError("KnowledgeRevisionRef instances must not be subclasses.")
    return KnowledgeRevisionRef(entry_id=reference.entry_id, revision=reference.revision)


def _validate_positive_int(value: int, field_name: str) -> None:
    if isinstance(value, bool) or type(value) is not int:
        raise ValueError(f"`{field_name}` must be an integer.")
    if value <= 0:
        raise ValueError(f"`{field_name}` must be greater than 0.")


def _knowledge_entry_id(value: str, field_name: str = "entry_id") -> str:
    return _bounded_knowledge_identity(
        value,
        field_name,
        max_bytes=MAX_KNOWLEDGE_ENTRY_ID_BYTES,
    )


def _knowledge_chunk_id(value: str, field_name: str = "chunk_id") -> str:
    return _bounded_knowledge_identity(
        value,
        field_name,
        max_bytes=MAX_KNOWLEDGE_CHUNK_ID_BYTES,
    )


def _bounded_knowledge_identity(value: str, field_name: str, *, max_bytes: int) -> str:
    clean = require_clean_nonblank(value, field_name)
    if len(clean.encode("utf-8")) > max_bytes:
        raise ValueError(f"`{field_name}` must be at most {max_bytes} UTF-8 bytes.")
    return clean


def _validate_knowledge_revision(value: int, field_name: str) -> None:
    _validate_positive_int(value, field_name)
    if value > MAX_KNOWLEDGE_REVISION:
        raise ValueError(f"`{field_name}` must be at most {MAX_KNOWLEDGE_REVISION}.")


def _validate_nonnegative_int(value: int, field_name: str) -> None:
    if isinstance(value, bool) or type(value) is not int:
        raise ValueError(f"`{field_name}` must be an integer.")
    if value < 0:
        raise ValueError(f"`{field_name}` must be greater than or equal to 0.")


def _dedupe_strings(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _knowledge_publication_operation_id(operation_id: str) -> str:
    clean = require_clean_nonblank(operation_id, "operation_id")
    if len(clean.encode("utf-8")) > 256:
        raise ValueError("`operation_id` must be at most 256 UTF-8 bytes.")
    return clean


def _next_knowledge_revision(expected_revision: int) -> int:
    _validate_knowledge_revision(expected_revision, "expected_revision")
    if expected_revision == MAX_KNOWLEDGE_REVISION:
        raise ValueError(f"Knowledge revision cannot advance beyond {MAX_KNOWLEDGE_REVISION}.")
    return expected_revision + 1


def _copy_entry_chunks(
    entry_id: str,
    entry_revision: int,
    chunks: list[KnowledgeChunk],
) -> list[KnowledgeChunk]:
    if type(chunks) is not list:
        raise ValueError("`chunks` must be a list.")
    if not chunks:
        raise ValueError("`chunks` cannot be empty.")
    copied_chunks = [copy_knowledge_chunk(chunk) for chunk in chunks]
    seen_ids: set[str] = set()
    seen_indexes: set[int] = set()
    for chunk in copied_chunks:
        if chunk.entry_id != entry_id:
            raise ValueError("Knowledge chunks must belong to the entry.")
        if chunk.entry_revision != entry_revision:
            raise ValueError("Knowledge chunks must belong to the exact entry revision.")
        if chunk.id in seen_ids:
            raise ValueError("Knowledge chunk ids must be unique within an entry.")
        if chunk.chunk_index in seen_indexes:
            raise ValueError("Knowledge chunk indexes must be unique within an entry.")
        seen_ids.add(chunk.id)
        seen_indexes.add(chunk.chunk_index)
    return sorted(copied_chunks, key=lambda chunk: chunk.chunk_index)


def _copy_entry_evidence(
    entry_id: str,
    entry_revision: int,
    evidence: list[KnowledgeEvidence],
    *,
    chunks: list[KnowledgeChunk],
) -> list[KnowledgeEvidence]:
    if type(evidence) is not list:
        raise ValueError("`evidence` must be a list.")
    copied = [copy_knowledge_evidence(item) for item in evidence]
    chunk_ids = {chunk.id for chunk in chunks}
    seen_ids: set[str] = set()
    for item in copied:
        if item.entry_id != entry_id:
            raise ValueError("Knowledge evidence must belong to the entry.")
        if item.entry_revision != entry_revision:
            raise ValueError("Knowledge evidence must belong to the exact entry revision.")
        if item.chunk_id is not None and item.chunk_id not in chunk_ids:
            raise ValueError("Knowledge evidence chunk must belong to the exact entry revision.")
        if item.id in seen_ids:
            raise ValueError("Knowledge evidence ids must be unique within a revision.")
        seen_ids.add(item.id)
    return sorted(copied, key=lambda item: item.id)


def _knowledge_semantic_watch_identity(value: str, field_name: str) -> str:
    return _bounded_knowledge_identity(value, field_name, max_bytes=256)
