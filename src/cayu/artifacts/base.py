from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, ClassVar, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    copy_durable_metadata,
    freeze_json_value,
    require_clean_nonblank,
    require_durable_text,
    require_nonblank,
    thaw_json_value,
)
from cayu.artifacts._closure import ArtifactClosureClaim

_ARTIFACT_CONTENT_TYPE_MAX_LENGTH = 1024


class ArtifactScope(StrEnum):
    SESSION = "session"
    ENVIRONMENT = "environment"


class InvalidArtifactIdError(ValueError):
    """An artifact identifier is not valid for the selected store."""


class ArtifactStoreUnavailableError(RuntimeError):
    """An artifact store cannot currently complete an operation."""


class ArtifactIdentityConflictError(ValueError):
    """An idempotent write named an artifact id that holds other bytes or metadata.

    Also raised when the id holds a corrupt or incomplete artifact that a
    deterministic retry cannot prove is its own.
    """


class ArtifactMetadata(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
        hide_input_in_errors=True,
    )

    id: str
    filename: str
    content_type: str = "application/octet-stream"
    size_bytes: int
    scope: ArtifactScope = ArtifactScope.SESSION
    session_id: str | None = None
    agent_name: str | None = None
    environment_name: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    labels: Mapping[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)
    metadata: Mapping[str, Any] = Field(default_factory=dict)

    @field_validator("labels", mode="before")
    @classmethod
    def copy_access_labels(cls, value):
        from cayu._validation import copy_label_map

        return copy_label_map(value, "artifact labels")

    @field_validator("labels")
    @classmethod
    def freeze_access_labels(cls, value):
        return freeze_json_value(value)

    @field_serializer("labels")
    def serialize_access_labels(self, value):
        return dict(value)

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_metadata(cls, value: Mapping[str, Any]) -> dict[str, Any]:
        return copy_durable_metadata(value, "metadata")

    @field_validator("metadata")
    @classmethod
    def freeze_metadata(cls, value: Mapping[str, Any]) -> Mapping[str, Any]:
        return freeze_json_value(value)

    @field_serializer("metadata")
    def serialize_metadata(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return thaw_json_value(value)

    @field_validator("id")
    @classmethod
    def validate_clean_nonblank(cls, value: str, info) -> str:
        return require_clean_nonblank(
            require_durable_text(value, info.field_name),
            info.field_name,
        )

    @field_validator("content_type")
    @classmethod
    def validate_content_type(cls, value: str, info) -> str:
        value = require_clean_nonblank(value, info.field_name)
        if any(ord(char) < 0x20 or ord(char) == 0x7F for char in value):
            raise ValueError(f"`{info.field_name}` must not contain control characters.")
        if any(ord(char) > 0x7E for char in value):
            raise ValueError(f"`{info.field_name}` must contain printable ASCII characters only.")
        if len(value) > _ARTIFACT_CONTENT_TYPE_MAX_LENGTH:
            raise ValueError(
                f"`{info.field_name}` must be at most "
                f"{_ARTIFACT_CONTENT_TYPE_MAX_LENGTH} characters."
            )
        return value

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value: str, info) -> str:
        return require_nonblank(
            require_durable_text(value, info.field_name),
            info.field_name,
        )

    @field_validator("session_id", "agent_name", "environment_name")
    @classmethod
    def validate_optional_clean_nonblank(
        cls,
        value: str | None,
        info,
    ) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(
            require_durable_text(value, info.field_name),
            info.field_name,
        )

    @field_validator("size_bytes")
    @classmethod
    def validate_size_bytes(cls, value: int, info) -> int:
        if type(value) is not int:
            raise ValueError(f"`{info.field_name}` must be an integer.")
        if value < 0:
            raise ValueError(f"`{info.field_name}` must be non-negative.")
        if value > MAX_DURABLE_JSON_INTEGER:
            raise ValueError(f"`{info.field_name}` must fit in a signed 64-bit integer.")
        return value

    @model_validator(mode="after")
    def validate_scope_owner(self) -> ArtifactMetadata:
        if self.scope == ArtifactScope.SESSION and self.session_id is None:
            raise ValueError("Session-scoped artifacts require session_id.")
        if self.scope == ArtifactScope.ENVIRONMENT and self.environment_name is None:
            raise ValueError("Environment-scoped artifacts require environment_name.")
        return self

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        """Return an independently validated immutable metadata record."""

        payload = self.model_dump(round_trip=True)
        if update is not None:
            payload.update(update)
        copied = type(self).model_validate(payload)
        fields_set = set(self.model_fields_set)
        if update is not None:
            fields_set.update(update)
        object.__setattr__(copied, "__pydantic_fields_set__", fields_set)
        return copied


@dataclass(frozen=True)
class ArtifactReadResult:
    metadata: ArtifactMetadata
    content: bytes
    total_bytes: int
    truncated: bool = False
    source_bytes_read: int | None = None
    redaction_truncated: bool = False
    offset: int = 0

    def __post_init__(self) -> None:
        if type(self.metadata) is not ArtifactMetadata:
            raise TypeError("ArtifactReadResult metadata must be ArtifactMetadata.")
        metadata = ArtifactMetadata.model_validate(self.metadata.model_dump())
        if type(self.content) is not bytes:
            raise TypeError("ArtifactReadResult content must be bytes.")
        if type(self.total_bytes) is not int:
            raise TypeError("ArtifactReadResult total_bytes must be an integer.")
        if self.total_bytes < 0:
            raise ValueError("ArtifactReadResult total_bytes must be non-negative.")
        if type(self.truncated) is not bool:
            raise TypeError("ArtifactReadResult truncated must be a bool.")
        source_bytes_read = (
            len(self.content) if self.source_bytes_read is None else self.source_bytes_read
        )
        if type(source_bytes_read) is not int:
            raise TypeError("ArtifactReadResult source_bytes_read must be an integer or None.")
        if source_bytes_read < 0:
            raise ValueError("ArtifactReadResult source_bytes_read must be non-negative.")
        if source_bytes_read < len(self.content):
            raise ValueError("ArtifactReadResult source progress cannot be smaller than content.")
        if self.total_bytes < source_bytes_read:
            raise ValueError(
                "ArtifactReadResult total_bytes cannot be smaller than content or source progress."
            )
        if type(self.offset) is not int or not 0 <= self.offset <= self.total_bytes:
            raise ValueError("ArtifactReadResult offset must be within the artifact.")
        if self.offset + source_bytes_read > self.total_bytes:
            raise ValueError("ArtifactReadResult range exceeds artifact size.")
        expected_truncated = self.offset + source_bytes_read < self.total_bytes
        if self.truncated != expected_truncated:
            raise ValueError(
                "ArtifactReadResult truncated must match source progress and total_bytes."
            )
        if type(self.redaction_truncated) is not bool:
            raise TypeError("ArtifactReadResult redaction_truncated must be a bool.")
        if metadata.size_bytes != self.total_bytes:
            raise ValueError("ArtifactReadResult metadata size_bytes must equal total_bytes.")
        object.__setattr__(self, "metadata", metadata)
        object.__setattr__(self, "source_bytes_read", source_bytes_read)


def copy_artifact_read_result(
    value: ArtifactReadResult,
    *,
    expected_artifact_id: str | None = None,
    max_content_bytes: int | None = None,
    expected_offset: int = 0,
) -> ArtifactReadResult:
    """Copy and revalidate a store read at a consumer boundary."""

    if type(value) is not ArtifactReadResult:
        raise TypeError("Artifact store reads must return ArtifactReadResult.")
    if max_content_bytes is not None:
        if type(max_content_bytes) is not int:
            raise TypeError("max_content_bytes must be an integer or None.")
        if max_content_bytes < 0:
            raise ValueError("max_content_bytes must be non-negative.")
    copied = ArtifactReadResult(
        metadata=value.metadata,
        content=value.content,
        total_bytes=value.total_bytes,
        truncated=value.truncated,
        source_bytes_read=value.source_bytes_read,
        redaction_truncated=value.redaction_truncated,
        offset=value.offset,
    )
    if copied.offset != expected_offset:
        raise ValueError("Artifact store returned a different offset.")
    if expected_artifact_id is not None and copied.metadata.id != expected_artifact_id:
        raise ValueError("Artifact store returned metadata for a different artifact id.")
    if max_content_bytes is not None and len(copied.content) > max_content_bytes:
        raise ValueError("Artifact store returned content beyond the requested byte limit.")
    return copied


@dataclass(frozen=True)
class ArtifactListResult:
    artifacts: tuple[ArtifactMetadata, ...]
    total_count: int | None
    truncated: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.artifacts, ArtifactMetadata):
            artifacts = (self.artifacts,)
        elif isinstance(self.artifacts, str | bytes):
            raise TypeError("ArtifactListResult artifacts must be an iterable of ArtifactMetadata.")
        else:
            try:
                artifacts = tuple(self.artifacts)
            except TypeError as exc:
                raise TypeError(
                    "ArtifactListResult artifacts must be an iterable of ArtifactMetadata."
                ) from exc
        validated_artifacts = []
        for artifact in artifacts:
            if type(artifact) is not ArtifactMetadata:
                raise TypeError("ArtifactListResult artifact entries must be ArtifactMetadata.")
            validated_artifacts.append(ArtifactMetadata.model_validate(artifact.model_dump()))
        if self.total_count is not None:
            if type(self.total_count) is not int:
                raise TypeError("ArtifactListResult total_count must be an integer.")
            if self.total_count < 0:
                raise ValueError("ArtifactListResult total_count must be non-negative.")
            if self.total_count < len(artifacts):
                raise ValueError("ArtifactListResult total_count cannot be smaller than artifacts.")
        if type(self.truncated) is not bool:
            raise TypeError("ArtifactListResult truncated must be a bool.")
        if not self.truncated and self.total_count is None:
            raise ValueError("ArtifactListResult total_count is required when not truncated.")
        if not self.truncated and self.total_count != len(artifacts):
            raise ValueError(
                "ArtifactListResult total_count must equal artifacts when not truncated."
            )
        object.__setattr__(self, "artifacts", tuple(validated_artifacts))


def _require_matching_artifact(
    existing: ArtifactReadResult,
    *,
    expected: ArtifactMetadata,
    content: bytes,
) -> None:
    """Require an idempotent write to match stored bytes and immutable metadata."""

    comparable_existing = existing.metadata.model_dump(
        mode="json",
        exclude={"created_at"},
    )
    comparable_expected = expected.model_dump(
        mode="json",
        exclude={"created_at"},
    )
    if comparable_existing != comparable_expected or existing.content != content:
        raise ArtifactIdentityConflictError(
            "Artifact identity already exists with different content or metadata."
        )


# One overview page holds at most this many sessions (the session list limit).
MAX_ARTIFACT_COUNT_SESSIONS = 1000


def artifact_count_session_ids(session_ids: Sequence[str]) -> tuple[str, ...]:
    """Validate the session IDs of one count read and drop repeats, keeping order."""

    if isinstance(session_ids, str | bytes) or not isinstance(session_ids, Iterable):
        raise TypeError("session_ids must be a sequence of session IDs.")
    page = tuple(
        dict.fromkeys(
            require_clean_nonblank(session_id, "session_id") for session_id in session_ids
        )
    )
    if len(page) > MAX_ARTIFACT_COUNT_SESSIONS:
        raise ValueError(
            f"An artifact count read takes at most {MAX_ARTIFACT_COUNT_SESSIONS} sessions."
        )
    return page


class ArtifactStore(ABC):
    """Durable uploaded/generated file storage for an environment.

    Every subclass's ``put_bytes``, ``delete`` and ``delete_session_closure_artifact``
    also record the commit or deletion in the artifact index of each session store
    bound with ``bind_artifact_index`` (``cayu.artifacts._index``), so lists and
    counts read the index instead of the store. Unbound stores are unaffected.
    """

    # Public diagnostic metadata; subclasses changing backend must override it.
    storage_kind: ClassVar[Literal["local_disk", "s3", "unknown"]] = "unknown"

    id: str

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        from cayu.artifacts._index import install_artifact_index_hooks

        install_artifact_index_hooks(cls)

    @abstractmethod
    async def put_bytes(
        self,
        content: bytes,
        *,
        artifact_id: str | None = None,
        filename: str,
        content_type: str | None = None,
        scope: ArtifactScope = ArtifactScope.SESSION,
        session_id: str | None = None,
        agent_name: str | None = None,
        environment_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ArtifactMetadata:
        """Store bytes and return a durable artifact reference.

        ``artifact_id`` opts into idempotent addressing. Implementations must
        return an existing artifact only when its content and immutable metadata
        match the requested value exactly; a conflicting identity must fail.
        This decision must be atomic across concurrent callers: for conflicting
        writes to one identity, at most one value may commit and every loser must
        observe a conflict rather than replace or acknowledge the winner.

        Cancellation or a caller-owned timeout after dispatch does not prove
        that the mutation stopped. Implementations must settle the invocation
        as one of: ``committed`` when the exact bytes and immutable metadata are
        durable, readable by id, and list-visible; ``absent`` only after positive
        proof that no state owned by the invocation remains; or
        ``reconciliation_required`` with bounded, content-free identity evidence.
        Caller cancellation remains authoritative after that classification.
        Reconciliation-required evidence is diagnostic only: it is never
        ``ArtifactMetadata`` and cannot authorize reads or publication.

        Built-in stores attach evidence to the authoritative exception and emit
        late completion through ``ArtifactWriteSettlementObserver``. Third-party
        stores must provide equivalent semantics. They register an operation
        before dispatch with ``register_artifact_write_operation`` so Cayu can
        identify active work at a runtime deadline, and atomically record its
        terminal classification and release observer ownership through that
        registration. ``record_artifact_write_settlement`` is only for
        already-terminal evidence without an active registration.
        """

    @abstractmethod
    async def read_bytes(
        self,
        artifact_id: str,
        *,
        max_bytes: int | None = None,
    ) -> ArtifactReadResult:
        """Read an artifact by id.

        ``max_bytes`` is a hard materialization boundary. When it is not
        ``None``, implementations must not read into application memory or
        return more than ``max_bytes`` content bytes. They must report the
        artifact's full size in ``total_bytes`` when known and set
        ``truncated=True`` whenever additional bytes exist.

        This guarantee is load-bearing for server and tool callers that use
        ``ArtifactStore`` implementations supplied by applications. A store
        that ignores ``max_bytes`` violates the public contract.

        Implementations should raise ``InvalidArtifactIdError`` when the id is
        syntactically invalid for the store, and ``FileNotFoundError`` when a
        valid id does not exist. They should raise
        ``ArtifactStoreUnavailableError`` for operational backend failures.
        Other validation failures indicate invalid store data rather than a
        malformed caller request.
        """

    async def read_range(
        self, artifact_id: str, *, offset: int, max_bytes: int
    ) -> ArtifactReadResult:
        """Read a bounded range of an immutable artifact, without scanning its prefix.

        Offsets address stored bytes. Return the exact offset, full committed size,
        and at most max_bytes bytes; truncated means bytes remain after this range.
        Offset equal to size returns an empty final range; beyond size is invalid.
        Content read amplification must not grow with offset. Metadata I/O is extra.
        Adapters without range support raise NotImplementedError; callers must not
        emulate this operation by fetching ever larger prefixes. Identity and
        content must remain immutable across calls (deletion may yield not found).
        """
        raise NotImplementedError("Artifact store does not support bounded range reads.")

    @abstractmethod
    async def list(
        self,
        *,
        scope: ArtifactScope | None = None,
        session_id: str | None = None,
        agent_name: str | None = None,
        environment_name: str | None = None,
        limit: int | None = None,
    ) -> ArtifactListResult:
        """List artifact metadata.

        Implementations should raise ``ArtifactStoreUnavailableError`` for
        operational backend failures.

        Session closure calls ``list(scope=SESSION, session_id=...)`` on every
        session delete, and the store's own ``claim_session_closure`` lists the
        session again. Find a session's artifacts through an index by session,
        so the cost grows with that session's artifacts, not with the whole store.
        """

    async def count_session_artifacts(self, session_ids: Sequence[str]) -> dict[str, int]:
        """Count the session-scoped artifacts of several sessions in one read.

        Every requested session maps to its count, zero included, the same
        ``total_count`` that ``list(scope=SESSION, session_id=...)`` reports.
        The default asks ``list`` once per session; a store that reads its
        inventory as a whole should override it to read the inventory once.
        Raises ``ArtifactStoreUnavailableError`` when a count is incomplete.
        """

        counts: dict[str, int] = {}
        for session_id in artifact_count_session_ids(session_ids):
            result = await self.list(scope=ArtifactScope.SESSION, session_id=session_id, limit=1)
            if (
                type(result) is not ArtifactListResult
                or type(result.total_count) is not int
                or result.total_count < len(result.artifacts)
                or (not result.truncated and result.total_count != len(result.artifacts))
                or any(
                    artifact.scope != ArtifactScope.SESSION or artifact.session_id != session_id
                    for artifact in result.artifacts
                )
            ):
                raise ArtifactStoreUnavailableError(
                    "Artifact store cannot provide a complete count."
                )
            counts[session_id] = result.total_count
        return counts

    supports_metadata_scan: ClassVar[bool] = False

    async def scan_metadata(
        self,
        consume: Callable[[tuple[ArtifactMetadata, ...]], Awaitable[None]],
        *,
        scope: ArtifactScope | None = None,
        session_id: str | None = None,
        agent_name: str | None = None,
        environment_name: str | None = None,
        batch_size: int = 100,
        max_records: int = 100_000,
    ) -> int:
        """Visit a complete filtered inventory in bounded batches, without file bytes.

        Optional trusted-operator read; opt in with supports_metadata_scan.
        Success returns the exact number delivered to the awaited consumer.
        Each identity occurs once. Exhaustion, including empty, proves completeness;
        partial/unreadable inventories and max_records exhaustion must raise.
        max_records bounds delivered/processed metadata before caller filters; one
        extra record may be read to detect overflow. batch_size bounds each
        callback (1..500); max_records is at most 100000. The callback
        may fail or be cancelled: stop reading, close scan resources, and propagate
        its exception. Thread-backed reads must settle before their iterator closes.
        Existing list ordering and unknown-count contracts are independent.
        """
        raise NotImplementedError("Artifact metadata scanning is unsupported.")

    @property
    def supports_session_closure_claims(self) -> bool:
        """Whether closure fences publication and retains an exact durable set."""
        return False

    async def load_session_closure_claim(self, session_id: str) -> ArtifactClosureClaim | None:
        """Load a retained claim without acquiring authority or mutating artifacts."""
        raise NotImplementedError("Artifact store does not support closure claims.")

    async def claim_session_closure(
        self, session_id: str, plan_id: str, *, max_records: int, max_bytes: int
    ) -> ArtifactClosureClaim:
        """Fence a session and durably capture its complete artifact set.

        Claim acquisition must serialize with every session-scoped publication.
        An accepted claim proves earlier writes have settled and blocks later
        writes, including after process restart. Uncertain external mutations
        cannot be treated as quiescent. Exact replay returns the original set,
        including artifacts already deleted; a different plan is a conflict.
        The claim remains durable after the last artifact is deleted.
        A set larger than ``max_records`` or ``max_bytes`` is refused, never cut
        short. A closure may claim on the strength of a listing it took earlier,
        so this check, made under the store's lock, is the one that decides.
        """
        raise NotImplementedError("Artifact store does not support closure claims.")

    async def delete_session_closure_artifact(
        self, claim: ArtifactClosureClaim, artifact_id: str
    ) -> None:
        """Delete only an item authenticated by the exact retained claim.

        Validate the complete claim, item membership, session ownership, and
        immutable metadata digest before mutation. An absent claimed item is
        idempotent success; a replacement under the same ID is a conflict.
        Cancellation does not release an in-flight deletion's ownership.
        """
        raise NotImplementedError("Artifact store does not support claimed deletion.")

    @property
    def supports_pins(self) -> bool:
        """Whether durable pins serialize with deletion across processes."""
        return False

    async def pin(self, artifact_id: str, *, owner: str) -> None:
        """Retain an existing artifact until this exact owner releases its pin.

        Pinning an absent artifact must fail. Success must be durable and
        serialize with delete; repeated acquisition by an owner is idempotent.
        """
        raise NotImplementedError("Artifact store does not support durable pins.")

    async def release_pin(self, artifact_id: str, *, owner: str) -> None:
        """Release only this owner. Callers must first retire dependent state."""
        raise NotImplementedError("Artifact store does not support durable pins.")

    async def has_retention_pins(self, artifact_id: str) -> bool | None:
        """Report whether any durable pin retains the artifact, for retention planning.

        Covers public pins and resource-retention pins. ``None`` means the store
        cannot tell; retention then keeps the artifact. Deletion still enforces
        pins itself, so this is a planning read, not an authority.
        """
        return None

    @abstractmethod
    async def delete(self, artifact_id: str) -> None:
        """Delete an artifact if it exists."""
