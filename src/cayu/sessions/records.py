"""Session, event and transcript records independent of storage backends."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from hashlib import sha256
from typing import Any, cast
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    TypeAdapter,
    field_validator,
    model_validator,
)

from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    MAX_SESSION_ID_BYTES,
    canonical_durable_json_bytes,
    copy_durable_json_object,
    copy_durable_json_value,
    copy_durable_metadata,
    copy_label_map,
    copy_session_metadata,
)
from cayu._validation import require_durable_clean_nonblank as require_clean_nonblank
from cayu.build_provenance import (
    RuntimeBuildProvenance,
    copy_runtime_build_provenance,
    legacy_runtime_build_provenance,
    runtime_build_provenance_identity,
)
from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineReport, deadline_from_metadata
from cayu.events import Event, EventType, copy_event
from cayu.execution_profiles import ExecutionProfileIdentity
from cayu.messages import Message, copy_message
from cayu.sessions._execution_profile_checkpoint import (
    EXECUTION_PROFILE_METADATA_KEY,
    _ImmutableJsonModelCache,
    execution_profile_from_session_metadata,
)
from cayu.sessions.invocation import (
    SessionExecutionSource,
    SessionInvocation,
    SessionInvocationBinding,
    copy_session_invocation,
)
from cayu.tools.exposure import ToolCapabilityCeiling, tool_capability_ceiling_from_session_metadata


class SessionStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    INTERRUPTING = "interrupting"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


RUNTIME_BUILD_PROVENANCE_METADATA_KEY = "cayu:runtime_build_provenance"


class Session(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    # SessionStore implementations set this from RunRequest.session_id or mint it
    # before constructing the record so invocation.root_session_id is exact.
    id: str = Field(default_factory=lambda: str(uuid4()))
    # One store-owned incarnation of ``id``. Deleting and recreating the same
    # public session ID must mint a different value so durable work cannot
    # publish into the replacement session.
    instance_id: str = Field(default_factory=lambda: str(uuid4()), frozen=True)
    agent_name: str
    provider_name: str
    model: str
    parent_session_id: str | None = None
    causal_budget_id: str
    runtime_name: str = "cayu"
    runtime_version: str | None = None
    environment_name: str | None = None
    status: SessionStatus = SessionStatus.PENDING
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    last_activity_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    run_epoch: StrictInt = Field(default=0, ge=0, le=MAX_DURABLE_JSON_INTEGER)
    invocation: SessionInvocation = Field(frozen=True)
    labels: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def execution_deadline(self) -> ExecutionDeadline:
        return deadline_from_metadata(self.metadata)

    @model_validator(mode="before")
    @classmethod
    def default_causal_budget_id(cls, value: Any) -> Any:
        if isinstance(value, dict):
            value = dict(value)
            session_id = value.get("id")
            if session_id is None:
                session_id = str(uuid4())
                value["id"] = session_id
            if value.get("causal_budget_id") is None and isinstance(session_id, str):
                value["causal_budget_id"] = session_id
        return value

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return copy_session_metadata(value)

    @field_validator("labels", mode="before")
    @classmethod
    def copy_labels(cls, value) -> dict[str, str]:
        return copy_label_map(value, "labels")

    @field_validator(
        "agent_name",
        "provider_name",
        "model",
        "causal_budget_id",
        "runtime_name",
    )
    @classmethod
    def validate_nonblank_fields(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str, info) -> str:
        # The byte ceiling is a creation-boundary contract. Session records may
        # predate it or come from an external store, and must remain loadable so
        # operators can inspect and migrate them.
        return require_clean_nonblank(value, info.field_name)

    @field_validator("instance_id")
    @classmethod
    def validate_instance_id(cls, value: str) -> str:
        return SessionInvocationBinding.validate_session_instance_id(value)

    @field_validator("parent_session_id", "environment_name", "runtime_version")
    @classmethod
    def validate_optional_nonblank_fields(
        cls,
        value: str | None,
        info,
    ) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, info.field_name)

    @model_validator(mode="after")
    def validate_profile_build_provenance(self) -> Session:
        if EXECUTION_PROFILE_METADATA_KEY not in self.metadata:
            return self
        profile = execution_profile_from_session_metadata(self.metadata)
        if profile.schema_version >= 6 and (
            profile.runtime_build_provenance
            != _runtime_build_provenance_identity_from_session_metadata(self.metadata)
        ):
            raise ValueError(
                "Session runtime build provenance conflicts with its execution profile."
            )
        return self

    @property
    def tool_capability_ceiling(self) -> ToolCapabilityCeiling:
        """Return the session's required durable application-tool authority."""

        return tool_capability_ceiling_from_session_metadata(self.metadata)

    @property
    def runtime_build_provenance(self) -> RuntimeBuildProvenance:
        """Load exact build provenance without attributing legacy work to this process."""

        return runtime_build_provenance_from_session_metadata(self.metadata)

    @property
    def runtime_build_fingerprint(self) -> str | None:
        return self.runtime_build_provenance.fingerprint

    @property
    def runtime_source_revision(self) -> str | None:
        return self.runtime_build_provenance.source_revision


class EventRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sequence: StrictInt = Field(ge=1, le=MAX_DURABLE_JSON_INTEGER)
    event: Event

    @field_validator("event")
    @classmethod
    def copy_event(cls, value: Event) -> Event:
        return copy_event(value)


def stored_event_record(sequence: int, event: Event) -> EventRecord:
    """An EventRecord around an event a store decoder just built for this record.

    ``EventRecord`` copies its event so a caller's later edits cannot reach it.
    A decoder's fresh event has no other holder, so that copy is skipped. Any
    other value takes the validating constructor.
    """

    if type(event) is Event and type(sequence) is int and 1 <= sequence <= MAX_DURABLE_JSON_INTEGER:
        return EventRecord.model_construct(sequence=sequence, event=event)
    return EventRecord(sequence=sequence, event=event)


@dataclass(frozen=True, slots=True)
class EventHead:
    """Where a stored event sits and what it is, without its payload.

    ``timestamp`` is the event's own, as ``Event`` reads it, so anything derived
    from a head matches what the full record gives.
    """

    sequence: int
    session_id: str
    event_id: str
    type: EventType | str
    timestamp: datetime

    @classmethod
    def of(cls, record: EventRecord) -> EventHead:
        event = record.event
        return cls(record.sequence, event.session_id, event.id, event.type, event.timestamp)


@dataclass(frozen=True, slots=True)
class SessionLineage:
    """Which session a session runs under, without the rest of its row.

    ``run_lineage`` is the value its metadata holds under the run-lineage key,
    and ``has_run_lineage`` whether the metadata holds that key at all, as a
    loaded ``Session`` gives them.
    """

    id: str
    instance_id: str
    parent_session_id: str | None
    source: SessionExecutionSource
    has_run_lineage: bool
    run_lineage: Any = None

    @classmethod
    def of(cls, session: Session) -> SessionLineage:
        from cayu.session_metadata import RUN_LINEAGE_METADATA_KEY

        return cls(
            id=session.id,
            instance_id=session.instance_id,
            parent_session_id=session.parent_session_id,
            source=session.invocation.source,
            has_run_lineage=RUN_LINEAGE_METADATA_KEY in session.metadata,
            run_lineage=copy_durable_json_value(
                session.metadata.get(RUN_LINEAGE_METADATA_KEY), "run_lineage"
            ),
        )

    @property
    def run_id(self) -> str:
        """The incarnation's run identity, as ``session_run_id`` names it."""

        from cayu.sessions._run_identity import incarnation_run_id

        return incarnation_run_id(self.id, self.instance_id)

    @property
    def parent_run_id(self) -> str | None:
        """The retained parent run, as ``session_run_lineage`` reads it."""

        marker = self.run_lineage
        if not isinstance(marker, dict) or marker.get("is_root") is True:
            return None
        return marker["parent_run_id"]


def stored_session_lineage(
    session_id: str,
    instance_id: str,
    parent_session_id: str | None,
    source: str,
    has_run_lineage: bool,
    run_lineage: object,
) -> SessionLineage:
    """A lineage from stored columns, as a loaded ``Session`` gives it."""

    return SessionLineage(
        id=session_id,
        instance_id=instance_id,
        parent_session_id=parent_session_id,
        source=SessionExecutionSource(source),
        has_run_lineage=bool(has_run_lineage),
        run_lineage=copy_durable_json_value(run_lineage, "run_lineage"),
    )


_EVENT_TIMESTAMP = TypeAdapter(datetime)
_EVENT_TYPES = frozenset(EventType)


def stored_event_head(
    sequence: int, session_id: str, event_id: str, event_type: str, timestamp: object
) -> EventHead:
    """A head from stored columns, its type and timestamp validated as ``Event`` validates them."""

    return EventHead(
        sequence=sequence,
        session_id=session_id,
        event_id=event_id,
        type=EventType(event_type) if event_type in _EVENT_TYPES else event_type,
        timestamp=_EVENT_TIMESTAMP.validate_python(timestamp),
    )


@dataclass(frozen=True, slots=True)
class RunnerObservedEventIdentity:
    """Lightweight identity for one event drained by a runner-owned execution.

    Sequence and type are the stable public/durable identity boundary; public
    streams intentionally replace private durable event IDs with authority-safe
    aliases. The eval runner retains this projection instead of full payloads
    while streaming a fresh run, then the store compares it with the complete
    append-only event log inside the bounded snapshot used for evidence.
    """

    session_id: str
    sequence: int | None
    event_type: EventType | str


class TranscriptRecord(BaseModel):
    """One retained message with its zero-based absolute transcript index.

    Physical retention never renumbers this index; it is not a page offset.
    """

    model_config = ConfigDict(extra="forbid")

    index: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    interaction_id: str | None = None
    message: Message

    @field_validator("interaction_id")
    @classmethod
    def validate_interaction_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, "interaction_id")

    @field_validator("message")
    @classmethod
    def copy_message(cls, value: Message) -> Message:
        return copy_message(value)


def copy_session(session: Session) -> Session:
    if type(session) is not Session:
        raise TypeError("Session copy requires a Session.")
    return Session(
        id=session.id,
        instance_id=session.instance_id,
        agent_name=session.agent_name,
        provider_name=session.provider_name,
        model=session.model,
        parent_session_id=session.parent_session_id,
        causal_budget_id=session.causal_budget_id,
        runtime_name=session.runtime_name,
        runtime_version=session.runtime_version,
        environment_name=session.environment_name,
        status=session.status,
        created_at=session.created_at,
        updated_at=session.updated_at,
        last_activity_at=session.last_activity_at,
        run_epoch=session.run_epoch,
        invocation=copy_session_invocation(session.invocation),
        labels=copy_label_map(session.labels, "labels"),
        metadata=copy_session_metadata(session.metadata),
    )


_RUNTIME_BUILD_PROVENANCE_CACHE: _ImmutableJsonModelCache[
    tuple[RuntimeBuildProvenance, RuntimeBuildProvenance]
] = _ImmutableJsonModelCache()


def _validated_runtime_build_provenance_pair(
    raw: Any,
) -> tuple[RuntimeBuildProvenance, RuntimeBuildProvenance]:
    def validate(value: Any) -> tuple[RuntimeBuildProvenance, RuntimeBuildProvenance]:
        provenance = RuntimeBuildProvenance.model_validate(
            copy_durable_json_value(value, "runtime_build_provenance")
        )
        return provenance, runtime_build_provenance_identity(provenance)

    return _RUNTIME_BUILD_PROVENANCE_CACHE.get_or_validate(raw, validate)


def _runtime_build_provenance_identity_from_session_metadata(
    metadata: Mapping[str, Any],
) -> RuntimeBuildProvenance:
    if not isinstance(metadata, Mapping):
        raise TypeError("Session metadata must be an object.")
    raw = metadata.get(RUNTIME_BUILD_PROVENANCE_METADATA_KEY)
    if raw is None:
        return runtime_build_provenance_identity(legacy_runtime_build_provenance())
    try:
        return _validated_runtime_build_provenance_pair(raw)[1]
    except Exception as exc:
        raise ValueError("Session runtime build-provenance metadata is malformed.") from exc


def runtime_build_provenance_from_session_metadata(
    metadata: Mapping[str, Any],
) -> RuntimeBuildProvenance:
    """Load bounded build provenance, mapping old rows to explicit legacy state."""

    if not isinstance(metadata, Mapping):
        raise TypeError("Session metadata must be an object.")
    raw = metadata.get(RUNTIME_BUILD_PROVENANCE_METADATA_KEY)
    if raw is None:
        return legacy_runtime_build_provenance()
    try:
        return _validated_runtime_build_provenance_pair(raw)[0]
    except Exception as exc:
        raise ValueError("Session runtime build-provenance metadata is malformed.") from exc


def _require_bounded_session_id(value: str, field_name: str) -> str:
    value = require_clean_nonblank(value, field_name)
    if len(value.encode("utf-8")) > MAX_SESSION_ID_BYTES:
        raise ValueError(f"`{field_name}` must not exceed {MAX_SESSION_ID_BYTES} UTF-8 bytes.")
    return value


_PENDING_ACTION_PROFILE_METADATA_KEYS = (
    "cayu:execution_profile",
    "cayu:tool_capability_ceiling",
    "cayu:fork_simulated_tools",
    "cayu:fork_overlay",
)


class PendingActionSession(BaseModel):
    """Bounded session identity embedded in pending-action query results."""

    model_config = ConfigDict(extra="forbid")

    id: str
    instance_id: str | None = None
    agent_name: str
    provider_name: str
    model: str
    parent_session_id: str | None = None
    causal_budget_id: str
    runtime_name: str
    runtime_version: str | None = None
    runtime_build_provenance: RuntimeBuildProvenance = Field(
        default_factory=legacy_runtime_build_provenance
    )
    environment_name: str | None = None
    status: SessionStatus
    created_at: datetime
    updated_at: datetime
    labels: dict[str, str] = Field(default_factory=dict)
    execution_deadline: ExecutionDeadlineReport | None = None
    # Runtime-owned profile keys read from the same session row for zero-extra-read drift checks.
    profile_metadata: dict[str, Any] = Field(default_factory=dict, exclude=True, repr=False)

    @classmethod
    def from_session(cls, session: Session) -> PendingActionSession:
        return cls(
            id=session.id,
            instance_id=session.instance_id,
            agent_name=session.agent_name,
            provider_name=session.provider_name,
            model=session.model,
            parent_session_id=session.parent_session_id,
            causal_budget_id=session.causal_budget_id,
            runtime_name=session.runtime_name,
            runtime_version=session.runtime_version,
            runtime_build_provenance=session.runtime_build_provenance,
            environment_name=session.environment_name,
            status=session.status,
            created_at=session.created_at,
            updated_at=session.updated_at,
            labels=session.labels,
            execution_deadline=ExecutionDeadlineReport.from_metadata(
                session.metadata, top_level=session.parent_session_id is None
            ),
            profile_metadata={
                key: session.metadata[key]
                for key in _PENDING_ACTION_PROFILE_METADATA_KEYS
                if key in session.metadata
            },
        )

    @field_validator(
        "id",
        "agent_name",
        "provider_name",
        "model",
        "causal_budget_id",
        "runtime_name",
    )
    @classmethod
    def validate_nonblank_fields(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("instance_id", "parent_session_id", "environment_name", "runtime_version")
    @classmethod
    def validate_optional_nonblank_fields(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, info.field_name)

    @field_validator("created_at", "updated_at")
    @classmethod
    def normalize_timestamps(cls, value: datetime, info) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{info.field_name} must be timezone-aware.")
        return value.astimezone(UTC)

    @field_validator("labels", mode="before")
    @classmethod
    def copy_labels(cls, value: dict[str, str]) -> dict[str, str]:
        return copy_label_map(value, "labels")


class PendingActionKind(StrEnum):
    TOOL_APPROVAL = "tool_approval"
    USER_INPUT = "user_input"
    MANUAL_RECOVERY = "manual_recovery"
    DELEGATED_ACTION = "delegated_action"
    WAKE = "wake"


class SessionRuntimeIdentity(BaseModel):
    """Exact Cayu runtime identity adopted at an invocation safe boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    runtime_name: str = "cayu"
    runtime_version: str | None = None
    runtime_build_provenance: RuntimeBuildProvenance

    @field_validator("runtime_name")
    @classmethod
    def validate_runtime_name(cls, value: str) -> str:
        return require_clean_nonblank(value, "runtime_name")

    @field_validator("runtime_version")
    @classmethod
    def validate_runtime_version(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, "runtime_version")

    @field_validator("runtime_build_provenance", mode="before")
    @classmethod
    def validate_runtime_build_provenance(cls, value: object) -> RuntimeBuildProvenance:
        if isinstance(value, RuntimeBuildProvenance):
            value = value.model_dump(mode="json")
        return RuntimeBuildProvenance.model_validate(value)


def copy_session_runtime_identity(identity: SessionRuntimeIdentity) -> SessionRuntimeIdentity:
    if type(identity) is not SessionRuntimeIdentity:
        raise TypeError("identity must be a SessionRuntimeIdentity.")
    return SessionRuntimeIdentity.model_validate(identity.model_dump(mode="json"))


class SessionIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider_name: str
    model: str
    runtime_name: str = "cayu"
    runtime_version: str | None = None
    runtime_build_provenance: RuntimeBuildProvenance = Field(
        default_factory=lambda: RuntimeBuildProvenance.unavailable("caller_unspecified")
    )
    execution_profile: ExecutionProfileIdentity | None = None

    @model_validator(mode="before")
    @classmethod
    def inherit_profile_build_provenance(cls, value: object) -> object:
        if not isinstance(value, Mapping) or "runtime_build_provenance" in value:
            return value
        mapping = cast("Mapping[str, object]", value)
        raw_profile = mapping.get("execution_profile")
        if raw_profile is None:
            return value
        profile = ExecutionProfileIdentity.model_validate(raw_profile)
        copied = dict(mapping)
        copied["runtime_build_provenance"] = profile.runtime_build_provenance.model_dump(
            mode="json"
        )
        return copied

    @field_validator("provider_name", "model", "runtime_name")
    @classmethod
    def validate_nonblank_fields(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("runtime_version")
    @classmethod
    def validate_optional_runtime_version(
        cls,
        value: str | None,
        info,
    ) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, info.field_name)

    @field_validator("runtime_build_provenance", mode="before")
    @classmethod
    def validate_runtime_build_provenance(cls, value: object) -> RuntimeBuildProvenance:
        if isinstance(value, RuntimeBuildProvenance):
            value = value.model_dump(mode="json")
        return RuntimeBuildProvenance.model_validate(value)

    @model_validator(mode="after")
    def validate_profile_build_provenance(self) -> SessionIdentity:
        if self.execution_profile is not None and (
            self.execution_profile.runtime_build_provenance
            != runtime_build_provenance_identity(self.runtime_build_provenance)
        ):
            raise ValueError(
                "Session runtime build provenance conflicts with its execution profile."
            )
        return self

    @property
    def runtime_build_fingerprint(self) -> str | None:
        return self.runtime_build_provenance.fingerprint

    @property
    def runtime_source_revision(self) -> str | None:
        return self.runtime_build_provenance.source_revision


def _queued_dispatch_session_instance_fingerprint(session: Session) -> str:
    """Identify one durable session creation without exposing invocation origin data."""

    if type(session) is not Session:
        raise TypeError("Queued dispatch session identity requires a Session.")
    created_at = session.created_at
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise ValueError("Queued dispatch session creation time must be timezone-aware.")
    material = {
        "record_type": "cayu.queued-dispatch-session-instance",
        "schema_version": 1,
        "session_id": session.id,
        "parent_session_id": session.parent_session_id,
        "causal_budget_id": session.causal_budget_id,
        "created_at": created_at.astimezone(UTC).isoformat(),
        "root_invocation_id": session.invocation.root_invocation_id,
        "root_session_id": session.invocation.root_session_id,
        "source": session.invocation.source.value,
    }
    return sha256(
        canonical_durable_json_bytes(material, "queued_dispatch.session_instance")
    ).hexdigest()


def _fork_source_session_instance_fingerprint(session: Session) -> str:
    """Identify one exact fork-source incarnation without exposing its private UUID."""

    if type(session) is not Session:
        raise TypeError("Fork source session identity requires a Session.")
    material = {
        "record_type": "cayu.fork-source-session-instance",
        "schema_version": 1,
        "session_id": session.id,
        "instance_id": session.instance_id,
    }
    return sha256(
        canonical_durable_json_bytes(material, "fork_source.session_instance")
    ).hexdigest()


def copy_session_identity(identity: SessionIdentity) -> SessionIdentity:
    if type(identity) is not SessionIdentity:
        raise TypeError("Session creation requires a SessionIdentity.")
    return SessionIdentity(
        provider_name=identity.provider_name,
        model=identity.model,
        runtime_name=identity.runtime_name,
        runtime_version=identity.runtime_version,
        runtime_build_provenance=copy_runtime_build_provenance(identity.runtime_build_provenance),
        execution_profile=(
            None
            if identity.execution_profile is None
            else ExecutionProfileIdentity.model_validate(
                identity.execution_profile.model_dump(mode="json")
            )
        ),
    )


class SessionStateSnapshot(BaseModel):
    """Bounded session state for status polling and control-plane coordination."""

    model_config = ConfigDict(extra="forbid")

    id: str
    status: SessionStatus
    updated_at: datetime
    last_activity_at: datetime

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        return require_clean_nonblank(value, "id")

    @field_validator("updated_at", "last_activity_at")
    @classmethod
    def normalize_timestamp(cls, value: datetime, info) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{info.field_name} must be timezone-aware.")
        return value.astimezone(UTC)


class SessionInvocationSnapshot(SessionInvocationBinding):
    """Bounded immutable invocation state for trusted task/dispatch boundaries."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    status: SessionStatus


class SessionStatusConflict(ValueError):
    """A session status transition was rejected because the session was not in an
    allowed source status (e.g. resuming a session another worker is already
    running). Subclasses ``ValueError`` so existing ``except ValueError`` handlers
    keep working; callers that need to react specifically (e.g. requeue) catch this.
    """


class SessionIdRetired(ValueError):
    """A new session was refused because a deleted session had its id.

    Deletion through ``CayuApp.delete_session`` or ``CayuApp.erase_session_closure`` keeps a
    receipt, and the id can't name another session while the store has it.
    """

    def __init__(self, session_id: str) -> None:
        super().__init__(
            f"Session identity was retired by closure: a session with the id {session_id!r} was "
            "deleted. Use a new session id."
        )
        self.session_id = session_id


class SessionClosedConflict(SessionStatusConflict):
    """The session was closed or abandoned for good, so nothing continues it any more.

    A plain ``SessionStatusConflict`` may pass, such as one for a session that another
    worker is running. This one never does. A fork of the session starts without the
    closing.
    """


class SessionApprovalCheckpointPending(RuntimeError):
    """Admission was blocked by a retained ``pending_tool_approval`` checkpoint.

    This identifies only the blocking checkpoint, including a retained
    continuation after a decision was already supplied. It does not establish
    that approval is still outstanding or authorize any operation; an
    authorized caller should inspect ``query_pending_actions`` for the
    session's current wait and treat missing, changed, or ambiguous evidence
    as unresolved.
    """


class SessionInputCheckpointPending(RuntimeError):
    """Admission was blocked by a retained ``pending_user_input`` checkpoint.

    This identifies only the blocking checkpoint for a non-wake input pause,
    including a retained continuation after an answer was already supplied. It
    does not establish that an answer is still outstanding or authorize any
    operation; an authorized caller should inspect ``query_pending_actions``
    for the session's current wait and treat missing, changed, or ambiguous
    evidence as unresolved.
    """


class SessionWakeCheckpointPending(RuntimeError):
    """Admission was blocked by a retained ``sleep_until`` wake checkpoint.

    This identifies only the blocking checkpoint (either ``pending_wake`` or a
    handed-over ``pending_user_input`` carrying a wake record), including a
    retained continuation after delivery. It does not establish that a timer
    will run again or authorize any operation; an authorized caller should
    inspect ``query_pending_actions`` for the session's current wait and treat
    missing, changed, or ambiguous evidence as unresolved.
    """


class SessionInterruptionCascadePending(RuntimeError):
    """Admission was blocked by an unfinished ``pending_interruption_cascade`` checkpoint.

    An interruption cascade stops background and durable subagent descendants
    after an operator interruption. Continuation waits while a cascade is in
    progress, and raises this refusal when the cascade failed (or cannot be
    waited on without deadlocking), requiring an explicit retry via
    ``interrupt_session(...)``.
    """


class SessionToolEffectPending(RuntimeError):
    """A new message was refused because a tool call's outside effect is unknown.

    The call may have happened, so its round stays open and nothing runs it again.
    ``tool_name`` and ``tool_call_id`` name it. The message was not stored: the caller
    still has it, even if recovering an abandoned run updated the session first.
    """

    def __init__(self, *, tool_name: str, tool_call_id: str) -> None:
        super().__init__(
            f"Tool call {tool_call_id} ({tool_name}) may have taken effect, and its outcome is "
            "unknown, so the session can't take a new message. Settle the call first with "
            "reconcile_tool_effect(...) or `cayu inbox recover`. To keep the message for the "
            "next turn, queue it with EnqueueSessionMessageRequest(admit_idle=True)."
        )
        self.tool_name = tool_name
        self.tool_call_id = tool_call_id


CheckpointTransform = Callable[
    [Session, dict[str, Any] | None],
    dict[str, Any] | None,
]


StoreTimeCheckpointTransform = Callable[
    [Session, dict[str, Any] | None, datetime],
    dict[str, Any] | None,
]


def _validate_status_set(
    statuses: set[SessionStatus],
    field_name: str,
) -> set[SessionStatus]:
    if type(statuses) is not set:
        raise TypeError(f"{field_name} must be a set of SessionStatus values.")
    if not statuses:
        raise ValueError(f"{field_name} cannot be empty.")
    for status in statuses:
        if not isinstance(status, SessionStatus):
            raise ValueError(f"{field_name} must contain SessionStatus values.")
    return set(statuses)


SESSION_RUNTIME_METADATA_KEYS = frozenset({"subagent"})


SESSION_RUNTIME_METADATA_PREFIX = "cayu:"


def is_runtime_owned_session_metadata_key(key: str) -> bool:
    """Return whether a session metadata entry is owned by Cayu's runtime."""

    return key in SESSION_RUNTIME_METADATA_KEYS or key.startswith(SESSION_RUNTIME_METADATA_PREFIX)


def copy_session_user_metadata(replacement: dict[str, Any]) -> dict[str, Any]:
    """Validate and detach a complete user-authored metadata replacement."""

    copied_replacement = copy_durable_metadata(replacement)
    for key in copied_replacement:
        if is_runtime_owned_session_metadata_key(key):
            raise ValueError("Session metadata contains a runtime-owned key.")
    return copied_replacement


def session_user_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Detach only caller-authored metadata from a durable session record."""

    if type(metadata) is not dict:
        raise TypeError("Session metadata must be an object.")
    return copy_durable_json_object(
        {
            key: value
            for key, value in metadata.items()
            if not is_runtime_owned_session_metadata_key(key)
        },
        "session.user_metadata",
    )


def replace_session_user_metadata(
    current: dict[str, Any],
    replacement: dict[str, Any],
) -> dict[str, Any]:
    """Combine validated user metadata with the current runtime-owned entries.

    Callers perform this merge while holding the store's session lock. Runtime
    metadata participates in recovery and policy enforcement, so it must be read
    and retained in the same transaction that writes the replacement.
    """

    if type(current) is not dict:
        raise TypeError("Current session metadata must be an object.")
    if type(replacement) is not dict:
        raise TypeError("Session metadata replacement must be an object.")
    if any(is_runtime_owned_session_metadata_key(key) for key in replacement):
        raise ValueError("Session user metadata replacement contains a runtime-owned key.")
    runtime_metadata = {
        key: value for key, value in current.items() if is_runtime_owned_session_metadata_key(key)
    }
    return copy_session_metadata({**replacement, **runtime_metadata})


def update_session_annotations(
    current: dict[str, Any],
    replacement: dict[str, Any] | None,
    summary_patch: dict[str, Any] | None,
) -> dict[str, Any]:
    """Apply one annotation operation within the existing store write owner."""
    if summary_patch is not None:
        from cayu.session_metadata import (
            SUMMARY_METADATA_KEY,
            SUMMARY_TONE_METADATA_KEY,
            summary_metadata,
        )

        patch = summary_metadata(
            summary_patch[SUMMARY_METADATA_KEY], summary_patch[SUMMARY_TONE_METADATA_KEY]
        )
        return copy_session_metadata({**current, **patch})
    if replacement is None:
        raise ValueError("Annotation replacement is required.")
    return replace_session_user_metadata(current, replacement)
