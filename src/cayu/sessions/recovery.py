"""Typed registered-application recovery planning and execution contracts."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal, Self, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    copy_durable_metadata,
    require_durable_clean_nonblank,
)
from cayu._validation import require_durable_clean_nonblank as require_clean_nonblank
from cayu.collaboration._contracts import ContractValue
from cayu.collaboration.access import CollaborationAccessContext
from cayu.environments.factory import EnvironmentAllocationState
from cayu.events import Event, copy_event
from cayu.sessions import records as session_record_rules
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.records import PendingActionKind, SessionStatus, SessionStatusConflict
from cayu.tasks.records import TaskStatus

# These budgets are nested deliberately. A maximum-size session ID is
# base64-encoded into a list cursor that fits 4 KiB; a maximum-size custom-store
# list cursor is base64-encoded into a recovery cursor that fits 8 KiB.
MAX_INCOMPLETE_SESSIONS_RECOVERY_CURSOR_BYTES = 8192


class IncompleteSessionRecoveryAction(StrEnum):
    TERMINALIZED_ZERO_WORK = "terminalized_zero_work"
    SKIPPED_ACTIVE = "skipped_active"
    SKIPPED_EXECUTION_OWNER = "skipped_execution_owner"
    SKIPPED_TERMINAL = "skipped_terminal"
    SKIPPED_UNREGISTERED_AGENT = "skipped_unregistered_agent"
    REPAIRED_TERMINAL_OWNERSHIP = "repaired_terminal_ownership"
    REPAIRED_TERMINAL_EVIDENCE = "repaired_terminal_evidence"
    PENDING_APPROVAL = "pending_approval"
    PENDING_USER_INPUT = "pending_user_input"
    PENDING_TOOL_EFFECT = "pending_tool_effect"
    PENDING_SUBAGENT = "pending_subagent"
    AMBIGUOUS_PENDING_USER_INPUT = "ambiguous_pending_user_input"
    REPAIRED_TOOL_ROUND = "repaired_tool_round"
    REPAIRED_WORKSPACE_OBSERVATION = "repaired_workspace_observation"
    REPAIRED_WORKSPACE_FINALIZATION = "repaired_workspace_finalization"
    RECONCILED_ENVIRONMENT_LIFECYCLE = "reconciled_environment_lifecycle"
    REAPED_ALLOCATION = "reaped_allocation"
    PENDING_ALLOCATION_CLEANUP = "pending_allocation_cleanup"
    REPAIRED_PROVIDER_OPERATION_RESOLUTION = "repaired_provider_operation_resolution"
    INTERRUPTED_ABANDONED = "interrupted_abandoned"
    ABANDONED_TOOL_EFFECT = "abandoned_tool_effect"
    # A running session whose owner was provably gone failed as abandoned.
    ABANDONED_ORPHANED_RUN = "abandoned_orphaned_run"
    CLOSED = "closed"
    # A person gave up the files that a sandbox still owed, and the sandbox with them.
    DISCARDED_SANDBOX = "discarded_sandbox"
    FINALIZED_INTERRUPT = "finalized_interrupt"
    FAILED = "failed"


class IncompleteSessionRecoveryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    session_id: str
    inactive_for_seconds: StrictInt | None = Field(
        default=None,
        ge=0,
        le=MAX_DURABLE_JSON_INTEGER,
    )
    reason: str = "worker_recovered_incomplete_session"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("session_id", "reason")
    @classmethod
    def validate_nonblank_fields(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return copy_durable_metadata(value)


class IncompleteSessionsRecoveryRequest(BaseModel):
    """Select and bound one resumable incomplete-session recovery page."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    statuses: set[SessionStatus]
    limit: StrictInt = Field(default=100, ge=1, le=1000)
    inspection_limit: StrictInt = Field(default=1000, ge=1, le=10_000)
    cursor: str | None = None
    inactive_for_seconds: StrictInt | None = Field(
        default=None,
        ge=0,
        le=MAX_DURABLE_JSON_INTEGER,
    )
    reason: str = "worker_recovered_incomplete_session"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("statuses", mode="before")
    @classmethod
    def copy_statuses(cls, value) -> set[SessionStatus]:
        if value is None:
            raise ValueError("statuses is required for batch incomplete-session recovery.")
        if not isinstance(value, (set, list, tuple)):
            raise ValueError("statuses must be a set of SessionStatus values.")
        statuses: set[SessionStatus] = set()
        for status in value:
            if not isinstance(status, SessionStatus):
                status = SessionStatus(status)
            statuses.add(status)
        if not statuses:
            raise ValueError("statuses must not be empty.")
        recoverable_statuses = {
            SessionStatus.PENDING,
            SessionStatus.RUNNING,
            SessionStatus.INTERRUPTING,
            SessionStatus.COMPLETED,
            SessionStatus.FAILED,
            SessionStatus.INTERRUPTED,
        }
        unsupported_statuses = statuses - recoverable_statuses
        if unsupported_statuses:
            unsupported = ", ".join(sorted(status.value for status in unsupported_statuses))
            supported = ", ".join(sorted(status.value for status in recoverable_statuses))
            raise ValueError(
                f"statuses contains unsupported recovery status values: {unsupported}. "
                f"Supported values are: {supported}."
            )
        return statuses

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        return require_clean_nonblank(value, "reason")

    @field_validator("cursor")
    @classmethod
    def validate_cursor(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = require_clean_nonblank(value, "cursor")
        if len(value.encode("utf-8")) > MAX_INCOMPLETE_SESSIONS_RECOVERY_CURSOR_BYTES:
            raise ValueError(
                f"cursor exceeds its {MAX_INCOMPLETE_SESSIONS_RECOVERY_CURSOR_BYTES}-byte limit."
            )
        return value

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return copy_durable_metadata(value)


class IncompleteSessionRecoveryResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    previous_status: SessionStatus
    status: SessionStatus
    actions: tuple[IncompleteSessionRecoveryAction, ...]
    events: tuple[Event, ...] = Field(default_factory=tuple)
    pending_approval_id: str | None = None
    pending_user_input_id: str | None = None
    pending_subagent_session_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=1000)
    message: str
    execution_lease_expires_at: datetime | None = None

    @field_validator("pending_subagent_session_ids")
    @classmethod
    def validate_pending_subagent_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for session_id in value:
            session_record_rules._require_bounded_session_id(
                session_id, "pending_subagent_session_ids"
            )
        if len(set(value)) != len(value):
            raise ValueError("Pending subagent session identifiers must be unique.")
        return value

    @field_validator("session_id", "message")
    @classmethod
    def validate_nonblank_fields(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("events")
    @classmethod
    def copy_events(cls, value) -> tuple[Event, ...]:
        return tuple(copy_event(event) for event in value)


class IncompleteSessionsRecoveryPage(BaseModel):
    """One bounded batch-recovery page and its continuation position."""

    model_config = ConfigDict(extra="forbid")

    results: tuple[IncompleteSessionRecoveryResult, ...] = Field(
        default_factory=tuple,
        max_length=1000,
    )
    inspected_session_count: StrictInt = Field(
        default=0,
        ge=0,
        le=MAX_DURABLE_JSON_INTEGER,
    )
    next_cursor: str | None = None

    @field_validator("results")
    @classmethod
    def copy_results(cls, value) -> tuple[IncompleteSessionRecoveryResult, ...]:
        return tuple(result.model_copy(deep=True) for result in value)

    @field_validator("next_cursor")
    @classmethod
    def validate_next_cursor(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = require_clean_nonblank(value, "next_cursor")
        if len(value.encode("utf-8")) > MAX_INCOMPLETE_SESSIONS_RECOVERY_CURSOR_BYTES:
            raise ValueError(
                "next_cursor exceeds its "
                f"{MAX_INCOMPLETE_SESSIONS_RECOVERY_CURSOR_BYTES}-byte limit."
            )
        return value


def copy_incomplete_session_recovery_request(
    request: IncompleteSessionRecoveryRequest,
) -> IncompleteSessionRecoveryRequest:
    if type(request) is not IncompleteSessionRecoveryRequest:
        raise TypeError("Incomplete session recovery requires an IncompleteSessionRecoveryRequest.")
    return IncompleteSessionRecoveryRequest(
        session_id=request.session_id,
        inactive_for_seconds=request.inactive_for_seconds,
        reason=request.reason,
        metadata=copy_durable_metadata(request.metadata),
    )


def copy_incomplete_sessions_recovery_request(
    request: IncompleteSessionsRecoveryRequest,
) -> IncompleteSessionsRecoveryRequest:
    if type(request) is not IncompleteSessionsRecoveryRequest:
        raise TypeError(
            "Incomplete sessions recovery requires an IncompleteSessionsRecoveryRequest."
        )
    return IncompleteSessionsRecoveryRequest(
        statuses=set(request.statuses),
        limit=request.limit,
        inspection_limit=request.inspection_limit,
        cursor=request.cursor,
        inactive_for_seconds=request.inactive_for_seconds,
        reason=request.reason,
        metadata=copy_durable_metadata(request.metadata),
    )


RECOVERY_PLAN_SCHEMA_VERSION = 1
RECOVERY_PLAN_MAX_ITEMS = 1000
RECOVERY_PLAN_MAX_INSPECTIONS = 10_000
RECOVERY_PLAN_MAX_CONCURRENCY = 32
RECOVERY_PLAN_MAX_ID_CHARS = 512
RECOVERY_PLAN_MAX_CURSOR_BYTES = 8192
RECOVERY_PLAN_MAX_TASK_CLAIMS = 1000

_MODEL_CONFIG = ConfigDict(
    extra="forbid",
    frozen=True,
    hide_input_in_errors=True,
    revalidate_instances="always",
    validate_default=True,
)


def _clean_id(value: str, field_name: str) -> str:
    value = require_durable_clean_nonblank(value, field_name)
    if len(value) > RECOVERY_PLAN_MAX_ID_CHARS:
        raise ValueError(f"{field_name} cannot exceed {RECOVERY_PLAN_MAX_ID_CHARS} characters.")
    return value


def _utc(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")
    return value.astimezone(UTC)


class RecoveryPlanSelection(BaseModel):
    """Explicit, bounded selection of durable sessions to inspect."""

    model_config = _MODEL_CONFIG

    session_ids: tuple[str, ...] = Field(default=(), max_length=RECOVERY_PLAN_MAX_ITEMS)
    statuses: frozenset[SessionStatus] = frozenset()
    inactive_for_seconds: StrictInt | None = Field(
        default=None,
        ge=0,
        le=MAX_DURABLE_JSON_INTEGER,
    )
    cursor: str | None = None

    @field_validator("session_ids", mode="before")
    @classmethod
    def validate_session_ids(cls, value: object) -> tuple[str, ...]:
        if value is None:
            return ()
        if not isinstance(value, (list, tuple)):
            raise TypeError("session_ids must be a list or tuple.")
        items = cast("list[object] | tuple[object, ...]", value)
        if any(type(item) is not str for item in items):
            raise TypeError("session_ids items must be strings.")
        copied = tuple(_clean_id(cast("str", item), "session_ids") for item in items)
        if len(set(copied)) != len(copied):
            raise ValueError("session_ids must not contain duplicates.")
        return copied

    @field_validator("statuses", mode="before")
    @classmethod
    def validate_statuses(cls, value: object) -> frozenset[SessionStatus]:
        if value is None:
            return frozenset()
        if not isinstance(value, (set, frozenset, list, tuple)):
            raise TypeError("statuses must be a collection of SessionStatus values.")
        return frozenset(
            status if isinstance(status, SessionStatus) else SessionStatus(status)
            for status in value
        )

    @field_validator("cursor")
    @classmethod
    def validate_cursor(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = require_durable_clean_nonblank(value, "cursor")
        if len(value.encode("utf-8")) > RECOVERY_PLAN_MAX_CURSOR_BYTES:
            raise ValueError(f"cursor exceeds its {RECOVERY_PLAN_MAX_CURSOR_BYTES}-byte limit.")
        return value

    @model_validator(mode="after")
    def validate_selection(self) -> Self:
        if bool(self.session_ids) == bool(self.statuses):
            raise ValueError("Select exactly one of session_ids or statuses.")
        if self.session_ids and self.cursor is not None:
            raise ValueError("cursor is valid only for status-based recovery planning.")
        return self


class RecoveryPlanBounds(BaseModel):
    """Hard read and result bounds for one recovery plan page."""

    model_config = _MODEL_CONFIG

    item_limit: StrictInt = Field(default=100, ge=1, le=RECOVERY_PLAN_MAX_ITEMS)
    inspection_limit: StrictInt = Field(
        default=1000,
        ge=1,
        le=RECOVERY_PLAN_MAX_INSPECTIONS,
    )


class ProducerRecoveryExpectation(ContractValue):
    """Exact native attachment selection, not execution or cleanup authority."""

    model_config = _MODEL_CONFIG

    session_instance_id: str
    attachment_operation_key: str
    attachment_commitment: str

    @field_validator("session_instance_id", "attachment_operation_key")
    @classmethod
    def validate_identity(cls, value: str, info) -> str:
        return _clean_id(value, info.field_name)

    @field_validator("attachment_commitment")
    @classmethod
    def validate_commitment(cls, value: str) -> str:
        if (
            not value.startswith("sha256:")
            or len(value) != 71
            or any(character not in "0123456789abcdef" for character in value[7:])
        ):
            raise ValueError("Producer recovery requires an exact attachment commitment.")
        return value


class ContinuationRecoveryExpectation(ContractValue):
    """Exact consumed-ticket invocation selection, never a new execution grant."""

    session_instance_id: StrictStr = Field(min_length=1, max_length=512)
    ticket_key: StrictStr = Field(pattern=r"^session-continuation:[0-9a-f]{64}$")
    record_sha256: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    admission_command_digest: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    admission_expected_run_epoch: StrictInt = Field(ge=1, le=MAX_DURABLE_JSON_INTEGER)
    profile_digest: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")


class RecoveryPlanRequest(BaseModel):
    model_config = _MODEL_CONFIG

    selection: RecoveryPlanSelection
    bounds: RecoveryPlanBounds = Field(default_factory=RecoveryPlanBounds)
    producer: ProducerRecoveryExpectation | None = None
    continuation: ContinuationRecoveryExpectation | None = None
    participant_context: CollaborationAccessContext | None = None

    @model_validator(mode="after")
    def validate_producer_selection(self) -> Self:
        selected = int(self.producer is not None) + int(self.continuation is not None)
        if selected > 1:
            raise ValueError("Recovery requires one native ownership selection.")
        if (selected == 0) != (self.participant_context is None):
            raise ValueError(
                "Native recovery selection and current access must be supplied together."
            )
        if selected and (len(self.selection.session_ids) != 1 or self.participant_context is None):
            raise ValueError("Native recovery requires one exact target and current access.")
        return self


class RecoveryRegistrationStatus(StrEnum):
    TERMINALIZATION_ONLY = "terminalization_only"
    READY = "ready"
    MISSING_AGENT = "missing_agent"
    MISSING_PROVIDER = "missing_provider"
    MISSING_ENVIRONMENT = "missing_environment"
    INCOMPATIBLE = "incompatible"


class RecoveryRegistrationEvidence(BaseModel):
    """Safe result of comparing durable execution authority with this app."""

    model_config = _MODEL_CONFIG

    status: RecoveryRegistrationStatus
    expected_execution_profile_fingerprint: str | None = None
    validated_execution_profile_fingerprint: str | None = None
    reason_code: str | None = None

    @field_validator(
        "expected_execution_profile_fingerprint",
        "validated_execution_profile_fingerprint",
    )
    @classmethod
    def validate_fingerprint(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError(f"{info.field_name} must be a lowercase SHA-256 digest.")
        return value

    @field_validator("reason_code")
    @classmethod
    def validate_reason_code(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = require_durable_clean_nonblank(value, "reason_code")
        if len(value) > 128:
            raise ValueError("reason_code cannot exceed 128 characters.")
        return value


class RecoveryPlanAction(StrEnum):
    TERMINALIZE_ZERO_WORK = "terminalize_zero_work"
    AUTOMATIC_REPAIR = "automatic_repair"
    LEAVE_INTACT = "leave_intact"
    MODEL_MARK_FAILED = "model_mark_failed"
    MODEL_MARK_INTERRUPTED = "model_mark_interrupted"
    TOOL_MARK_COMPLETED = "tool_mark_completed"
    TOOL_MARK_FAILED = "tool_mark_failed"


class RecoveryBlockerCode(StrEnum):
    REGISTRATION_UNAVAILABLE = "registration_unavailable"
    REGISTRATION_INCOMPATIBLE = "registration_incompatible"
    ACTIVE_RECOVERY_CLAIM = "active_recovery_claim"
    ACTIVE_EXECUTION_OWNER = "active_execution_owner"
    ACTIVE_TASK_CLAIM = "active_task_claim"
    BUDGET_SETTLEMENT_PENDING = "budget_settlement_pending"
    MODEL_EFFECT_OUTCOME_UNKNOWN = "model_effect_outcome_unknown"
    TOOL_EFFECT_OUTCOME_UNKNOWN = "tool_effect_outcome_unknown"
    TOOL_EFFECT_CONTINUATION_REQUIRED = "tool_effect_continuation_required"
    TOOL_APPROVAL_REQUIRED = "tool_approval_required"
    USER_INPUT_REQUIRED = "user_input_required"
    INVALID_DURABLE_STATE = "invalid_durable_state"


class StartupRecoveryBlockedSession(BaseModel):
    """Bounded operator evidence; contains no checkpoint or exception content."""

    model_config = _MODEL_CONFIG
    session_id: str
    blocker_codes: tuple[RecoveryBlockerCode, ...] = Field(min_length=1, max_length=16)

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str) -> str:
        return _clean_id(value, "session_id")


class StartupRecoveryResult(BaseModel):
    """Latest process-local interruption sweep, retaining at most 100 blocked roots."""

    model_config = _MODEL_CONFIG
    schema_version: Literal[1] = 1
    completed: StrictBool = False
    status: Literal["not_started", "running", "completed", "failed"] = "not_started"
    sweep_count: StrictInt = Field(default=0, ge=0)
    scheduled_roots: StrictInt = Field(default=0, ge=0)
    deferred_session_count: StrictInt = Field(default=0, ge=0)
    skipped_session_count: StrictInt = Field(default=0, ge=0)
    blocked_session_count: StrictInt = Field(default=0, ge=0)
    blocked_sessions: tuple[StartupRecoveryBlockedSession, ...] = Field(default=(), max_length=100)
    blocked_sessions_truncated: StrictBool = False


class RecoveryPlanBlocker(BaseModel):
    model_config = _MODEL_CONFIG

    code: RecoveryBlockerCode
    action_ref: str | None = None

    @field_validator("action_ref")
    @classmethod
    def validate_action_ref(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _clean_id(value, "action_ref")


class RecoveryClaimEvidence(BaseModel):
    model_config = _MODEL_CONFIG

    claim_ref: str
    lease_expires_at: datetime

    @field_validator("claim_ref")
    @classmethod
    def validate_claim_ref(cls, value: str) -> str:
        return _clean_id(value, "claim_ref")

    @field_validator("lease_expires_at")
    @classmethod
    def normalize_lease(cls, value: datetime) -> datetime:
        return _utc(value, "lease_expires_at")


class RecoveryTaskClaimEvidence(BaseModel):
    model_config = _MODEL_CONFIG

    task_ref: str
    status: TaskStatus
    # Direct attachments remain bound to their exact session incarnation;
    # "unowned" is reserved for receipt-backed worker handoffs.
    ownership_status: Literal["active", "expired", "unowned", "direct", "invalid"] = "active"
    worker_ref: str | None = None
    lease_expires_at: datetime | None = None

    @field_validator("task_ref", "worker_ref")
    @classmethod
    def validate_refs(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return _clean_id(value, info.field_name)

    @field_validator("lease_expires_at")
    @classmethod
    def normalize_lease(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return _utc(value, "lease_expires_at")


class RecoveryPendingActionEvidence(BaseModel):
    model_config = _MODEL_CONFIG

    action_ref: str
    kind: PendingActionKind
    tool_name: str | None = None
    round_ref: str | None = None
    tool_call_ref: str | None = None

    @field_validator("action_ref", "round_ref", "tool_call_ref")
    @classmethod
    def validate_refs(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return _clean_id(value, info.field_name)

    @field_validator("tool_name")
    @classmethod
    def validate_tool_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_durable_clean_nonblank(value, "tool_name")


class RecoveryModelStageEvidence(BaseModel):
    model_config = _MODEL_CONFIG

    stage_ref: str
    state: Literal["in_flight", "completed"]
    dispatched: StrictBool
    provider_reattachment_supported: StrictBool
    provider_operation_ref: str | None = None
    local_http_cleanup: Literal["unknown", "succeeded", "failed"] = "unknown"
    reservation_count: StrictInt = Field(ge=0, le=32)

    @field_validator("stage_ref", "provider_operation_ref")
    @classmethod
    def validate_refs(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return _clean_id(value, info.field_name)


class RecoveryEnvironmentEvidence(BaseModel):
    model_config = _MODEL_CONFIG

    allocation_states: tuple[EnvironmentAllocationState, ...] = Field(
        default=(),
        max_length=64,
    )
    completion_finalization_pending: StrictBool = False
    finalization_outcome: Literal["completed", "failed", "interrupted"] | None = None


class RecoveryInterruptionCascadeEvidence(BaseModel):
    model_config = _MODEL_CONFIG

    attempt_ref: str
    generation: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    claim_ref: str | None = None
    lease_expires_at: datetime | None = None
    failure_recorded: StrictBool = False

    @field_validator("attempt_ref", "claim_ref")
    @classmethod
    def validate_refs(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return _clean_id(value, info.field_name)

    @field_validator("lease_expires_at")
    @classmethod
    def normalize_lease(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return _utc(value, "lease_expires_at")


class RecoveryPlanExecutionEvidence(BaseModel):
    model_config = _MODEL_CONFIG

    plan_ref: str
    item_ref: str
    execution_ref: str
    decision_ref: str
    lease_expires_at: datetime

    @field_validator("plan_ref", "item_ref", "execution_ref", "decision_ref")
    @classmethod
    def validate_refs(cls, value: str, info) -> str:
        return _clean_id(value, info.field_name)

    @field_validator("lease_expires_at")
    @classmethod
    def normalize_lease(cls, value: datetime) -> datetime:
        return _utc(value, "lease_expires_at")


class RecoveryPlanItem(BaseModel):
    """One secret-free snapshot whose exact state gates later mutation."""

    model_config = _MODEL_CONFIG

    item_id: str
    state_fingerprint: str
    authority_fingerprint: str
    session_id: str
    agent_name: str
    provider_name: str
    environment_name: str | None = None
    status: SessionStatus
    run_epoch: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    execution_profile_fingerprint: str | None = None
    registration: RecoveryRegistrationEvidence
    recovery_claim: RecoveryClaimEvidence | None = None
    plan_execution: RecoveryPlanExecutionEvidence | None = None
    run_fence_ref: str
    run_operation_ref: str | None = None
    task_claims: tuple[RecoveryTaskClaimEvidence, ...] = Field(
        default=(), max_length=RECOVERY_PLAN_MAX_TASK_CLAIMS
    )
    pending_actions: tuple[RecoveryPendingActionEvidence, ...] = Field(default=(), max_length=200)
    active_model_stage: RecoveryModelStageEvidence | None = None
    environment_recovery: RecoveryEnvironmentEvidence
    interruption_cascade: RecoveryInterruptionCascadeEvidence | None = None
    blockers: tuple[RecoveryPlanBlocker, ...] = Field(default=(), max_length=256)
    allowed_actions: tuple[RecoveryPlanAction, ...] = Field(min_length=1, max_length=8)

    @field_validator(
        "item_id",
        "session_id",
        "agent_name",
        "provider_name",
        "run_fence_ref",
    )
    @classmethod
    def validate_ids(cls, value: str, info) -> str:
        return _clean_id(value, info.field_name)

    @field_validator("environment_name", "run_operation_ref")
    @classmethod
    def validate_optional_ids(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return _clean_id(value, info.field_name)

    @field_validator(
        "state_fingerprint",
        "authority_fingerprint",
        "execution_profile_fingerprint",
    )
    @classmethod
    def validate_fingerprints(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError(f"{info.field_name} must be a lowercase SHA-256 digest.")
        return value

    @model_validator(mode="after")
    def validate_actions(self) -> Self:
        if len(set(self.allowed_actions)) != len(self.allowed_actions):
            raise ValueError("allowed_actions must not contain duplicates.")
        if RecoveryPlanAction.LEAVE_INTACT not in self.allowed_actions:
            raise ValueError("Every recovery item must allow leave_intact.")
        return self


class RecoveryPlan(BaseModel):
    """One immutable, content-addressed read-only recovery plan page."""

    model_config = _MODEL_CONFIG

    record_type: Literal["cayu.recovery-plan"] = "cayu.recovery-plan"
    schema_version: Literal[1] = RECOVERY_PLAN_SCHEMA_VERSION
    plan_id: str
    created_at: datetime
    request: RecoveryPlanRequest
    items: tuple[RecoveryPlanItem, ...] = Field(default=(), max_length=RECOVERY_PLAN_MAX_ITEMS)
    inspected_session_count: StrictInt = Field(ge=0, le=RECOVERY_PLAN_MAX_INSPECTIONS)
    next_cursor: str | None = None

    @field_validator("plan_id")
    @classmethod
    def validate_plan_id(cls, value: str) -> str:
        return _clean_id(value, "plan_id")

    @field_validator("created_at")
    @classmethod
    def normalize_created_at(cls, value: datetime) -> datetime:
        return _utc(value, "created_at")

    @field_validator("next_cursor")
    @classmethod
    def validate_next_cursor(cls, value: str | None) -> str | None:
        return RecoveryPlanSelection.validate_cursor(value)


class RecoveryDecision(BaseModel):
    """One operator-selected action, bound to an exact plan item."""

    model_config = _MODEL_CONFIG

    item_id: str
    action: RecoveryPlanAction
    message: str | None = Field(default=None, max_length=4096)

    @field_validator("item_id")
    @classmethod
    def validate_item_id(cls, value: str) -> str:
        return _clean_id(value, "item_id")

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_durable_clean_nonblank(value, "message")

    @model_validator(mode="after")
    def require_tool_evidence_message(self) -> Self:
        if (
            self.action
            in {
                RecoveryPlanAction.TOOL_MARK_COMPLETED,
                RecoveryPlanAction.TOOL_MARK_FAILED,
            }
            and self.message is None
        ):
            raise ValueError("Tool recovery decisions require an operator evidence message.")
        return self


class RecoveryExecutionRequest(BaseModel):
    model_config = _MODEL_CONFIG

    plan: RecoveryPlan
    execution_id: str
    decisions: tuple[RecoveryDecision, ...] = Field(default=(), max_length=RECOVERY_PLAN_MAX_ITEMS)
    max_concurrency: StrictInt = Field(default=1, ge=1, le=RECOVERY_PLAN_MAX_CONCURRENCY)

    @field_validator("execution_id")
    @classmethod
    def validate_execution_id(cls, value: str) -> str:
        return _clean_id(value, "execution_id")

    @model_validator(mode="after")
    def validate_decisions(self) -> Self:
        item_ids = {item.item_id for item in self.plan.items}
        selected = [decision.item_id for decision in self.decisions]
        if len(set(selected)) != len(selected):
            raise ValueError("decisions must not contain duplicate item ids.")
        unknown = set(selected) - item_ids
        if unknown:
            raise ValueError("decisions contain item ids outside the supplied plan.")
        return self


class RecoveryItemExecutionStatus(StrEnum):
    EXECUTED = "executed"
    LEFT_INTACT = "left_intact"
    BLOCKED = "blocked"
    FAILED = "failed"


class RecoveryItemReceipt(BaseModel):
    model_config = _MODEL_CONFIG

    plan_id: str
    item_id: str
    execution_id: str
    session_id: str
    action: RecoveryPlanAction
    status: RecoveryItemExecutionStatus
    final_session_status: SessionStatus
    final_run_epoch: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    recovery_actions: tuple[IncompleteSessionRecoveryAction, ...] = ()
    event_ids: tuple[str, ...] = Field(default=(), max_length=256)
    receipt_event_id: str | None = None
    replayed: StrictBool = False
    error_code: str | None = None

    @field_validator(
        "plan_id",
        "item_id",
        "execution_id",
        "session_id",
        "receipt_event_id",
        "error_code",
    )
    @classmethod
    def validate_ids(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return _clean_id(value, info.field_name)


class RecoveryReceipt(BaseModel):
    """Bounded aggregate of per-session durable recovery receipts."""

    model_config = _MODEL_CONFIG

    record_type: Literal["cayu.recovery-receipt"] = "cayu.recovery-receipt"
    schema_version: Literal[1] = RECOVERY_PLAN_SCHEMA_VERSION
    plan_id: str
    execution_id: str
    items: tuple[RecoveryItemReceipt, ...] = Field(max_length=RECOVERY_PLAN_MAX_ITEMS)

    @field_validator("plan_id", "execution_id")
    @classmethod
    def validate_ids(cls, value: str, info) -> str:
        return _clean_id(value, info.field_name)


class StaleRecoveryPlanError(RuntimeError):
    """The durable state no longer matches the supplied plan item."""


class RecoveryPlanExecutionFenced(RuntimeError):
    """Another live owner holds the per-session plan execution slot."""


__all__ = [
    "RECOVERY_PLAN_MAX_CONCURRENCY",
    "RECOVERY_PLAN_MAX_INSPECTIONS",
    "RECOVERY_PLAN_MAX_ITEMS",
    "RECOVERY_PLAN_SCHEMA_VERSION",
    "RecoveryBlockerCode",
    "RecoveryClaimEvidence",
    "RecoveryDecision",
    "RecoveryEnvironmentEvidence",
    "RecoveryExecutionRequest",
    "RecoveryInterruptionCascadeEvidence",
    "RecoveryItemExecutionStatus",
    "RecoveryItemReceipt",
    "RecoveryModelStageEvidence",
    "RecoveryPendingActionEvidence",
    "RecoveryPlan",
    "RecoveryPlanAction",
    "RecoveryPlanBlocker",
    "RecoveryPlanBounds",
    "RecoveryPlanExecutionEvidence",
    "RecoveryPlanExecutionFenced",
    "RecoveryPlanItem",
    "RecoveryPlanRequest",
    "RecoveryPlanSelection",
    "RecoveryReceipt",
    "RecoveryRegistrationEvidence",
    "RecoveryRegistrationStatus",
    "RecoveryTaskClaimEvidence",
    "StaleRecoveryPlanError",
]


_INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY = "incomplete_session_recovery_claim"
# In the claim: the run epoch that the recovery's own fence starts.
_CLAIMED_RUN_EPOCH_KEY = "run_epoch"
# In the claim: the run it takes over, when only the claim that it replaces showed its loss.
_LOST_RUN_EPOCH_KEY = "lost_run_epoch"


def _recovery_of_run_is_lost(claim: Any, *, run_epoch: int, now: datetime) -> bool:
    """Whether the recovery that fenced exactly this run let its claim expire.

    A recovery stores the claim in the write that fences the run, and its owner only after that.
    One whose process died in between left this as the only evidence. A claim about another run,
    or a reservation whose fence never came, says nothing about this one, unless it replaced a
    claim that did.
    """

    if not isinstance(claim, Mapping) or run_epoch not in (
        claim.get(_CLAIMED_RUN_EPOCH_KEY),
        claim.get(_LOST_RUN_EPOCH_KEY),
    ):
        return False
    parsed = _incomplete_recovery_claim_from_checkpoint(
        {_INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY: dict(claim)}
    )
    return parsed is not None and parsed[1] <= now


def _incomplete_recovery_claim_from_checkpoint(
    checkpoint: Mapping[str, Any] | None,
) -> tuple[str, datetime] | None:
    """Parse the runtime-owned incomplete-session recovery lease."""
    if checkpoint is None or _INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY not in checkpoint:
        return None
    marker = checkpoint[_INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY]
    if type(marker) is not dict or marker.get("version") != 1:
        raise ValueError("Incomplete-session recovery claim checkpoint is invalid.")
    claim_id = require_clean_nonblank(marker.get("claim_id"), "recovery_claim.claim_id")
    claimed_at_value = require_clean_nonblank(
        marker.get("claimed_at"),
        "recovery_claim.claimed_at",
    )
    expires_at_value = require_clean_nonblank(
        marker.get("claim_expires_at"),
        "recovery_claim.claim_expires_at",
    )
    try:
        claimed_at = datetime.fromisoformat(claimed_at_value)
        expires_at = datetime.fromisoformat(expires_at_value)
    except ValueError as exc:
        raise ValueError("Incomplete-session recovery claim timestamps are invalid.") from exc
    if (
        claimed_at.tzinfo is None
        or claimed_at.utcoffset() is None
        or expires_at.tzinfo is None
        or expires_at.utcoffset() is None
        or expires_at <= claimed_at
    ):
        raise ValueError("Incomplete-session recovery claim timestamps are invalid.")
    return claim_id, expires_at


def _active_unexpired_incomplete_recovery_claim_id(
    checkpoint: dict[str, Any] | None,
    *,
    now: datetime,
) -> str | None:
    """Return the durable recovery owner while its lease remains live."""
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware.")
    claim = _incomplete_recovery_claim_from_checkpoint(checkpoint)
    if claim is None:
        return None
    claim_id, expires_at = claim
    return claim_id if expires_at.astimezone(UTC) > now.astimezone(UTC) else None


def _require_live_incomplete_recovery_claim_for_run_epoch_transfer(
    checkpoint: Mapping[str, Any] | None,
    *,
    now: datetime,
) -> None:
    """Reject a run-epoch transfer authorized by an expired recovery lease."""

    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware.")
    claim = _incomplete_recovery_claim_from_checkpoint(checkpoint)
    if claim is None:
        return
    _claim_id, expires_at = claim
    if expires_at.astimezone(UTC) <= now.astimezone(UTC):
        raise SessionRunFenced(
            "Incomplete-session recovery claim expired before run ownership transfer."
        )


class SessionExecutionInProgress(SessionStatusConflict):
    """Continuation cannot establish that the current execution was abandoned."""

    def __init__(self, session_id: str, status: SessionStatus) -> None:
        self.session_id = session_id
        self.status = status
        super().__init__(
            f"Session {session_id!r} is {status.value}: execution is still in progress "
            "or its process stopped before releasing ownership. Retry after its execution "
            "lease expires; continuation recovers an abandoned owner automatically. "
            "For sessions without execution ownership, confirm that the previous executor "
            "has stopped before calling app.recover_incomplete_session("
            "IncompleteSessionRecoveryRequest(session_id=...))."
        )


class SessionRunEnding(SessionExecutionInProgress):
    """The run that paused or ended the session has not let go of it yet.

    Nothing was changed. The text says what to do, and that depends on ``status``, which is
    ``running`` for a decision that came before the run had stored its pause, and on
    ``task``, the session's running task:

    - ``None``: it has none. The same call is accepted once that run has let go.
    - ``"run"``: the run has it, without a worker. The same call is accepted then too.
    - ``"worker"``: a worker has it. Once the run has let go, that worker hands the task off
      or keeps it, which nothing stored says yet. The decision then needs the authority of a
      claim of the continuation, or that worker's own.
    """

    def __init__(
        self,
        session_id: str,
        status: SessionStatus,
        *,
        task: Literal["run", "worker"] | None = None,
    ) -> None:
        self.session_id = session_id
        self.status = status
        self.task = task
        still = (
            f"Session {session_id!r} waits for this decision, but the run that asked for it is "
            "still pausing."
            if status is SessionStatus.RUNNING
            else f"Session {session_id!r} is {status.value}, but its last run is still "
            "finishing, for example copying its workspace back."
        )
        again = (
            "then look at the session's task, which a worker has. If that worker has handed it "
            "off, as run_task_worker does, claim the continuation and send the decision with "
            "that claim's task_worker_id and task_handoff_id. If it keeps the task, send the "
            "decision with that worker's own, while its lease lasts."
            if task == "worker"
            else "or send the same call again shortly."
        )
        lost = (
            "the call is accepted once the run's execution lease has expired."
            if task is None and status is SessionStatus.RUNNING
            else "recover_incomplete_session(...) finishes the run once its execution lease has "
            "expired; call it first."
        )
        if task == "worker":
            lost += (
                " A task worker that recovers interrupted handoffs then hands the task off, "
                "once the task's lease has expired."
            )
        SessionStatusConflict.__init__(
            self,
            f"{still} Finish reading that run's stream, {again} If the run's process is gone, "
            f"{lost}",
        )


GO_ON_WITHOUT_FILES = (
    "If its sandbox is gone for good, or you have copied out of it by hand what you need, give "
    "those files up: "
    "CayuApp.discard_session_sandbox(session_id, reason=...), or `cayu session discard-sandbox`."
)


class SessionOwesFiles(SessionStatusConflict):
    """The session's last turn left files that still have to be copied to its workspace.

    A turn that began now would bind the workspace without them and delete them, so nothing
    was changed: a pending approval, question or wake is still open. Waiting doesn't help.
    The same call is accepted once the files are copied back or given up.
    """

    def __init__(self, session_id: str, status: SessionStatus) -> None:
        self.session_id = session_id
        self.status = status
        super().__init__(
            f"Session {session_id!r} is {status.value} and still has to copy its workspace "
            "back, and nobody is doing that now. Recover it first: "
            "CayuApp.recover_incomplete_session(IncompleteSessionRecoveryRequest("
            f"session_id=...)). {GO_ON_WITHOUT_FILES}"
        )

    def __reduce__(self):
        return type(self), (self.session_id, self.status)


_INTERRUPTION_CASCADE_ATTEMPT_ID_MAX_CHARS = 128


_INTERRUPTION_CASCADE_CLAIM_ID_MAX_CHARS = 128


_INTERRUPTION_CASCADE_TIMESTAMP_MAX_CHARS = 64


_INTERRUPTION_CASCADE_GENERATION_MAX_CHARS = 32


_INTERRUPTION_CASCADE_MISSING = object()


def _project_interruption_cascade_marker_fields(
    marker_type: str | None,
    field_types: Mapping[str, str | None],
    field_values: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Build the bounded marker view used by control-plane status polling."""

    if marker_type is None or marker_type == "null":
        return None
    if marker_type != "object":
        return {}

    projected: dict[str, Any] = {}

    def required_string(field: str, max_chars: int) -> None:
        value = field_values.get(field)
        if (
            field_types.get(field) == "string"
            and type(value) is str
            and value.strip()
            and len(value) <= max_chars
        ):
            projected[field] = value
        else:
            projected[field] = None

    def optional_string(field: str, max_chars: int) -> None:
        field_type = field_types.get(field)
        if field_type is None or field_type == "null":
            return
        value = field_values.get(field)
        if type(value) is str and field_type == "string" and len(value) <= max_chars:
            projected[field] = value
        else:
            projected[field] = 0

    required_string("attempt_id", _INTERRUPTION_CASCADE_ATTEMPT_ID_MAX_CHARS)
    projected["interrupt_payload"] = (
        {} if field_types.get("interrupt_payload") == "object" else None
    )

    generation_type = field_types.get("generation")
    if generation_type is not None:
        generation = field_values.get("generation")
        try:
            if (
                generation_type not in {"integer", "number"}
                or type(generation) is not str
                or len(generation) > _INTERRUPTION_CASCADE_GENERATION_MAX_CHARS
                or not generation.lstrip("-").isdigit()
            ):
                raise ValueError
            projected["generation"] = int(generation)
        except ValueError:
            projected["generation"] = None

    failure_type = field_types.get("failure_recorded")
    if failure_type is not None:
        failure = field_values.get("failure_recorded")
        if failure_type == "boolean" and type(failure) is bool:
            projected["failure_recorded"] = failure
        else:
            projected["failure_recorded"] = None

    optional_string("claim_id", _INTERRUPTION_CASCADE_CLAIM_ID_MAX_CHARS)
    optional_string("claim_expires_at", _INTERRUPTION_CASCADE_TIMESTAMP_MAX_CHARS)
    optional_string("created_at", _INTERRUPTION_CASCADE_TIMESTAMP_MAX_CHARS)
    return projected


def _project_interruption_cascade_marker(marker: Any) -> dict[str, Any] | None:
    if marker is _INTERRUPTION_CASCADE_MISSING or marker is None:
        return None
    if type(marker) is not dict:
        return {}

    field_types: dict[str, str | None] = {}
    field_values: dict[str, Any] = {}
    for field in (
        "attempt_id",
        "interrupt_payload",
        "generation",
        "failure_recorded",
        "claim_id",
        "claim_expires_at",
        "created_at",
    ):
        if field not in marker:
            field_types[field] = None
            continue
        value = marker[field]
        if value is None:
            field_types[field] = "null"
        elif type(value) is str:
            field_types[field] = "string"
            max_chars = {
                "attempt_id": _INTERRUPTION_CASCADE_ATTEMPT_ID_MAX_CHARS,
                "claim_id": _INTERRUPTION_CASCADE_CLAIM_ID_MAX_CHARS,
                "claim_expires_at": _INTERRUPTION_CASCADE_TIMESTAMP_MAX_CHARS,
                "created_at": _INTERRUPTION_CASCADE_TIMESTAMP_MAX_CHARS,
            }.get(field, _INTERRUPTION_CASCADE_GENERATION_MAX_CHARS)
            field_values[field] = value[: max_chars + 1]
        elif type(value) is bool:
            field_types[field] = "boolean"
            field_values[field] = value
        elif type(value) is int:
            field_types[field] = "integer"
            field_values[field] = str(value)[: _INTERRUPTION_CASCADE_GENERATION_MAX_CHARS + 1]
        elif type(value) is float:
            field_types[field] = "number"
            field_values[field] = str(value)[: _INTERRUPTION_CASCADE_GENERATION_MAX_CHARS + 1]
        elif type(value) is dict:
            field_types[field] = "object"
        elif type(value) is list:
            field_types[field] = "array"
        else:
            field_types[field] = "other"
    return _project_interruption_cascade_marker_fields("object", field_types, field_values)
