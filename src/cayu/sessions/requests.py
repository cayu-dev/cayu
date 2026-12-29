"""Session request contracts, input evidence and authenticated copying rules."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import datetime
from hashlib import sha256
from types import MappingProxyType
from typing import Any, Literal
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema  # noqa: TC002 - Pydantic needs this at runtime.

from cayu._clock import normalize_utc_datetime
from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    canonical_durable_json_bytes,
    copy_durable_metadata,
    copy_label_map,
    require_durable_json_text,
)
from cayu._validation import require_durable_clean_nonblank as require_clean_nonblank
from cayu._validation import require_durable_nonblank as require_nonblank
from cayu.approvals.actors import ResolutionActor, copy_resolution_actor
from cayu.approvals.authorization_grants import APPROVED_ARGUMENTS_REAUTHORIZATION_METADATA_KEY
from cayu.budgets.base import BudgetLimit, copy_request_budget_limits
from cayu.budgets.run_limits import RunLimits, copy_run_limits
from cayu.build_provenance import RuntimeBuildProvenance
from cayu.configuration import DEFAULT_MAX_STEPS, MAX_STEPS
from cayu.connections.models import MODEL_SLOT_METADATA_KEY
from cayu.context.structured_output import StructuredOutputSpec, copy_structured_output_spec
from cayu.context.thinking import ThinkingConfig
from cayu.deadlines import (
    EXECUTION_DEADLINE_METADATA_KEYS,
    ExecutionDeadline,
    current_execution_deadline,
)
from cayu.execution_profiles import (
    ExecutionProfileAdoptionIntent,
    copy_execution_profile_adoption_intent,
)
from cayu.messages import Message, detach_message
from cayu.providers.retry_policy import RetryPolicy, copy_retry_policy
from cayu.runtime.loop_policies import LoopPolicy, validate_loop_policies
from cayu.runtime.tool_completion import ToolCompletionPolicy, copy_tool_completion_policy
from cayu.session_metadata import (
    INBOX_ASK_METADATA_KEY,
    KNOWLEDGE_MAINTENANCE_RUN_METADATA_KEY,
    MAX_SESSION_TITLE_LENGTH,
    SESSION_SETTINGS_METADATA_KEY,
    reject_session_display_metadata,
    validate_title,
)
from cayu.sessions import records as session_record_rules
from cayu.sessions import transcript_input as session_transcript_input
from cayu.sessions._execution_profile_checkpoint import EXECUTION_PROFILE_METADATA_KEY
from cayu.sessions._fork_simulation import FORK_SIMULATED_TOOLS_METADATA_KEY
from cayu.sessions._model_failover import (
    MODEL_TARGET_PROJECTION_METADATA_KEY,
    ModelFailoverPolicy,
    ModelTarget,
    copy_optional_model_failover_policy,
)
from cayu.sessions._run_identity import (
    EVAL_TRIAL_METADATA_KEY,
    ISOLATED_WORKSPACE_METADATA_KEY,
    RUN_LINEAGE_METADATA_KEY,
    TASK_METADATA_KEY,
)
from cayu.sessions._successor_seed import SuccessorSeed
from cayu.sessions._tool_call_proposal_record import (
    TOOL_CALL_PROPOSAL_METADATA_KEY,
    held_tool_call_proposal,
    is_runtime_tool_call_proposal_holder,
    runtime_tool_call_proposal_holder,
)
from cayu.sessions.fork_overlays import (
    FORK_LINEAGE_METADATA_KEY,
    FORK_OVERLAY_METADATA_KEY,
    ForkOverlay,
    copy_fork_overlay,
)
from cayu.sessions.forks import (
    FORK_EXECUTION_PROFILE_METADATA_KEY,
    FORK_SOURCE_SNAPSHOT_METADATA_KEY,
    PROMPT_ANATOMY_TRANSITION_METADATA_KEY,
    ForkExecutionProfileSelection,
    ForkSourceSnapshot,
    ForkSystemPromptPolicy,
    ForkWorkspaceIsolation,
)
from cayu.sessions.invocation import (
    InvocationOrigin,
    InvocationOriginClaim,
    InvocationOriginTrust,
    SessionExecutionSource,
    SessionInvocationBinding,
    copy_invocation_origin,
    copy_invocation_origin_claim,
    copy_task_invocation,
)
from cayu.sessions.records import Session, SessionIdentity
from cayu.sessions.transcript_input import (
    DeferredInteractionInput,
    copy_transcript_messages,
    session_messages_input_contract_evidence,
)
from cayu.tasks.creation import TaskInvocationSnapshot
from cayu.tools.exposure import (
    TOOL_CAPABILITY_CEILING_METADATA_KEY,
    ToolCapabilityCeiling,
    copy_tool_capability_ceiling,
)
from cayu.tools.grants import TargetedToolGrant, validate_targeted_tool_grants
from cayu.tools.policy import (
    TOOL_POLICY_DRY_RUN_METADATA_KEY,
    TOOL_POLICY_REAUTHORIZATION_METADATA_KEY,
)

# Compaction guidance can carry a domain glossary or a list of facts to keep.
COMPACTION_INSTRUCTIONS_MAX_CHARS = 32_768
_RUNTIME_SESSION_CREATE_CLAIM_TOKEN = object()
_RUNTIME_SESSION_INSTANCE_AUTHORITY_TOKEN = object()
_RUNTIME_INITIAL_TRANSCRIPT_AUTHORITY_TOKEN = object()
_RUNTIME_PREPARED_SESSION_AUTHORITY_TOKEN = object()
_RUNTIME_RESUME_TRANSPORT_METADATA_TOKEN = object()


class _RuntimeSessionCreateClaim:
    """Authenticated process-local authority for one durable create readback."""

    expected_session_material: _SessionCreateMaterial | None
    interaction_id: str | None
    messages_sha256: str | None
    request_sha256: str | None

    __slots__ = (
        "claim_id",
        "expected_session_material",
        "interaction_id",
        "messages_sha256",
        "request_sha256",
        "session_id",
        "token",
    )

    def __init__(self, *, session_id: str, claim_id: str) -> None:
        self.token = _RUNTIME_SESSION_CREATE_CLAIM_TOKEN
        self.session_id = session_id
        self.claim_id = require_clean_nonblank(claim_id, "session create claim_id")
        self.expected_session_material = None
        self.interaction_id = None
        self.messages_sha256 = None
        self.request_sha256 = None

    def __deepcopy__(self, memo: dict[int, Any]) -> None:
        # Generic deep copies are caller-controlled and must not duplicate
        # runtime authority. The explicit RunRequest copier authenticates and
        # preserves the original handoff instead.
        return None


class _RuntimeSessionInstanceAuthority:
    """Authenticated process-local authority for one preallocated incarnation."""

    __slots__ = ("session_id", "session_instance_id", "token")

    def __init__(self, *, session_id: str, session_instance_id: str) -> None:
        self.token = _RUNTIME_SESSION_INSTANCE_AUTHORITY_TOKEN
        self.session_id = session_id
        self.session_instance_id = session_instance_id

    def __deepcopy__(self, memo: dict[int, Any]) -> None:
        return None


class _RuntimeInitialTranscriptAuthority:
    """Authenticated process-local handoff for an exact initial transcript."""

    __slots__ = (
        "initial_transcript_messages",
        "interaction_id",
        "session_id",
        "source_messages",
        "token",
    )

    def __init__(
        self,
        *,
        session_id: str,
        interaction_id: str,
        source_messages: list[Message],
        initial_transcript_messages: list[Message],
    ) -> None:
        self.token = _RUNTIME_INITIAL_TRANSCRIPT_AUTHORITY_TOKEN
        self.session_id = session_id
        self.interaction_id = interaction_id
        self.source_messages = tuple(detach_message(message) for message in source_messages)
        self.initial_transcript_messages = tuple(
            detach_message(message) for message in initial_transcript_messages
        )

    def __deepcopy__(self, memo: dict[int, Any]) -> None:
        return None


@dataclass(frozen=True, slots=True)
class _RuntimePreparedSessionAuthority:
    """Process-local proof that a claimed queue task may start one PENDING session."""

    token: object
    session_id: str
    queue_task_id: str
    dispatch_operation_id: str
    terminal_event_id: str
    interaction_id: str
    interaction_started_event_id: str
    idempotency_key: str
    submission_sha256: str
    provider_name: str
    model: str
    policy_evidence: bytes | None

    def __post_init__(self) -> None:
        if self.policy_evidence is not None and type(self.policy_evidence) is not bytes:
            raise TypeError("Prepared policy evidence must be immutable bytes.")
        for field_name in (
            "provider_name",
            "model",
            "session_id",
            "queue_task_id",
            "dispatch_operation_id",
            "terminal_event_id",
            "interaction_id",
            "interaction_started_event_id",
            "idempotency_key",
            "submission_sha256",
        ):
            require_clean_nonblank(getattr(self, field_name), field_name)


_RUNTIME_MODEL_SLOT_TOKEN = object()


@dataclass(frozen=True, slots=True)
class _RuntimeModelSlot:
    """Process-local proof that session preparation chose the slot a new session records."""

    token: object
    record: Mapping[str, str]


def bind_runtime_model_slot(request: RunRequest, record: Mapping[str, str] | None) -> None:
    """Record, on a prepared request, the slot its new session's model came from."""

    request._runtime_model_slot = (
        None
        if record is None
        else _RuntimeModelSlot(_RUNTIME_MODEL_SLOT_TOKEN, MappingProxyType(dict(record)))
    )


def bind_runtime_tool_call_proposal(request: RunRequest, record: Mapping[str, Any]) -> None:
    """Record, on a proposal request, the one call its new session may raise."""

    request._runtime_tool_call_proposal = runtime_tool_call_proposal_holder(record)


def runtime_tool_call_proposal(request: RunRequest) -> dict[str, Any] | None:
    """The proposal record bound to ``request``; None for any other request."""

    return held_tool_call_proposal(request._runtime_tool_call_proposal)


@dataclass(frozen=True, slots=True)
class _RuntimeSessionSettings:
    """Process-local proof that session preparation read the settings a new session records."""

    token: object
    record: Mapping[str, Any]


_RUNTIME_SESSION_SETTINGS_TOKEN = object()


def bind_runtime_session_settings(request: RunRequest, record: Mapping[str, Any] | None) -> None:
    """Record, on a prepared request, the ``next_session`` settings its new session keeps."""

    request._runtime_session_settings = (
        None
        if not record
        else _RuntimeSessionSettings(
            _RUNTIME_SESSION_SETTINGS_TOKEN, MappingProxyType(copy_durable_metadata(dict(record)))
        )
    )


def runtime_session_settings(request: RunRequest) -> dict[str, Any] | None:
    """The settings session preparation bound to ``request``; None for anything else."""

    holder = request._runtime_session_settings
    if (
        type(holder) is not _RuntimeSessionSettings
        or holder.token is not _RUNTIME_SESSION_SETTINGS_TOKEN
    ):
        return None
    return copy_durable_metadata(dict(holder.record))


@dataclass(frozen=True, slots=True)
class _RuntimeInboxAsk:
    """Process-local proof that the inbox made the fork, with its record as JSON.

    Fork preparation copies its request deeply, so this holds only text.
    """

    record: str


def bind_inbox_ask(request: ForkSessionRequest, record: Mapping[str, Any]) -> None:
    """Make the fork a side conversation about an inbox item, which only answers."""

    request._runtime_inbox_ask = _RuntimeInboxAsk(json.dumps(copy_durable_metadata(dict(record))))


def runtime_inbox_ask(request: ForkSessionRequest) -> dict[str, Any] | None:
    """The record ``bind_inbox_ask`` put on ``request``; None for anything else."""

    holder = request._runtime_inbox_ask
    return json.loads(holder.record) if type(holder) is _RuntimeInboxAsk else None


@dataclass(frozen=True, slots=True)
class _RuntimeKnowledgeMaintenance:
    """Process-local proof that the runtime asks a question of knowledge maintenance, with
    its record as JSON."""

    record: str


def bind_knowledge_maintenance(request: RunRequest, record: Mapping[str, Any]) -> None:
    """Make the run one of knowledge maintenance, which only answers."""

    request._runtime_knowledge_maintenance = _RuntimeKnowledgeMaintenance(
        json.dumps(copy_durable_metadata(dict(record)))
    )


def runtime_knowledge_maintenance(request: RunRequest) -> dict[str, Any] | None:
    """The record ``bind_knowledge_maintenance`` put on ``request``; None for anything else."""

    holder = request._runtime_knowledge_maintenance
    return json.loads(holder.record) if type(holder) is _RuntimeKnowledgeMaintenance else None


def bind_successor_seed(request: ForkSessionRequest, seed: SuccessorSeed) -> None:
    """Make the fork a rollover's successor, created together with its context."""

    request._runtime_successor_seed = seed


def runtime_successor_seed(request: ForkSessionRequest) -> SuccessorSeed | None:
    """The seed ``bind_successor_seed`` put on ``request``; None for anything else."""

    holder = request._runtime_successor_seed
    return holder if type(holder) is SuccessorSeed else None


def runtime_model_slot(request: RunRequest) -> dict[str, str] | None:
    """The slot record session preparation bound to ``request``; None for anything else."""

    holder = request._runtime_model_slot
    if type(holder) is not _RuntimeModelSlot or holder.token is not _RUNTIME_MODEL_SLOT_TOKEN:
        return None
    return dict(holder.record)


@dataclass(frozen=True, slots=True)
class _RuntimeResumeTransportMetadataAuthority:
    """Positive provenance for per-attempt metadata kept outside semantic input."""

    token: object
    values: tuple[tuple[str, str], ...]


def _empty_run_request_authority() -> frozenset[tuple[str, str]]:
    return frozenset()


def _copy_optional_tool_capability_ceiling(
    value: object,
) -> ToolCapabilityCeiling | None:
    if value is None:
        return None
    if isinstance(value, ToolCapabilityCeiling):
        return copy_tool_capability_ceiling(value)
    return ToolCapabilityCeiling.model_validate(value)


class RunRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        arbitrary_types_allowed=True,
        hide_input_in_errors=True,
    )

    agent_name: str
    messages: list[Message]
    title: str | None = Field(default=None, max_length=MAX_SESSION_TITLE_LENGTH)

    execution_deadline: ExecutionDeadline = Field(
        default_factory=current_execution_deadline,
        exclude_if=lambda boundary: boundary.expires_at is None,
    )
    # Optional caller-provided id for a new session. It must be unique.
    session_id: str | None = None
    parent_session_id: str | None = None
    # Durable budget/accounting identity shared by related sessions. Defaults to
    # task_id when present, otherwise session_id. Forks inherit the source value.
    causal_budget_id: str | None = None
    task_id: str | None = None
    task_worker_id: str | None = None
    # Exact claim generation for worker-owned fresh task attachment. Worker
    # identifiers are reusable after lease expiry and are not authority alone.
    task_lease_expires_at: datetime | None = None
    # Exact per-run execution target. When omitted, the agent model and provider
    # routing/defaults select the initial target.
    target: ModelTarget | None = None
    failover: ModelFailoverPolicy | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Durable application-tool maximum. None selects the current registered catalog.
    tool_capability_ceiling: ToolCapabilityCeiling | None = None
    # Interaction-scoped addressability requests resolved from the registered catalogue.
    tool_grants: tuple[TargetedToolGrant, ...] = ()
    environment_name: str | None = None
    labels: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    invocation_origin: InvocationOriginClaim | None = None
    max_steps: StrictInt | None = Field(default=DEFAULT_MAX_STEPS, ge=1, le=MAX_STEPS)
    limits: RunLimits = Field(default_factory=RunLimits)
    budget_limits: tuple[BudgetLimit, ...] = Field(default_factory=tuple)
    retry_policy: RetryPolicy | None = None
    structured_output: StructuredOutputSpec | None = None
    thinking: ThinkingConfig | None = None
    tool_completion: ToolCompletionPolicy | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Complete a single-call round from a designated successful none or idempotent tool.",
    )
    loop_policies: SkipJsonSchema[tuple[LoopPolicy, ...]] = Field(
        default_factory=tuple,
        exclude=True,
    )
    _runtime_generated_authority: frozenset[tuple[str, str]] = PrivateAttr(
        default_factory=_empty_run_request_authority
    )
    _runtime_session_create_claim: object | None = PrivateAttr(default=None)
    _runtime_session_instance_authority: object | None = PrivateAttr(default=None)
    _runtime_initial_transcript_authority: object | None = PrivateAttr(default=None)
    _runtime_work_attempt_creation: object | None = PrivateAttr(default=None)
    _runtime_event_base_deadline: ExecutionDeadline | None = PrivateAttr(default=None)
    _input_redactions_applied: bool = PrivateAttr(default=False)
    _verified_invocation_origin: InvocationOrigin | None = PrivateAttr(default=None)
    _runtime_invocation_source: SessionExecutionSource | None = PrivateAttr(default=None)
    _runtime_task_invocation: TaskInvocationSnapshot | None = PrivateAttr(default=None)
    _runtime_prepared_session_authority: object | None = PrivateAttr(default=None)
    # The model slot this new session's model came from (``bind_runtime_model_slot``): written
    # to the session's metadata when it is created, never taken from the caller.
    _runtime_model_slot: object | None = PrivateAttr(default=None)
    # The call a tool-call proposal session may raise (``bind_runtime_tool_call_proposal``):
    # written to the new session's metadata, never taken from the caller.
    _runtime_tool_call_proposal: object | None = PrivateAttr(default=None)
    # The next_session settings this new session keeps (``bind_runtime_session_settings``),
    # written to its metadata when it is created, like the model slot.
    _runtime_session_settings: object | None = PrivateAttr(default=None)
    # Set by ``bind_knowledge_maintenance`` alone.
    _runtime_knowledge_maintenance: object | None = PrivateAttr(default=None)

    @field_validator("title", mode="before")
    @classmethod
    def validate_display_title(cls, value: object) -> str | None:
        return validate_title(value)

    @field_validator("failover", mode="before")
    @classmethod
    def copy_failover(cls, value: object) -> ModelFailoverPolicy | None:
        return copy_optional_model_failover_policy(value)

    @field_validator("messages")
    @classmethod
    def copy_messages(cls, value):
        return [session_transcript_input._copy_caller_input_message(message) for message in value]

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_request_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        copied = copy_durable_metadata(value)
        reject_session_display_metadata(copied)
        reserved_key = next(
            (
                key
                for key in (
                    *EXECUTION_DEADLINE_METADATA_KEYS,
                    MODEL_TARGET_PROJECTION_METADATA_KEY,
                    EXECUTION_PROFILE_METADATA_KEY,
                    TOOL_CAPABILITY_CEILING_METADATA_KEY,
                    PROMPT_ANATOMY_TRANSITION_METADATA_KEY,
                    FORK_EXECUTION_PROFILE_METADATA_KEY,
                    FORK_OVERLAY_METADATA_KEY,
                    FORK_LINEAGE_METADATA_KEY,
                    FORK_SIMULATED_TOOLS_METADATA_KEY,
                    RUN_LINEAGE_METADATA_KEY,
                    EVAL_TRIAL_METADATA_KEY,
                    ISOLATED_WORKSPACE_METADATA_KEY,
                    TASK_METADATA_KEY,
                    MODEL_SLOT_METADATA_KEY,
                    TOOL_CALL_PROPOSAL_METADATA_KEY,
                    TOOL_POLICY_DRY_RUN_METADATA_KEY,
                    TOOL_POLICY_REAUTHORIZATION_METADATA_KEY,
                    APPROVED_ARGUMENTS_REAUTHORIZATION_METADATA_KEY,
                    SESSION_SETTINGS_METADATA_KEY,
                    INBOX_ASK_METADATA_KEY,
                    KNOWLEDGE_MAINTENANCE_RUN_METADATA_KEY,
                )
                if key in copied
            ),
            None,
        )
        if reserved_key is not None:
            copied.clear()
            if reserved_key in EXECUTION_DEADLINE_METADATA_KEYS:
                authority_name = "execution-deadline authority"
            elif reserved_key == MODEL_TARGET_PROJECTION_METADATA_KEY:
                authority_name = "model-target authority"
            elif reserved_key == EXECUTION_PROFILE_METADATA_KEY:
                authority_name = "execution-profile authority"
            elif reserved_key == FORK_EXECUTION_PROFILE_METADATA_KEY:
                authority_name = "fork-profile authority"
            elif reserved_key == TOOL_CAPABILITY_CEILING_METADATA_KEY:
                authority_name = "tool-capability-ceiling authority"
            elif reserved_key == FORK_OVERLAY_METADATA_KEY:
                authority_name = "fork-overlay authority"
            elif reserved_key == FORK_LINEAGE_METADATA_KEY:
                authority_name = "fork-lineage authority"
            elif reserved_key == FORK_SIMULATED_TOOLS_METADATA_KEY:
                authority_name = "fork-simulation authority"
            elif reserved_key == RUN_LINEAGE_METADATA_KEY:
                authority_name = "run-lineage authority"
            elif reserved_key == EVAL_TRIAL_METADATA_KEY:
                authority_name = "eval-trial authority"
            elif reserved_key == ISOLATED_WORKSPACE_METADATA_KEY:
                authority_name = "isolated-workspace authority"
            elif reserved_key == TASK_METADATA_KEY:
                authority_name = "task authority"
            elif reserved_key == MODEL_SLOT_METADATA_KEY:
                authority_name = "model-slot authority"
            elif reserved_key == TOOL_CALL_PROPOSAL_METADATA_KEY:
                authority_name = "tool-call-proposal authority"
            elif reserved_key == TOOL_POLICY_DRY_RUN_METADATA_KEY:
                authority_name = "tool-policy dry-run authority"
            elif reserved_key == TOOL_POLICY_REAUTHORIZATION_METADATA_KEY:
                authority_name = "tool-policy reauthorization authority"
            elif reserved_key == APPROVED_ARGUMENTS_REAUTHORIZATION_METADATA_KEY:
                authority_name = "approved-arguments reauthorization authority"
            elif reserved_key == SESSION_SETTINGS_METADATA_KEY:
                authority_name = "session-settings authority"
            elif reserved_key == INBOX_ASK_METADATA_KEY:
                authority_name = "inbox-ask authority"
            elif reserved_key == KNOWLEDGE_MAINTENANCE_RUN_METADATA_KEY:
                authority_name = "knowledge-maintenance authority"
            else:
                authority_name = "prompt-transition authority"
            raise ValueError(f"metadata[{reserved_key!r}] is runtime-owned {authority_name}.")
        return copied

    @field_validator("labels", mode="before")
    @classmethod
    def copy_request_labels(cls, value) -> dict[str, str]:
        return copy_label_map(value, "labels", allow_reserved=False)

    @field_validator("structured_output")
    @classmethod
    def copy_structured_output(
        cls,
        value: StructuredOutputSpec | None,
    ) -> StructuredOutputSpec | None:
        return copy_structured_output_spec(value)

    @field_validator("tool_capability_ceiling", mode="before")
    @classmethod
    def copy_tool_capability_ceiling(
        cls,
        value: object,
    ) -> ToolCapabilityCeiling | None:
        return _copy_optional_tool_capability_ceiling(value)

    @field_validator("tool_grants", mode="before")
    @classmethod
    def copy_tool_grants(cls, value: object) -> tuple[TargetedToolGrant, ...]:
        return validate_targeted_tool_grants(value)

    @field_validator("budget_limits", mode="before")
    @classmethod
    def copy_budget_limits(cls, value) -> tuple[BudgetLimit, ...]:
        return copy_request_budget_limits(value)

    @field_validator("limits")
    @classmethod
    def copy_limits(cls, value: RunLimits) -> RunLimits:
        return copy_run_limits(value)

    @field_validator("tool_completion", mode="before")
    @classmethod
    def copy_tool_completion(cls, value: object) -> ToolCompletionPolicy | None:
        return copy_tool_completion_policy(value)

    @field_validator("loop_policies", mode="before")
    @classmethod
    def copy_loop_policies(cls, value) -> tuple[LoopPolicy, ...]:
        return validate_loop_policies(value, field_name="loop_policies")

    @field_validator("agent_name")
    @classmethod
    def validate_nonblank_agent_name(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("session_id")
    @classmethod
    def validate_optional_session_id(
        cls,
        value: str | None,
        info,
    ) -> str | None:
        if value is None:
            return None
        return session_record_rules._require_bounded_session_id(value, info.field_name)

    @field_validator(
        "parent_session_id",
        "causal_budget_id",
        "task_id",
        "task_worker_id",
        "environment_name",
    )
    @classmethod
    def validate_optional_nonblank_strings(
        cls,
        value: str | None,
        info,
    ) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, info.field_name)

    @model_validator(mode="after")
    def validate_task_worker_handoff(self) -> RunRequest:
        if self.task_worker_id is not None and self.task_id is None:
            raise ValueError("RunRequest.task_worker_id requires task_id.")
        if (self.task_worker_id is None) != (self.task_lease_expires_at is None):
            raise ValueError(
                "RunRequest.task_worker_id and task_lease_expires_at must be supplied together."
            )
        return self

    @field_validator("task_lease_expires_at")
    @classmethod
    def normalize_task_lease_expires_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return normalize_utc_datetime(value, "task_lease_expires_at")


def session_input_contract_evidence(
    request: RunRequest | ResumeRequest,
    *,
    message_start_index: int,
) -> str:
    """Return the canonical runtime-owned fresh-input contract for one request."""

    if type(request) not in {RunRequest, ResumeRequest}:
        raise TypeError("request must be an exact RunRequest or ResumeRequest.")
    return session_messages_input_contract_evidence(
        request.messages,
        message_start_index=message_start_index,
        redactions_applied=request._input_redactions_applied,
        structured_output_requested=request.structured_output is not None,
    )


# The start event of a resume admitted under an idempotency key; its id proves that the key
# was used. Pruning the event leaves a session operation under the same id.
KEYED_RESUME_EVENT_ID_PREFIX = "resume_"
# A custom event that was emitted with an idempotency key.
KEYED_EVENT_ID_PREFIX = "keyed_"


class ResumeRequest(BaseModel):
    """Continue a conversation; omitted loop controls inherit verified prior settings.

    Omitted ``max_steps``, ``limits``, ``retry_policy``, and ``structured_output``
    inherit from verified durable invocation settings, including when a provider
    fails before its first completion. Explicit values (including ``None``) still
    pass normal execution-profile admission. Missing matching evidence leaves
    request defaults subject to that admission. Session-scoped limits are not reset.
    Ordinary-turn ``tool_completion`` remains an explicit per-turn policy.

    ``expected_run_epoch`` makes the resume conditional: it is admitted only
    while ``Session.run_epoch`` still has that value, checked in the same
    durable admission that starts the run. Any run admitted after the caller
    read the session advances the epoch, so a caller that inspected a session
    and decided to continue it gets ``SessionRunFenced`` instead of a second
    turn when another process continued it first.

    ``execution_deadline`` gives the session a new execution deadline before it
    continues, for example after its own passed. It goes through the same
    admission check as a new run's (refused when already expired or longer
    than an enclosing ``execution_deadline_scope``) and then replaces the
    stored deadline for this and later runs. ``None`` keeps the stored one.
    """

    model_config = ConfigDict(
        extra="forbid",
        arbitrary_types_allowed=True,
        hide_input_in_errors=True,
    )

    session_id: str
    # A new execution deadline for the session, admitted before it continues. It
    # replaces the stored one, which ``None`` keeps.
    execution_deadline: ExecutionDeadline | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Restrictive optimistic guard: never resume a replacement incarnation.
    expected_session_instance_id: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    expected_run_epoch: StrictInt | None = Field(
        default=None, ge=0, le=MAX_DURABLE_JSON_INTEGER, exclude_if=lambda value: value is None
    )
    # Optional exact task lease owner for a receipt-backed task continuation.
    task_worker_id: str | None = None
    task_handoff_id: str | None = None
    messages: list[Message]
    target: ModelTarget | None = None
    failover: ModelFailoverPolicy | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # None preserves the durable maximum; an explicit subset narrows it permanently.
    tool_capability_ceiling: ToolCapabilityCeiling | None = None
    # Fresh grants apply only to the newly admitted ordinary interaction.
    tool_grants: tuple[TargetedToolGrant, ...] = ()
    profile_adoption: ExecutionProfileAdoptionIntent | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    max_steps: StrictInt | None = Field(default=DEFAULT_MAX_STEPS, ge=1, le=MAX_STEPS)
    limits: RunLimits = Field(default_factory=RunLimits)
    budget_limits: tuple[BudgetLimit, ...] = Field(default_factory=tuple)
    retry_policy: RetryPolicy | None = None
    structured_output: StructuredOutputSpec | None = None
    thinking: ThinkingConfig | None = None
    tool_completion: ToolCompletionPolicy | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Complete a single-call round from a designated successful none or idempotent tool.",
    )
    loop_policies: SkipJsonSchema[tuple[LoopPolicy, ...]] = Field(
        default_factory=tuple,
        exclude=True,
    )
    _runtime_transport_metadata_authority: object | None = PrivateAttr(default=None)
    _input_redactions_applied: bool = PrivateAttr(default=False)
    _renews_inherited_deadline: bool = PrivateAttr(default=False)
    # A runtime DeadlineOutcomeAdmission: request models name no implementation type.
    _observed_admission: Any = PrivateAttr(default=None)
    # The id of the interaction.started event this resume's admission writes.
    _start_event_id: str | None = PrivateAttr(default=None)
    # True only for internal takeover resumes carrying a synthetic placeholder message.
    _synthetic_takeover_input: bool = PrivateAttr(default=False)

    @field_validator("failover", mode="before")
    @classmethod
    def copy_failover(cls, value: object) -> ModelFailoverPolicy | None:
        return copy_optional_model_failover_policy(value)

    @field_validator("messages")
    @classmethod
    def copy_messages(cls, value):
        copied_messages = [
            session_transcript_input._copy_caller_input_message(message) for message in value
        ]
        if not copied_messages:
            raise ValueError("ResumeRequest messages cannot be empty.")
        return copied_messages

    @field_validator("expected_session_instance_id")
    @classmethod
    def validate_expected_session_instance_id(cls, value: str | None) -> str | None:
        return (
            None if value is None else require_clean_nonblank(value, "expected_session_instance_id")
        )

    @field_validator("task_worker_id", "task_handoff_id")
    @classmethod
    def validate_optional_task_worker_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, "task continuation authority")

    @model_validator(mode="after")
    def validate_task_handoff_authority(self) -> ResumeRequest:
        if self.task_handoff_id is not None and self.task_worker_id is None:
            raise ValueError("task_handoff_id requires task_worker_id.")
        return self

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_request_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        copied = copy_durable_metadata(value)
        reject_session_display_metadata(copied)
        if any(key in copied for key in EXECUTION_DEADLINE_METADATA_KEYS):
            raise ValueError("Session metadata contains runtime-owned deadline authority.")
        return copied

    @field_validator("structured_output")
    @classmethod
    def copy_structured_output(
        cls,
        value: StructuredOutputSpec | None,
    ) -> StructuredOutputSpec | None:
        return copy_structured_output_spec(value)

    @field_validator("tool_capability_ceiling", mode="before")
    @classmethod
    def copy_tool_capability_ceiling(
        cls,
        value: object,
    ) -> ToolCapabilityCeiling | None:
        return _copy_optional_tool_capability_ceiling(value)

    @field_validator("tool_grants", mode="before")
    @classmethod
    def copy_tool_grants(cls, value: object) -> tuple[TargetedToolGrant, ...]:
        return validate_targeted_tool_grants(value)

    @field_validator("profile_adoption", mode="before")
    @classmethod
    def copy_profile_adoption(
        cls,
        value: object,
    ) -> ExecutionProfileAdoptionIntent | None:
        if value is None:
            return None
        if isinstance(value, ExecutionProfileAdoptionIntent):
            return copy_execution_profile_adoption_intent(value)
        return ExecutionProfileAdoptionIntent.model_validate(value)

    @field_validator("budget_limits", mode="before")
    @classmethod
    def copy_budget_limits(cls, value) -> tuple[BudgetLimit, ...]:
        return copy_request_budget_limits(value)

    @field_validator("limits")
    @classmethod
    def copy_limits(cls, value: RunLimits) -> RunLimits:
        return copy_run_limits(value)

    @field_validator("tool_completion", mode="before")
    @classmethod
    def copy_tool_completion(cls, value: object) -> ToolCompletionPolicy | None:
        return copy_tool_completion_policy(value)

    @field_validator("loop_policies", mode="before")
    @classmethod
    def copy_loop_policies(cls, value) -> tuple[LoopPolicy, ...]:
        return validate_loop_policies(value, field_name="loop_policies")

    @field_validator("session_id")
    @classmethod
    def validate_optional_nonblank_strings(
        cls,
        value: str | None,
        info,
    ) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, info.field_name)


class CompactSessionRequest(BaseModel):
    """Request an explicit, application-owned compaction of durable session context."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    session_id: str
    idempotency_key: str = Field(max_length=256)
    expected_run_epoch: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    expected_transcript_cursor: StrictInt = Field(ge=0, le=MAX_DURABLE_JSON_INTEGER)
    reason: Literal["application_requested"] = "application_requested"
    instructions: str | None = Field(default=None, max_length=COMPACTION_INSTRUCTIONS_MAX_CHARS)
    limits: RunLimits = Field(default_factory=RunLimits)
    budget_limits: tuple[BudgetLimit, ...] = Field(default_factory=tuple)
    requested_by: ResolutionActor | None = None

    @field_validator("session_id", "idempotency_key")
    @classmethod
    def validate_required_strings(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("instructions")
    @classmethod
    def validate_optional_instructions(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_nonblank(value, "instructions")

    @field_validator("limits")
    @classmethod
    def copy_limits(cls, value: RunLimits) -> RunLimits:
        return copy_run_limits(value)

    @field_validator("budget_limits", mode="before")
    @classmethod
    def copy_budget_limits(cls, value) -> tuple[BudgetLimit, ...]:
        return copy_request_budget_limits(value)

    @field_validator("requested_by")
    @classmethod
    def copy_requested_by(cls, value: ResolutionActor | None) -> ResolutionActor | None:
        return copy_resolution_actor(value)

    @model_validator(mode="after")
    def validate_durable_text(self) -> CompactSessionRequest:
        require_durable_json_text(
            self.model_dump(mode="json", exclude={"requested_by"}),
            "CompactSessionRequest",
        )
        if self.requested_by is not None:
            require_durable_json_text(
                self.requested_by.model_dump(mode="json", exclude={"claims"}),
                "CompactSessionRequest.requested_by",
            )
        return self


class InterruptSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    session_id: str
    reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    requested_by: ResolutionActor | None = None

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_request_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return copy_durable_metadata(value)

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("reason")
    @classmethod
    def validate_optional_reason(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, info.field_name)

    @field_validator("requested_by")
    @classmethod
    def copy_requested_by(cls, value: ResolutionActor | None) -> ResolutionActor | None:
        return copy_resolution_actor(value)


class ForkSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    source_session_id: str
    session_id: str | None = None
    agent_name: str | None = None
    model: str | None = None
    environment_name: str | None = None
    # None inherits the source maximum; an explicit subset narrows it for the child.
    tool_capability_ceiling: ToolCapabilityCeiling | None = None
    transcript_cursor: StrictInt | None = Field(default=None, ge=0, le=MAX_DURABLE_JSON_INTEGER)
    copy_checkpoint: StrictBool = True
    system_prompt_policy: ForkSystemPromptPolicy = ForkSystemPromptPolicy.INHERIT_SOURCE
    execution_profile_selection: ForkExecutionProfileSelection = (
        ForkExecutionProfileSelection.INHERIT_PARENT
    )
    profile_adoption: ExecutionProfileAdoptionIntent | None = None
    expected_source: ForkSourceSnapshot | None = None
    initial_invocation: ResumeRequest | None = None
    initial_dispatch_id: str | None = None
    # Only an enrolled controller entrance may admit an overlay. An absent
    # overlay is omitted from the request identity so existing fork digests and
    # generated child ids are unchanged.
    overlay: ForkOverlay | None = Field(default=None, exclude_if=lambda value: value is None)
    # Absent keeps the shared-workspace behaviour and, like overlay, the identity.
    workspace: ForkWorkspaceIsolation | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    metadata: dict[str, Any] = Field(default_factory=dict)
    # Set by ``bind_inbox_ask``; never a field, so no caller can send it.
    _runtime_inbox_ask: object | None = PrivateAttr(default=None)
    # Set by ``bind_successor_seed``; its digest is in the request's metadata.
    _runtime_successor_seed: object | None = PrivateAttr(default=None)

    @field_validator("session_id")
    @classmethod
    def validate_optional_destination_session_id(
        cls,
        value: str | None,
        info,
    ) -> str | None:
        if value is None:
            return None
        return session_record_rules._require_bounded_session_id(value, info.field_name)

    @field_validator(
        "source_session_id",
        "agent_name",
        "model",
        "environment_name",
        "initial_dispatch_id",
    )
    @classmethod
    def validate_optional_nonblank_strings(
        cls,
        value: str | None,
        info,
    ) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, info.field_name)

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_request_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        copied = copy_durable_metadata(value)
        reject_session_display_metadata(copied)
        reserved_authority_kinds = {
            **dict.fromkeys(EXECUTION_DEADLINE_METADATA_KEYS, "execution-deadline authority"),
            MODEL_TARGET_PROJECTION_METADATA_KEY: "model-target authority",
            EXECUTION_PROFILE_METADATA_KEY: "execution-profile authority",
            TOOL_CAPABILITY_CEILING_METADATA_KEY: "tool-capability-ceiling authority",
            PROMPT_ANATOMY_TRANSITION_METADATA_KEY: "prompt-transition authority",
            FORK_EXECUTION_PROFILE_METADATA_KEY: "fork-profile authority",
            FORK_SOURCE_SNAPSHOT_METADATA_KEY: "fork-source authority",
            FORK_OVERLAY_METADATA_KEY: "fork-overlay authority",
            FORK_LINEAGE_METADATA_KEY: "fork-lineage authority",
            FORK_SIMULATED_TOOLS_METADATA_KEY: "fork-simulation authority",
            RUN_LINEAGE_METADATA_KEY: "run-lineage authority",
            EVAL_TRIAL_METADATA_KEY: "eval-trial authority",
            ISOLATED_WORKSPACE_METADATA_KEY: "isolated-workspace authority",
            TASK_METADATA_KEY: "task authority",
            MODEL_SLOT_METADATA_KEY: "model-slot authority",
            TOOL_CALL_PROPOSAL_METADATA_KEY: "tool-call-proposal authority",
            TOOL_POLICY_DRY_RUN_METADATA_KEY: "tool-policy dry-run authority",
            TOOL_POLICY_REAUTHORIZATION_METADATA_KEY: "tool-policy reauthorization authority",
            APPROVED_ARGUMENTS_REAUTHORIZATION_METADATA_KEY: (
                "approved-arguments reauthorization authority"
            ),
            SESSION_SETTINGS_METADATA_KEY: "session-settings authority",
            INBOX_ASK_METADATA_KEY: "inbox-ask authority",
            KNOWLEDGE_MAINTENANCE_RUN_METADATA_KEY: "knowledge-maintenance authority",
        }
        reserved_key = next(
            (key for key in reserved_authority_kinds if key in copied),
            None,
        )
        if reserved_key is not None:
            copied.clear()
            raise ValueError(
                f"metadata[{reserved_key!r}] is runtime-owned "
                f"{reserved_authority_kinds[reserved_key]}."
            )
        return copied

    @field_validator("tool_capability_ceiling", mode="before")
    @classmethod
    def copy_tool_capability_ceiling(
        cls,
        value: object,
    ) -> ToolCapabilityCeiling | None:
        return _copy_optional_tool_capability_ceiling(value)

    @field_validator("profile_adoption", mode="before")
    @classmethod
    def copy_profile_adoption(
        cls,
        value: object,
    ) -> ExecutionProfileAdoptionIntent | None:
        if value is None:
            return None
        if isinstance(value, ExecutionProfileAdoptionIntent):
            return copy_execution_profile_adoption_intent(value)
        return ExecutionProfileAdoptionIntent.model_validate(value)

    @field_validator("overlay", mode="before")
    @classmethod
    def copy_overlay(cls, value: object) -> ForkOverlay | None:
        return copy_fork_overlay(value)

    @field_validator("expected_source", mode="before")
    @classmethod
    def copy_expected_source(cls, value: object) -> ForkSourceSnapshot | None:
        if value is None:
            return None
        if isinstance(value, ForkSourceSnapshot):
            value = value.model_dump(mode="json")
        return ForkSourceSnapshot.model_validate(value)

    @field_validator("initial_invocation", mode="before")
    @classmethod
    def copy_initial_invocation(cls, value: object) -> ResumeRequest | None:
        if value is None:
            return None
        if isinstance(value, ResumeRequest):
            return copy_resume_request(value)
        return ResumeRequest.model_validate(value)

    @model_validator(mode="after")
    def validate_execution_profile_selection(self) -> ForkSessionRequest:
        if (
            self.expected_source is not None
            and self.expected_source.source_session_id != self.source_session_id
        ):
            raise ValueError("expected_source must identify source_session_id exactly.")
        if self.expected_source is not None and (
            self.transcript_cursor is not None or not self.copy_checkpoint
        ):
            raise ValueError(
                "An exact expected_source requires the complete transcript and checkpoint."
            )
        if self.initial_invocation is not None and (
            self.session_id is None or self.initial_invocation.session_id != self.session_id
        ):
            raise ValueError("initial_invocation requires an explicit matching child session_id.")
        if (self.initial_invocation is None) != (self.initial_dispatch_id is None):
            raise ValueError(
                "initial_invocation and initial_dispatch_id must be supplied together."
            )
        if self.initial_invocation is not None and self.expected_source is None:
            raise ValueError("initial_invocation requires an exact expected_source snapshot.")
        if self.initial_invocation is not None and self.workspace is not None:
            raise ValueError(
                "An isolated-workspace fork is continued with resume, not initial_invocation."
            )
        if self.initial_invocation is not None and (
            self.initial_invocation.task_worker_id is not None
            or self.initial_invocation.task_handoff_id is not None
        ):
            raise ValueError(
                "initial_invocation cannot contain task continuation authority because "
                "durable dispatch cannot reconstruct it."
            )
        if self.initial_invocation is not None and (
            self.initial_invocation.target is not None
            or self.initial_invocation.profile_adoption is not None
        ):
            raise ValueError(
                "Configure child profile adoption on the fork; initial_invocation cannot "
                "change the model target or adopt another profile."
            )
        if self.initial_invocation is not None and self.initial_invocation.loop_policies:
            raise ValueError(
                "initial_invocation cannot contain process-local loop_policies because "
                "durable dispatch cannot reconstruct them."
            )
        if (
            self.overlay is not None
            and self.overlay.tools
            and self.execution_profile_selection is ForkExecutionProfileSelection.INHERIT_PARENT
        ):
            raise ValueError(
                "Fork overlay tools change the child's tools and require "
                "execution_profile_selection='current_child' with profile_adoption."
            )
        if self.execution_profile_selection is ForkExecutionProfileSelection.INHERIT_PARENT:
            if self.profile_adoption is not None:
                raise ValueError("Parent-profile inheritance cannot include profile_adoption.")
            if (
                self.agent_name is not None
                or self.model is not None
                or self.environment_name is not None
            ):
                raise ValueError(
                    "Fork agent/model/environment overrides require execution_profile_selection="
                    "'current_child'."
                )
            if self.system_prompt_policy is ForkSystemPromptPolicy.CURRENT_AGENT:
                raise ValueError(
                    "The current agent system prompt requires execution_profile_selection="
                    "'current_child'."
                )
        elif self.profile_adoption is None:
            raise ValueError("Current-child profile selection requires profile_adoption.")
        return self


@dataclass(frozen=True, slots=True)
class _SessionCreateMaterial:
    agent_name: str
    provider_name: str
    model: str
    parent_session_id: str | None
    causal_budget_id: str
    runtime_name: str
    runtime_version: str | None
    runtime_build_provenance: RuntimeBuildProvenance
    environment_name: str | None

    @classmethod
    def from_request(
        cls,
        request: RunRequest,
        *,
        identity: SessionIdentity,
        session_id: str,
    ) -> _SessionCreateMaterial:
        return cls(
            agent_name=request.agent_name,
            provider_name=identity.provider_name,
            model=identity.model,
            parent_session_id=request.parent_session_id,
            causal_budget_id=request.causal_budget_id or request.task_id or session_id,
            runtime_name=identity.runtime_name,
            runtime_version=identity.runtime_version,
            runtime_build_provenance=identity.runtime_build_provenance,
            environment_name=request.environment_name,
        )

    @classmethod
    def from_session(cls, session: Session) -> _SessionCreateMaterial:
        return cls(
            agent_name=session.agent_name,
            provider_name=session.provider_name,
            model=session.model,
            parent_session_id=session.parent_session_id,
            causal_budget_id=session.causal_budget_id,
            runtime_name=session.runtime_name,
            runtime_version=session.runtime_version,
            runtime_build_provenance=session.runtime_build_provenance,
            environment_name=session.environment_name,
        )


def copy_run_request(request: RunRequest) -> RunRequest:
    if type(request) is not RunRequest:
        raise TypeError("Session creation requires a RunRequest.")
    messages = getattr(request, "messages", None)
    if type(messages) is not list:
        raise ValueError("RunRequest messages must be a list.")
    copied = RunRequest(
        agent_name=request.agent_name,
        title=validate_title(request.title),
        messages=[detach_message(message) for message in messages],
        session_id=request.session_id,
        execution_deadline=request.execution_deadline,
        parent_session_id=request.parent_session_id,
        causal_budget_id=request.causal_budget_id,
        task_id=request.task_id,
        task_worker_id=request.task_worker_id,
        task_lease_expires_at=request.task_lease_expires_at,
        failover=copy_optional_model_failover_policy(request.failover),
        target=(
            None
            if request.target is None
            else ModelTarget(
                provider_name=request.target.provider_name,
                model=request.target.model,
            )
        ),
        tool_capability_ceiling=_copy_optional_tool_capability_ceiling(
            request.tool_capability_ceiling
        ),
        tool_grants=validate_targeted_tool_grants(request.tool_grants),
        environment_name=request.environment_name,
        labels=copy_label_map(request.labels, "labels"),
        metadata=copy_durable_metadata(request.metadata),
        invocation_origin=copy_invocation_origin_claim(request.invocation_origin),
        budget_limits=copy_request_budget_limits(request.budget_limits),
        retry_policy=copy_retry_policy(request.retry_policy) if request.retry_policy else None,
        structured_output=copy_structured_output_spec(request.structured_output),
        tool_completion=copy_tool_completion_policy(request.tool_completion),
        loop_policies=validate_loop_policies(request.loop_policies, field_name="loop_policies"),
    )
    copied = copied.model_copy(
        update={
            "max_steps": request.max_steps,
            "limits": copy_run_limits(request.limits),
            "thinking": (
                None
                if request.thinking is None
                else ThinkingConfig(
                    enabled=request.thinking.enabled,
                    effort=request.thinking.effort,
                    max_tokens=request.thinking.max_tokens,
                    include_in_transcript=request.thinking.include_in_transcript,
                )
            ),
        }
    )
    copied_fields_set = set(copied.model_fields_set)
    for field_name in (
        "max_steps",
        "limits",
        "retry_policy",
        "thinking",
        "tool_completion",
        "execution_deadline",
    ):
        if field_name not in request.model_fields_set:
            copied_fields_set.discard(field_name)
    object.__setattr__(copied, "__pydantic_fields_set__", copied_fields_set)
    copied._runtime_generated_authority = request._runtime_generated_authority
    copied._runtime_event_base_deadline = request._runtime_event_base_deadline
    model_slot = request._runtime_model_slot
    copied._runtime_model_slot = (
        model_slot
        if type(model_slot) is _RuntimeModelSlot and model_slot.token is _RUNTIME_MODEL_SLOT_TOKEN
        else None
    )
    proposal = request._runtime_tool_call_proposal
    copied._runtime_tool_call_proposal = (
        proposal if is_runtime_tool_call_proposal_holder(proposal) else None
    )
    session_settings = request._runtime_session_settings
    copied._runtime_session_settings = (
        session_settings
        if type(session_settings) is _RuntimeSessionSettings
        and session_settings.token is _RUNTIME_SESSION_SETTINGS_TOKEN
        else None
    )
    maintenance = request._runtime_knowledge_maintenance
    copied._runtime_knowledge_maintenance = (
        maintenance if type(maintenance) is _RuntimeKnowledgeMaintenance else None
    )
    prepared_creation = request._runtime_work_attempt_creation
    copied._runtime_work_attempt_creation = (
        prepared_creation
        if type(prepared_creation) is _PreparedWorkAttemptCreation
        and prepared_creation.token is _PREPARED_WORK_ATTEMPT_CREATION_TOKEN
        else None
    )
    create_claim = request._runtime_session_create_claim
    copied._runtime_session_create_claim = (
        create_claim
        if type(create_claim) is _RuntimeSessionCreateClaim
        and create_claim.token is _RUNTIME_SESSION_CREATE_CLAIM_TOKEN
        else None
    )
    session_instance_authority = request._runtime_session_instance_authority
    copied._runtime_session_instance_authority = (
        session_instance_authority
        if type(session_instance_authority) is _RuntimeSessionInstanceAuthority
        and session_instance_authority.token is _RUNTIME_SESSION_INSTANCE_AUTHORITY_TOKEN
        and session_instance_authority.session_id == request.session_id
        else None
    )
    initial_transcript_authority = request._runtime_initial_transcript_authority
    copied._runtime_initial_transcript_authority = (
        initial_transcript_authority
        if type(initial_transcript_authority) is _RuntimeInitialTranscriptAuthority
        and initial_transcript_authority.token is _RUNTIME_INITIAL_TRANSCRIPT_AUTHORITY_TOKEN
        and initial_transcript_authority.session_id == request.session_id
        and initial_transcript_authority.source_messages == tuple(request.messages)
        else None
    )
    copied._input_redactions_applied = request._input_redactions_applied
    copied._verified_invocation_origin = (
        None
        if request._verified_invocation_origin is None
        else copy_invocation_origin(request._verified_invocation_origin)
    )
    copied._runtime_invocation_source = request._runtime_invocation_source
    copied._runtime_task_invocation = (
        None
        if request._runtime_task_invocation is None
        else TaskInvocationSnapshot(
            id=request._runtime_task_invocation.id,
            session_id=request._runtime_task_invocation.session_id,
            session_instance_id=request._runtime_task_invocation.session_instance_id,
            invocation=copy_task_invocation(request._runtime_task_invocation.invocation),
        )
    )
    prepared_authority = request._runtime_prepared_session_authority
    copied._runtime_prepared_session_authority = (
        prepared_authority
        if type(prepared_authority) is _RuntimePreparedSessionAuthority
        and prepared_authority.token is _RUNTIME_PREPARED_SESSION_AUTHORITY_TOKEN
        else None
    )
    return copied


def resume_for_later_content(request: ResumeRequest, admission: Any) -> ResumeRequest:
    """``request``, noting in the runtime's ``admission`` the run it is admitted as, if it is.

    It also replaces a deadline the session only inherited: the limit of the task handler
    its last turn started in. The caller's own limit is stored in its place in the admission
    itself, so a resume that isn't admitted changes nothing. A deadline set for the session
    holds.
    """

    copied = copy_resume_request(request)
    copied._renews_inherited_deadline = True
    copied._observed_admission = admission
    return copied


def copy_resume_request(request: ResumeRequest) -> ResumeRequest:
    if type(request) is not ResumeRequest:
        raise TypeError("Session resume requires a ResumeRequest.")
    messages = getattr(request, "messages", None)
    if type(messages) is not list:
        raise ValueError("ResumeRequest messages must be a list.")
    copied = ResumeRequest(
        session_id=request.session_id,
        execution_deadline=request.execution_deadline,
        expected_session_instance_id=request.expected_session_instance_id,
        expected_run_epoch=request.expected_run_epoch,
        task_worker_id=request.task_worker_id,
        task_handoff_id=request.task_handoff_id,
        failover=copy_optional_model_failover_policy(request.failover),
        messages=[detach_message(message) for message in messages],
        target=(
            None
            if request.target is None
            else ModelTarget(
                provider_name=request.target.provider_name,
                model=request.target.model,
            )
        ),
        tool_capability_ceiling=_copy_optional_tool_capability_ceiling(
            request.tool_capability_ceiling
        ),
        tool_grants=validate_targeted_tool_grants(request.tool_grants),
        profile_adoption=(
            None
            if request.profile_adoption is None
            else copy_execution_profile_adoption_intent(request.profile_adoption)
        ),
        metadata=copy_durable_metadata(request.metadata),
        budget_limits=copy_request_budget_limits(request.budget_limits),
        retry_policy=copy_retry_policy(request.retry_policy) if request.retry_policy else None,
        structured_output=copy_structured_output_spec(request.structured_output),
        tool_completion=copy_tool_completion_policy(request.tool_completion),
        loop_policies=validate_loop_policies(request.loop_policies, field_name="loop_policies"),
    )
    copied = copied.model_copy(
        update={
            "max_steps": request.max_steps,
            "limits": copy_run_limits(request.limits),
            "thinking": (
                None
                if request.thinking is None
                else ThinkingConfig(
                    enabled=request.thinking.enabled,
                    effort=request.thinking.effort,
                    max_tokens=request.thinking.max_tokens,
                    include_in_transcript=request.thinking.include_in_transcript,
                )
            ),
        }
    )
    copied_fields_set = set(copied.model_fields_set)
    for field_name in (
        "max_steps",
        "limits",
        "thinking",
        "retry_policy",
        "tool_completion",
        "structured_output",
        "expected_session_instance_id",
        "expected_run_epoch",
        "execution_deadline",
    ):
        if field_name not in request.model_fields_set:
            copied_fields_set.discard(field_name)
    object.__setattr__(copied, "__pydantic_fields_set__", copied_fields_set)
    authority = request._runtime_transport_metadata_authority
    if (
        type(authority) is _RuntimeResumeTransportMetadataAuthority
        and authority.token is _RUNTIME_RESUME_TRANSPORT_METADATA_TOKEN
    ):
        copied._runtime_transport_metadata_authority = authority
    copied._input_redactions_applied = request._input_redactions_applied
    copied._renews_inherited_deadline = request._renews_inherited_deadline
    copied._observed_admission = request._observed_admission
    copied._start_event_id = request._start_event_id
    copied._synthetic_takeover_input = request._synthetic_takeover_input
    return copied


def copy_compact_session_request(request: CompactSessionRequest) -> CompactSessionRequest:
    if type(request) is not CompactSessionRequest:
        raise TypeError("Session compaction requires a CompactSessionRequest.")
    return CompactSessionRequest(
        session_id=request.session_id,
        idempotency_key=request.idempotency_key,
        expected_run_epoch=request.expected_run_epoch,
        expected_transcript_cursor=request.expected_transcript_cursor,
        reason=request.reason,
        instructions=request.instructions,
        limits=copy_run_limits(request.limits),
        budget_limits=copy_request_budget_limits(request.budget_limits),
        requested_by=copy_resolution_actor(request.requested_by),
    )


def copy_interrupt_session_request(request: InterruptSessionRequest) -> InterruptSessionRequest:
    if type(request) is not InterruptSessionRequest:
        raise TypeError("Session interruption requires an InterruptSessionRequest.")
    return InterruptSessionRequest(
        session_id=request.session_id,
        reason=request.reason,
        metadata=copy_durable_metadata(request.metadata),
        requested_by=copy_resolution_actor(request.requested_by),
    )


def copy_fork_session_request(request: ForkSessionRequest) -> ForkSessionRequest:
    if type(request) is not ForkSessionRequest:
        raise TypeError("Session fork requires a ForkSessionRequest.")
    copied = ForkSessionRequest(
        source_session_id=request.source_session_id,
        session_id=request.session_id,
        agent_name=request.agent_name,
        model=request.model,
        environment_name=request.environment_name,
        tool_capability_ceiling=_copy_optional_tool_capability_ceiling(
            request.tool_capability_ceiling
        ),
        transcript_cursor=request.transcript_cursor,
        copy_checkpoint=request.copy_checkpoint,
        system_prompt_policy=request.system_prompt_policy,
        execution_profile_selection=request.execution_profile_selection,
        profile_adoption=(
            None
            if request.profile_adoption is None
            else copy_execution_profile_adoption_intent(request.profile_adoption)
        ),
        expected_source=(
            None
            if request.expected_source is None
            else ForkSourceSnapshot.model_validate(request.expected_source.model_dump(mode="json"))
        ),
        initial_invocation=(
            None
            if request.initial_invocation is None
            else copy_resume_request(request.initial_invocation)
        ),
        initial_dispatch_id=request.initial_dispatch_id,
        overlay=copy_fork_overlay(request.overlay),
        workspace=(
            None
            if request.workspace is None
            else ForkWorkspaceIsolation.model_validate(request.workspace.model_dump())
        ),
        metadata=copy_durable_metadata(request.metadata),
    )
    copied._runtime_inbox_ask = request._runtime_inbox_ask
    copied._runtime_successor_seed = request._runtime_successor_seed
    return copied


_PREPARED_WORK_ATTEMPT_CREATION_TOKEN = object()


@dataclass(frozen=True, slots=True)
class _PreparedWorkAttemptCreation:
    """Permission to finish exactly one already-admitted metadata creation.

    This capability is not serialized and never authorizes execution. Recovery
    must reconstruct it from the acknowledged durable preparation each time.
    """

    request_sha256: str
    token: object = dataclass_field(repr=False)

    def __deepcopy__(self, memo: dict[int, Any]) -> _PreparedWorkAttemptCreation:
        return self


def _run_request_invocation_lifecycle_authority_sha256(request: RunRequest) -> str:
    """Hash authenticated private create authority omitted from model serialization."""

    copied = copy_run_request(request)
    create_claim = copied._runtime_session_create_claim
    create_claim_material: dict[str, Any] | None = None
    if type(create_claim) is _RuntimeSessionCreateClaim and (
        create_claim.token is _RUNTIME_SESSION_CREATE_CLAIM_TOKEN
    ):
        expected = create_claim.expected_session_material
        create_claim_material = {
            "claim_id": create_claim.claim_id,
            "session_id": create_claim.session_id,
            "interaction_id": create_claim.interaction_id,
            "messages_sha256": create_claim.messages_sha256,
            "request_sha256": create_claim.request_sha256,
            "expected_session_material": (
                None
                if expected is None
                else {
                    "agent_name": expected.agent_name,
                    "provider_name": expected.provider_name,
                    "model": expected.model,
                    "parent_session_id": expected.parent_session_id,
                    "causal_budget_id": expected.causal_budget_id,
                    "runtime_name": expected.runtime_name,
                    "runtime_version": expected.runtime_version,
                    "environment_name": expected.environment_name,
                }
            ),
        }
    instance = copied._runtime_session_instance_authority
    instance_material = (
        None
        if type(instance) is not _RuntimeSessionInstanceAuthority
        or instance.token is not _RUNTIME_SESSION_INSTANCE_AUTHORITY_TOKEN
        else {
            "session_id": instance.session_id,
            "session_instance_id": instance.session_instance_id,
        }
    )
    transcript = copied._runtime_initial_transcript_authority
    transcript_material = (
        None
        if type(transcript) is not _RuntimeInitialTranscriptAuthority
        or transcript.token is not _RUNTIME_INITIAL_TRANSCRIPT_AUTHORITY_TOKEN
        else {
            "session_id": transcript.session_id,
            "interaction_id": transcript.interaction_id,
            "source_messages": [
                item.model_dump(mode="json") for item in transcript.source_messages
            ],
            "initial_transcript_messages": [
                item.model_dump(mode="json") for item in transcript.initial_transcript_messages
            ],
        }
    )
    prepared = runtime_prepared_session_authority(copied)
    prepared_material = (
        None
        if prepared is None
        else {
            "session_id": prepared.session_id,
            "queue_task_id": prepared.queue_task_id,
            "dispatch_operation_id": prepared.dispatch_operation_id,
            "terminal_event_id": prepared.terminal_event_id,
            "interaction_id": prepared.interaction_id,
            "interaction_started_event_id": prepared.interaction_started_event_id,
            "idempotency_key": prepared.idempotency_key,
            "submission_sha256": prepared.submission_sha256,
        }
    )
    material = {
        "runtime_generated_authority": [
            list(item) for item in sorted(copied._runtime_generated_authority)
        ],
        "session_create_claim": create_claim_material,
        "session_instance_authority": instance_material,
        "initial_transcript_authority": transcript_material,
        "input_redactions_applied": copied._input_redactions_applied,
        "verified_invocation_origin": (
            None
            if copied._verified_invocation_origin is None
            else copied._verified_invocation_origin.model_dump(mode="json")
        ),
        "runtime_invocation_source": (
            None
            if copied._runtime_invocation_source is None
            else copied._runtime_invocation_source.value
        ),
        "task_invocation": (
            None
            if copied._runtime_task_invocation is None
            else copied._runtime_task_invocation.model_dump(mode="json")
        ),
        "prepared_session_authority": prepared_material,
    }
    return sha256(
        canonical_durable_json_bytes(material, "run request lifecycle authority")
    ).hexdigest()


def run_request_with_prepared_session_authority(
    request: RunRequest,
    *,
    session_id: str,
    queue_task_id: str,
    dispatch_operation_id: str,
    terminal_event_id: str,
    interaction_id: str,
    interaction_started_event_id: str,
    idempotency_key: str,
    submission_sha256: str,
    provider_name: str,
    model: str,
    policy_evidence: bytes | None,
) -> RunRequest:
    """Bind a validated claimed queue operation to one pre-created child session."""

    copied = copy_run_request(request)
    if copied.session_id != session_id:
        raise ValueError("Prepared session authority conflicts with the run request.")
    copied._runtime_prepared_session_authority = _RuntimePreparedSessionAuthority(
        token=_RUNTIME_PREPARED_SESSION_AUTHORITY_TOKEN,
        session_id=session_id,
        queue_task_id=queue_task_id,
        dispatch_operation_id=dispatch_operation_id,
        terminal_event_id=terminal_event_id,
        interaction_id=interaction_id,
        interaction_started_event_id=interaction_started_event_id,
        idempotency_key=idempotency_key,
        submission_sha256=submission_sha256,
        provider_name=provider_name,
        model=model,
        policy_evidence=policy_evidence,
    )
    return copied


def runtime_prepared_session_authority(
    request: RunRequest,
) -> _RuntimePreparedSessionAuthority | None:
    """Return authenticated prepared-session authority, clearing malformed copies."""

    if type(request) is not RunRequest:
        raise TypeError("Prepared session authority requires a RunRequest.")
    authority = request._runtime_prepared_session_authority
    if authority is None:
        return None
    if (
        type(authority) is not _RuntimePreparedSessionAuthority
        or authority.token is not _RUNTIME_PREPARED_SESSION_AUTHORITY_TOKEN
        or authority.session_id != request.session_id
    ):
        request._runtime_prepared_session_authority = None
        return None
    return authority


def run_request_with_runtime_generated_authority(
    request: RunRequest,
    *field_names: str,
) -> RunRequest:
    """Attest exact run authority selected by a trusted runtime boundary."""

    if type(request) is not RunRequest:
        raise TypeError("Runtime authority requires a RunRequest.")
    authority = set(request._runtime_generated_authority)
    for field_name in field_names:
        if field_name not in {
            "session_id",
            "task_id",
            "parent_session_id",
            "causal_budget_id",
        }:
            raise ValueError("Unsupported runtime-generated run authority field.")
        value = getattr(request, field_name)
        if type(value) is not str or not value.strip():
            raise ValueError(
                f"RunRequest.{field_name} must be a non-empty string before attestation."
            )
        authority.add((field_name, value))
    copied = copy_run_request(request)
    copied._runtime_generated_authority = frozenset(authority)
    return copied


def run_request_authority_is_runtime_generated(
    request: RunRequest,
    *,
    field_name: str,
    value: str,
) -> bool:
    """Return positive in-process provenance for exact generated run authority."""

    return (
        type(request) is RunRequest
        and type(field_name) is str
        and type(value) is str
        and getattr(request, field_name, None) == value
        and (field_name, value) in request._runtime_generated_authority
    )


def run_request_with_runtime_invocation(
    request: RunRequest,
    *,
    source: SessionExecutionSource,
    verified_origin: InvocationOrigin | None = None,
) -> RunRequest:
    """Attach invocation authority minted by a trusted Cayu runtime boundary."""

    if type(request) is not RunRequest:
        raise TypeError("Runtime invocation authority requires a RunRequest.")
    if type(source) is not SessionExecutionSource:
        raise TypeError("source must be a SessionExecutionSource.")
    if verified_origin is not None:
        verified_origin = copy_invocation_origin(verified_origin)
        if verified_origin.trust is not InvocationOriginTrust.SERVER_VERIFIED:
            raise ValueError("Runtime-verified origins must use server_verified trust.")
        if request.invocation_origin is not None:
            raise ValueError("A verified invocation cannot also carry a host origin claim.")
        if source is not SessionExecutionSource.HTTP_RUN:
            raise ValueError("Server-verified invocation origins require an HTTP run source.")
    copied = copy_run_request(request)
    copied._runtime_invocation_source = source
    copied._verified_invocation_origin = verified_origin
    return copied


def run_request_with_task_invocation(
    request: RunRequest,
    task_invocation: TaskInvocationSnapshot,
) -> RunRequest:
    """Bind trusted durable task provenance to a session-creation request."""

    if type(request) is not RunRequest:
        raise TypeError("Task invocation authority requires a RunRequest.")
    if request.task_id is None:
        raise ValueError("Task invocation authority requires RunRequest.task_id.")
    if type(task_invocation) is not TaskInvocationSnapshot:
        raise TypeError("Task invocation authority requires a TaskInvocationSnapshot.")
    if task_invocation.id != request.task_id:
        raise ValueError("Task invocation identity conflicts with RunRequest.task_id.")
    if task_invocation.session_id is not None and task_invocation.session_id != request.session_id:
        raise ValueError("Task session identity conflicts with RunRequest.session_id.")
    if request.invocation_origin is not None or request._verified_invocation_origin is not None:
        raise ValueError("Task-backed sessions must inherit their task origin.")
    copied = copy_run_request(request)
    copied._runtime_task_invocation = TaskInvocationSnapshot(
        id=task_invocation.id,
        session_id=task_invocation.session_id,
        session_instance_id=task_invocation.session_instance_id,
        invocation=copy_task_invocation(task_invocation.invocation),
    )
    if copied._runtime_invocation_source is None:
        copied._runtime_invocation_source = SessionExecutionSource.TASK
    return copied


def run_request_with_runtime_session_instance_authority(
    request: RunRequest,
    *,
    session_instance_id: str,
) -> RunRequest:
    """Bind one trusted pre-create session incarnation to an internal request."""

    if type(request) is not RunRequest:
        raise TypeError("Runtime session-instance authority requires a RunRequest.")
    session_id = request.session_id
    if type(session_id) is not str:
        raise ValueError("Runtime session-instance authority requires a session_id.")
    session_instance_id = SessionInvocationBinding.validate_session_instance_id(session_instance_id)
    current = request._runtime_session_instance_authority
    if current is not None and (
        type(current) is not _RuntimeSessionInstanceAuthority
        or current.token is not _RUNTIME_SESSION_INSTANCE_AUTHORITY_TOKEN
        or current.session_id != session_id
        or current.session_instance_id != session_instance_id
    ):
        raise ValueError("Runtime session-instance authority conflicts with the request.")
    copied = copy_run_request(request)
    copied._runtime_session_instance_authority = _RuntimeSessionInstanceAuthority(
        session_id=session_id,
        session_instance_id=session_instance_id,
    )
    return copied


def _authenticated_session_instance_id_for_run_request(
    request: RunRequest,
    *,
    session_id: str,
) -> str | None:
    """Return positive runtime-owned incarnation authority without minting one."""

    if type(request) is not RunRequest:
        raise TypeError("Session instance authority inspection requires a RunRequest.")
    if request._runtime_session_instance_authority is None:
        return None
    return session_instance_id_for_run_request(request, session_id=session_id)


def session_instance_id_for_run_request(
    request: RunRequest,
    *,
    session_id: str,
) -> str:
    """Mint one store-owned incarnation for a newly created session."""

    if type(request) is not RunRequest:
        raise TypeError("Session instance derivation requires a RunRequest.")
    session_id = session_record_rules._require_bounded_session_id(session_id, "session_id")
    task_invocation = request._runtime_task_invocation
    authority = request._runtime_session_instance_authority
    if authority is not None:
        if (
            type(authority) is not _RuntimeSessionInstanceAuthority
            or authority.token is not _RUNTIME_SESSION_INSTANCE_AUTHORITY_TOKEN
            or authority.session_id != session_id
        ):
            raise ValueError("Runtime session-instance authority conflicts with the request.")
        if task_invocation is not None and (
            task_invocation.session_id not in {None, session_id}
            or task_invocation.session_instance_id not in {None, authority.session_instance_id}
        ):
            raise ValueError("Task session-instance authority conflicts with session creation.")
        return authority.session_instance_id
    if task_invocation is not None and task_invocation.session_instance_id is not None:
        raise ValueError(
            "A task already bound to a session instance cannot create that session again."
        )
    return str(uuid4())


_RUNTIME_RESUME_TRANSPORT_METADATA_KEYS = frozenset({"traceparent", "tracestate"})


def run_request_with_runtime_initial_transcript_authority(
    request: RunRequest,
    *,
    interaction_id: str,
    initial_transcript_messages: list[Message],
) -> RunRequest:
    """Bind the exact runtime-rendered initial transcript to session creation."""

    if type(request) is not RunRequest:
        raise TypeError("Runtime initial transcript authority requires a RunRequest.")
    session_id = request.session_id
    if type(session_id) is not str:
        raise ValueError("Runtime initial transcript authority requires a session_id.")
    interaction_id = require_clean_nonblank(interaction_id, "interaction_id")
    initial = copy_transcript_messages(initial_transcript_messages)
    source = copy_transcript_messages(request.messages)
    DeferredInteractionInput(
        interaction_id=interaction_id,
        source_messages=source,
        initial_transcript_messages=initial,
    )
    current = request._runtime_initial_transcript_authority
    if current is not None and (
        type(current) is not _RuntimeInitialTranscriptAuthority
        or current.token is not _RUNTIME_INITIAL_TRANSCRIPT_AUTHORITY_TOKEN
        or current.session_id != session_id
        or current.interaction_id != interaction_id
        or current.source_messages != tuple(source)
        or current.initial_transcript_messages != tuple(initial)
    ):
        raise ValueError("Runtime initial transcript authority conflicts with the request.")
    copied = copy_run_request(request)
    copied._runtime_initial_transcript_authority = _RuntimeInitialTranscriptAuthority(
        session_id=session_id,
        interaction_id=interaction_id,
        source_messages=source,
        initial_transcript_messages=initial,
    )
    return copied


def deferred_interaction_input_for_run_request(
    request: RunRequest,
    *,
    session_id: str,
    interaction_id: str,
    source_messages: list[Message],
) -> DeferredInteractionInput:
    """Resolve an authenticated full initial projection or source-only fallback."""

    if type(request) is not RunRequest:
        raise TypeError("Deferred interaction input requires a RunRequest.")
    source = copy_transcript_messages(source_messages)
    authority = request._runtime_initial_transcript_authority
    if authority is None:
        return DeferredInteractionInput(
            interaction_id=interaction_id,
            source_messages=source,
        )
    if (
        type(authority) is not _RuntimeInitialTranscriptAuthority
        or authority.token is not _RUNTIME_INITIAL_TRANSCRIPT_AUTHORITY_TOKEN
        or authority.session_id != session_id
        or authority.interaction_id != interaction_id
        or authority.source_messages != tuple(source)
    ):
        raise ValueError("Runtime initial transcript authority conflicts with session creation.")
    return DeferredInteractionInput(
        interaction_id=interaction_id,
        source_messages=source,
        initial_transcript_messages=list(authority.initial_transcript_messages),
    )


def _with_runtime_resume_transport_metadata(
    request: ResumeRequest,
    metadata: dict[str, Any],
) -> ResumeRequest:
    """Detach and attest exact server-owned tracing metadata as transport-only input."""

    copied = copy_resume_request(request)
    owned_metadata = copy_durable_metadata(metadata, "transport_metadata")
    if not owned_metadata:
        copied._runtime_transport_metadata_authority = None
        return copied
    if any(key not in _RUNTIME_RESUME_TRANSPORT_METADATA_KEYS for key in owned_metadata):
        raise ValueError("Runtime resume transport metadata contains an unsupported field.")
    values: list[tuple[str, str]] = []
    semantic_metadata = copy_durable_metadata(copied.metadata)
    for key in sorted(owned_metadata):
        value = owned_metadata[key]
        if type(value) is not str or semantic_metadata.get(key) != value:
            raise ValueError("Runtime resume transport metadata does not match the request.")
        values.append((key, value))
        semantic_metadata.pop(key)
    copied = copied.model_copy(update={"metadata": semantic_metadata})
    copied._runtime_transport_metadata_authority = _RuntimeResumeTransportMetadataAuthority(
        token=_RUNTIME_RESUME_TRANSPORT_METADATA_TOKEN,
        values=tuple(values),
    )
    return copied


def _runtime_resume_transport_metadata(request: ResumeRequest) -> dict[str, str]:
    """Return an owned transport-only trace context from runtime-attested authority."""

    if type(request) is not ResumeRequest:
        raise TypeError("Runtime resume transport metadata requires a ResumeRequest.")
    authority = request._runtime_transport_metadata_authority
    if (
        type(authority) is not _RuntimeResumeTransportMetadataAuthority
        or authority.token is not _RUNTIME_RESUME_TRANSPORT_METADATA_TOKEN
    ):
        return {}
    return dict(authority.values)


def _fork_initial_invocation_request_sha256(request: ResumeRequest) -> str:
    """Hash one exact, already-prepared first invocation for a session fork."""

    copied = copy_resume_request(request)
    return sha256(
        canonical_durable_json_bytes(
            copied.model_dump(mode="json", warnings=False),
            "fork_initial_invocation",
        )
    ).hexdigest()


def with_event_base_deadline(request: RunRequest) -> RunRequest:
    """Capture the independent run bound before the event tightens it."""
    from cayu.deadlines import independent_event_deadline

    copied = request.model_copy()
    copied._runtime_event_base_deadline = independent_event_deadline(
        request.execution_deadline, explicit="execution_deadline" in request.model_fields_set
    )
    return copied
