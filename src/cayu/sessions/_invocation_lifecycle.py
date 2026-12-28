"""Invocation command contracts and validation of transaction-owned lifecycle evidence.

Live invocation context, cleanup admission and async command dispatch remain runtime-owned.
These components use session values and preserve the native stores' atomic boundaries.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from enum import StrEnum
from hashlib import sha256
from typing import Annotated, Any, Literal, TypeAlias, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    StrictBool,
    StrictInt,
    TypeAdapter,
    field_validator,
    model_validator,
)

from cayu._validation import (
    DurableValueError,
    canonical_bounded_durable_json_bytes,
    canonical_durable_json_bytes,
    copy_durable_json_object,
    inspect_bounded_durable_json,
    require_durable_clean_nonblank,
)
from cayu.build_provenance import (
    RuntimeBuildProvenance,
    copy_runtime_build_provenance,
    legacy_runtime_build_provenance,
    runtime_build_provenance_identity,
)
from cayu.events import (
    Event,
    EventType,
    copy_event,
    event_envelope_authority_is_runtime_generated,
)
from cayu.execution_profiles import (
    ExecutionProfileComponentClass,
    ExecutionProfileDecision,
    ExecutionProfileDecisionKind,
    ExecutionProfileIdentity,
    ExecutionProfileRejectionResult,
    changed_execution_profile_components,
    direct_tool_capability_ceiling_component,
    execution_profile_changes_authority,
    execution_profile_provider_target_component,
    execution_profile_runtime_component,
)
from cayu.messages import Message, detach_message
from cayu.sessions._checkpoint_mutations import (
    RuntimePublicationMutation,
    apply_runtime_publication_checkpoint_mutation,
)
from cayu.sessions._deadline_replacement import (
    ExecutionDeadlineAdmission,
    copy_optional_execution_deadline_admission,
    execution_deadline_metadata_snapshot,
)
from cayu.sessions._durable_operation_ownership import DurableOperationOwnership
from cayu.sessions._execution_profile_checkpoint import (
    ActiveInvocationExecutionProfile,
    active_invocation_execution_profile_from_checkpoint,
    execution_profile_baseline_from_session_metadata,
    execution_profile_from_session_metadata,
)
from cayu.sessions._execution_profile_rules import SessionModelTransition
from cayu.sessions._interaction_transitions import (
    InteractionTransitionResult,
    InteractionTransitionSpec,
)
from cayu.sessions._invocation_configuration import InvocationConfiguration
from cayu.sessions._invocation_terminal_decision import (
    InvocationTerminalOutcome,
    invocation_terminal_decision_from_checkpoint,
    invocation_terminal_decision_matches_recovery_profile,
    settled_invocation_terminal_decision_from_checkpoint,
)
from cayu.sessions._run_identity import validated_run_lineage_metadata
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.checkpoints import (
    ACTIVE_INVOCATION_EXECUTION_PROFILE_CHECKPOINT_KEY,
    CHECKPOINT_SCHEMA_VERSION_KEY,
    INVOCATION_CONFIGURATION_CHECKPOINT_KEY,
    INVOCATION_LIFECYCLE_RECEIPT_CHECKPOINT_KEY,
    INVOCATION_LIFECYCLE_RECEIPT_LEDGER_RECORD_TYPE,
    INVOCATION_LIFECYCLE_RECEIPT_LEDGER_SCHEMA_VERSION,
    INVOCATION_TERMINAL_DECISION_CHECKPOINT_KEY,
    SETTLED_INVOCATION_TERMINAL_DECISION_CHECKPOINT_KEY,
)
from cayu.sessions.invocation import SessionInvocationBinding
from cayu.sessions.invocation_release import InvocationReleaseEvidence
from cayu.sessions.records import (
    Session,
    SessionIdentity,
    SessionRuntimeIdentity,
    SessionStatus,
    copy_session,
    copy_session_identity,
    copy_session_runtime_identity,
    session_user_metadata,
)
from cayu.sessions.requests import (
    RunRequest,
    _authenticated_session_instance_id_for_run_request,
    _run_request_invocation_lifecycle_authority_sha256,
    copy_run_request,
    runtime_prepared_session_authority,
)
from cayu.tools.discovery import (
    ToolDiscoveryViewInitialization,
)
from cayu.tools.exposure import (
    ToolCapabilityCeiling,
    copy_tool_capability_ceiling,
    tool_capability_ceiling_from_session_metadata,
)

INVOCATION_LIFECYCLE_COMMAND_VERSION = 1


INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_ITEMS = 128


INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_BYTES = 8 * 1024 * 1024


_INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_NODES = 131_072


_INVOCATION_LIFECYCLE_RECEIPT_RECORD_TYPE = "cayu.invocation-lifecycle-command-receipt"


_INVOCATION_LIFECYCLE_RECEIPT_SCHEMA_VERSION = 1


_RELEASE_CLEANUP_AUTHORITY_TOKEN = object()


_RELEASE_STORE_AUTHORITY_TOKEN = object()


class InvocationLifecycleCommandKind(StrEnum):
    """Closed command family understood by lifecycle command version 1."""

    CREATE = "create"
    ADMIT = "admit"
    REBIND = "rebind"
    REJECT = "reject"
    SETTLE = "settle"
    RELEASE = "release"


class InvocationLifecycleCommandConflict(ValueError):
    """A stable lifecycle command identity names different authority."""


def _validate_invocation_binding(binding: Any) -> None:
    for field_name in (
        "session_id",
        "interaction_id",
        "agent_name",
        "provider_name",
        "model",
        "runtime_name",
    ):
        object.__setattr__(
            binding,
            field_name,
            require_durable_clean_nonblank(getattr(binding, field_name), field_name),
        )
    object.__setattr__(
        binding,
        "session_instance_id",
        SessionInvocationBinding.validate_session_instance_id(binding.session_instance_id),
    )
    run_epoch = binding.run_epoch
    if type(run_epoch) is not int or run_epoch < 1:
        raise ValueError("run_epoch must be a positive integer.")
    for field_name in ("runtime_version", "environment_name"):
        value = getattr(binding, field_name)
        if value is not None:
            object.__setattr__(
                binding,
                field_name,
                require_durable_clean_nonblank(value, field_name),
            )
    provenance = binding.runtime_build_provenance
    object.__setattr__(
        binding,
        "runtime_build_provenance",
        copy_runtime_build_provenance(provenance),
    )


@dataclass(frozen=True, slots=True)
class PreparedInvocationBinding:
    """A store target fixed before one invocation is durably admitted."""

    session_id: str
    session_instance_id: str
    interaction_id: str
    run_epoch: int
    agent_name: str
    provider_name: str
    model: str
    runtime_name: str
    runtime_version: str | None
    environment_name: str | None
    runtime_build_provenance: RuntimeBuildProvenance = dataclass_field(
        default_factory=legacy_runtime_build_provenance
    )

    def __post_init__(self) -> None:
        _validate_invocation_binding(self)


@dataclass(frozen=True, slots=True)
class AdmittedInvocationBinding:
    """Immutable durable authority projected from an admitted session."""

    session_id: str
    session_instance_id: str
    interaction_id: str
    run_epoch: int
    agent_name: str
    provider_name: str
    model: str
    runtime_name: str
    runtime_version: str | None
    environment_name: str | None
    runtime_build_provenance: RuntimeBuildProvenance = dataclass_field(
        default_factory=legacy_runtime_build_provenance
    )

    def __post_init__(self) -> None:
        _validate_invocation_binding(self)


InvocationBinding: TypeAlias = PreparedInvocationBinding | AdmittedInvocationBinding


class InvocationCheckpointPatch(BaseModel):
    """A bounded root-level CAS patch that cannot address invocation authority."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    mutation: RuntimePublicationMutation = Field(default_factory=RuntimePublicationMutation)

    @field_validator("mutation", mode="before")
    @classmethod
    def copy_mutation(cls, value: object) -> RuntimePublicationMutation:
        if isinstance(value, InvocationCheckpointPatch):
            value = value.mutation
        if isinstance(value, RuntimePublicationMutation):
            value = value.model_dump(mode="python")
        return RuntimePublicationMutation.model_validate(value)

    @model_validator(mode="after")
    def reject_authority_operations(self) -> InvocationCheckpointPatch:
        if any(
            operation.key
            in {
                CHECKPOINT_SCHEMA_VERSION_KEY,
                ACTIVE_INVOCATION_EXECUTION_PROFILE_CHECKPOINT_KEY,
                INVOCATION_CONFIGURATION_CHECKPOINT_KEY,
                INVOCATION_LIFECYCLE_RECEIPT_CHECKPOINT_KEY,
                INVOCATION_TERMINAL_DECISION_CHECKPOINT_KEY,
                SETTLED_INVOCATION_TERMINAL_DECISION_CHECKPOINT_KEY,
            }
            for operation in self.mutation.operations
        ):
            raise ValueError("Invocation checkpoint patches cannot mutate lifecycle authority.")
        return self


class _InvocationCommandModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )

    schema_version: Literal[1] = INVOCATION_LIFECYCLE_COMMAND_VERSION
    session_id: str
    expected_session_instance_id: str

    @field_validator("session_id")
    @classmethod
    def validate_identity(cls, value: str, info) -> str:
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("expected_session_instance_id")
    @classmethod
    def validate_session_instance_id(cls, value: str) -> str:
        return SessionInvocationBinding.validate_session_instance_id(value)


class CreateInvocationCommand(_InvocationCommandModel):
    kind: Literal[InvocationLifecycleCommandKind.CREATE] = InvocationLifecycleCommandKind.CREATE
    request: RunRequest
    identity: SessionIdentity
    active_profile: ActiveInvocationExecutionProfile
    interaction_started_event: Event
    interaction_source_messages: tuple[Message, ...]
    configuration: InvocationConfiguration | None = None
    checkpoint_patch: InvocationCheckpointPatch = Field(default_factory=InvocationCheckpointPatch)
    tool_discovery_initialization: ToolDiscoveryViewInitialization | None = None

    @field_validator("request", mode="before")
    @classmethod
    def copy_request(cls, value: RunRequest) -> RunRequest:
        return copy_run_request(value)

    @field_validator("identity", mode="before")
    @classmethod
    def copy_identity(cls, value: SessionIdentity) -> SessionIdentity:
        return copy_session_identity(value)

    @field_validator("interaction_started_event", mode="before")
    @classmethod
    def copy_event(cls, value: Event) -> Event:
        return copy_event(value)

    @field_validator("interaction_source_messages", mode="before")
    @classmethod
    def copy_messages(cls, value: object) -> tuple[Message, ...]:
        if type(value) not in (tuple, list):
            raise TypeError("interaction_source_messages must be a tuple or list.")
        items = cast("tuple[object, ...] | list[object]", value)
        if any(not isinstance(item, Message) for item in items):
            raise TypeError("interaction_source_messages must contain Message values.")
        return tuple(detach_message(cast("Message", item)) for item in items)

    @model_validator(mode="after")
    def validate_create_authority(self) -> CreateInvocationCommand:
        if self.request.session_id != self.session_id:
            raise ValueError("Create invocation request must carry the exact session ID.")
        if runtime_prepared_session_authority(self.request) is not None:
            raise ValueError("Create invocation cannot publish a prepared pending session.")
        if self.request.target is not None and (
            self.request.target.provider_name != self.identity.provider_name
            or self.request.target.model != self.identity.model
        ):
            raise ValueError("Create invocation request target conflicts with session identity.")
        if (
            _authenticated_session_instance_id_for_run_request(
                self.request,
                session_id=self.session_id,
            )
            != self.expected_session_instance_id
        ):
            raise ValueError(
                "Create invocation request lacks the exact authenticated session incarnation."
            )
        event = self.interaction_started_event
        if event.session_id != self.session_id or event.interaction_id is None:
            raise ValueError("Create invocation event belongs to another session or interaction.")
        if event.type is not EventType.INTERACTION_STARTED:
            raise ValueError("Create invocation requires an interaction-started event.")
        if (
            event.agent_name != self.request.agent_name
            or event.environment_name != self.request.environment_name
        ):
            raise ValueError("Create invocation event conflicts with request authority.")
        if tuple(self.request.messages) != self.interaction_source_messages:
            raise ValueError("Create invocation source messages conflict with the request.")
        if self.active_profile.session_id != self.session_id:
            raise ValueError("Create invocation profile belongs to another session.")
        if self.active_profile.interaction_id != event.interaction_id:
            raise ValueError("Create invocation profile belongs to another interaction.")
        if self.active_profile.run_epoch != 1:
            raise ValueError("A newly created invocation must own run epoch 1.")
        if self.identity.execution_profile != self.active_profile.profile:
            raise ValueError("Create invocation identity conflicts with active authority.")
        if self.request.tool_capability_ceiling is None:
            raise ValueError("Create invocation requires a resolved tool capability ceiling.")
        discovery = self.tool_discovery_initialization
        if discovery is not None and (
            discovery.session_id != self.session_id
            or discovery.agent_name != self.request.agent_name
            or discovery.ceiling_fingerprint
            != f"sha256:{self.request.tool_capability_ceiling.fingerprint}"
        ):
            raise ValueError(
                "Create invocation discovery initialization conflicts with request authority."
            )
        ceiling_component = direct_tool_capability_ceiling_component(
            self.request.tool_capability_ceiling.tool_names
        )
        if (
            self.active_profile.profile.component(ceiling_component.component_class)
            != ceiling_component
        ):
            raise ValueError("Create invocation profile conflicts with its tool ceiling.")
        provider_component = execution_profile_provider_target_component(
            self.identity.provider_name,
            self.identity.model,
        )
        if (
            self.active_profile.profile.component(provider_component.component_class)
            != provider_component
        ):
            raise ValueError("Create invocation profile conflicts with provider/model identity.")
        runtime_component = execution_profile_runtime_component(
            self.identity.runtime_name,
            self.identity.runtime_version,
            self.identity.runtime_build_provenance,
        )
        if (
            self.active_profile.profile.component(runtime_component.component_class)
            != runtime_component
        ):
            raise ValueError("Create invocation profile conflicts with runtime identity.")
        return self


class AdmitInvocationCommand(_InvocationCommandModel):
    kind: Literal[InvocationLifecycleCommandKind.ADMIT] = InvocationLifecycleCommandKind.ADMIT
    expected_statuses: tuple[SessionStatus, ...]
    expected_run_epoch: StrictInt = Field(ge=0)
    expected_checkpoint_sha256: str
    target_active_profile: ActiveInvocationExecutionProfile
    configuration: InvocationConfiguration | None = None

    checkpoint_patch: InvocationCheckpointPatch = Field(default_factory=InvocationCheckpointPatch)
    interaction_source_messages: tuple[Message, ...] = ()
    tool_capability_ceiling: ToolCapabilityCeiling
    interaction_started_event: Event | None = None
    continued_interaction_id: str | None = None
    defer_interaction_source: StrictBool = False
    model_transition: SessionModelTransition | None = None
    execution_profile_decision: ExecutionProfileDecision | None = None
    adopted_runtime_identity: SessionRuntimeIdentity | None = None
    expected_active_profile: ActiveInvocationExecutionProfile | None = None
    allow_pending_initial_interaction: StrictBool = False
    participant_permit_operation: str | None = None
    participant_permit_commitment: str | None = None
    temporary_service_operation_key: str | None = None
    deadline_admission: ExecutionDeadlineAdmission | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("expected_statuses", mode="before")
    @classmethod
    def copy_statuses(cls, value: object) -> tuple[SessionStatus, ...]:
        if type(value) not in (tuple, list, set, frozenset):
            raise TypeError("expected_statuses must be a status collection.")
        items = cast("tuple[object, ...] | list[object] | set[object] | frozenset[object]", value)
        statuses = tuple(sorted((SessionStatus(item) for item in items), key=str))
        if not statuses or len(set(statuses)) != len(statuses):
            raise ValueError("expected_statuses must be non-empty and unique.")
        return statuses

    @field_validator("interaction_source_messages", mode="before")
    @classmethod
    def copy_messages(cls, value: object) -> tuple[Message, ...]:
        if type(value) not in (tuple, list):
            raise TypeError("interaction_source_messages must be a tuple or list.")
        items = cast("tuple[object, ...] | list[object]", value)
        if any(not isinstance(item, Message) for item in items):
            raise TypeError("interaction_source_messages must contain Message values.")
        return tuple(detach_message(cast("Message", item)) for item in items)

    @field_validator("expected_checkpoint_sha256")
    @classmethod
    def validate_checkpoint_digest(cls, value: str) -> str:
        value = require_durable_clean_nonblank(value, "expected_checkpoint_sha256")
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("expected_checkpoint_sha256 must be lowercase SHA-256.")
        return value

    @field_validator("tool_capability_ceiling", mode="before")
    @classmethod
    def copy_ceiling(cls, value: ToolCapabilityCeiling) -> ToolCapabilityCeiling:
        return copy_tool_capability_ceiling(value)

    @field_validator("interaction_started_event", mode="before")
    @classmethod
    def copy_optional_event(cls, value: Event | None) -> Event | None:
        return None if value is None else copy_event(value)

    @field_validator("adopted_runtime_identity", mode="before")
    @classmethod
    def copy_optional_runtime_identity(
        cls,
        value: object,
    ) -> SessionRuntimeIdentity | None:
        if value is None:
            return None
        if isinstance(value, SessionRuntimeIdentity):
            return copy_session_runtime_identity(value)
        return SessionRuntimeIdentity.model_validate(value)

    @field_validator("deadline_admission", mode="before")
    @classmethod
    def copy_deadline_admission(cls, value: object) -> ExecutionDeadlineAdmission | None:
        return copy_optional_execution_deadline_admission(value)

    @field_validator("continued_interaction_id")
    @classmethod
    def validate_continued_interaction(cls, value: str | None) -> str | None:
        return (
            None
            if value is None
            else require_durable_clean_nonblank(value, "continued_interaction_id")
        )

    @model_validator(mode="after")
    def validate_admission_authority(self) -> AdmitInvocationCommand:
        if self.deadline_admission is not None and (
            self.deadline_admission.session_instance_id != self.expected_session_instance_id
            or self.deadline_admission.expected_run_epoch != self.expected_run_epoch
            or self.deadline_admission.expected_status not in self.expected_statuses
        ):
            raise ValueError("Execution deadline admission conflicts with invocation source.")
        if self.temporary_service_operation_key is not None:
            from cayu.sessions._session_continuation import CONTINUATION_SERVICE_PREFIX

            key = self.temporary_service_operation_key
            suffix = key.removeprefix(CONTINUATION_SERVICE_PREFIX)
            if (
                not key.startswith(CONTINUATION_SERVICE_PREFIX)
                or len(suffix) != 64
                or any(character not in "0123456789abcdef" for character in suffix)
            ):
                raise ValueError("Temporary service operation key is invalid.")
        if (self.participant_permit_operation is None) != (
            self.participant_permit_commitment is None
        ):
            raise ValueError("Participant permit identity must be supplied as a pair.")
        if self.participant_permit_operation is not None:
            require_durable_clean_nonblank(
                self.participant_permit_operation, "participant_permit_operation"
            )
            if not isinstance(self.participant_permit_commitment, str):
                raise ValueError("participant_permit_commitment must be text.")
            commitment = require_durable_clean_nonblank(
                self.participant_permit_commitment, "participant_permit_commitment"
            )
            if len(commitment) != 64 or any(c not in "0123456789abcdef" for c in commitment):
                raise ValueError("participant_permit_commitment must be lowercase SHA-256.")
        target = self.target_active_profile
        if target.session_id != self.session_id:
            raise ValueError("Admission target belongs to another session.")
        if target.run_epoch != self.expected_run_epoch + 1:
            raise ValueError("Admission target must claim the next run epoch.")
        decision = self.execution_profile_decision
        runtime_changed = (
            decision is not None
            and ExecutionProfileComponentClass.RUNTIME in decision.changed_component_classes
        )
        requires_runtime_identity = (
            runtime_changed
            and decision is not None
            and decision.kind is ExecutionProfileDecisionKind.ADOPTED
        )
        if requires_runtime_identity != (self.adopted_runtime_identity is not None):
            raise ValueError(
                "An adopted runtime profile change requires its exact target runtime identity."
            )
        if self.adopted_runtime_identity is not None:
            runtime_component = execution_profile_runtime_component(
                self.adopted_runtime_identity.runtime_name,
                self.adopted_runtime_identity.runtime_version,
                self.adopted_runtime_identity.runtime_build_provenance,
            )
            if target.profile.component(ExecutionProfileComponentClass.RUNTIME) != (
                runtime_component
            ):
                raise ValueError("Adopted runtime identity conflicts with admission authority.")
        expected = self.expected_active_profile
        if expected is not None:
            if expected.session_id != self.session_id:
                raise ValueError("Admission source belongs to another session.")
            if expected.run_epoch != self.expected_run_epoch - 1:
                raise ValueError(
                    "Admission source must carry the immediately preceding released epoch."
                )
        ceiling_component = direct_tool_capability_ceiling_component(
            self.tool_capability_ceiling.tool_names
        )
        if target.profile.component(ceiling_component.component_class) != ceiling_component:
            raise ValueError("Admission target profile conflicts with its tool ceiling.")
        starts = self.interaction_started_event is not None
        continues = self.continued_interaction_id is not None
        if starts == continues:
            raise ValueError("Admission requires exactly one new or continued interaction.")
        interaction_id = (
            self.interaction_started_event.interaction_id
            if self.interaction_started_event is not None
            else self.continued_interaction_id
        )
        if interaction_id is None or target.interaction_id != interaction_id:
            raise ValueError("Admission target belongs to another interaction.")
        if self.interaction_started_event is not None and (
            self.interaction_started_event.session_id != self.session_id
        ):
            raise ValueError("Admission event belongs to another session.")
        if (
            self.interaction_started_event is not None
            and self.interaction_started_event.type is not EventType.INTERACTION_STARTED
        ):
            raise ValueError("Admission requires an interaction-started event.")
        if continues:
            if expected is None:
                raise ValueError("Continued admission requires prior active authority.")
            # Pending work may move to a new profile only with the durable adoption
            # decision that names both profiles, committed with this admission.
            adopted = (
                decision is not None
                and decision.kind is ExecutionProfileDecisionKind.ADOPTED
                and decision.expected_profile == expected.profile
                and decision.candidate_profile == target.profile
            )
            if expected.profile != target.profile and not adopted:
                raise ValueError("Continued admission cannot replace its execution profile.")
        return self


class RebindInvocationCommand(_InvocationCommandModel):
    kind: Literal[InvocationLifecycleCommandKind.REBIND] = InvocationLifecycleCommandKind.REBIND
    expected_statuses: tuple[SessionStatus, ...]
    expected_run_epoch: StrictInt = Field(ge=0)
    expected_session_sha256: str
    expected_checkpoint_sha256: str
    expected_active_profile: ActiveInvocationExecutionProfile
    target_active_profile: ActiveInvocationExecutionProfile
    target_status: SessionStatus | None = None
    checkpoint_patch: InvocationCheckpointPatch = Field(default_factory=InvocationCheckpointPatch)

    @field_validator("expected_statuses", mode="before")
    @classmethod
    def copy_statuses(cls, value: object) -> tuple[SessionStatus, ...]:
        return AdmitInvocationCommand.copy_statuses(value)

    @field_validator("expected_session_sha256", "expected_checkpoint_sha256")
    @classmethod
    def validate_source_digest(cls, value: str, info) -> str:
        value = require_durable_clean_nonblank(value, info.field_name)
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError(f"{info.field_name} must be lowercase SHA-256.")
        return value

    @model_validator(mode="after")
    def validate_rebind_authority(self) -> RebindInvocationCommand:
        expected = self.expected_active_profile
        target = self.target_active_profile
        if expected.session_id != self.session_id or target.session_id != self.session_id:
            raise ValueError("Rebind authority belongs to another session.")
        if expected.run_epoch not in {self.expected_run_epoch, self.expected_run_epoch - 1}:
            raise ValueError("Rebind source does not match the expected session epoch.")
        if target.run_epoch != self.expected_run_epoch + 1:
            raise ValueError("Rebind target must claim the next run epoch.")
        if target.interaction_id != expected.interaction_id or target.profile != expected.profile:
            raise ValueError("Rebind cannot replace interaction or profile authority.")
        if self.target_status is not None and self.target_status in {
            SessionStatus.COMPLETED,
            SessionStatus.FAILED,
        }:
            raise ValueError("Rebind cannot perform terminal settlement.")
        return self


class RejectInvocationCommand(_InvocationCommandModel):
    kind: Literal[InvocationLifecycleCommandKind.REJECT] = InvocationLifecycleCommandKind.REJECT
    expected_statuses: tuple[SessionStatus, ...]
    expected_run_epoch: StrictInt = Field(ge=0)
    expected_profile: ExecutionProfileIdentity
    candidate_profile: ExecutionProfileIdentity
    event: Event
    decision: ExecutionProfileDecision | None = None
    expected_active_profile: ActiveInvocationExecutionProfile | None = None

    @field_validator("expected_statuses", mode="before")
    @classmethod
    def copy_statuses(cls, value: object) -> tuple[SessionStatus, ...]:
        return AdmitInvocationCommand.copy_statuses(value)

    @field_validator("event", mode="before")
    @classmethod
    def copy_rejection_event(cls, value: Event) -> Event:
        return copy_event(value)

    @model_validator(mode="after")
    def validate_rejection_authority(self) -> RejectInvocationCommand:
        if self.event.session_id != self.session_id:
            raise ValueError("Rejection event belongs to another session.")
        changed = changed_execution_profile_components(
            self.expected_profile,
            self.candidate_profile,
        )
        if not changed:
            raise ValueError("Rejection requires a changed candidate profile.")
        if self.decision is not None:
            if self.decision.kind not in {
                ExecutionProfileDecisionKind.MIGRATION_REQUIRED,
                ExecutionProfileDecisionKind.REJECTED,
            }:
                raise ValueError("Only non-admitting decisions can reject an invocation.")
            if (
                self.decision.expected_profile != self.expected_profile
                or self.decision.candidate_profile != self.candidate_profile
                or self.decision.changed_component_classes != changed
                or self.decision.event != self.event
            ):
                raise ValueError("Rejection decision conflicts with command authority.")
        else:
            expected_payload = {
                "expected_profile_fingerprint": self.expected_profile.fingerprint,
                "candidate_profile_fingerprint": self.candidate_profile.fingerprint,
                "changed_component_classes": [component.value for component in changed],
            }
            if (
                self.event.type is not EventType.SESSION_EXECUTION_PROFILE_REJECTED
                or self.event.interaction_id is not None
                or self.event.payload != expected_payload
            ):
                raise ValueError("Rejection event conflicts with command authority.")
        if self.expected_active_profile is not None:
            if self.expected_active_profile.session_id != self.session_id:
                raise ValueError("Rejection authority belongs to another session.")
            if self.expected_active_profile.run_epoch not in {
                self.expected_run_epoch,
                self.expected_run_epoch - 1,
            }:
                raise ValueError("Rejection authority belongs to another run epoch.")
            if self.expected_active_profile.profile != self.expected_profile:
                raise ValueError("Rejection expectation conflicts with active authority.")
        return self


class SettleInvocationCommand(_InvocationCommandModel):
    kind: Literal[InvocationLifecycleCommandKind.SETTLE] = InvocationLifecycleCommandKind.SETTLE
    expected_run_epoch: StrictInt = Field(ge=1)
    expected_active_profile: ActiveInvocationExecutionProfile
    expected_authority_state: Literal["active", "released"] = "active"
    recovery_claim_id: str | None = None
    terminalization_only: StrictBool = False
    terminalization_plan_ownership: DurableOperationOwnership | None = None
    transition: InteractionTransitionSpec

    @model_validator(mode="after")
    def validate_settlement_authority(self) -> SettleInvocationCommand:
        if self.terminalization_only and (
            self.recovery_claim_id is None
            or self.transition.model_completion_stage_settlement is None
            or self.transition.terminal_event is None
        ):
            raise ValueError(
                "Model terminalization requires a claim and paired stage/session settlement."
            )
        active = self.expected_active_profile
        if active.session_id != self.session_id:
            raise ValueError("Settlement authority belongs to another session.")
        expected_profile_epoch = self.expected_run_epoch - (
            self.expected_authority_state == "released"
        )
        if active.run_epoch != expected_profile_epoch:
            raise ValueError("Settlement authority belongs to another run epoch.")
        if self.transition.event.session_id != self.session_id:
            raise ValueError("Settlement event belongs to another session.")
        interaction_id = self.transition.event.interaction_id
        if interaction_id is None or not all(
            event_envelope_authority_is_runtime_generated(
                self.transition.event,
                field_name=field_name,
                value=value,
            )
            for field_name, value in (
                ("session_id", self.session_id),
                ("interaction_id", interaction_id),
            )
        ):
            raise ValueError("Settlement event lacks runtime-owned session/interaction authority.")
        return self


class ReleaseInvocationCommand(_InvocationCommandModel):
    kind: Literal[InvocationLifecycleCommandKind.RELEASE] = InvocationLifecycleCommandKind.RELEASE
    expected_run_epoch: StrictInt = Field(ge=1)
    expected_active_profile: ActiveInvocationExecutionProfile
    settlement_transition: InteractionTransitionSpec | None = None
    recovery_claim_id: str | None = None
    terminal_session_event: Event | None = None
    _cleanup_authority: object | None = PrivateAttr(default=None)
    _store_authority: object | None = PrivateAttr(default=None)

    @field_validator("recovery_claim_id", mode="before")
    @classmethod
    def validate_recovery_claim_id(cls, value: object) -> str | None:
        if value is None:
            return None
        if type(value) is not str:
            raise TypeError("recovery_claim_id must be a string.")
        return require_durable_clean_nonblank(value, "recovery_claim_id")

    @field_validator("terminal_session_event", mode="before")
    @classmethod
    def copy_terminal_session_event(cls, value: Event | None) -> Event | None:
        return None if value is None else copy_event(value)

    @model_validator(mode="after")
    def validate_release_authority(self) -> ReleaseInvocationCommand:
        active = self.expected_active_profile
        if active.session_id != self.session_id:
            raise ValueError("Release authority belongs to another session.")
        if active.run_epoch != self.expected_run_epoch:
            raise ValueError("Release authority belongs to another run epoch.")
        authority_count = sum(
            value is not None
            for value in (
                self.settlement_transition,
                self.recovery_claim_id,
                self.terminal_session_event,
            )
        )
        if authority_count != 1:
            raise ValueError(
                "Release requires exactly one interaction settlement, terminal session "
                "event, or recovery claim."
            )
        if self.terminal_session_event is not None:
            if (
                self.terminal_session_event.session_id != self.session_id
                or self.terminal_session_event.interaction_id is not None
                or self.terminal_session_event.type
                not in {
                    EventType.SESSION_COMPLETED,
                    EventType.SESSION_FAILED,
                    EventType.SESSION_INTERRUPTED,
                }
            ):
                raise ValueError("Release terminal event must be session-scoped terminal evidence.")
            return self
        if self.settlement_transition is None:
            return self
        if self.settlement_transition.event.session_id != self.session_id:
            raise ValueError("Release settlement belongs to another session.")
        if self.settlement_transition.to_status not in {
            SessionStatus.COMPLETED,
            SessionStatus.FAILED,
            SessionStatus.INTERRUPTED,
        } and not (
            self.settlement_transition.to_status is SessionStatus.RUNNING
            and self.settlement_transition.event.type == EventType.INTERACTION_COMPLETED
            and self.settlement_transition.only_if_no_queued_messages
            and self.settlement_transition.checkpoint_mutation is not None
        ):
            raise ValueError("Release requires a terminal settlement transition.")
        return self


InvocationLifecycleCommand: TypeAlias = Annotated[
    CreateInvocationCommand
    | AdmitInvocationCommand
    | RebindInvocationCommand
    | RejectInvocationCommand
    | SettleInvocationCommand
    | ReleaseInvocationCommand,
    Field(discriminator="kind"),
]


_INVOCATION_COMMAND_ADAPTER = TypeAdapter(InvocationLifecycleCommand)


@dataclass(frozen=True, slots=True)
class _ReleaseInvocationAuthority:
    token: object
    command_sha256: str


class _ExternalExecutionOrigin(BaseModel):
    """Constant-size native cleanup provenance, never an execution permit."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    registration_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    admission_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    admission_kind: Literal["create", "admit"]
    admission_epoch: StrictInt = Field(ge=1)


class _InvocationLifecycleCommandReceipt(BaseModel):
    """Durable evidence and original result for one atomic lifecycle mutation."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    record_type: Literal["cayu.invocation-lifecycle-command-receipt"] = (
        _INVOCATION_LIFECYCLE_RECEIPT_RECORD_TYPE
    )
    schema_version: Literal[1] = _INVOCATION_LIFECYCLE_RECEIPT_SCHEMA_VERSION
    kind: InvocationLifecycleCommandKind
    command_identity: str
    command_sha256: str
    session_id: str
    session_instance_id: str
    result_session: Session
    active_profile: ActiveInvocationExecutionProfile
    participant_permit_operation: str | None = None
    participant_permit_commitment: str | None = None
    temporary_service_operation_key: str | None = Field(
        default=None, pattern=r"^session-continuation:service:[0-9a-f]{64}$"
    )
    # Existing receipts must retain their original content commitment on upgrade.
    external_execution_origin: _ExternalExecutionOrigin | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    record_sha256: str = ""

    @field_validator(
        "command_identity",
        "session_id",
        "command_sha256",
        "record_sha256",
    )
    @classmethod
    def validate_text(cls, value: str, info) -> str:
        if info.field_name in {"command_sha256", "record_sha256"} and value == "":
            return value
        value = require_durable_clean_nonblank(value, info.field_name)
        if info.field_name.endswith("sha256") and (
            len(value) != 64 or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError(f"{info.field_name} must be lowercase SHA-256.")
        return value

    @field_validator("session_instance_id")
    @classmethod
    def validate_instance_id(cls, value: str) -> str:
        return SessionInvocationBinding.validate_session_instance_id(value)

    @field_validator("result_session", mode="before")
    @classmethod
    def copy_result_session(cls, value: object) -> Session:
        if type(value) is Session:
            return copy_session(value)
        return Session.model_validate(value)

    @model_validator(mode="after")
    def validate_record(self) -> _InvocationLifecycleCommandReceipt:
        origin = self.external_execution_origin
        if origin is not None and (
            origin.admission_epoch > self.active_profile.run_epoch
            or self.participant_permit_operation is not None
            or self.participant_permit_commitment is not None
            or (
                self.kind
                in {InvocationLifecycleCommandKind.CREATE, InvocationLifecycleCommandKind.ADMIT}
                and (
                    origin.admission_kind != self.kind.value
                    or origin.admission_epoch != self.active_profile.run_epoch
                    or origin.admission_sha256 != self.command_sha256
                )
            )
        ):
            raise ValueError("External execution origin conflicts with lifecycle authority.")
        if self.temporary_service_operation_key is not None and (
            self.kind is not InvocationLifecycleCommandKind.ADMIT
            or self.participant_permit_operation is None
            or self.participant_permit_commitment is None
        ):
            raise ValueError("Temporary service evidence requires exact permit admission.")
        if (
            self.result_session.id != self.session_id
            or self.result_session.instance_id != self.session_instance_id
            or self.active_profile.session_id != self.session_id
        ):
            raise ValueError("Lifecycle receipt result conflicts with its session authority.")
        expected_result_epoch = self.active_profile.run_epoch + (
            self.kind is InvocationLifecycleCommandKind.RELEASE
        )
        if self.result_session.run_epoch != expected_result_epoch:
            raise ValueError("Lifecycle receipt result conflicts with its run authority.")
        result_profile = execution_profile_from_session_metadata(self.result_session.metadata)
        if execution_profile_changes_authority(
            changed_execution_profile_components(result_profile, self.active_profile.profile)
        ):
            raise ValueError("Lifecycle receipt result metadata conflicts with its active profile.")
        result_ceiling = tool_capability_ceiling_from_session_metadata(self.result_session.metadata)
        ceiling_component = direct_tool_capability_ceiling_component(result_ceiling.tool_names)
        if result_profile.component(ceiling_component.component_class) != ceiling_component:
            raise ValueError("Lifecycle receipt result metadata conflicts with its tool ceiling.")
        provider_component = execution_profile_provider_target_component(
            self.result_session.provider_name,
            self.result_session.model,
        )
        if result_profile.component(provider_component.component_class) != provider_component:
            raise ValueError(
                "Lifecycle receipt result metadata conflicts with its provider target."
            )
        runtime_component = execution_profile_runtime_component(
            self.result_session.runtime_name,
            self.result_session.runtime_version,
            self.result_session.runtime_build_provenance,
        )
        if result_profile.component(runtime_component.component_class) != runtime_component:
            raise ValueError(
                "Lifecycle receipt result metadata conflicts with its runtime identity."
            )
        if (
            self.kind
            in {
                InvocationLifecycleCommandKind.CREATE,
                InvocationLifecycleCommandKind.ADMIT,
            }
            and self.result_session.status is not SessionStatus.RUNNING
        ):
            raise ValueError("Lifecycle admission receipt must return a running session.")
        if (
            self.kind is InvocationLifecycleCommandKind.RELEASE
            and self.result_session.status
            not in {
                SessionStatus.RUNNING,
                SessionStatus.COMPLETED,
                SessionStatus.FAILED,
                SessionStatus.INTERRUPTED,
            }
        ):
            raise ValueError("Lifecycle release receipt must return a settled session.")
        material = self.model_dump(mode="json", exclude={"record_sha256"})
        expected = sha256(
            canonical_bounded_durable_json_bytes(
                material,
                "invocation lifecycle receipt",
                max_bytes=INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_BYTES,
                max_nodes=_INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_NODES,
            )
        ).hexdigest()
        if self.record_sha256 not in {"", expected}:
            raise ValueError("Lifecycle receipt digest does not match its contents.")
        object.__setattr__(self, "record_sha256", expected)
        return self


def _projected_invocation_release_receipt(
    reserved_receipt: _InvocationLifecycleCommandReceipt,
    *,
    result_session: Session,
) -> _InvocationLifecycleCommandReceipt:
    """Build the largest release receipt possible for one active authority."""

    return _InvocationLifecycleCommandReceipt(
        kind=InvocationLifecycleCommandKind.RELEASE,
        command_identity=(
            f"{InvocationLifecycleCommandKind.RELEASE.value}:"
            f"{reserved_receipt.session_id}:{reserved_receipt.session_instance_id}:"
            f"{reserved_receipt.active_profile.run_epoch}"
        ),
        command_sha256="f" * 64,
        session_id=reserved_receipt.session_id,
        session_instance_id=reserved_receipt.session_instance_id,
        result_session=result_session.model_copy(
            update={
                "run_epoch": reserved_receipt.active_profile.run_epoch + 1,
                # This is the longest permitted status spelling, so the
                # projection cannot under-reserve the final receipt.
                "status": SessionStatus.INTERRUPTED,
            }
        ),
        active_profile=reserved_receipt.active_profile,
        external_execution_origin=reserved_receipt.external_execution_origin,
    )


def _require_projected_invocation_release_capacity(
    receipts: tuple[_InvocationLifecycleCommandReceipt, ...],
    reserved_receipt: _InvocationLifecycleCommandReceipt,
    *,
    result_session: Session,
) -> None:
    projected_release = _projected_invocation_release_receipt(
        reserved_receipt,
        result_session=result_session,
    )
    projected_receipts = {item.command_identity: item for item in receipts}
    projected_receipts[projected_release.command_identity] = projected_release
    projected_material = {
        "record_type": INVOCATION_LIFECYCLE_RECEIPT_LEDGER_RECORD_TYPE,
        "schema_version": INVOCATION_LIFECYCLE_RECEIPT_LEDGER_SCHEMA_VERSION,
        "receipts": [
            projected_receipts[key].model_dump(mode="json") for key in sorted(projected_receipts)
        ],
        "release_capacity_command_identity": None,
        # The final ledger digest is always a lowercase SHA-256 value.
        "record_sha256": "f" * 64,
    }
    canonical_bounded_durable_json_bytes(
        projected_material,
        "invocation lifecycle receipt ledger release capacity",
        max_bytes=INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_BYTES,
        max_nodes=_INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_NODES,
    )


class _InvocationLifecycleReceiptLedger(BaseModel):
    """Identity-keyed lifecycle receipts retained across later state changes."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    record_type: Literal["cayu.invocation-lifecycle-command-receipt-ledger"] = (
        INVOCATION_LIFECYCLE_RECEIPT_LEDGER_RECORD_TYPE
    )
    schema_version: Literal[1] = INVOCATION_LIFECYCLE_RECEIPT_LEDGER_SCHEMA_VERSION
    receipts: tuple[_InvocationLifecycleCommandReceipt, ...] = Field(
        default=(),
        max_length=INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_ITEMS,
    )
    release_capacity_command_identity: str | None = None
    record_sha256: str = ""

    @field_validator("receipts", mode="before")
    @classmethod
    def copy_receipts(cls, value: object) -> object:
        if type(value) not in (tuple, list):
            raise TypeError("Lifecycle receipt ledger entries must be a tuple or list.")
        receipt_values = cast("tuple[object, ...] | list[object]", value)
        if len(receipt_values) > INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_ITEMS:
            raise ValueError("Lifecycle receipt ledger exceeds its retained command limit.")
        return receipt_values

    @field_validator("release_capacity_command_identity")
    @classmethod
    def validate_release_capacity_identity(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_durable_clean_nonblank(value, "release_capacity_command_identity")

    @model_validator(mode="after")
    def validate_ledger(self) -> _InvocationLifecycleReceiptLedger:
        identities = tuple(item.command_identity for item in self.receipts)
        if tuple(sorted(identities)) != identities or len(set(identities)) != len(identities):
            raise ValueError("Lifecycle receipt ledger identities must be unique and sorted.")
        if self.receipts:
            create_receipts = tuple(
                item for item in self.receipts if item.kind is InvocationLifecycleCommandKind.CREATE
            )
            if len(create_receipts) > 1:
                raise ValueError("Lifecycle receipt ledger has conflicting creation authority.")
            baseline_authority = (
                create_receipts[0].active_profile.profile
                if create_receipts
                else execution_profile_baseline_from_session_metadata(
                    self.receipts[0].result_session.metadata
                )
            )
            if any(
                execution_profile_baseline_from_session_metadata(item.result_session.metadata)
                != baseline_authority
                for item in self.receipts
            ):
                raise ValueError("Lifecycle receipt ledger lost its immutable profile baseline.")
            active_receipts = tuple(
                item
                for item in self.receipts
                if item.kind
                in {
                    InvocationLifecycleCommandKind.CREATE,
                    InvocationLifecycleCommandKind.ADMIT,
                    InvocationLifecycleCommandKind.REBIND,
                }
            )
            active_epochs = tuple(item.active_profile.run_epoch for item in active_receipts)
            if len(set(active_epochs)) != len(active_epochs):
                raise ValueError(
                    "Lifecycle receipt ledger has conflicting active command authority."
                )
            if active_receipts:
                latest_active_receipt = max(
                    active_receipts,
                    key=lambda item: item.active_profile.run_epoch,
                )
                latest_release_identity = (
                    f"{InvocationLifecycleCommandKind.RELEASE.value}:"
                    f"{latest_active_receipt.session_id}:"
                    f"{latest_active_receipt.session_instance_id}:"
                    f"{latest_active_receipt.active_profile.run_epoch}"
                )
                latest_is_released = any(
                    item.command_identity == latest_release_identity for item in self.receipts
                )
                expected_reservation = (
                    None if latest_is_released else latest_active_receipt.command_identity
                )
                if self.release_capacity_command_identity != expected_reservation:
                    raise ValueError(
                        "Lifecycle receipt ledger lost its current release capacity authority."
                    )
        reserved_receipt = None
        if self.release_capacity_command_identity is not None:
            reserved_receipt = next(
                (
                    item
                    for item in self.receipts
                    if item.command_identity == self.release_capacity_command_identity
                ),
                None,
            )
            if reserved_receipt is None or reserved_receipt.kind not in {
                InvocationLifecycleCommandKind.CREATE,
                InvocationLifecycleCommandKind.ADMIT,
                InvocationLifecycleCommandKind.REBIND,
            }:
                raise ValueError(
                    "Lifecycle receipt ledger release capacity lacks active command authority."
                )
            projected_identity = (
                f"{InvocationLifecycleCommandKind.RELEASE.value}:"
                f"{reserved_receipt.session_id}:{reserved_receipt.session_instance_id}:"
                f"{reserved_receipt.active_profile.run_epoch}"
            )
            if any(item.command_identity == projected_identity for item in self.receipts):
                raise ValueError(
                    "Lifecycle receipt ledger retains release capacity after exact release."
                )
            if len(self.receipts) + 1 > INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_ITEMS:
                raise ValueError("Lifecycle receipt ledger exceeds its retained command limit.")
        material = self.model_dump(mode="json", exclude={"record_sha256"})
        expected = sha256(
            canonical_bounded_durable_json_bytes(
                material,
                "invocation lifecycle receipt ledger",
                max_bytes=INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_BYTES,
                max_nodes=_INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_NODES,
            )
        ).hexdigest()
        if self.record_sha256 not in {"", expected}:
            raise ValueError("Lifecycle receipt ledger digest does not match its contents.")
        object.__setattr__(self, "record_sha256", expected)
        canonical_bounded_durable_json_bytes(
            self.model_dump(mode="json"),
            "invocation lifecycle receipt ledger",
            max_bytes=INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_BYTES,
            max_nodes=_INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_NODES,
        )
        if reserved_receipt is not None:
            _require_projected_invocation_release_capacity(
                self.receipts,
                reserved_receipt,
                result_session=reserved_receipt.result_session,
            )
        return self


def _receipt_parent_matches_session(
    result: Session,
    session: Session,
    *,
    allow_detached_parent: bool,
) -> bool:
    if result.parent_session_id == session.parent_session_id:
        return True
    if (
        not allow_detached_parent
        or result.parent_session_id is None
        or session.parent_session_id is not None
    ):
        return False
    try:
        result_lineage = validated_run_lineage_metadata(result.metadata)
        session_lineage = validated_run_lineage_metadata(session.metadata)
    except ValueError:
        return False
    return (
        result_lineage is not None
        and result_lineage == session_lineage
        and result_lineage["is_root"] is False
        and result_lineage["parent_session_id"] == result.parent_session_id
    )


def _require_receipt_result_matches_immutable_session_fields(
    result: Session,
    session: Session,
    *,
    allow_detached_parent: bool = False,
) -> None:
    if (
        result.id != session.id
        or result.instance_id != session.instance_id
        or result.agent_name != session.agent_name
        or not _receipt_parent_matches_session(
            result, session, allow_detached_parent=allow_detached_parent
        )
        or result.causal_budget_id != session.causal_budget_id
        or result.environment_name != session.environment_name
        or result.created_at != session.created_at
        or result.invocation != session.invocation
        or execution_profile_baseline_from_session_metadata(result.metadata)
        != execution_profile_baseline_from_session_metadata(session.metadata)
    ):
        raise RuntimeError("Durable invocation lifecycle receipt forged session authority.")


def _require_receipt_result_matches_live_session(
    receipt: _InvocationLifecycleCommandReceipt,
    session: Session,
    *,
    allow_detached_parent: bool = False,
) -> None:
    """Bind immutable receipt fields to the independently loaded durable session."""

    result = receipt.result_session
    _require_receipt_result_matches_immutable_session_fields(
        result, session, allow_detached_parent=allow_detached_parent
    )
    if (
        result.runtime_name != session.runtime_name
        or result.runtime_version != session.runtime_version
        or result.runtime_build_provenance != session.runtime_build_provenance
    ):
        raise RuntimeError("Durable invocation lifecycle receipt forged session authority.")


def _require_receipt_result_matches_command(
    receipt: _InvocationLifecycleCommandReceipt,
    command: CreateInvocationCommand
    | AdmitInvocationCommand
    | RebindInvocationCommand
    | ReleaseInvocationCommand,
    session: Session,
) -> None:
    """Validate every command-derived result field before exact replay."""

    _require_receipt_result_matches_live_session(receipt, session)
    result = receipt.result_session
    if type(command) is CreateInvocationCommand:
        expected_causal_budget_id = (
            command.request.causal_budget_id or command.request.task_id or command.session_id
        )
        if (
            result.status is not SessionStatus.RUNNING
            or result.agent_name != command.request.agent_name
            or result.provider_name != command.identity.provider_name
            or result.model != command.identity.model
            or result.parent_session_id != command.request.parent_session_id
            or result.causal_budget_id != expected_causal_budget_id
            or result.runtime_name != command.identity.runtime_name
            or result.runtime_version != command.identity.runtime_version
            or result.environment_name != command.request.environment_name
            or result.labels != command.request.labels
            or session_user_metadata(result.metadata)
            != session_user_metadata(command.request.metadata)
            or tool_capability_ceiling_from_session_metadata(result.metadata)
            != command.request.tool_capability_ceiling
        ):
            raise RuntimeError("Durable invocation create receipt forged its result snapshot.")
        return
    if type(command) is AdmitInvocationCommand:
        if (
            result.status is not SessionStatus.RUNNING
            or tool_capability_ceiling_from_session_metadata(result.metadata)
            != command.tool_capability_ceiling
            or (
                command.adopted_runtime_identity is not None
                and (
                    result.runtime_name != command.adopted_runtime_identity.runtime_name
                    or result.runtime_version != command.adopted_runtime_identity.runtime_version
                    or result.runtime_build_provenance
                    != command.adopted_runtime_identity.runtime_build_provenance
                )
            )
            or (
                command.deadline_admission is not None
                and execution_deadline_metadata_snapshot(result.metadata)
                != command.deadline_admission.target_metadata
            )
        ):
            raise RuntimeError("Durable invocation admission receipt forged its result snapshot.")
        return
    if type(command) is RebindInvocationCommand:
        expected_statuses = (
            command.expected_statuses if command.target_status is None else (command.target_status,)
        )
        if result.status not in expected_statuses:
            raise RuntimeError("Durable invocation rebind receipt forged its result status.")
        return
    if type(command) is not ReleaseInvocationCommand:
        raise AssertionError("Receipt validation received an unsupported command type.")
    release_command = command
    if release_command.settlement_transition is not None:
        transition = release_command.settlement_transition
        permitted_statuses = {transition.to_status}
        if transition.only_if_no_queued_messages:
            permitted_statuses.update(transition.from_statuses)
        if (
            transition.to_status is SessionStatus.RUNNING
            and transition.event.type == EventType.INTERACTION_COMPLETED
            and transition.checkpoint_mutation is not None
        ):
            permitted_statuses.add(SessionStatus.COMPLETED)
        if result.status not in permitted_statuses:
            raise RuntimeError("Durable invocation release receipt forged settlement status.")
        return
    if release_command.terminal_session_event is not None:
        expected_statuses_by_event_type: dict[str, SessionStatus] = {
            EventType.SESSION_COMPLETED: SessionStatus.COMPLETED,
            EventType.SESSION_FAILED: SessionStatus.FAILED,
            EventType.SESSION_INTERRUPTED: SessionStatus.INTERRUPTED,
        }
        expected_status = expected_statuses_by_event_type[
            release_command.terminal_session_event.type
        ]
        if result.status is not expected_status:
            raise RuntimeError("Durable invocation release receipt forged terminal status.")
        return
    if result.status not in {
        SessionStatus.COMPLETED,
        SessionStatus.FAILED,
        SessionStatus.INTERRUPTED,
    }:
        raise RuntimeError("Durable invocation recovery receipt forged terminal status.")


def _invocation_lifecycle_command_identity(command: InvocationLifecycleCommand) -> str:
    if type(command) is CreateInvocationCommand:
        epoch = command.active_profile.run_epoch
    elif type(command) in {AdmitInvocationCommand, RebindInvocationCommand}:
        profiled_command = cast(
            "AdmitInvocationCommand | RebindInvocationCommand",
            command,
        )
        epoch = profiled_command.target_active_profile.run_epoch
    elif type(command) is ReleaseInvocationCommand:
        epoch = command.expected_run_epoch
    else:
        raise TypeError("This lifecycle command does not own a command receipt.")
    return (
        f"{command.kind.value}:{command.session_id}:{command.expected_session_instance_id}:{epoch}"
    )


def _invocation_lifecycle_command_sha256(command: InvocationLifecycleCommand) -> str:
    material: dict[str, Any] = {
        "command": command.model_dump(mode="json", warnings=False),
    }
    if type(command) is CreateInvocationCommand:
        material["request_private_authority_sha256"] = (
            _run_request_invocation_lifecycle_authority_sha256(command.request)
        )
    return sha256(
        canonical_durable_json_bytes(
            material,
            "invocation lifecycle command",
        )
    ).hexdigest()


def invocation_admission_command_sha256(command: AdmitInvocationCommand) -> str:
    """Use the receiving owner's complete receipt identity for admission handoffs."""
    if type(command) is not AdmitInvocationCommand:
        raise TypeError("Admission identity requires a typed AdmitInvocationCommand.")
    return _invocation_lifecycle_command_sha256(command)


def _invocation_lifecycle_command_receipt(
    command: CreateInvocationCommand
    | AdmitInvocationCommand
    | RebindInvocationCommand
    | ReleaseInvocationCommand,
    *,
    active_profile: ActiveInvocationExecutionProfile,
    result_session: Session,
    external_execution_origin: _ExternalExecutionOrigin | None = None,
) -> _InvocationLifecycleCommandReceipt:
    return _InvocationLifecycleCommandReceipt(
        kind=command.kind,
        command_identity=_invocation_lifecycle_command_identity(command),
        command_sha256=_invocation_lifecycle_command_sha256(command),
        session_id=command.session_id,
        session_instance_id=command.expected_session_instance_id,
        result_session=result_session,
        active_profile=active_profile,
        participant_permit_operation=getattr(command, "participant_permit_operation", None),
        participant_permit_commitment=getattr(command, "participant_permit_commitment", None),
        temporary_service_operation_key=getattr(command, "temporary_service_operation_key", None),
        external_execution_origin=external_execution_origin,
    )


# Every lifecycle command appends a receipt, and one turn reads the same ledger
# many times (admission, dispatch, settlement, release). Full validation of an
# unchanged ledger is deterministic in its exact JSON value, so reads reuse it.
# The source is still walked under the ledger bounds before it is hashed, and
# callers only ever receive private copies of a cached ledger.
#
# A validated ledger retains about three times its source text, so the cache
# counts at most 8 MiB of source (one ledger at its limit). Appending a receipt
# makes a new ledger, so the cache keeps only the ledger it validated last
# for each session: an earlier version is dropped as soon as a later one is
# cached. Entries stay keyed by their exact content; the session only decides
# which entry a later one replaces, so different ledgers are never conflated.
_VALIDATED_LEDGER_CACHE_MAX_SOURCE_BYTES = 8 * 1024 * 1024
_VALIDATED_LEDGER_CACHE_MAX_ENTRIES = 128
_validated_ledgers: OrderedDict[
    bytes, tuple[_InvocationLifecycleReceiptLedger, int, str | None]
] = OrderedDict()
_validated_ledger_by_session: dict[str, bytes] = {}
_validated_ledger_source_bytes = 0
_validated_ledger_lock = threading.Lock()


def _validate_receipt_ledger(raw: dict[str, Any]) -> _InvocationLifecycleReceiptLedger:
    return _InvocationLifecycleReceiptLedger.model_validate(raw)


def _receipt_ledger_session(ledger: _InvocationLifecycleReceiptLedger) -> str | None:
    """The one session a validated ledger's receipts belong to, if there is one."""

    sessions = {receipt.session_id for receipt in ledger.receipts}
    return next(iter(sessions)) if len(sessions) == 1 else None


def _evict_validated_ledger(key: bytes) -> None:
    """Remove one cache entry. Callers hold ``_validated_ledger_lock``."""

    global _validated_ledger_source_bytes
    _, size, session_id = _validated_ledgers.pop(key)
    _validated_ledger_source_bytes -= size
    if session_id is not None and _validated_ledger_by_session.get(session_id) == key:
        del _validated_ledger_by_session[session_id]


def _validated_receipt_ledger(raw: dict[str, Any]) -> _InvocationLifecycleReceiptLedger:
    """Return a shared validated ledger. Callers must copy anything they hand out."""

    global _validated_ledger_source_bytes
    inspect_bounded_durable_json(
        raw,
        "invocation lifecycle receipt ledger",
        max_bytes=INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_BYTES,
        max_nodes=_INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_NODES,
    )
    try:
        # After the bounded walk this is plain JSON, so the text identifies the
        # value exactly, including number types and key order. Frozen JSON
        # containers have no such text and are validated without caching.
        text = json.dumps(raw, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except TypeError:
        return _validate_receipt_ledger(raw)
    source = text.encode("utf-8")
    key = sha256(source).digest()
    with _validated_ledger_lock:
        cached = _validated_ledgers.get(key)
        if cached is not None:
            _validated_ledgers.move_to_end(key)
            return cached[0]
    ledger = _validate_receipt_ledger(raw)
    size = len(source)
    if size > _VALIDATED_LEDGER_CACHE_MAX_SOURCE_BYTES:
        return ledger
    session_id = _receipt_ledger_session(ledger)
    with _validated_ledger_lock:
        if key not in _validated_ledgers:
            if session_id is not None:
                previous = _validated_ledger_by_session.get(session_id)
                if previous is not None:
                    _evict_validated_ledger(previous)
                _validated_ledger_by_session[session_id] = key
            _validated_ledgers[key] = (ledger, size, session_id)
            _validated_ledger_source_bytes += size
        while (
            _validated_ledger_source_bytes > _VALIDATED_LEDGER_CACHE_MAX_SOURCE_BYTES
            or len(_validated_ledgers) > _VALIDATED_LEDGER_CACHE_MAX_ENTRIES
        ):
            _evict_validated_ledger(next(iter(_validated_ledgers)))
    return ledger


def _shared_receipt_ledger_from_checkpoint(
    checkpoint: dict[str, Any] | None,
) -> _InvocationLifecycleReceiptLedger:
    """Validate the checkpoint's ledger and return the shared, never-exposed result."""

    if checkpoint is None:
        return _InvocationLifecycleReceiptLedger()
    raw = checkpoint.get(INVOCATION_LIFECYCLE_RECEIPT_CHECKPOINT_KEY)
    if raw is None:
        return _InvocationLifecycleReceiptLedger()
    if (
        type(raw) is not dict
        or raw.get("record_type") != INVOCATION_LIFECYCLE_RECEIPT_LEDGER_RECORD_TYPE
        or raw.get("schema_version") != INVOCATION_LIFECYCLE_RECEIPT_LEDGER_SCHEMA_VERSION
        or "release_capacity_command_identity" not in raw
        or not raw.get("record_sha256")
    ):
        raise RuntimeError("Durable invocation lifecycle receipt ledger is incomplete.")
    raw_receipts = raw.get("receipts")
    if type(raw_receipts) is not list:
        raise RuntimeError("Durable invocation lifecycle receipt ledger is incomplete.")
    if len(raw_receipts) > INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_ITEMS:
        raise RuntimeError("Durable invocation lifecycle receipt ledger exceeds its limit.")
    if any(
        type(receipt) is not dict
        or receipt.get("record_type") != _INVOCATION_LIFECYCLE_RECEIPT_RECORD_TYPE
        or receipt.get("schema_version") != _INVOCATION_LIFECYCLE_RECEIPT_SCHEMA_VERSION
        or not receipt.get("record_sha256")
        for receipt in raw_receipts
    ):
        raise RuntimeError("Durable invocation lifecycle receipt ledger is incomplete.")
    try:
        return _validated_receipt_ledger(raw)
    except (DurableValueError, TypeError, ValueError) as exc:
        raise RuntimeError("Durable invocation lifecycle receipt ledger is malformed.") from exc


def _invocation_lifecycle_receipt_ledger_from_checkpoint(
    checkpoint: dict[str, Any] | None,
) -> _InvocationLifecycleReceiptLedger:
    return _shared_receipt_ledger_from_checkpoint(checkpoint).model_copy(deep=True)


def invocation_lifecycle_receipt_history_present(
    checkpoint: dict[str, Any] | None,
) -> bool:
    """Return positive validated evidence that lifecycle authority once existed."""

    if checkpoint is None or INVOCATION_LIFECYCLE_RECEIPT_CHECKPOINT_KEY not in checkpoint:
        return False
    _shared_receipt_ledger_from_checkpoint(checkpoint)
    return True


def require_invocation_lifecycle_release_capacity(
    checkpoint: dict[str, Any] | None,
    result_session: Session,
) -> None:
    """Keep mutable session fields inside the active release reservation."""

    ledger = _invocation_lifecycle_receipt_ledger_from_checkpoint(checkpoint)
    command_identity = ledger.release_capacity_command_identity
    if command_identity is None:
        return
    reserved_receipt = next(
        (item for item in ledger.receipts if item.command_identity == command_identity),
        None,
    )
    if reserved_receipt is None:  # pragma: no cover - ledger validation owns this
        raise RuntimeError("Invocation release capacity lost its active receipt.")
    if (
        result_session.id != reserved_receipt.session_id
        or result_session.instance_id != reserved_receipt.session_instance_id
        or result_session.run_epoch != reserved_receipt.active_profile.run_epoch
    ):
        raise SessionRunFenced("Session mutation lost active invocation release authority.")
    _require_projected_invocation_release_capacity(
        ledger.receipts,
        reserved_receipt,
        result_session=result_session,
    )


def _invocation_lifecycle_receipt_from_checkpoint(
    checkpoint: dict[str, Any] | None,
    *,
    command_identity: str,
) -> _InvocationLifecycleCommandReceipt | None:
    ledger = _shared_receipt_ledger_from_checkpoint(checkpoint)
    receipt = next(
        (item for item in ledger.receipts if item.command_identity == command_identity),
        None,
    )
    return None if receipt is None else receipt.model_copy(deep=True)


def _receipt_ledger_material(
    receipts: tuple[_InvocationLifecycleCommandReceipt, ...],
    *,
    release_capacity_command_identity: str | None,
) -> dict[str, Any]:
    return {
        "record_type": INVOCATION_LIFECYCLE_RECEIPT_LEDGER_RECORD_TYPE,
        "schema_version": INVOCATION_LIFECYCLE_RECEIPT_LEDGER_SCHEMA_VERSION,
        "receipts": [item.model_dump(mode="json") for item in receipts],
        "release_capacity_command_identity": release_capacity_command_identity,
        "record_sha256": "f" * 64,
    }


def _compact_invocation_lifecycle_receipts(
    receipts: dict[str, _InvocationLifecycleCommandReceipt],
    *,
    retained_command_identity: str,
    release_capacity_command_identity: str | None,
    result_session: Session,
    enforce_encoded_limit: bool = False,
    pending_admission_identities: frozenset[str] = frozenset(),
) -> tuple[_InvocationLifecycleCommandReceipt, ...]:
    """Retain the newest replay epochs while reserving the active release."""

    protected_identities = {retained_command_identity, *pending_admission_identities}
    if release_capacity_command_identity is not None:
        protected_identities.add(release_capacity_command_identity)
    item_limit = INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_ITEMS
    required_items = 1 + int(release_capacity_command_identity is not None)
    if item_limit < required_items:
        raise ValueError("Lifecycle receipt ledger cannot retain active release capacity.")

    def ordered() -> tuple[_InvocationLifecycleCommandReceipt, ...]:
        return tuple(receipts[key] for key in sorted(receipts))

    def fits(candidate: tuple[_InvocationLifecycleCommandReceipt, ...]) -> bool:
        if len(candidate) + int(release_capacity_command_identity is not None) > item_limit:
            return False
        if not enforce_encoded_limit:
            return True
        try:
            canonical_bounded_durable_json_bytes(
                _receipt_ledger_material(
                    candidate,
                    release_capacity_command_identity=release_capacity_command_identity,
                ),
                "invocation lifecycle receipt ledger",
                max_bytes=INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_BYTES,
                max_nodes=_INVOCATION_LIFECYCLE_RECEIPT_LEDGER_MAX_NODES,
            )
            if release_capacity_command_identity is not None:
                reserved_receipt = receipts[release_capacity_command_identity]
                _require_projected_invocation_release_capacity(
                    candidate,
                    reserved_receipt,
                    result_session=result_session,
                )
        except DurableValueError:
            return False
        return True

    candidate = ordered()
    while not fits(candidate):
        protected_epochs = {
            item.active_profile.run_epoch
            for item in candidate
            if item.command_identity in protected_identities
        }
        removable_epochs = sorted(
            {
                item.active_profile.run_epoch
                for item in candidate
                if item.active_profile.run_epoch not in protected_epochs
            }
        )
        if not removable_epochs:
            # The current command and its mandatory release projection do not
            # fit by themselves. Reject before the store mutates session state.
            raise ValueError("Lifecycle receipt ledger cannot retain active command authority.")
        oldest_epoch = removable_epochs[0]
        for identity, item in tuple(receipts.items()):
            if (
                identity not in protected_identities
                and item.active_profile.run_epoch == oldest_epoch
            ):
                del receipts[identity]
        candidate = ordered()
    return candidate


def _require_release_authority(
    command: ReleaseInvocationCommand,
    *,
    token: object,
    attribute: str,
    message: str,
) -> None:
    authority = getattr(command, attribute)
    if (
        type(authority) is not _ReleaseInvocationAuthority
        or authority.token is not token
        or authority.command_sha256 != _invocation_lifecycle_command_sha256(command)
    ):
        raise SessionRunFenced(message)


def require_invocation_release_store_authority(command: ReleaseInvocationCommand) -> None:
    """Reject direct store release calls that bypass cleanup and settlement proof."""

    _require_release_authority(
        command,
        token=_RELEASE_STORE_AUTHORITY_TOKEN,
        attribute="_store_authority",
        message="Invocation release lacks authenticated cleanup/settlement authority.",
    )


def invocation_release_replay_from_state(
    session: Session,
    checkpoint: dict[str, Any] | None,
    command: ReleaseInvocationCommand,
    *,
    _ledger: _InvocationLifecycleReceiptLedger | None = None,
) -> InvocationReleaseResult | None:
    """Validate an exact release receipt while the store owns its atomic state."""

    ledger = (
        _invocation_lifecycle_receipt_ledger_from_checkpoint(checkpoint)
        if _ledger is None
        else _ledger
    )
    receipt = next(
        (
            item
            for item in ledger.receipts
            if item.command_identity == _invocation_lifecycle_command_identity(command)
        ),
        None,
    )
    if receipt is None:
        return None
    if receipt.command_sha256 != _invocation_lifecycle_command_sha256(command):
        raise InvocationLifecycleCommandConflict(
            "Invocation release identity was reused with new authority."
        )
    if (
        receipt.kind is not InvocationLifecycleCommandKind.RELEASE
        or receipt.session_instance_id != command.expected_session_instance_id
        or receipt.active_profile != command.expected_active_profile
        or receipt.result_session.run_epoch != command.expected_run_epoch + 1
        or session.id != command.session_id
        or session.instance_id != command.expected_session_instance_id
        or session.run_epoch < receipt.result_session.run_epoch
    ):
        raise RuntimeError("Durable invocation release receipt conflicts with its session.")
    _require_receipt_result_matches_command(receipt, command, session)
    return InvocationReleaseResult(
        session=receipt.result_session,
        active_profile=receipt.active_profile,
        replayed=True,
    )


def _require_released_invocation_command_receipt(
    session: Session,
    checkpoint: dict[str, Any] | None,
    *,
    session_id: str,
    session_instance_id: str,
    active_profile: ActiveInvocationExecutionProfile,
    events: tuple[Event, ...] = (),
) -> _InvocationLifecycleCommandReceipt:
    """Require one exact, durably completed release at its successor epoch."""

    released_run_epoch = active_profile.run_epoch + 1
    require_invocation_command_authority(
        session,
        checkpoint,
        session_id=session_id,
        session_instance_id=session_instance_id,
        run_epochs=frozenset({released_run_epoch}),
        active_profile=active_profile,
        events=events,
    )
    receipt = _invocation_lifecycle_receipt_from_checkpoint(
        checkpoint,
        command_identity=(
            f"{InvocationLifecycleCommandKind.RELEASE.value}:"
            f"{session_id}:{session_instance_id}:{active_profile.run_epoch}"
        ),
    )
    if (
        receipt is None
        or receipt.kind is not InvocationLifecycleCommandKind.RELEASE
        or receipt.session_id != session_id
        or receipt.session_instance_id != session_instance_id
        or receipt.active_profile != active_profile
        or receipt.result_session.instance_id != session_instance_id
        or receipt.result_session.run_epoch != released_run_epoch
        or session.run_epoch != receipt.result_session.run_epoch
    ):
        raise SessionRunFenced("Invocation command lacks exact durable released-profile authority.")
    _require_receipt_result_matches_live_session(receipt, session, allow_detached_parent=True)
    return receipt


def _historical_completed_release_from_state(
    session: Session,
    checkpoint: dict[str, Any] | None,
    *,
    session_id: str,
    session_instance_id: str,
    active_profile: ActiveInvocationExecutionProfile,
) -> InvocationReleaseResult | None:
    """Authenticate one historical COMPLETED RELEASE receipt, including after later turns."""

    return _historical_terminal_release_from_state(
        session,
        checkpoint,
        session_id=session_id,
        session_instance_id=session_instance_id,
        active_profile=active_profile,
        status=SessionStatus.COMPLETED,
    )


def _historical_terminal_release_from_state(
    session: Session,
    checkpoint: dict[str, Any] | None,
    *,
    session_id: str,
    session_instance_id: str,
    active_profile: ActiveInvocationExecutionProfile,
    status: SessionStatus,
) -> InvocationReleaseResult | None:
    receipt = _historical_terminal_release_receipt_from_state(
        session,
        checkpoint,
        session_id=session_id,
        session_instance_id=session_instance_id,
        active_profile=active_profile,
        status=status,
    )
    if receipt is None:
        return None
    return InvocationReleaseResult(
        session=receipt.result_session,
        active_profile=receipt.active_profile,
        replayed=True,
    )


def _historical_terminal_release_receipt_from_state(
    session: Session,
    checkpoint: dict[str, Any] | None,
    *,
    session_id: str,
    session_instance_id: str,
    active_profile: ActiveInvocationExecutionProfile,
    status: SessionStatus,
) -> _InvocationLifecycleCommandReceipt | None:
    """Authenticate a released endpoint independently of the latest session status."""

    if status not in {SessionStatus.COMPLETED, SessionStatus.FAILED}:
        raise ValueError("Expected a completed or failed invocation.")
    if type(session) is not Session or type(active_profile) is not ActiveInvocationExecutionProfile:
        raise TypeError("Historical release check requires Session and active profile.")
    if (
        session.id != session_id
        or session.instance_id != session_instance_id
        or active_profile.session_id != session_id
    ):
        raise SessionRunFenced("Historical release check belongs to another session incarnation.")
    released_run_epoch = active_profile.run_epoch + 1
    if session.run_epoch < released_run_epoch:
        return None
    receipt = _invocation_lifecycle_receipt_from_checkpoint(
        checkpoint,
        command_identity=(
            f"{InvocationLifecycleCommandKind.RELEASE.value}:"
            f"{session_id}:{session_instance_id}:{active_profile.run_epoch}"
        ),
    )
    if receipt is None:
        return None
    if (
        receipt.kind is not InvocationLifecycleCommandKind.RELEASE
        or receipt.session_id != session_id
        or receipt.session_instance_id != session_instance_id
        or receipt.result_session.id != session_id
        or receipt.result_session.instance_id != session_instance_id
        or receipt.result_session.run_epoch != released_run_epoch
    ):
        raise RuntimeError("Durable invocation release receipt conflicts with its session.")
    if receipt.active_profile != active_profile or receipt.result_session.status is not status:
        return None
    _require_receipt_result_matches_immutable_session_fields(receipt.result_session, session)
    if (
        receipt.active_profile.profile.schema_version >= 6
        and receipt.active_profile.profile.runtime_build_provenance
        != runtime_build_provenance_identity(receipt.result_session.runtime_build_provenance)
    ):
        raise RuntimeError("Durable invocation release receipt forged build provenance.")
    if session.run_epoch == released_run_epoch:
        _require_receipt_result_matches_live_session(receipt, session)
        if (
            session.status is not status
            or active_invocation_execution_profile_from_checkpoint(checkpoint) != active_profile
        ):
            return None
    return receipt


def require_released_invocation_command_authority(
    session: Session,
    checkpoint: dict[str, Any] | None,
    *,
    session_id: str,
    session_instance_id: str,
    active_profile: ActiveInvocationExecutionProfile,
    events: tuple[Event, ...] = (),
) -> None:
    """Require one exact, durably completed release at its successor epoch."""

    _require_released_invocation_command_receipt(
        session,
        checkpoint,
        session_id=session_id,
        session_instance_id=session_instance_id,
        active_profile=active_profile,
        events=events,
    )


def require_invocation_rebind_lineage(
    checkpoint: dict[str, Any] | None,
    *,
    session_instance_id: str,
    original: ActiveInvocationExecutionProfile,
    current: ActiveInvocationExecutionProfile,
) -> None:
    """Prove same-invocation epoch transfers from retained store-owned receipts.

    Rebinding preserves an invocation's complete profile and interaction. A new
    admission is not a rebind, even if it happens to use identical values.
    This is provenance for retained output/cleanup, not current execution authority.
    """

    if (
        current.session_id != original.session_id
        or current.interaction_id != original.interaction_id
        or current.profile != original.profile
        or current.run_epoch < original.run_epoch
    ):
        raise SessionRunFenced("Invocation rebind lineage conflicts with its origin.")
    if current.run_epoch == original.run_epoch:
        return
    ledger = _invocation_lifecycle_receipt_ledger_from_checkpoint(checkpoint)
    relevant = [
        receipt
        for receipt in ledger.receipts
        if original.run_epoch <= receipt.active_profile.run_epoch <= current.run_epoch
    ]
    if any(
        receipt.session_id != original.session_id
        or receipt.session_instance_id != session_instance_id
        or receipt.active_profile.interaction_id != original.interaction_id
        or receipt.active_profile.profile != original.profile
        for receipt in relevant
    ):
        raise SessionRunFenced("Invocation rebind lineage contains conflicting authority.")
    transfers = sorted(
        (
            receipt
            for receipt in relevant
            if receipt.kind is not InvocationLifecycleCommandKind.RELEASE
            and receipt.active_profile.run_epoch > original.run_epoch
        ),
        key=lambda receipt: receipt.active_profile.run_epoch,
    )
    epoch = original.run_epoch
    for receipt in transfers:
        target = receipt.active_profile.run_epoch
        released = any(
            prior.kind is InvocationLifecycleCommandKind.RELEASE
            and prior.active_profile.run_epoch == epoch
            and prior.result_session.run_epoch == target - 1
            for prior in relevant
        )
        if receipt.kind is not InvocationLifecycleCommandKind.REBIND or not (
            target == epoch + 1 or (target == epoch + 2 and released)
        ):
            raise SessionRunFenced("Invocation rebind lineage is incomplete.")
        epoch = target
    if epoch != current.run_epoch:
        raise SessionRunFenced("Invocation rebind lineage is unavailable.")


def released_invocation_evidence(
    session: Session,
    checkpoint: dict[str, Any] | None,
    *,
    session_id: str,
    session_instance_id: str,
    active_profile: ActiveInvocationExecutionProfile,
) -> InvocationReleaseEvidence:
    """Project exact durable cleanup proof without exposing checkpoint internals."""

    receipt = _require_released_invocation_command_receipt(
        session,
        checkpoint,
        session_id=session_id,
        session_instance_id=session_instance_id,
        active_profile=active_profile,
    )
    return InvocationReleaseEvidence(
        session_id=receipt.session_id,
        session_instance_id=receipt.session_instance_id,
        interaction_id=receipt.active_profile.interaction_id,
        command_identity=receipt.command_identity,
        command_sha256=receipt.command_sha256,
        record_sha256=receipt.record_sha256,
        profile_fingerprint=receipt.active_profile.profile.fingerprint,
        run_epoch=receipt.active_profile.run_epoch,
        released_run_epoch=receipt.result_session.run_epoch,
    )


def require_invocation_admission_source_authority(
    session: Session,
    checkpoint: dict[str, Any] | None,
    *,
    session_id: str,
    session_instance_id: str,
    expected_active_profile: ActiveInvocationExecutionProfile | None,
) -> None:
    """Require a virgin session or one exact typed-release predecessor."""

    current_active_profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
    if expected_active_profile is None:
        if current_active_profile is not None or invocation_lifecycle_receipt_history_present(
            checkpoint
        ):
            raise SessionRunFenced(
                "Invocation admission lacks exact predecessor release authority."
            )
        return
    require_released_invocation_command_authority(
        session,
        checkpoint,
        session_id=session_id,
        session_instance_id=session_instance_id,
        active_profile=expected_active_profile,
    )


def _checkpoint_after_predecessor_terminal_decision(
    session: Session,
    checkpoint: dict[str, Any] | None,
    *,
    expected_active_profile: ActiveInvocationExecutionProfile | None,
) -> dict[str, Any] | None:
    """Retire only the settled winner owned by the admitted predecessor.

    A settled decision is the acknowledgement-loss authority for the terminal
    invocation. The next typed admission is the first boundary allowed to
    consume it, atomically with installing the successor invocation.
    """

    active_decision = invocation_terminal_decision_from_checkpoint(checkpoint)
    if active_decision is not None:
        raise SessionRunFenced(
            "Invocation admission found an unsettled predecessor terminal decision."
        )
    settled = settled_invocation_terminal_decision_from_checkpoint(checkpoint)
    if settled is None:
        return None if checkpoint is None else copy_durable_json_object(checkpoint, "checkpoint")
    if expected_active_profile is None:
        raise SessionRunFenced(
            "Invocation admission lacks the profile authority for its settled predecessor."
        )
    expected_outcome = {
        SessionStatus.FAILED: InvocationTerminalOutcome.FAILED,
        SessionStatus.INTERRUPTED: InvocationTerminalOutcome.INTERRUPTED,
    }.get(session.status)
    if expected_outcome is None or settled.outcome is not expected_outcome:
        raise SessionRunFenced(
            "Invocation admission found a status-inconsistent settled predecessor."
        )
    # Recovery may advance the session epoch while retaining a predecessor
    # profile that was itself rebound from the terminal decision's owner.
    # Source authority has already authenticated that exact durable profile.
    if not invocation_terminal_decision_matches_recovery_profile(
        settled,
        session_id=session.id,
        session_instance_id=session.instance_id,
        current_run_epoch=expected_active_profile.run_epoch,
        interaction_id=expected_active_profile.interaction_id,
        execution_profile_fingerprint=expected_active_profile.profile.fingerprint,
    ):
        raise SessionRunFenced(
            "Invocation admission found a settled decision from another predecessor."
        )
    updated = copy_durable_json_object(checkpoint, "checkpoint")
    updated.pop(SETTLED_INVOCATION_TERMINAL_DECISION_CHECKPOINT_KEY)
    return updated or None


class InvocationMutationResult(BaseModel):
    """One admitted or rebound invocation and its exact active authority."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    session: Session
    active_profile: ActiveInvocationExecutionProfile
    replayed: StrictBool = False

    @field_validator("session", mode="before")
    @classmethod
    def copy_result_session(cls, value: Session) -> Session:
        return copy_session(value)

    @model_validator(mode="after")
    def validate_result_authority(self) -> InvocationMutationResult:
        if self.active_profile.session_id != self.session.id:
            raise ValueError("Invocation result authority belongs to another session.")
        if self.active_profile.run_epoch != self.session.run_epoch:
            raise ValueError("Invocation result authority belongs to another run epoch.")
        return self


class InvocationReleaseResult(BaseModel):
    """Exact durable result of releasing one invocation run epoch."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    session: Session
    active_profile: ActiveInvocationExecutionProfile
    replayed: StrictBool

    @field_validator("session", mode="before")
    @classmethod
    def copy_result_session(cls, value: Session) -> Session:
        return copy_session(value)

    @model_validator(mode="after")
    def validate_release_result(self) -> InvocationReleaseResult:
        if self.active_profile.session_id != self.session.id:
            raise ValueError("Release result authority belongs to another session.")
        if self.session.run_epoch != self.active_profile.run_epoch + 1:
            raise ValueError("Release result does not carry the fenced successor epoch.")
        if self.session.status not in {
            SessionStatus.RUNNING,
            SessionStatus.COMPLETED,
            SessionStatus.FAILED,
            SessionStatus.INTERRUPTED,
        }:
            raise ValueError("Release result does not carry a settled invocation state.")
        return self


InvocationLifecycleResult: TypeAlias = (
    InvocationMutationResult
    | InvocationReleaseResult
    | ExecutionProfileRejectionResult
    | InteractionTransitionResult
)


def copy_invocation_lifecycle_command(command: object) -> InvocationLifecycleCommand:
    """Revalidate and detach one command before any store receives it."""

    copied = _INVOCATION_COMMAND_ADAPTER.validate_python(command)
    if type(command) is ReleaseInvocationCommand and type(copied) is ReleaseInvocationCommand:
        digest = _invocation_lifecycle_command_sha256(copied)
        for attribute, token in (
            ("_cleanup_authority", _RELEASE_CLEANUP_AUTHORITY_TOKEN),
            ("_store_authority", _RELEASE_STORE_AUTHORITY_TOKEN),
        ):
            authority = getattr(command, attribute)
            if (
                type(authority) is _ReleaseInvocationAuthority
                and authority.token is token
                and authority.command_sha256 == digest
            ):
                setattr(
                    copied,
                    attribute,
                    _ReleaseInvocationAuthority(token=token, command_sha256=digest),
                )
    return copied


def replay_invocation_lifecycle_command_from_state(
    session: Session,
    checkpoint: dict[str, Any] | None,
    replay_command: CreateInvocationCommand
    | AdmitInvocationCommand
    | RebindInvocationCommand
    | ReleaseInvocationCommand,
) -> InvocationMutationResult | InvocationReleaseResult | None:
    """Authenticate an exact command receipt against transaction-owned state."""

    identity = _invocation_lifecycle_command_identity(replay_command)
    receipt = _invocation_lifecycle_receipt_from_checkpoint(
        checkpoint,
        command_identity=identity,
    )
    if receipt is None:
        return None
    if receipt.command_sha256 != _invocation_lifecycle_command_sha256(replay_command):
        raise InvocationLifecycleCommandConflict(
            "Invocation lifecycle command identity was reused with new authority."
        )
    if (
        receipt.kind is not replay_command.kind
        or receipt.session_id != replay_command.session_id
        or receipt.session_instance_id != replay_command.expected_session_instance_id
        or session.instance_id != replay_command.expected_session_instance_id
    ):
        raise RuntimeError("Durable invocation lifecycle receipt conflicts with its session.")
    if session.run_epoch < receipt.result_session.run_epoch:
        raise RuntimeError("Durable invocation lifecycle receipt is ahead of its session.")
    if type(replay_command) is CreateInvocationCommand:
        expected_active = replay_command.active_profile
    elif type(replay_command) in {AdmitInvocationCommand, RebindInvocationCommand}:
        profiled_command = cast(
            "AdmitInvocationCommand | RebindInvocationCommand",
            replay_command,
        )
        expected_active = profiled_command.target_active_profile
    elif type(replay_command) is ReleaseInvocationCommand:
        expected_active = replay_command.expected_active_profile
    else:
        raise AssertionError("Replay validation received an unsupported command type.")
    if receipt.active_profile != expected_active:
        raise RuntimeError("Durable invocation lifecycle receipt lost active authority.")
    _require_receipt_result_matches_command(receipt, replay_command, session)
    if type(replay_command) is ReleaseInvocationCommand:
        return InvocationReleaseResult(
            session=receipt.result_session,
            active_profile=receipt.active_profile,
            replayed=True,
        )
    return InvocationMutationResult(
        session=receipt.result_session,
        active_profile=receipt.active_profile,
        replayed=True,
    )


def reconcile_invocation_admission_from_state(
    session: Session,
    checkpoint: dict[str, Any] | None,
    *,
    session_id: str,
    session_instance_id: str,
    expected_run_epoch: int,
    command_sha256: str,
    profile_sha256: str,
) -> InvocationMutationResult | None:
    """Read exact positive admission evidence without constructing a new command.

    The source owner retains the expected command digest before dispatch. An
    absent receipt is not exclusion and never authorizes another dispatch.
    """
    if session.id != session_id or session.instance_id != session_instance_id:
        raise SessionRunFenced("Admission readback belongs to another session incarnation.")
    target_epoch = expected_run_epoch + 1
    identity = (
        f"{InvocationLifecycleCommandKind.ADMIT.value}:"
        f"{session_id}:{session_instance_id}:{target_epoch}"
    )
    receipt = _invocation_lifecycle_receipt_from_checkpoint(checkpoint, command_identity=identity)
    if receipt is None:
        return None
    if (
        receipt.command_sha256 != command_sha256
        or receipt.kind is not InvocationLifecycleCommandKind.ADMIT
        or receipt.session_id != session_id
        or receipt.session_instance_id != session_instance_id
        or receipt.active_profile.session_id != session_id
        or receipt.active_profile.run_epoch != target_epoch
        or receipt.active_profile.profile.fingerprint != profile_sha256
        or receipt.result_session.id != session_id
        or receipt.result_session.instance_id != session_instance_id
        or receipt.result_session.run_epoch != target_epoch
        or session.run_epoch < target_epoch
    ):
        raise InvocationLifecycleCommandConflict(
            "Admission receipt conflicts with retained authority."
        )
    return InvocationMutationResult(
        session=receipt.result_session,
        active_profile=receipt.active_profile,
        replayed=True,
    )


def superseding_invocation_admission_digest_from_state(
    session: Session,
    checkpoint: dict[str, Any] | None,
    *,
    session_id: str,
    session_instance_id: str,
    expected_run_epoch: int,
    command_sha256: str,
) -> str | None:
    """Return positive evidence that a different admission won this exact epoch.

    A conflicting/malformed receipt is not exclusion evidence. Authenticate the
    winning receipt against its own complete authority before returning its digest.
    """
    identity = (
        f"{InvocationLifecycleCommandKind.ADMIT.value}:"
        f"{session_id}:{session_instance_id}:{expected_run_epoch + 1}"
    )
    receipt = _invocation_lifecycle_receipt_from_checkpoint(checkpoint, command_identity=identity)
    if receipt is None or receipt.command_sha256 == command_sha256:
        return None
    result = reconcile_invocation_admission_from_state(
        session,
        checkpoint,
        session_id=session_id,
        session_instance_id=session_instance_id,
        expected_run_epoch=expected_run_epoch,
        command_sha256=receipt.command_sha256,
        profile_sha256=receipt.active_profile.profile.fingerprint,
    )
    assert result is not None
    return receipt.command_sha256


_LOWERCASE_SHA256_PATTERN = r"^[0-9a-f]{64}$"


def _create_result_projection_sha256(source: CreateInvocationCommand | Session) -> str:
    if isinstance(source, CreateInvocationCommand):
        identity: SessionIdentity | Session = source.identity
        owner: RunRequest | Session = source.request
        status = SessionStatus.RUNNING
        causal_budget_id = (
            source.request.causal_budget_id or source.request.task_id or source.session_id
        )
        ceiling = source.request.tool_capability_ceiling
    else:
        identity = source
        owner = source
        status = source.status
        causal_budget_id = source.causal_budget_id
        ceiling = tool_capability_ceiling_from_session_metadata(source.metadata)
    assert ceiling is not None
    projection = {
        "status": status.value,
        "agent_name": owner.agent_name,
        "provider_name": identity.provider_name,
        "model": identity.model,
        "parent_session_id": owner.parent_session_id,
        "causal_budget_id": causal_budget_id,
        "runtime_name": identity.runtime_name,
        "runtime_version": identity.runtime_version,
        "runtime_build_provenance": identity.runtime_build_provenance.model_dump(mode="json"),
        "environment_name": owner.environment_name,
        "labels": dict(owner.labels),
        "user_metadata": session_user_metadata(owner.metadata),
        "tool_capability_ceiling": ceiling.model_dump(mode="json"),
    }
    return sha256(
        canonical_durable_json_bytes(projection, "invocation create result projection")
    ).hexdigest()


class InvocationCreationExpectation(BaseModel):
    """Detached, round-trippable pre-dispatch expectation for CREATE readback."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    record_type: Literal["cayu.invocation-creation-expectation"] = (
        "cayu.invocation-creation-expectation"
    )
    schema_version: Literal[1] = INVOCATION_LIFECYCLE_COMMAND_VERSION
    session_id: str
    session_instance_id: str
    interaction_id: str
    command_sha256: str = Field(pattern=_LOWERCASE_SHA256_PATTERN)
    profile_fingerprint: str = Field(pattern=_LOWERCASE_SHA256_PATTERN)
    result_projection_sha256: str = Field(pattern=_LOWERCASE_SHA256_PATTERN)

    @field_validator("session_id", "interaction_id")
    @classmethod
    def validate_identity_text(cls, value: str, info) -> str:
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("session_instance_id")
    @classmethod
    def validate_instance_id(cls, value: str) -> str:
        return SessionInvocationBinding.validate_session_instance_id(value)


@dataclass(frozen=True, slots=True)
class InvocationCreationProof:
    """Historical proof that one expected CREATE was durably admitted.

    Grants no execution authority, carries no actionable snapshot, and makes
    no claim of completion.
    """

    command_identity: str
    record_sha256: str
    expectation: InvocationCreationExpectation
    admitted_run_epoch: Literal[1] = 1


def invocation_creation_expectation(
    command: CreateInvocationCommand,
) -> InvocationCreationExpectation:
    """Derive detached pre-dispatch readback authority from one CREATE command."""

    if type(command) is not CreateInvocationCommand:
        raise TypeError("Creation expectation requires a typed CreateInvocationCommand.")
    copied = copy_invocation_lifecycle_command(command)
    assert type(copied) is CreateInvocationCommand
    return InvocationCreationExpectation(
        session_id=copied.session_id,
        session_instance_id=copied.expected_session_instance_id,
        interaction_id=copied.active_profile.interaction_id,
        command_sha256=_invocation_lifecycle_command_sha256(copied),
        profile_fingerprint=copied.active_profile.profile.fingerprint,
        result_projection_sha256=_create_result_projection_sha256(copied),
    )


def reconcile_invocation_creation_from_state(
    session: Session | None,
    checkpoint: dict[str, Any] | None,
    expected: InvocationCreationExpectation,
) -> InvocationCreationProof | None:
    """Read exact positive CREATE admission evidence without the full command.

    Returns ``None`` when the session, checkpoint, or retained CREATE receipt is
    absent; missing proof is unknown and never authorizes retry.
    """

    if type(expected) is not InvocationCreationExpectation:
        raise TypeError("Creation reconciliation requires a typed InvocationCreationExpectation.")
    expected = InvocationCreationExpectation.model_validate(expected.model_dump(mode="python"))
    if session is None:
        if checkpoint is not None:
            raise ValueError(
                "Creation reconciliation cannot inspect a checkpoint without its session."
            )
        return None
    if type(session) is not Session:
        raise TypeError("session must be a Session or None.")
    if session.id != expected.session_id or session.instance_id != expected.session_instance_id:
        raise SessionRunFenced("Creation readback belongs to another session incarnation.")
    identity = (
        f"{InvocationLifecycleCommandKind.CREATE.value}:"
        f"{expected.session_id}:{expected.session_instance_id}:1"
    )
    ledger = _shared_receipt_ledger_from_checkpoint(checkpoint)
    receipt = next((item for item in ledger.receipts if item.command_identity == identity), None)
    if receipt is None:
        return None
    if receipt.command_sha256 != expected.command_sha256:
        raise InvocationLifecycleCommandConflict(
            "Invocation lifecycle command identity was reused with new authority."
        )
    if (
        receipt.kind is not InvocationLifecycleCommandKind.CREATE
        or receipt.session_id != expected.session_id
        or receipt.session_instance_id != expected.session_instance_id
        or receipt.active_profile.session_id != expected.session_id
        or receipt.active_profile.run_epoch != 1
        or receipt.result_session.id != expected.session_id
        or receipt.result_session.instance_id != expected.session_instance_id
        or receipt.result_session.run_epoch != 1
        or receipt.result_session.status is not SessionStatus.RUNNING
    ):
        raise RuntimeError("Durable invocation lifecycle receipt conflicts with its session.")
    if session.run_epoch < 1:
        raise RuntimeError("Durable invocation lifecycle receipt is ahead of its session.")
    if (
        receipt.active_profile.interaction_id != expected.interaction_id
        or receipt.active_profile.profile.fingerprint != expected.profile_fingerprint
    ):
        raise InvocationLifecycleCommandConflict(
            "Creation receipt conflicts with retained authority."
        )
    result = receipt.result_session
    _require_receipt_result_matches_immutable_session_fields(
        result, session, allow_detached_parent=True
    )
    original_baseline = execution_profile_baseline_from_session_metadata(result.metadata)
    original_runtime = execution_profile_runtime_component(
        result.runtime_name,
        result.runtime_version,
        result.runtime_build_provenance,
    )
    if original_baseline.component(ExecutionProfileComponentClass.RUNTIME) != original_runtime:
        raise RuntimeError("Durable invocation lifecycle receipt forged session authority.")
    witness_receipt = max(
        (
            item
            for item in ledger.receipts
            if item.kind is InvocationLifecycleCommandKind.ADMIT
            and item.session_id == expected.session_id
            and item.session_instance_id == expected.session_instance_id
            and item.result_session.id == expected.session_id
            and item.result_session.instance_id == expected.session_instance_id
            and item.active_profile.run_epoch == item.result_session.run_epoch <= session.run_epoch
        ),
        key=lambda item: item.result_session.run_epoch,
        default=receipt,
    )
    witness = witness_receipt.result_session
    if witness_receipt is not receipt:
        expected_witness_identity = (
            f"{InvocationLifecycleCommandKind.ADMIT.value}:"
            f"{expected.session_id}:{expected.session_instance_id}:{witness.run_epoch}"
        )
        if (
            witness_receipt.command_identity != expected_witness_identity
            or not witness_receipt.command_sha256
        ):
            raise RuntimeError("Durable invocation lifecycle receipt conflicts with its session.")
    _require_receipt_result_matches_live_session(
        witness_receipt, session, allow_detached_parent=True
    )
    try:
        live_expected = execution_profile_from_session_metadata(session.metadata)
        live_runtime = execution_profile_runtime_component(
            session.runtime_name,
            session.runtime_version,
            session.runtime_build_provenance,
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "Durable invocation lifecycle receipt forged session authority."
        ) from exc
    if live_expected.component(ExecutionProfileComponentClass.RUNTIME) != live_runtime or (
        live_expected.schema_version >= 6
        and live_expected.runtime_build_provenance
        != runtime_build_provenance_identity(session.runtime_build_provenance)
    ):
        raise RuntimeError("Durable invocation lifecycle receipt forged session authority.")
    if (
        execution_profile_from_session_metadata(result.metadata) != receipt.active_profile.profile
        or _create_result_projection_sha256(result) != expected.result_projection_sha256
    ):
        raise RuntimeError("Durable invocation create receipt forged its result snapshot.")
    return InvocationCreationProof(
        command_identity=receipt.command_identity,
        record_sha256=receipt.record_sha256,
        expectation=expected,
    )


def _reconcile_invocation_creation_profile_from_state(
    session: Session | None,
    checkpoint: dict[str, Any] | None,
    expected: InvocationCreationExpectation,
) -> tuple[InvocationCreationProof, ActiveInvocationExecutionProfile] | None:
    """Return validated CREATE proof alongside its authenticated active invocation profile."""

    proof = reconcile_invocation_creation_from_state(session, checkpoint, expected)
    if proof is None:
        return None
    receipt = _invocation_lifecycle_receipt_from_checkpoint(
        checkpoint, command_identity=proof.command_identity
    )
    if receipt is None:
        return None
    return proof, receipt.active_profile


def _apply_checkpoint_patch(
    patch: InvocationCheckpointPatch,
    checkpoint: dict[str, Any] | None,
) -> dict[str, Any] | None:
    return apply_runtime_publication_checkpoint_mutation(patch.mutation, checkpoint)


def _invocation_session_state_sha256(session: Session) -> str:
    return sha256(
        canonical_durable_json_bytes(
            session.model_dump(mode="json"),
            "invocation lifecycle source session",
        )
    ).hexdigest()


def require_invocation_command_authority(
    session: Session,
    checkpoint: dict[str, Any] | None,
    *,
    session_id: str,
    session_instance_id: str,
    run_epochs: frozenset[int],
    active_profile: ActiveInvocationExecutionProfile | None,
    events: tuple[Event, ...] = (),
) -> None:
    if session.id != session_id or session.instance_id != session_instance_id:
        raise SessionRunFenced("Invocation command belongs to another session incarnation.")
    if session.run_epoch not in run_epochs:
        rendered = ", ".join(str(item) for item in sorted(run_epochs))
        raise SessionRunFenced(
            "Invocation command lost its run epoch: expected one of "
            f"{{{rendered}}}, current {session.run_epoch}."
        )
    if active_profile is not None:
        current = active_invocation_execution_profile_from_checkpoint(checkpoint)
        if current != active_profile:
            raise SessionRunFenced("Invocation command lost its active profile authority.")
    if any(
        event.session_id != session.id
        or event.agent_name != session.agent_name
        or event.environment_name != session.environment_name
        for event in events
    ):
        raise SessionRunFenced("Invocation command event conflicts with session authority.")
