"""Session-scoped environment provisioning, binding, and finalization.

The lifecycle owns concrete environment resources and their durable reconnect
state. Session orchestration, task ownership, hook execution, and terminal
status decisions belong to the session engine behind :class:`CayuApp`.
"""

from __future__ import annotations

import asyncio
import builtins
import hashlib
import inspect
import json
import logging
import weakref
from collections.abc import Awaitable, Callable, Collection, Coroutine, Iterator
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from datetime import datetime
from hashlib import sha256
from math import isfinite
from typing import Any, Literal
from uuid import UUID, uuid4, uuid5

from cayu._exception_groups import (
    exception_group_children,
    exception_tree_contains,
    failure_control_cause,
    iter_exception_tree,
)
from cayu._task_wait import (
    CapturedAwaitableOutcome,
    await_shielded_task_outcome,
    capture_awaitable_outcome,
    redeliver_task_cancellation,
    restore_task_cancellation_requests,
    unexpected_child_cancellation_error,
)
from cayu._validation import (
    canonical_durable_json_bytes,
    copy_durable_json_object,
    copy_durable_metadata,
    copy_durable_record,
    copy_json_value,
    copy_label_map,
    require_clean_nonblank,
)
from cayu._workspace_mutation import (
    WorkspaceMutationSettlementError,
)
from cayu.capabilities import CapabilityState
from cayu.configuration import DEFAULT_MAX_ENVIRONMENT_LIFECYCLE_OWNERS
from cayu.egress.transitions import (
    _EGRESS_AUTHORITY_PARKED_OUTCOME,
    EgressAuthorityAdoptionHandler,
)
from cayu.environments._cleanup_handoff import KeptTeardowns, keep_cleanup_owners
from cayu.environments._copy_back_attempt import asked_of_environment, asked_of_session
from cayu.environments._finalization_disposal import finalization_disposal_checkpoint
from cayu.environments._phase_timing import EnvironmentPhaseTimer
from cayu.environments.admission import (
    ExecutionAdmissionCandidate,
    ExecutionAdmissionDecision,
    ExecutionAdmissionError,
    ExecutionCapabilityEvidence,
    ExecutionEnvironmentAuthority,
    ExecutionExecutableEvidenceState,
    ExecutionRequirements,
    _copy_execution_admission_candidate,
    _structured_execution_refusal,
    evaluate_execution_admission,
)
from cayu.environments.base import (
    Environment,
    WorkspaceInstructions,
    copy_environment,
    load_workspace_instructions,
)
from cayu.environments.bindings import (
    _PARKED_COMPLETED_OUTCOME,
    BoundWorkspace,
    WorkspaceBinding,
    WorkspaceSnapshot,
    _EnvironmentLifecycleBindAttempt,
    _runtime_owned_workspace_observer_name,
    copy_workspace_snapshot,
)
from cayu.environments.deferred import (
    DeferredWorkspaceBinding,
    current_materialization_trigger,
)
from cayu.environments.docker_coding import DockerCodingEnvironmentFactory
from cayu.environments.factory import (
    EnvironmentAllocationScope,
    EnvironmentAllocationState,
    EnvironmentFactory,
    EnvironmentFactoryOperation,
    EnvironmentFactoryReleaseAction,
    EnvironmentFactoryRequest,
    EnvironmentFactoryResult,
    attach_environment_factory_cleanup_settlement_task,
    combine_environment_factory_cleanup_settlement_tasks,
    environment_factory_cleanup_retry_available,
    environment_factory_cleanup_settlement_task,
    environment_factory_cleanup_settlement_tasks,
    register_environment_factory_cleanup_retry,
    retry_environment_factory_cleanup_settlement_task,
)
from cayu.environments.lifecycle import (
    MAX_ENVIRONMENT_PROGRESS_EVENTS,
    EnvironmentLifecycleOperation,
    EnvironmentLifecyclePhase,
    EnvironmentLifecycleProgress,
    EnvironmentLifecycleProgressStatus,
    EnvironmentLifecycleTransition,
    EnvironmentLifecycleTransitionOutcome,
    EnvironmentLifecycleTransitionPhase,
    RuntimeEnvironmentLifecycleProgressReporter,
    _reset_environment_lifecycle_progress_reporter,
    _set_environment_lifecycle_progress_reporter,
    environment_lifecycle_progress_from_event,
)
from cayu.environments.process_ownership import current_process_local_owner
from cayu.environments.rebuild import declared_rebuild_record
from cayu.events import (
    Event,
    EventType,
    copy_event,
    event_with_runtime_envelope_authority,
    event_with_runtime_generated_id,
    event_with_runtime_payload_authority,
)
from cayu.execution_profiles import (
    ExecutionProfileIdentity,
    event_with_execution_profile_authority,
    event_with_execution_profile_fingerprint_authority,
)
from cayu.runners.base import Runner, RunnerExecutionAdmissionObserver
from cayu.runtime import _environment_operation_boundary as environment_operation_boundary
from cayu.runtime import _fork_workspaces
from cayu.runtime import _invocation_secrets as invocation_secrets
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime import _stopped_turn_copy_back as stopped_turn
from cayu.runtime._allocation_fingerprints import (
    _checkpoint_allocation_fingerprint as _checkpoint_allocation_fingerprint,
)
from cayu.runtime._allocation_fingerprints import (
    _live_allocation_fingerprint as _live_allocation_fingerprint,
)
from cayu.runtime._allocation_fingerprints import (
    _published_allocation_fingerprint as _published_allocation_fingerprint,
)
from cayu.runtime._allocation_fingerprints import (
    _reconnect_allocation_fingerprint as _reconnect_allocation_fingerprint,
)
from cayu.runtime._allocation_fingerprints import (
    _retired_allocation_fingerprint as _retired_allocation_fingerprint,
)
from cayu.runtime._allocation_fingerprints import (
    _validated_allocation_fingerprint as _validated_allocation_fingerprint,
)
from cayu.runtime._binding_cleanup import (
    _binding_outcome_for_terminal_event,
    append_binding_finalize_cancellation,
    attach_binding_cleanup_status,
    attach_binding_finalize_safe_payload,
    binding_cleanup_payload,
    binding_cleanup_status,
    binding_finalize_cancellation,
    binding_finalize_error_details,
    binding_finalize_explicit_cancellation,
    binding_finalize_failure_payload,
    binding_finalize_fatal_signal,
    binding_finalize_safe_payload,
    binding_finalize_workspace_output_committed,
)
from cayu.runtime._completed_producer_turn import CompletedProducerTurn, copying_back
from cayu.runtime._completion_recovery_check import require_completion_recovery
from cayu.runtime._copy_back_claim import (
    CopyBackClaim,
    claiming_copy_back,
    cleanup_run_epoch,
    finish_disposal,
    had_marker,
    note_marker_recorded,
    own_marker,
    settle_before_next_turn,
)
from cayu.runtime._diagnostics import (
    ExceptionDiagnostic,
    _attach_runtime_exception_payload,
    _runtime_exception_payload,
    bound_diagnostic_text,
    exception_diagnostic,
)
from cayu.runtime._egress_allocation_parking import (
    EgressAllocationParking,
    FinalizedAllocation,
    finalize_allocation,
)
from cayu.runtime._environment_allocation import (
    _UNREAD_ALLOCATION_CHECKPOINT,
    ENVIRONMENT_FACTORY_ALLOCATION_IDENTITY_BINDING_CHECKPOINT_KEY,
    ENVIRONMENT_FACTORY_ALLOCATION_IDENTITY_CHECKPOINT_KEY,
    ENVIRONMENT_FACTORY_ALLOCATION_INTENTS_CHECKPOINT_KEY,
    ENVIRONMENT_FACTORY_ALLOCATION_OWNER_CHECKPOINT_KEY,
    ENVIRONMENT_FACTORY_ALLOCATION_RECEIPTS_CHECKPOINT_KEY,
    ENVIRONMENT_FACTORY_RECONNECT_CHECKPOINT_KEY,
    DurableEnvironmentAllocationContext,
    EnvironmentAllocationCoordinator,
    EnvironmentAllocationReceipt,
    EnvironmentAllocationRecord,
    checkpoint_object_map,
    environment_allocation_parent_session_id,
    environment_allocation_source_owner_session_id,
    load_allocation_intents_checkpoint,
    set_checkpoint_allocation_identity,
)
from cayu.runtime._environment_allocation import (
    _factory_reconnect_state_from_checkpoint as _factory_reconnect_state_from_checkpoint,
)
from cayu.runtime._environment_allocation import (
    environment_factory_checkpoint_may_be_committed as _environment_factory_checkpoint_may_be_committed,
)
from cayu.runtime._environment_allocation import (
    mark_environment_factory_checkpoint_may_be_committed as _mark_environment_factory_checkpoint_may_be_committed,
)
from cayu.runtime._environment_allocation import (
    require_bounded_reconnect_metadata as _require_bounded_reconnect_metadata,
)
from cayu.runtime._environment_cleanup_owner import (
    _retain_cleanup_execution_profile,
    _retain_cleanup_invocation_context,
    own_setup,
)
from cayu.runtime._environment_egress_parking import parks_for_egress_adoption
from cayu.runtime._environment_exit_ownership import EnvironmentExitOwnership
from cayu.runtime._environment_exposure import (
    ExposureAdmissionSettlementPending,
    await_environment_exposure_settlement,
    expose_registered_environment,
    refresh_and_require_environment_exposed,
    transfer_queued_environment_exposure,
)
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._exception_detail import exception_detail, exception_detail_suffix
from cayu.runtime._final_workspace_payloads import (
    _final_git_receipt_payload,
    _final_workspace_revision_payload,
    _final_workspace_snapshot_payload,
    _source_publication_receipt_payload,
    _workspace_snapshot_payload,
)
from cayu.runtime._initial_system_prompt import (
    render_initial_system_prompt as render_initial_system_prompt,
)
from cayu.runtime._initial_system_prompt import (
    render_initial_system_prompt_with_contributions as render_initial_system_prompt_with_contributions,
)
from cayu.runtime._invocation_lifecycle import (
    InvocationContext,
    _authenticated_invocation_context,
    _release_invocation_command_with_cleanup_authority,
)
from cayu.runtime._outcome_decision_settlement import checkpoint_with_completion_decision
from cayu.runtime._owed_copy_back import (
    cancelled_finalization_retained_for_retry,
    clear_finished_copy_back,
    copied_back_by_a_retry,
    decided_outcome,
    failed_finalization_retained_for_retry,
    marks_end,
    owes_failed_finalization,
    settle_ended_marker,
    settle_swept_copy_back,
    start_cut_copy_back,
)
from cayu.runtime._retained_environment_end import (
    RetainedEnvironmentEndWatches,
    release_is_retained,
)
from cayu.runtime._session_control import SessionControl
from cayu.runtime._shared_environment_allocations import SharedEnvironmentAllocations
from cayu.runtime._tool_execution_requirements import (
    cleanup_execution_requirements,
    effective_execution_requirements,
)
from cayu.runtime._unsaved_bind import (
    lost_bind_operation,
    record_bind,
    settle_unsaved_bind,
    still_to_be_tried,
)
from cayu.runtime._workspace_claims import WorkspaceClaims, name_bind
from cayu.runtime._workspace_observation_keyring import (
    require_materialized_workspace_observation_keyring,
)
from cayu.runtime._workspace_save_retries import WorkspaceSaveRetries
from cayu.runtime.public_authority import PublicAuthorityAliasCodec
from cayu.sessions import _completion_finalization as completion_finalization
from cayu.sessions._checkpoint_mutations import (
    RuntimePublicationCheckpointOperation,
    RuntimePublicationMutation,
)
from cayu.sessions._checkpoint_preservation import (
    _invocation_lifecycle_authority_mutation_scope,
    _invocation_lifecycle_authority_read_scope,
)
from cayu.sessions._checkpoint_publication import _initial_transcript_pending_interaction_id
from cayu.sessions._execution_profile_checkpoint import (
    ActiveInvocationExecutionProfile,
    active_invocation_execution_profile_from_checkpoint,
)
from cayu.sessions._interaction_transitions import (
    QueuedInteractionProfileHandoff,
    _copy_queued_interaction_profile_handoff,
)
from cayu.sessions._invocation_lifecycle import (
    ReleaseInvocationCommand,
    invocation_lifecycle_receipt_history_present,
)
from cayu.sessions._invocation_scope import (
    _current_session_invocation_settlement_transition,
    _current_session_invocation_terminal_event,
    _current_session_run_epoch,
    _deactivate_session_interaction,
    _deactivate_session_run_fence,
)
from cayu.sessions._invocation_terminal_decision import (
    InvocationTerminalDecision,
)
from cayu.sessions._operation_records import SessionOperationPublication
from cayu.sessions._paired_writes import unsettled_owed_decision
from cayu.sessions._terminal_evidence import (
    TERMINAL_EVIDENCE_EVENT_TYPES,
    TERMINAL_EVIDENCE_QUERY_LIMIT,
    _session_run_operation_from_checkpoint,
    classify_current_terminal_evidence,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.cleanup import DEFAULT_RECOVERY_CLEANUP_STEP_TIMEOUT_SECONDS
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.messaging import SessionMessageDeliveryBatch
from cayu.sessions.outcomes import failure_code_of
from cayu.sessions.records import CheckpointTransform, Session, SessionStatus, session_user_metadata
from cayu.sessions.recovery import _incomplete_recovery_claim_from_checkpoint
from cayu.sessions.store import SessionStore
from cayu.tools._operation_boundary import BoundedInvocationOperationRegistry
from cayu.tools.exposure import tool_capability_ceiling_from_session_metadata
from cayu.vaults.redaction import SecretRedactor
from cayu.workspaces.observation_recovery import (
    _WORKSPACE_OBSERVATION_OBSERVER_ALIAS_FIELD,
    _WORKSPACE_OBSERVATION_WORKSPACE_ALIAS_FIELD,
    raise_workspace_observation_concurrent_control,
    restore_workspace_observation_cancellation_requests,
    retain_workspace_observation_pending_cancellation_requests,
)
from cayu.workspaces.revisions import (
    WorkspaceIdentity,
    WorkspaceMutationAttributionConfidence,
    WorkspacePathRevision,
    WorkspaceRevisionDeltaStatus,
    WorkspaceRevisionObservation,
    WorkspaceRevisionObservationLimitExceeded,
    WorkspaceRevisionObservationLimits,
    WorkspaceRevisionObservationStatus,
    compare_workspace_revisions,
    copy_bounded_workspace_revision_observation,
)

FAILURE_DIAGNOSTIC_TEXT_MAX_BYTES = 4096
_PENDING_ALLOCATION_DISPOSAL_KEY = "environment_factory_pending_disposals"
_RETIRED_ALLOCATION_DISPOSAL_KEY = "environment_factory_retired_disposals"
_ALLOCATION_GENERATIONS_KEY = "environment_factory_allocation_generations"
_ENVIRONMENT_FACTORY_RELEASE_ERROR_ATTRIBUTE = "_cayu_environment_factory_release"
_MAX_LAZY_ENVIRONMENT_CLEANUP_SETTLEMENTS = 16
_PRE_EXPOSURE_ADMISSION_SETTLEMENT_TIMEOUT_SECONDS = 1.0
_LAZY_ENVIRONMENT_CLEANUP_ADMISSION_BUDGET_SECONDS = 0.01
_FINAL_WORKSPACE_OBSERVATION_TIMEOUT_SECONDS = 30.0
_MAX_RETAINED_FINAL_WORKSPACE_OBSERVATIONS = 64

_RunFenceReleaseKey = tuple[str, int]

logger = logging.getLogger(__name__)

CheckpointTransformFactory = Callable[[dict[str, Any]], CheckpointTransform]
_ENVIRONMENT_LIFECYCLE_RECOVERY_EVENT_NAMESPACE = UUID("0a916d45-7be8-4ca3-b66a-00d2c63d1f38")
_ENVIRONMENT_LIFECYCLE_PROGRESS_QUERY_BATCH_SIZE = 5000
_ENVIRONMENT_LIFECYCLE_PROGRESS_QUERY_LIMIT = (
    len(EnvironmentLifecycleOperation) * MAX_ENVIRONMENT_PROGRESS_EVENTS
)


def _transition_evidence_fields(
    evidence: ExecutionCapabilityEvidence | None,
) -> tuple[
    str | None,
    tuple[CapabilityState, ...],
    tuple[ExecutionExecutableEvidenceState, ...],
    datetime | None,
]:
    if evidence is None:
        return None, (), (), None
    states = tuple(sorted({claim.state for claim in evidence.claims}))
    executable_states = tuple(
        sorted(
            {
                executable.state
                for executable in (
                    ()
                    if evidence.tool_requirements is None
                    else evidence.tool_requirements.executables
                )
            }
        )
    )
    expirations = [
        value
        for value in (
            *(claim.valid_until for claim in evidence.claims),
            *(
                ()
                if evidence.tool_requirements is None
                else (
                    executable.valid_until for executable in evidence.tool_requirements.executables
                )
            ),
        )
        if value is not None
    ]
    return evidence.schema_version, states, executable_states, min(expirations, default=None)


async def _await_with_environment_lifecycle_reporter(
    reporter: RuntimeEnvironmentLifecycleProgressReporter | None,
    operation: Callable[[], Awaitable[Any]],
    *,
    phase_timer: EnvironmentPhaseTimer | None = None,
) -> Any:
    if phase_timer is not None:
        with phase_timer.installed():
            return await _await_with_environment_lifecycle_reporter(reporter, operation)
    if reporter is None:
        return await operation()
    token = _set_environment_lifecycle_progress_reporter(reporter)
    try:
        return await operation()
    finally:
        _reset_environment_lifecycle_progress_reporter(token)


async def _report_environment_lifecycle(
    reporter: RuntimeEnvironmentLifecycleProgressReporter | None,
    phase: EnvironmentLifecyclePhase,
    status: EnvironmentLifecycleProgressStatus,
    *,
    phase_timer: EnvironmentPhaseTimer | None = None,
    **counters: int | None,
) -> EnvironmentLifecycleProgress | None:
    if phase_timer is not None:
        phase_timer.observe(
            phase,
            status,
            items=counters.get("items_completed"),
            bytes_=counters.get("bytes_completed"),
        )
    if reporter is None:
        return None
    return await reporter.report(phase, status, **counters)


def _phase_timings_payload(
    phase_timer: EnvironmentPhaseTimer, *, include_unfinished: bool
) -> dict[str, Any]:
    """The operation's step timings for its terminal event; nothing when none were timed."""

    timings = phase_timer.payload(include_unfinished=include_unfinished)
    return {"phase_timings": timings} if timings else {}


async def _finish_environment_lifecycle(
    reporter: RuntimeEnvironmentLifecycleProgressReporter | None,
    *,
    status: EnvironmentLifecycleProgressStatus,
    phase: EnvironmentLifecyclePhase | None = None,
    retained_owner: bool = False,
) -> EnvironmentLifecycleProgress | None:
    if reporter is None:
        return None
    return await reporter.finish(
        status=status,
        phase=phase,
        retained_owner=retained_owner,
    )


@contextmanager
def _preserve_failure_progress_control(
    primary: BaseException,
    progress_failure: BaseException | None,
) -> Iterator[None]:
    """Keep diagnostic control pending while the primary still owns cleanup."""
    if progress_failure is None or not (
        binding_finalize_fatal_signal(progress_failure) is not None
        or binding_finalize_explicit_cancellation(progress_failure) is not None
    ):
        yield
        return
    errors = [primary, progress_failure]
    try:
        yield
    except BaseException as later:
        errors.append(later)
    # Inspect explicit propagated trees, never historical causes or contexts.
    # A later wrapper can repeat an older signal; its identity is not a new
    # delivery and must not outrank the signal captured during progress.
    ordered: list[BaseException] = []
    seen_signals: set[int] = set()
    for error in errors:
        for item in iter_exception_tree(error):
            if id(item) not in seen_signals:
                ordered.append(item)
                seen_signals.add(id(item))
    signals = [
        item for item in ordered if isinstance(item, (GeneratorExit, KeyboardInterrupt, SystemExit))
    ]
    if not signals:
        signals = [item for item in ordered if isinstance(item, asyncio.CancelledError)]
    signal = signals[-1]
    # A control signal can already carry the release failure from the current
    # cleanup boundary. Preserve it without treating causal history as a new
    # signal when selecting which cancellation to propagate.
    if signal.__cause__ is not None:
        errors.append(signal.__cause__)
    raise signal from failure_control_cause(errors, signal)


def _allocation_replacement_enabled(
    registered_environment: runtime_records.RegisteredEnvironment,
) -> bool:
    policy = registered_environment.spec.workspace_checkpoint_policy
    return policy is not None and policy.allocation_replacement == "restore"


def _durable_workspace_checkpoint(
    checkpoint: dict[str, Any] | None, *, session: Session, environment_name: str
) -> bool:
    from cayu.workspaces.checkpoint_lifecycle import WORKSPACE_CHECKPOINTS_KEY

    record = (checkpoint or {}).get(WORKSPACE_CHECKPOINTS_KEY, {}).get(environment_name)
    return (
        type(record) is dict
        and record.get("phase") == "durable"
        and record.get("session_id") == session.id
        and record.get("environment_name") == environment_name
    )


def _replacement_predecessor(
    checkpoint: dict[str, Any] | None, *, session: Session, environment_name: str
) -> dict[str, Any]:
    retired = (checkpoint or {}).get(_ALLOCATION_GENERATIONS_KEY, {}).get(environment_name)
    if (
        type(retired) is not dict
        or retired.get("reason") != "replacement"
        or retired.get("session_instance_id") != session.instance_id
    ):
        return {}
    predecessor = retired.get("reconnect_metadata")
    if type(predecessor) is not dict or not predecessor:
        raise RuntimeError("Allocation replacement lost its predecessor identity.")
    return copy_durable_record(predecessor, "replacement_predecessor")


def _retired_allocation_generation(
    checkpoint: dict[str, Any] | None, *, session: Session, environment_name: str
) -> str | None:
    retired = (checkpoint or {}).get(_ALLOCATION_GENERATIONS_KEY, {}).get(environment_name)
    if retired is None:
        return None
    generation = retired.get("successor_generation")
    if (
        retired.get("session_instance_id") != session.instance_id
        or type(generation) is not str
        or len(generation) != 32
        or any(character not in "0123456789abcdef" for character in generation)
    ):
        raise RuntimeError("Terminal allocation lost its successor generation.")
    return generation


class EnvironmentCapacityError(RuntimeError):
    """Raised before provisioning when process-local lifecycle capacity is full."""


@dataclass(frozen=True)
class EnvironmentBindingResult:
    registered_environment: runtime_records.RegisteredEnvironment | None
    events: list[Event]
    error: Exception | None = None


@dataclass(frozen=True)
class EnvironmentFactoryResolutionResult:
    registered_environment: runtime_records.RegisteredEnvironment | None
    events: list[Event]
    error: Exception | None = None


@dataclass(frozen=True)
class EnvironmentBindingFinalizeResult:
    event: Event
    events: list[Event]
    cancellation: asyncio.CancelledError | None = None
    cancellation_requests_consumed: int = 0


@dataclass(frozen=True)
class _CompletionRecoveryAuthority:
    """Process-local proof for exact completion cleanup, never execution admission."""

    issuer: object = field(repr=False)
    binding: object = field(repr=False)
    profile: ExecutionProfileIdentity = field(repr=False)
    recovery_claim_id: str = field(repr=False)
    marker_bytes: bytes = field(repr=False)


@dataclass(frozen=True)
class _CommandBindingRecoveryAuthority:
    issuer: object = field(repr=False)
    binding: object = field(repr=False)
    profile: ExecutionProfileIdentity = field(repr=False)
    record_bytes: bytes = field(repr=False)
    operation_key: str = field(repr=False)


@dataclass(frozen=True)
class _TerminalBindingFinalization:
    """Private prepared transfer of one saved binding to terminal cleanup."""

    record_bytes: bytes = field(repr=False)
    marker_bytes: bytes = field(repr=False)

    def marker(self) -> dict[str, Any]:
        return json.loads(self.marker_bytes)


def _command_binding_key(environment_name: str) -> str:
    return "command-binding:v1:" + sha256(environment_name.encode()).hexdigest()


@dataclass(frozen=True)
class _EnvironmentCleanupSettlementOutcome:
    error: BaseException | None = None
    task_cancelled: bool = False


@dataclass
class _ActiveEnvironmentSetup:
    registered_environment: runtime_records.RegisteredEnvironment
    disposal_recovery_factory: EnvironmentFactory | None = field(default=None, repr=False)
    execution_profile: ExecutionProfileIdentity | None = None
    invocation_context: InvocationContext | None = field(default=None, repr=False)
    rejected_binding_cleanup: Callable[[], Awaitable[None]] | None = field(default=None, repr=False)
    cleanup_predecessor_context: InvocationContext | None = field(default=None, repr=False)
    cleanup_started: bool = False
    cleanup_finished: bool = False
    prebind_release_tombstone: bool = False
    cleanup_error: BaseException | None = None
    cleanup_release_safe: bool = False
    pending_finalize_failure_event: Event | None = None
    cleanup_settlement_started: bool = False
    cleanup_settlement_deferred: bool = False
    cleanup_requires_finalize_retry: bool = False
    copy_back_claim: CopyBackClaim = field(default_factory=CopyBackClaim)
    finalize_retry_failures: int = 0
    pending_disposal_retirement: Callable[[], Awaitable[WorkspaceSnapshot | None]] | None = field(
        default=None, repr=False
    )
    # Set once the binding proved the environment is gone for good.
    environment_end_reason: str | None = None
    pending_completion_marker_clear: dict[str, Any] | None = field(default=None, repr=False)
    # A stop from this process cancelled the copy-back of a turn that had completed.
    stop_cut_copy_back: bool = False
    # The generation whose copy-back a retry finished and has not recorded yet.
    unrecorded_copy_back: str | None = None
    cleanup_retry_outcome: str | None = None
    completed_turn: CompletedProducerTurn | None = field(default=None, repr=False)
    egress_parking: EgressAllocationParking | None = field(default=None, repr=False)
    cleanup_retry_metadata: dict[str, Any] | None = None
    cleanup_settlement_task: asyncio.Task[_EnvironmentCleanupSettlementOutcome] | None = None
    admission_settlement_task: asyncio.Task[None] | None = None
    release_failed_binding_reservations: Callable[[], None] | None = field(
        default=None,
        repr=False,
    )

    @property
    def cleanup_ready_for_retry(self) -> bool:
        # A failed admission-settlement prefix has not begun binding cleanup.
        # It still needs the same retained-owner sweep before that cleanup can
        # start; requiring cleanup_started would orphan the bound workspace.
        return self.cleanup_finished and (
            self.cleanup_started or self.admission_settlement_task is not None
        )


def _advance_cleanup_environment(
    owner: _ActiveEnvironmentSetup,
    registered_environment: runtime_records.RegisteredEnvironment,
) -> None:
    context = owner.invocation_context
    if context is not None:
        if owner.cleanup_predecessor_context is None:
            owner.cleanup_predecessor_context = context
        context_source = context
        if (
            context.registered_environment is not None
            and context.registered_environment.environment_exposure is not None
            and registered_environment.environment_exposure is None
        ):
            # Ordinary invocation transfers cannot revoke exposure authority.
            # Cleanup may do so only by returning to the exact authenticated
            # predecessor retained before exposure was minted, then advancing
            # that context to the released owner representation.
            predecessor = owner.cleanup_predecessor_context
            if (
                predecessor is None
                or predecessor.registered_environment is None
                or predecessor.registered_environment.environment_exposure is not None
            ):
                raise RuntimeError(
                    "Environment cleanup cannot revoke exposure without its predecessor."
                )
            context_source = predecessor
        context = context_source.with_registered_environment(
            registered_environment,
            validated_profile=context_source.profile,
        )
    owner.registered_environment = registered_environment
    owner.invocation_context = context


#: Every environment lifecycle in this process, so recovery in one application can see
#: cleanup another application sharing the store still runs for a session.
_PROCESS_ENVIRONMENT_LIFECYCLES: weakref.WeakSet[EnvironmentLifecycle] = weakref.WeakSet()


def process_retains_environment_cleanup(
    session_id: str, *, excluding: EnvironmentLifecycle | None = None
) -> bool:
    """Whether another application in this process still owns environment cleanup for
    ``session_id``: an owner admission, a deferred factory cleanup, or a setup whose cleanup
    hasn't finished or is settling. ``excluding`` is the asking application's own
    lifecycle, whose cleanup its recovery already coordinates with."""

    return any(
        lifecycle is not excluding and lifecycle.retains_environment_cleanup(session_id)
        for lifecycle in tuple(_PROCESS_ENVIRONMENT_LIFECYCLES)
    )


class EnvironmentLifecycle(EnvironmentExitOwnership):
    """Own environment factory, workspace binding, and reconnect state."""

    def __init__(
        self,
        *,
        session_store: SessionStore,
        event_writer: RuntimeEventWriter,
        checkpoint_transform: CheckpointTransformFactory,
        secret_redactor: SecretRedactor | None = None,
        max_environment_lifecycle_owners: int = DEFAULT_MAX_ENVIRONMENT_LIFECYCLE_OWNERS,
        egress_authority_adoption_handler: EgressAuthorityAdoptionHandler | None = None,
        execution_presence_stopped: Callable[[str, int], Awaitable[None]] | None = None,
        shared_allocations: SharedEnvironmentAllocations | None = None,
        session_runs: Callable[[], SessionControl[Any]] | None = None,
    ) -> None:
        self._session_store = session_store
        self._event_writer = event_writer
        self._checkpoint_transform = checkpoint_transform
        self._secret_redactor = secret_redactor or SecretRedactor()
        self._allocation_coordinator = EnvironmentAllocationCoordinator(
            session_store=session_store,
            checkpoint_transform=checkpoint_transform,
            secret_redactor=self._secret_redactor,
        )
        if (
            type(max_environment_lifecycle_owners) is not int
            or max_environment_lifecycle_owners <= 0
        ):
            raise ValueError("max_environment_lifecycle_owners must be a positive integer.")
        self._max_environment_lifecycle_owners = max_environment_lifecycle_owners
        self._egress_authority_adoption_handler = egress_authority_adoption_handler
        self._execution_presence_stopped = execution_presence_stopped
        # Allocations shared by the sessions of one allocation scope. An agent
        # session owns its scope while its environment is set up here, or while
        # its run is in progress here: an environment without a workspace
        # binding sets nothing up, and its session still owns the scope, as
        # the run its invocation admitted.
        self._session_runs = session_runs
        self.workspace_claims = WorkspaceClaims(session_store)
        self.shared_allocations = shared_allocations or SharedEnvironmentAllocations(
            session_store=session_store
        )
        self.shared_allocations.bind_session_presence(
            lambda session_id: (
                session_id in self._active_environment_setups
                or (session_runs is not None and session_runs().has_active_run(session_id))
            ),
            session_run_here=self._session_run_here,
        )
        # A workflow run's shared allocations are recorded in its checkpoint,
        # through the same runtime store as every other allocation record.
        self.shared_allocations.bind_durable_records(
            session_store, process_local_store=lambda: self._process_local_store
        )
        # Factory results and bound workspaces contain process-local handles
        # that cannot be reconstructed from durable session state. Retain the
        # authoritative owner across async-generator yield boundaries until the
        # setup is adopted or finalized. The run fence permits one owner per
        # session.
        self._active_environment_setups: dict[str, _ActiveEnvironmentSetup] = {}
        self._unclaimed_environment_handoffs: dict[
            _RunFenceReleaseKey,
            tuple[Callable[[], Coroutine[Any, Any, None]], Callable[[], bool]],
        ] = {}
        # A started handoff restore is retained environment cleanup: the run
        # fence stays held until it completes. A failed restore stays retained
        # until its pre-invocation owner no longer holds the handoff.
        self._environment_handoff_restores: dict[
            str, tuple[asyncio.Task[None], Callable[[], bool]]
        ] = {}
        self._pending_environment_owner_admissions: set[str] = set()
        self._deferred_factory_cleanup_tasks: dict[str, asyncio.Task[None]] = {}
        self._leftover_teardown = KeptTeardowns()
        self._deferred_factory_cleanup_profiles: dict[str, ExecutionProfileIdentity] = {}
        self._deferred_run_fence_release_events: dict[_RunFenceReleaseKey, asyncio.Event] = {}
        self._deferred_run_fence_release_tasks: dict[_RunFenceReleaseKey, asyncio.Task[None]] = {}
        # A retained owner whose environment is proven gone can never settle by
        # itself; release its workspace reservation and mutation fence then.
        self._retained_environment_ends = RetainedEnvironmentEndWatches(
            self._active_environment_setups,
            owner_type=_ActiveEnvironmentSetup,
            settle=lambda session_id, owner: self.abort_environment_setup(
                session_id=session_id,
                original_error=None,
                allow_deferred_settlement=True,
                execution_profile=owner.execution_profile,
                invocation_context=owner.invocation_context,
            ),
            clear_completion_marker=self._clear_abandoned_completion_finalization,
        )
        self._final_workspace_observation_operations = BoundedInvocationOperationRegistry(
            max_operations=_MAX_RETAINED_FINAL_WORKSPACE_OBSERVATIONS
        )
        super().__init__(session_store, self._active_environment_setups, self.shared_allocations)
        self.fork_workspaces = _fork_workspaces.ForkWorkspaceRegistry()
        _PROCESS_ENVIRONMENT_LIFECYCLES.add(self)

    def retains_environment_cleanup(self, session_id: str) -> bool:
        """Whether this application is still running environment cleanup for ``session_id``.
        A cleanup that finished and waits for recovery to retry it is not running, and a
        deferred run-fence release only waits for cleanup, so neither counts."""

        if session_id in self._pending_environment_owner_admissions:
            return True
        factory_cleanup = self._deferred_factory_cleanup_tasks.get(session_id)
        if factory_cleanup is not None and not factory_cleanup.done():
            return True
        setup_owner = self._active_environment_setups.get(session_id)
        if setup_owner is None:
            return False
        # A final observer can outlive both settlement tasks after its timeout.
        if setup_owner.registered_environment.workspace_mutation_fence.has_uncertain_mutations():
            return True
        return not setup_owner.cleanup_ready_for_retry or any(
            task is not None and not task.done()
            for task in (setup_owner.cleanup_settlement_task, setup_owner.admission_settlement_task)
        )

    def _session_run_here(self, session_id: str) -> tuple[str, int] | None:
        """The incarnation and run epoch of the run this process executes for a session."""

        owner = self._active_environment_setups.get(session_id)
        context = None if owner is None else owner.invocation_context
        if context is None:
            # No environment setup saw the run (an environment without a
            # workspace binding); its invocation, still in progress, did.
            if owner is None and self._session_runs is not None:
                return self._session_runs().active_run_identity(session_id)
            return None
        return context.binding.session_instance_id, context.binding.run_epoch

    async def _emit_transition(
        self,
        *,
        session: Session,
        agent_name: str | None,
        registered_environment: runtime_records.RegisteredEnvironment,
        execution_profile: ExecutionProfileIdentity | None,
        phase: EnvironmentLifecycleTransitionPhase,
        outcome: EnvironmentLifecycleTransitionOutcome,
        candidate: str,
        events: list[Event],
        ownership: Literal["runtime", "factory", "binding", "deferred"] = "runtime",
        evidence: ExecutionCapabilityEvidence | None = None,
        decision: ExecutionAdmissionDecision | None = None,
        release_action: EnvironmentFactoryReleaseAction | None = None,
    ) -> Event:
        if decision is not None:
            if decision.candidate != candidate:
                raise ValueError("Lifecycle transition changed its selected candidate.")
            evidence = decision.evidence
        (
            evidence_schema,
            evidence_states,
            executable_evidence_states,
            evidence_valid_until,
        ) = _transition_evidence_fields(evidence)
        refusals = () if decision is None else decision.refusals
        transition = EnvironmentLifecycleTransition(
            phase=phase,
            outcome=outcome,
            candidate=candidate,
            binding_generation_id=registered_environment.binding_generation_id,
            evidence_schema=evidence_schema,
            evidence_states=evidence_states,
            executable_evidence_states=executable_evidence_states,
            evidence_valid_until=evidence_valid_until,
            refusal_codes=tuple(sorted({refusal.code for refusal in refusals})),
            refusal_capabilities=tuple(
                sorted(
                    {refusal.capability for refusal in refusals if refusal.capability is not None}
                )
            ),
            refusal_executable_sha256=tuple(
                sorted(
                    {
                        "sha256:" + sha256(refusal.executable.encode("utf-8")).hexdigest()
                        for refusal in refusals
                        if refusal.executable is not None
                    }
                )
            ),
            ownership=ownership,
            release_action=None if release_action is None else release_action.value,
        )
        transition_event = _event_with_binding_generation_authority(
            event_with_execution_profile_authority(
                Event(
                    type=EventType.ENVIRONMENT_LIFECYCLE_TRANSITION,
                    session_id=session.id,
                    agent_name=agent_name,
                    environment_name=registered_environment.spec.name,
                    payload=transition.to_payload(),
                ),
                execution_profile,
            )
        )
        persisted = await self._event_writer.emit(transition_event)
        events.append(persisted)
        return persisted

    async def _emit_release_transition(
        self,
        *,
        session_id: str,
        agent_name: str | None,
        registered_environment: runtime_records.RegisteredEnvironment,
        execution_profile: ExecutionProfileIdentity | None,
        events: list[Event],
        action: EnvironmentFactoryReleaseAction,
        outcome: EnvironmentLifecycleTransitionOutcome,
        retained: bool,
        ownership: Literal["runtime", "factory", "binding", "deferred"] = "factory",
    ) -> Event:
        candidate = registered_environment.execution_candidate or registered_environment.spec.name
        transition = EnvironmentLifecycleTransition(
            phase=EnvironmentLifecycleTransitionPhase.RELEASE,
            outcome=outcome,
            candidate=candidate,
            binding_generation_id=registered_environment.binding_generation_id,
            ownership="deferred" if retained else ownership,
            release_action=action.value,
        )
        event = _event_with_binding_generation_authority(
            event_with_execution_profile_authority(
                Event(
                    type=EventType.ENVIRONMENT_LIFECYCLE_TRANSITION,
                    session_id=session_id,
                    agent_name=agent_name,
                    environment_name=registered_environment.spec.name,
                    payload=transition.to_payload(),
                ),
                execution_profile,
            )
        )
        persisted = await self._event_writer.emit(event)
        events.append(persisted)
        return persisted

    async def authorize_completion_recovery(
        self,
        *,
        session: Session,
        invocation_context: InvocationContext,
        marker: dict[str, Any],
    ) -> _CompletionRecoveryAuthority:
        """Authenticate the coordinator's completion-only durable recovery entrance."""
        claim_id = invocation_context.recovery_claim_id
        if claim_id is None:
            raise SessionRunFenced("Completion recovery requires its live recovery claim.")
        authority = _CompletionRecoveryAuthority(
            issuer=self,
            binding=invocation_context.binding,
            profile=invocation_context.profile,
            recovery_claim_id=claim_id,
            marker_bytes=canonical_durable_json_bytes(marker, "completion recovery marker"),
        )
        await self._validate_completion_recovery(
            authority, session=session, invocation_context=invocation_context
        )
        return authority

    async def authorize_command_binding_recovery(
        self,
        *,
        session: Session,
        invocation_context: InvocationContext,
        source_run_epoch: int,
        operation_key: str | None = None,
    ) -> _CommandBindingRecoveryAuthority:
        """Restore saved binding ownership, never repeat its initial source copy."""
        environment = invocation_context.registered_environment
        if environment is None or invocation_context.recovery_claim_id is None:
            raise SessionRunFenced("Command binding recovery requires its claimed invocation.")
        operation_key = operation_key or _command_binding_key(environment.spec.name)
        record = await self._session_store.load_session_operation(session.id, operation_key)
        if record is None or record.get("source_run_epoch") != source_run_epoch:
            raise RuntimeError("Command binding recovery has no matching source generation.")
        authority = _CommandBindingRecoveryAuthority(
            issuer=self,
            binding=invocation_context.binding,
            profile=invocation_context.profile,
            record_bytes=canonical_durable_json_bytes(record, "command binding state"),
            operation_key=operation_key,
        )
        await self._validate_command_binding_recovery(
            authority, session=session, invocation_context=invocation_context
        )
        return authority

    async def _lost_bind(
        self,
        session: Session,
        invocation_context: InvocationContext | None,
        environment: runtime_records.RegisteredEnvironment | None,
    ) -> _CommandBindingRecoveryAuthority | None:
        """The bind of the lost run that this recovery goes on with, if it left one."""

        operation = await lost_bind_operation(
            self._session_store, session, invocation_context, environment
        )
        if operation is None or invocation_context is None:
            return None
        return await self.authorize_command_binding_recovery(
            session=session,
            invocation_context=invocation_context,
            source_run_epoch=operation["source_run_epoch"],
            operation_key=operation["operation_key"],
        )

    async def prepare_terminal_binding_finalization(
        self,
        *,
        session: Session,
        execution_profile: ExecutionProfileIdentity,
        registered_environment: runtime_records.RegisteredEnvironment | None,
    ) -> _TerminalBindingFinalization | None:
        """Inspect saved Docker binding ownership without reconnecting or writing."""
        if session.status not in {SessionStatus.FAILED, SessionStatus.INTERRUPTED}:
            return None
        name = session.environment_name
        if name is None:
            return None
        record = await self._session_store.load_session_operation(
            session.id, _command_binding_key(name)
        )
        if record is None:
            # Deferred bindings do not publish the eager command-binding record;
            # their allocation receipt alone does not imply a missing owner.
            if (
                registered_environment is not None
                and isinstance(registered_environment.factory, DockerCodingEnvironmentFactory)
                and not registered_environment.factory.deferred_materialization
            ):
                checkpoint = await self._session_store.load_checkpoint(session.id)
                if (
                    self._allocation_coordinator.receipt_from_checkpoint(
                        checkpoint, environment_name=name
                    )
                    is not None
                ):
                    raise RuntimeError("Terminal Docker allocation lost its saved binding owner.")
            return None
        generation = record.get("binding_generation_id")
        if (
            record.get("record_type") != "cayu.command_binding.v1"
            or record.get("session_instance_id") != session.instance_id
            or type(record.get("execution_profile")) is not str
            or record.get("environment") != name
            or type(record.get("source_run_epoch")) is not int
            or not 0 < record["source_run_epoch"] <= session.run_epoch
            or type(generation) is not str
            or not generation.strip()
            or type(record.get("binding_state")) is not dict
        ):
            raise RuntimeError("Terminal binding recovery conflicts with durable ownership.")
        releases = await self._session_store.query_events(
            EventQuery(
                session_id=session.id,
                environment_name=name,
                event_types=(EventType.ENVIRONMENT_LIFECYCLE_TRANSITION,),
                order_by=EventOrder.SEQUENCE_DESC,
                limit=5000,
            )
        )
        released = any(
            item.event.environment_name == name
            and item.event.payload.get("binding_generation_id") == generation
            and item.event.payload.get("execution_profile_fingerprint")
            == record["execution_profile"]
            and item.event.payload.get("phase") == "release"
            and item.event.payload.get("outcome") == "released"
            and item.event.payload.get("release_action") == "discard"
            for item in releases
        )
        if released:
            # The saved record can outlive its allocation until a successor binds.
            # Its exact discard release settles it regardless of the live allocation.
            return None
        checkpoint = await self._session_store.load_checkpoint(session.id)
        # Teardown after a failed or interrupted run finalizes the binding and
        # disposes of its container before the session can be settled, for
        # example when a lost model call keeps it fenced. That disposal records
        # an exact retirement rather than a discard release; it equally proves
        # the recorded allocation is gone and nothing remains to finalize.
        disposed = self._retired_disposal_matches(
            checkpoint, environment_name=name, allocation=record.get("allocation")
        )
        if (
            disposed
            and self._allocation_coordinator.receipt_from_checkpoint(
                checkpoint, environment_name=name
            )
            is None
        ):
            reconnect, owner = _factory_reconnect_state_from_checkpoint(
                checkpoint, environment_name=name
            )
            if not reconnect and owner is None:
                return None
        allocation = await self.durable_live_allocation_fingerprint(
            session_id=session.id, environment_name=name
        )
        if allocation is None or record.get("allocation") != allocation:
            raise RuntimeError("Terminal binding recovery conflicts with its live allocation.")
        if record["execution_profile"] != execution_profile.fingerprint:
            raise RuntimeError("Terminal binding recovery conflicts with its invocation profile.")
        marker = {
            "version": 1,
            "outcome": "interrupted" if session.status is SessionStatus.INTERRUPTED else "failed",
            "task_id": None,
            "environment_name": name,
            "binding_generation_id": generation,
            "execution_profile_fingerprint": execution_profile.fingerprint,
            "binding_state": record["binding_state"],
        }
        if "bind_id" in record:
            marker["bind_id"] = record["bind_id"]
        completion_finalization.pending_completion_finalization_from_checkpoint(
            {completion_finalization.PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY: marker}
        )
        if len(releases) == 5000:
            raise RuntimeError("Terminal binding release evidence exceeds the inspection bound.")
        return _TerminalBindingFinalization(
            record_bytes=canonical_durable_json_bytes(record, "terminal binding record"),
            marker_bytes=canonical_durable_json_bytes(marker, "terminal binding marker"),
        )

    def _retired_disposal_matches(
        self,
        checkpoint: dict[str, Any] | None,
        *,
        environment_name: str,
        allocation: object,
    ) -> bool:
        """Whether a completed disposal retired exactly this binding's allocation."""
        if type(allocation) is not str or checkpoint is None:
            return False
        retired = checkpoint.get(_RETIRED_ALLOCATION_DISPOSAL_KEY, {}).get(environment_name)
        if (
            type(retired) is not dict
            or type(retired.get("reconnect_metadata")) is not dict
            or checkpoint.get(_PENDING_ALLOCATION_DISPOSAL_KEY, {}).get(environment_name)
            is not None
            or self._allocation_coordinator.record_from_checkpoint(
                checkpoint, environment_name=environment_name
            )
            is not None
        ):
            return False
        return _retired_allocation_fingerprint(retired) == allocation

    async def checkpoint_terminal_binding_finalization(
        self,
        *,
        session: Session,
        invocation_context: InvocationContext,
        expected: _TerminalBindingFinalization,
    ) -> None:
        """Transfer to the existing finalization owner before any external action."""
        current = await self.prepare_terminal_binding_finalization(
            session=session,
            execution_profile=invocation_context.profile,
            registered_environment=invocation_context.registered_environment,
        )
        if current != expected:
            raise RuntimeError("Terminal binding changed before cleanup admission.")
        source = json.loads(expected.record_bytes)
        authority = await self.authorize_command_binding_recovery(
            session=session,
            invocation_context=invocation_context,
            source_run_epoch=source["source_run_epoch"],
        )
        if authority.record_bytes != expected.record_bytes:
            raise RuntimeError("Terminal binding changed before cleanup transfer.")
        marker = expected.marker()

        def transfer(current_session, checkpoint, previous, store_now):
            claim = _incomplete_recovery_claim_from_checkpoint(checkpoint)
            active = active_invocation_execution_profile_from_checkpoint(checkpoint)
            if (
                current_session.instance_id != session.instance_id
                or current_session.run_epoch != session.run_epoch
                or current_session.status is not session.status
                or previous != source
                or claim is None
                or claim[0] != invocation_context.recovery_claim_id
                or claim[1] <= store_now
                or active != invocation_context.active_profile
            ):
                raise SessionRunFenced("Terminal binding cleanup lost its exact owner.")
            copied = copy_durable_record(checkpoint, "checkpoint")
            existing = completion_finalization.pending_completion_finalization_from_checkpoint(
                copied
            )
            if existing is not None and existing != marker:
                raise RuntimeError("Terminal binding conflicts with pending finalization.")
            copied = completion_finalization.checkpoint_with_owed_copy_back(copied, marker)
            return SessionOperationPublication(checkpoint=copied, operation_records={})

        with _invocation_lifecycle_authority_read_scope():
            await self._session_store.publish_session_operation_guarded_with_store_time(
                session.id,
                idempotency_key=_command_binding_key(source["environment"]),
                operation_transform=transfer,
                commit_guard=lambda: None,
                commit_time_guard=lambda _store_now: None,
                events=[],
                expected_statuses={session.status},
                expected_run_epoch=session.run_epoch,
            )

    async def _validate_command_binding_recovery(
        self,
        authority: _CommandBindingRecoveryAuthority,
        *,
        session: Session,
        invocation_context: InvocationContext | None,
    ) -> dict[str, Any]:
        if (
            type(authority) is not _CommandBindingRecoveryAuthority
            or authority.issuer is not self
            or invocation_context is None
            or authority.binding is not invocation_context.binding
            or authority.profile is not invocation_context.profile
            or invocation_context.recovery_claim_id is None
            or invocation_context.binding.session_id != session.id
            or invocation_context.binding.session_instance_id != session.instance_id
            or invocation_context.binding.run_epoch != session.run_epoch
            or invocation_context.registered_environment is None
        ):
            raise SessionRunFenced("Command binding recovery lost invocation authority.")
        environment = invocation_context.registered_environment
        record = json.loads(authority.record_bytes)
        persisted = await self._session_store.load_session_operation(
            session.id, authority.operation_key
        )
        allocation = None
        if environment.factory_backed:
            allocation = await self.durable_live_allocation_fingerprint(
                session_id=session.id, environment_name=environment.spec.name
            )
        if (
            persisted != record
            or record.get("record_type") != "cayu.command_binding.v1"
            or record.get("session_instance_id") != session.instance_id
            or record.get("execution_profile") != invocation_context.profile.fingerprint
            or record.get("environment") != environment.spec.name
            or record.get("allocation") != allocation
            or type(record.get("source_run_epoch")) is not int
            or not 0 < record["source_run_epoch"] < session.run_epoch
            or type(record.get("binding_state")) is not dict
            or type(record.get("binding_generation_id")) is not str
            or not record["binding_generation_id"].strip()
        ):
            raise RuntimeError("Command binding recovery conflicts with durable ownership.")

        def validate_owner(current: Session, checkpoint: dict[str, Any] | None, now: datetime):
            claim = _incomplete_recovery_claim_from_checkpoint(checkpoint)
            active = active_invocation_execution_profile_from_checkpoint(checkpoint)
            if (
                current.instance_id != session.instance_id
                or current.run_epoch != session.run_epoch
                or current.status != session.status
                or claim is None
                or claim[0] != invocation_context.recovery_claim_id
                or claim[1] <= now
                or active is None
                or active.profile.fingerprint != authority.profile.fingerprint
                or active.session_id != session.id
                or active.run_epoch != session.run_epoch
                or active.interaction_id != invocation_context.binding.interaction_id
            ):
                raise SessionRunFenced("Command binding recovery lost its current store owner.")
            return checkpoint

        with _invocation_lifecycle_authority_read_scope():
            await self._session_store.transform_checkpoint_with_store_time(
                session.id, validate_owner
            )
        return record

    async def _validate_completion_recovery(
        self,
        authority: _CompletionRecoveryAuthority,
        *,
        session: Session,
        invocation_context: InvocationContext | None,
    ) -> None:
        if (
            type(authority) is not _CompletionRecoveryAuthority
            or authority.issuer is not self
            or invocation_context is None
            or authority.binding is not invocation_context.binding
            or authority.profile is not invocation_context.profile
            or authority.recovery_claim_id != invocation_context.recovery_claim_id
            or invocation_context.binding.session_id != session.id
            or invocation_context.binding.session_instance_id != session.instance_id
            or invocation_context.binding.run_epoch != session.run_epoch
        ):
            raise SessionRunFenced("Completion recovery lost its private invocation authority.")

        def validate(current: Session, checkpoint: dict[str, Any] | None, now: datetime):
            require_completion_recovery(
                current,
                checkpoint,
                now,
                session=session,
                invocation_context=invocation_context,
                marker_bytes=authority.marker_bytes,
                claim=_incomplete_recovery_claim_from_checkpoint(checkpoint),
            )
            return checkpoint

        # The store's clock and transaction own the lease decision. This leaves
        # the checkpoint unchanged and grants no provider/tool execution rights.
        with _invocation_lifecycle_authority_read_scope():
            await self._session_store.transform_checkpoint_with_store_time(session.id, validate)

    async def _collect_final_admission_decision(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment,
    ) -> tuple[ExecutionAdmissionDecision, tuple[asyncio.Task[None], ...]]:
        selected_candidate = registered_environment.execution_candidate
        if selected_candidate is None:
            raise RuntimeError("Environment lifecycle lost its selected execution candidate.")
        runner = registered_environment.environment.runner
        final_candidate: ExecutionAdmissionCandidate | None = None
        final_candidate_malformed = False
        collection_settlement_tasks: tuple[asyncio.Task[None], ...] = ()
        effective_requirements = effective_execution_requirements(session, registered_agent)
        if runner is not None and registered_environment.execution_candidate_declared:
            observer = registered_environment.execution_admission_observer
            if (
                observer is None
                or observer.runner is not runner
                or observer.requirements != effective_requirements
            ):
                raise RuntimeError("Final evidence collection lost its request-scoped observer.")
            try:
                collected = await environment_operation_boundary.await_environment_operation(
                    observer.collect,
                    operation_name="Final environment admission evidence collection",
                    redactor=self._secret_redactor,
                )
            except Exception as error:
                # A collector may fail closed while an opaque live probe still
                # owns an authenticated settlement task. Preserve that owner on
                # the eventual structured refusal so teardown cannot race the
                # probe or release lifecycle capacity before it quiesces.
                collection_settlement_tasks = environment_factory_cleanup_settlement_tasks(error)
                collected = None
            if collected is not None:
                final_candidate = _copy_execution_admission_candidate(collected)
                final_candidate_malformed = final_candidate is None

        if final_candidate is None:
            if registered_environment.execution_candidate_declared:
                return (
                    _structured_execution_refusal(
                        candidate=selected_candidate,
                        requirements=effective_requirements,
                        evidence=None,
                        code=(
                            "malformed_evidence"
                            if final_candidate_malformed
                            else "missing_final_evidence"
                        ),
                    ),
                    collection_settlement_tasks,
                )
            return (
                evaluate_execution_admission(
                    candidate=selected_candidate,
                    requirements=effective_requirements,
                    evidence=None,
                    stage="pre_exposure",
                ),
                collection_settlement_tasks,
            )
        if runner is None:
            raise AssertionError("Final environment evidence exists without a runner.")
        selected_authority = registered_environment.execution_environment_authority
        if selected_authority is not None:
            try:
                final_authority = runner.execution_environment_authority()
            except BaseException as exc:
                if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
                    raise
                return (
                    _structured_execution_refusal(
                        candidate=selected_candidate,
                        requirements=effective_requirements,
                        evidence=final_candidate.evidence,
                        code="environment_authority_mismatch",
                    ),
                    collection_settlement_tasks,
                )
            if (
                type(final_authority) is not ExecutionEnvironmentAuthority
                or final_authority is not selected_authority
            ):
                return (
                    _structured_execution_refusal(
                        candidate=selected_candidate,
                        requirements=effective_requirements,
                        evidence=final_candidate.evidence,
                        code="environment_authority_mismatch",
                    ),
                    collection_settlement_tasks,
                )
        return (
            evaluate_execution_admission(
                candidate=selected_candidate,
                requirements=effective_requirements,
                evidence=final_candidate.evidence,
                stage="pre_exposure",
            ),
            collection_settlement_tasks,
        )

    async def _select_and_preflight_environment(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment,
        execution_profile: ExecutionProfileIdentity | None,
        events: list[Event],
        factory_candidate: ExecutionAdmissionCandidate | None,
        completion_recovery: _CompletionRecoveryAuthority | None = None,
        invocation_context: InvocationContext | None = None,
    ) -> runtime_records.RegisteredEnvironment:
        if completion_recovery is not None:
            await self._validate_completion_recovery(
                completion_recovery, session=session, invocation_context=invocation_context
            )
            if invocation_context is None or (
                registered_agent is not invocation_context.registered_agent
                or registered_environment is not invocation_context.registered_environment
                or execution_profile is not invocation_context.profile
            ):
                raise SessionRunFenced("Completion selection lost its registered collaborators.")
        candidate_supplied = factory_candidate is not None
        candidate = (
            None
            if factory_candidate is None
            else _copy_execution_admission_candidate(factory_candidate)
        )
        candidate_declared = candidate is not None
        candidate_malformed = candidate_supplied and candidate is None
        if (
            candidate is None
            and registered_environment.factory is None
            and completion_recovery is None
        ):
            runner = registered_environment.environment.runner
            supplied = (
                None
                if runner is None
                else runner.execution_admission_candidate_for(
                    effective_execution_requirements(session, registered_agent)
                )
            )
            candidate_supplied = supplied is not None
            candidate = None if supplied is None else _copy_execution_admission_candidate(supplied)
            candidate_declared = candidate is not None
            candidate_malformed = candidate_supplied and candidate is None
        candidate_name = (
            registered_environment.spec.name if candidate is None else candidate.candidate
        )
        candidate_evidence = None if candidate is None else candidate.evidence
        selected_authority = None
        authority_malformed = False
        factory = registered_environment.factory
        if factory is not None:
            try:
                selected_authority = factory.execution_environment_authority()
            except Exception:
                authority_malformed = True
            else:
                authority_malformed = (
                    selected_authority is not None
                    and type(selected_authority) is not ExecutionEnvironmentAuthority
                )
            if authority_malformed:
                selected_authority = None
        selected = replace(
            registered_environment,
            execution_candidate=candidate_name,
            execution_candidate_declared=candidate_declared,
            execution_environment_authority=selected_authority,
            environment_exposure=None,
        )
        await self._emit_transition(
            session=session,
            agent_name=registered_agent.spec.name,
            registered_environment=selected,
            execution_profile=execution_profile,
            phase=EnvironmentLifecycleTransitionPhase.SELECTED,
            outcome=EnvironmentLifecycleTransitionOutcome.OBSERVED,
            candidate=candidate_name,
            events=events,
            evidence=candidate_evidence,
        )
        if completion_recovery is not None:
            if authority_malformed:
                raise RuntimeError("Completion recovery factory authority is malformed.")
            return selected
        effective_requirements = effective_execution_requirements(session, registered_agent)
        if candidate_malformed:
            decision = _structured_execution_refusal(
                candidate=candidate_name,
                requirements=effective_requirements,
                evidence=None,
                code="malformed_evidence",
                stage="pre_create",
            )
        elif authority_malformed:
            decision = _structured_execution_refusal(
                candidate=candidate_name,
                requirements=effective_requirements,
                evidence=candidate_evidence,
                code="environment_authority_mismatch",
                stage="pre_create",
            )
        else:
            decision = evaluate_execution_admission(
                candidate=candidate_name,
                requirements=effective_requirements,
                evidence=candidate_evidence if candidate_declared else None,
                stage="pre_create",
            )
        await self._emit_transition(
            session=session,
            agent_name=registered_agent.spec.name,
            registered_environment=selected,
            execution_profile=execution_profile,
            phase=EnvironmentLifecycleTransitionPhase.PREFLIGHT,
            outcome=(
                EnvironmentLifecycleTransitionOutcome.ACCEPTED
                if decision.status == "admitted"
                else EnvironmentLifecycleTransitionOutcome.REFUSED
            ),
            candidate=candidate_name,
            events=events,
            decision=decision,
        )
        decision.require_admitted()
        return selected

    def accept_queued_interaction(
        self,
        *,
        session: Session,
        invocation_context: InvocationContext,
        batch: SessionMessageDeliveryBatch,
        profile_handoff: QueuedInteractionProfileHandoff,
        predecessor_settlement_event: Event,
        interaction_started_event: Event,
    ) -> InvocationContext:
        """Transfer live exposure only after exact store-owned first delivery."""

        if (
            type(session) is not Session
            or type(session.run_epoch) is not int
            or type(invocation_context) is not InvocationContext
            or type(batch) is not SessionMessageDeliveryBatch
            or type(profile_handoff) is not QueuedInteractionProfileHandoff
            or type(predecessor_settlement_event) is not Event
            or type(interaction_started_event) is not Event
        ):
            raise TypeError(
                "Queued exposure transfer requires typed invocation and delivery proof."
            )
        invocation_context._validate()
        if invocation_context.registered_environment is None:
            # No exposure is being transferred. Preserve the existing
            # context-only SDK handoff contract (including recovery fixtures);
            # environmental publication proof is not an admission gate here.
            return invocation_context.with_queued_interaction(
                session, active_profile=profile_handoff.target_active_profile
            )
        # Custom stores may return post-construction mutations. Validate and
        # detach events before exact serialization can emit serializer warnings.
        predecessor_settlement_event = copy_event(predecessor_settlement_event)
        interaction_started_event = copy_event(interaction_started_event)
        delivered_events = tuple(copy_event(event) for event in batch.events)
        expected_started = interaction_started_event.model_dump(mode="json")
        handoff = _copy_queued_interaction_profile_handoff(
            session.id,
            batch.delivery_id,
            batch.interaction_id,
            interaction_started_event,
            profile_handoff,
        )
        assert handoff is not None
        if (
            not batch.messages
            or handoff.expected_session_instance_id != session.instance_id
            or handoff.expected_active_profile != invocation_context.active_profile
            or batch.active_invocation_profile != handoff.target_active_profile
            or predecessor_settlement_event.id != handoff.predecessor_settlement_event_id
            or predecessor_settlement_event.session_id != session.id
            or predecessor_settlement_event.type is not EventType.INTERACTION_COMPLETED
            or predecessor_settlement_event.interaction_id
            != invocation_context.binding.interaction_id
            or interaction_started_event.session_id != session.id
            or interaction_started_event.type is not EventType.INTERACTION_STARTED
            or sum(event.model_dump(mode="json") == expected_started for event in delivered_events)
            != 1
        ):
            raise SessionRunFenced("Queued exposure transfer lost exact atomic delivery proof.")
        successor = invocation_context.with_queued_interaction(
            session, active_profile=handoff.target_active_profile
        )
        transfer_queued_environment_exposure(
            session=session,
            predecessor=invocation_context,
            successor=successor,
        )
        return successor

    async def _admit_and_expose_environment(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment,
        execution_profile: ExecutionProfileIdentity | None,
        invocation_context: InvocationContext | None,
        events: list[Event],
    ) -> runtime_records.RegisteredEnvironment:
        candidate = registered_environment.execution_candidate
        if candidate is None:
            raise RuntimeError("Environment lifecycle lost its selected execution candidate.")

        runner = registered_environment.environment.runner
        if runner is not None:
            observer = runner.execution_admission_observer(
                effective_execution_requirements(session, registered_agent)
            )
            if (
                not isinstance(observer, RunnerExecutionAdmissionObserver)
                or observer.runner is not runner
                or observer.requirements
                != effective_execution_requirements(session, registered_agent)
            ):
                raise RuntimeError("Runner returned a mismatched admission observer.")
            registered_environment = replace(
                registered_environment,
                execution_admission_observer=observer,
            )
        observed, collection_settlement_tasks = await self._collect_final_admission_decision(
            session=session,
            registered_agent=registered_agent,
            registered_environment=registered_environment,
        )
        collection_settlement_task = combine_environment_factory_cleanup_settlement_tasks(
            collection_settlement_tasks,
            task_name="cayu-final-admission-evidence-settlement",
            failure_message="Final admission evidence probes failed to settle.",
        )
        try:
            await self._emit_transition(
                session=session,
                agent_name=registered_agent.spec.name,
                registered_environment=registered_environment,
                execution_profile=execution_profile,
                phase=EnvironmentLifecycleTransitionPhase.FINAL_EVIDENCE,
                outcome=EnvironmentLifecycleTransitionOutcome.OBSERVED,
                candidate=candidate,
                events=events,
                evidence=observed.evidence,
            )
            if observed.status == "refused":
                await self._emit_transition(
                    session=session,
                    agent_name=registered_agent.spec.name,
                    registered_environment=registered_environment,
                    execution_profile=execution_profile,
                    phase=EnvironmentLifecycleTransitionPhase.ADMISSION,
                    outcome=EnvironmentLifecycleTransitionOutcome.REFUSED,
                    candidate=candidate,
                    events=events,
                    decision=observed,
                )
        except BaseException as publication_error:
            if collection_settlement_task is not None:
                attach_environment_factory_cleanup_settlement_task(
                    publication_error,
                    collection_settlement_task,
                )
            raise
        if observed.status == "refused":
            refusal_error = ExecutionAdmissionError(observed)
            if collection_settlement_task is not None:
                attach_environment_factory_cleanup_settlement_task(
                    refusal_error,
                    collection_settlement_task,
                )
            raise refusal_error

        # Final-evidence publication is asynchronous. Re-evaluate the same
        # observation after it (without refreshing its TTL), then mint exposure
        # synchronously so expiring evidence cannot cross an unchecked boundary.
        decision = evaluate_execution_admission(
            candidate=observed.candidate,
            requirements=observed.requirements,
            evidence=observed.evidence,
            stage="pre_exposure",
        )
        if decision.status == "refused":
            await self._emit_transition(
                session=session,
                agent_name=registered_agent.spec.name,
                registered_environment=registered_environment,
                execution_profile=execution_profile,
                phase=EnvironmentLifecycleTransitionPhase.ADMISSION,
                outcome=EnvironmentLifecycleTransitionOutcome.REFUSED,
                candidate=candidate,
                events=events,
                decision=decision,
            )
            decision.require_admitted()
        exposed = expose_registered_environment(
            registered_environment,
            session=session,
            invocation_context=invocation_context,
            registered_agent=registered_agent,
            execution_profile=execution_profile,
            decision=decision,
        )
        setup_owner = self._active_environment_setups.get(session.id)
        if setup_owner is not None:
            _advance_cleanup_environment(setup_owner, exposed)
        await self._emit_transition(
            session=session,
            agent_name=registered_agent.spec.name,
            registered_environment=exposed,
            execution_profile=execution_profile,
            phase=EnvironmentLifecycleTransitionPhase.ADMISSION,
            outcome=EnvironmentLifecycleTransitionOutcome.ADMITTED,
            candidate=candidate,
            events=events,
            decision=decision,
        )
        await self._emit_transition(
            session=session,
            agent_name=registered_agent.spec.name,
            registered_environment=exposed,
            execution_profile=execution_profile,
            phase=EnvironmentLifecycleTransitionPhase.EXPOSURE,
            outcome=EnvironmentLifecycleTransitionOutcome.EXPOSED,
            candidate=candidate,
            events=events,
            decision=decision,
        )
        return exposed

    def _progress_reporter(
        self,
        *,
        operation: EnvironmentLifecycleOperation,
        session_id: str,
        operation_scope_id: str,
        agent_name: str | None,
        registered_environment: runtime_records.RegisteredEnvironment,
        execution_profile: ExecutionProfileIdentity | None,
        events: list[Event],
    ) -> RuntimeEnvironmentLifecycleProgressReporter | None:
        policy = registered_environment.spec.lifecycle_policy
        if policy is None:
            return None
        binding_generation_id = (
            registered_environment.binding_generation_id
            if operation
            in {
                EnvironmentLifecycleOperation.BINDING,
                EnvironmentLifecycleOperation.FINALIZATION,
                EnvironmentLifecycleOperation.RELEASE,
                EnvironmentLifecycleOperation.RETAINED_CLEANUP,
            }
            else None
        )

        async def publish(progress: EnvironmentLifecycleProgress) -> None:
            progress_event = event_with_execution_profile_authority(
                Event(
                    type=EventType.ENVIRONMENT_LIFECYCLE_PROGRESS,
                    session_id=session_id,
                    agent_name=agent_name,
                    environment_name=registered_environment.spec.name,
                    payload=progress.to_payload(),
                ),
                execution_profile,
            )
            if progress.binding_generation_id is not None:
                progress_event = _event_with_binding_generation_authority(progress_event)
            events.append(await self._event_writer.emit(progress_event))

        return RuntimeEnvironmentLifecycleProgressReporter(
            operation=operation,
            policy=policy,
            publish=asked_of_session(publish),
            binding_generation_id=binding_generation_id,
            operation_id=(
                "envop_"
                + sha256(
                    "\x00".join(
                        (
                            session_id,
                            operation_scope_id,
                            registered_environment.spec.name,
                            operation.value,
                            binding_generation_id or "",
                        )
                    ).encode("utf-8")
                ).hexdigest()[:32]
            ),
        )

    async def pending_allocation_names(
        self, session: Session, *, checkpoint: dict[str, Any] | None = _UNREAD_ALLOCATION_CHECKPOINT
    ) -> tuple[str, ...]:
        """Inventory durable setup authority independently of binding events."""
        if checkpoint is _UNREAD_ALLOCATION_CHECKPOINT:
            checkpoint = await load_allocation_intents_checkpoint(self._session_store, session.id)
        records = (checkpoint or {}).get(ENVIRONMENT_FACTORY_ALLOCATION_INTENTS_CHECKPOINT_KEY, {})
        if type(records) is not dict:
            raise ValueError("Environment allocation intents must be an object.")
        pending: list[str] = []
        for name in records:
            record = self._allocation_coordinator.record_from_checkpoint(
                checkpoint,
                environment_name=name,
            )
            assert record is not None
            if record.intent.session_id != session.id:
                if record.intent.session_id == environment_allocation_source_owner_session_id(
                    session,
                    environment_name=name,
                ):
                    continue
                raise ValueError("Pending allocation belongs to another session.")
            if record.intent.environment_name != name:
                raise ValueError("Pending allocation environment identity changed.")
            if record.state is not EnvironmentAllocationState.REAPED:
                pending.append(name)
        if _initial_transcript_pending_interaction_id(checkpoint) is not None:
            receipts = (checkpoint or {}).get(
                ENVIRONMENT_FACTORY_ALLOCATION_RECEIPTS_CHECKPOINT_KEY, {}
            )
            if type(receipts) is not dict:
                raise ValueError("Environment allocation receipts must be an object.")
            for name in receipts:
                receipt = self._allocation_coordinator.receipt_from_checkpoint(
                    checkpoint,
                    environment_name=name,
                )
                assert receipt is not None
                if receipt.intent.session_id != session.id:
                    if receipt.intent.session_id == environment_allocation_source_owner_session_id(
                        session,
                        environment_name=name,
                    ):
                        continue
                    raise ValueError("Allocation receipt belongs to another session.")
                if name in records or receipt.intent.environment_name != name:
                    raise ValueError("Allocation receipt conflicts with pending ownership.")
                pending.append(name)
        return tuple(pending)

    async def reap_pending_allocation(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment,
        execution_profile: ExecutionProfileIdentity,
        invocation_context: InvocationContext,
        published: bool = False,
    ) -> None:
        """Dispose exact unpublished ownership under the caller's recovery claim.

        ``published`` also takes back a sandbox that the session has used, which only a
        person's request to discard it may do.
        """
        name = registered_environment.spec.name
        factory = registered_environment.factory
        if factory is None:
            raise RuntimeError("Pending allocation lost its registered factory.")
        record = await self._allocation_coordinator.load_record(
            session_id=session.id,
            environment_name=name,
        )
        receipt = None
        if record is None:
            checkpoint = await self._session_store.load_checkpoint(session.id)
            receipt = self._allocation_coordinator.receipt_from_checkpoint(
                checkpoint,
                environment_name=name,
            )
            if receipt is None:
                raise RuntimeError("Pending allocation ownership changed before cleanup.")
            record = EnvironmentAllocationRecord(
                intent=receipt.intent,
                state=EnvironmentAllocationState.ACKNOWLEDGED,
                reconnect_metadata=receipt.reconnect_metadata,
            )
        if record.state is EnvironmentAllocationState.REAPED:
            if record.reconnect_metadata is not None:
                self._retire_preserved_factory_runners(
                    session.id, session.instance_id, name, record.reconnect_metadata
                )
            return
        request = EnvironmentFactoryRequest(
            session_id=session.id,
            agent_name=registered_agent.spec.name,
            environment_name=name,
            parent_session_id=environment_allocation_parent_session_id(session),
            causal_budget_id=session.causal_budget_id,
            labels=session.labels,
            metadata=session_user_metadata(session.metadata),
            execution_requirements=cleanup_execution_requirements(session, registered_agent),
            execution_profile_fingerprint=execution_profile.fingerprint,
            interaction_id=invocation_context.binding.interaction_id,
        )
        scope = factory.allocation_scope(request)
        if scope is None:
            raise RuntimeError("Pending allocation lost its provider scope.")
        if record.intent.scope != scope:
            raise RuntimeError("Pending allocation provider or adapter generation changed.")
        if receipt is not None:
            reclaim = (
                self._allocation_coordinator.reclaim_rejected_binding_publication
                if published
                else self._allocation_coordinator.reclaim_abandoned_publication
            )
            record = await reclaim(session=session, receipt=receipt)
        allocation = self._allocation_coordinator.context(
            session_id=session.id,
            inherited_owner_session_id=None,
            environment_name=name,
            scope=scope,
            existing=record,
        )
        async with asyncio.timeout(10.0):
            await factory.reap_allocation(request, allocation)
        current = await self._allocation_coordinator.load_record(
            session_id=session.id,
            environment_name=name,
        )
        if current is None:
            raise RuntimeError("Allocation publication won; physical cleanup is not complete.")
        if (
            current.intent != record.intent
            or current.state is not EnvironmentAllocationState.REAPED
        ):
            raise RuntimeError(
                "Factory cleanup remains pending; retry incomplete-session recovery."
            )
        if record.reconnect_metadata is not None:
            self._retire_preserved_factory_runners(
                session.id, session.instance_id, name, record.reconnect_metadata
            )

    async def release_deferred_materialization(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment,
    ) -> bool:
        """Remove a resource a crashed run materialized, under the recovery claim.

        Only for deferred factories, and never while completion finalization is
        pending: that resource still holds output the runtime has to publish.
        The allocation and its reconnect metadata stay with the session.
        """

        factory = registered_environment.factory
        if factory is None or getattr(factory, "deferred_materialization", False) is not True:
            return False
        name = registered_environment.spec.name
        checkpoint = await self._session_store.load_checkpoint(session.id)
        if completion_finalization.has_unsettled_copy_back(session.status, checkpoint):
            return False
        reconnect, owner = _factory_reconnect_state_from_checkpoint(
            checkpoint, environment_name=name
        )
        if not reconnect or owner != session.id:
            return False
        request = EnvironmentFactoryRequest(
            session_id=session.id,
            agent_name=registered_agent.spec.name,
            environment_name=name,
            operation=EnvironmentFactoryOperation.RECONNECT,
            reconnect_metadata=reconnect,
            execution_requirements=cleanup_execution_requirements(session, registered_agent),
        )
        try:
            await self._leftover_teardown.await_settled((session.id, name))
            released = await environment_operation_boundary.await_environment_operation(
                lambda: factory.release_deferred_materialization(request),
                operation_name="Deferred environment crash cleanup",
                redactor=self._secret_redactor,
            )
        except Exception as error:
            # Best effort; a handed-off teardown stays with the leftover for the next attempt.
            keep_cleanup_owners(error, into=self._leftover_teardown.bucket((session.id, name)))
            logger.warning(
                "Deferred environment crash cleanup failed; it is retried at the next "
                "materialization or finalization.",
                exc_info=True,
            )
            return False
        return released is True

    async def has_unsettled_progress(
        self,
        *,
        session_id: str,
        interaction_id: str | None,
    ) -> bool:
        """Return whether any bounded operation lacks terminal durable evidence."""

        return bool(
            await self._unsettled_environment_lifecycle_progress(
                session_id=session_id,
                interaction_id=interaction_id,
            )
        )

    async def reconcile_orphaned_progress(
        self,
        *,
        session_id: str,
        interaction_id: str | None,
        observed_at: datetime,
    ) -> tuple[Event, ...]:
        """Retain a fenced predecessor operation without replaying its effects."""

        unsettled = await self._unsettled_environment_lifecycle_progress(
            session_id=session_id,
            interaction_id=interaction_id,
        )
        if not unsettled:
            return ()
        persisted_events: list[Event] = []
        for source_event, source_progress in unsettled:
            terminal_progress = EnvironmentLifecycleProgress.model_validate(
                {
                    **source_progress.model_dump(mode="json"),
                    "status": EnvironmentLifecycleProgressStatus.RETAINED,
                    "event_index": source_progress.event_index + 1,
                    "deadline_scope": None,
                    "recovery_disposition": "orphaned_stale",
                    "operation_terminal": True,
                    "retained_owner": True,
                }
            )
            event_id = str(
                uuid5(
                    _ENVIRONMENT_LIFECYCLE_RECOVERY_EVENT_NAMESPACE,
                    "\0".join(
                        (
                            session_id,
                            source_event.interaction_id or "",
                            source_progress.operation_id,
                            "orphaned_stale",
                        )
                    ),
                )
            )
            event = event_with_runtime_generated_id(
                Event(
                    id=event_id,
                    type=EventType.ENVIRONMENT_LIFECYCLE_PROGRESS,
                    session_id=session_id,
                    interaction_id=source_event.interaction_id,
                    timestamp=observed_at,
                    agent_name=source_event.agent_name,
                    environment_name=source_event.environment_name,
                    payload=terminal_progress.to_payload(),
                )
            )
            event = event_with_runtime_envelope_authority(event, "session_id")
            if event.interaction_id is not None:
                event = event_with_runtime_envelope_authority(event, "interaction_id")
            if terminal_progress.binding_generation_id is not None:
                event = _event_with_binding_generation_authority(event)
            profile_fingerprint = source_event.payload.get("execution_profile_fingerprint")
            if profile_fingerprint is not None:
                if type(profile_fingerprint) is not str:
                    raise ValueError(
                        "Environment lifecycle execution profile authority is invalid."
                    )
                event = event_with_execution_profile_fingerprint_authority(
                    event,
                    profile_fingerprint,
                )
            persisted_events.append(await self._event_writer.persist_exact_replay(event))
        try:
            delivered = await self._event_writer.fan_out_persisted(persisted_events)
        except Exception as exc:
            logger.warning(
                "Environment lifecycle recovery evidence is durable but side-effect "
                "delivery remains pending: session_id=%s event_ids=%s error_type=%s",
                session_id,
                ",".join(event.id for event in persisted_events),
                type(exc).__name__,
            )
            return tuple(persisted_events)
        return tuple(delivered)

    async def _unsettled_environment_lifecycle_progress(
        self,
        *,
        session_id: str,
        interaction_id: str | None,
    ) -> tuple[tuple[Event, EnvironmentLifecycleProgress], ...]:
        latest_by_operation: dict[
            str,
            tuple[int, Event, EnvironmentLifecycleProgress],
        ] = {}
        remaining = _ENVIRONMENT_LIFECYCLE_PROGRESS_QUERY_LIMIT
        before_sequence: int | None = None
        while remaining > 0:
            batch_limit = min(
                remaining,
                _ENVIRONMENT_LIFECYCLE_PROGRESS_QUERY_BATCH_SIZE,
            )
            batch = await self._session_store.query_events(
                EventQuery(
                    session_id=session_id,
                    interaction_id=interaction_id,
                    event_type=EventType.ENVIRONMENT_LIFECYCLE_PROGRESS,
                    before_sequence=before_sequence,
                    order_by=EventOrder.SEQUENCE_DESC,
                    limit=batch_limit,
                )
            )
            for record in batch:
                progress = environment_lifecycle_progress_from_event(record.event)
                latest_by_operation.setdefault(
                    progress.operation_id,
                    (record.sequence, copy_event(record.event), progress),
                )
            remaining -= len(batch)
            if len(batch) < batch_limit or remaining == 0:
                break
            before_sequence = batch[-1].sequence

        return tuple(
            (event, progress)
            for _sequence, event, progress in sorted(
                (item for item in latest_by_operation.values() if not item[2].operation_terminal),
                key=lambda item: item[0],
            )
        )

    def _retain_deferred_factory_cleanup_execution_profile(
        self,
        session_id: str,
        execution_profile: ExecutionProfileIdentity | None,
    ) -> None:
        if execution_profile is None:
            return
        profiles = getattr(self, "_deferred_factory_cleanup_profiles", None)
        if profiles is None:
            profiles = {}
            self._deferred_factory_cleanup_profiles = profiles
        current = profiles.get(session_id)
        if current is None:
            profiles[session_id] = execution_profile
            return
        if current != execution_profile:
            raise RuntimeError("Environment cleanup owner execution profile changed.")

    def _has_retained_environment_cleanup(
        self, session_id: str, run: InvocationContext | None = None
    ) -> bool:
        """Whether cleanup is left of ``run``, or of any run of the session."""

        return (
            own_setup(self._active_environment_setups, session_id, run) is not None
            or session_id in self._deferred_factory_cleanup_tasks
            or session_id in self._environment_handoff_restores
        )

    def _signal_environment_cleanup_state_changed(self, session_id: str) -> None:
        retained_ends = getattr(self, "_retained_environment_ends", None)
        if retained_ends is not None:
            retained_ends.observe(session_id)
        events = getattr(self, "_deferred_run_fence_release_events", None)
        if events is None:
            return
        for (owned_session_id, _run_epoch), event in tuple(events.items()):
            if owned_session_id == session_id:
                event.set()

    def _deferred_factory_cleanup_completed(
        self,
        session_id: str,
        _task: asyncio.Task[None],
    ) -> None:
        self._harvest_deferred_factory_cleanups()
        self._signal_environment_cleanup_state_changed(session_id)

    def _harvest_deferred_run_fence_release(
        self,
        key: _RunFenceReleaseKey,
        task: asyncio.Task[None],
    ) -> None:
        tasks = getattr(self, "_deferred_run_fence_release_tasks", None)
        if tasks is None or tasks.get(key) is not task:
            return
        session_id, run_epoch = key
        try:
            task.result()
        except asyncio.CancelledError:
            # The process or loop stopped while environment cleanup was still
            # retained. That is an expected outcome, not a failure: the durable
            # epoch stays fenced and recovery finishes the cleanup.
            logger.info(
                "Session left fenced with pending environment cleanup; "
                "recover_incomplete_session or worker-startup recovery will finish it: "
                "session_id=%s run_epoch=%s",
                session_id,
                run_epoch,
            )
            return
        except BaseException as error:
            # A failed release also leaves the durable epoch fenced for explicit
            # worker-startup recovery.
            diagnostic = exception_diagnostic(
                error,
                empty_message="run fence release failed",
                nonportable_message="Run fence release failed with a non-portable diagnostic.",
                redactor=self._secret_redactor,
            )
            logger.warning(
                "Deferred environment run-fence release failed: "
                "session_id=%s run_epoch=%s error_type=%s error=%s",
                session_id,
                run_epoch,
                diagnostic.error_type,
                diagnostic.message,
            )
            return
        del tasks[key]
        events = getattr(self, "_deferred_run_fence_release_events", None)
        if events is not None:
            events.pop(key, None)

    def retire_repaired_run_fence_releases(
        self,
        *,
        session_id: str,
        repaired_run_epoch: int,
    ) -> None:
        """Forget failed older release tasks after durable recovery supersedes them."""

        tasks = getattr(self, "_deferred_run_fence_release_tasks", None)
        if tasks is None:
            return
        events = getattr(self, "_deferred_run_fence_release_events", None)
        for key, task in tuple(tasks.items()):
            owned_session_id, owned_run_epoch = key
            if (
                owned_session_id == session_id
                and owned_run_epoch < repaired_run_epoch
                and task.done()
            ):
                del tasks[key]
                if events is not None:
                    events.pop(key, None)

    async def release_settled_invocation(
        self,
        *,
        session_id: str,
        expected_session_instance_id: str,
        expected_active_profile: ActiveInvocationExecutionProfile,
    ) -> bool:
        """Release exactly this settled invocation's epoch, for an owner with no run.

        The release is bound to ``expected_active_profile`` and its epoch, so a
        successor that rebound the session first keeps its own epoch: that is a
        no-op, as is an invocation with no settlement receipt. While this process
        still owns environment cleanup for the session nothing is released, and
        incomplete-session recovery releases it later. Returns whether it released.
        """

        if self._has_retained_environment_cleanup(session_id):
            return False
        try:
            transition = await self._session_store.load_invocation_settlement_transition(
                session_id,
                expected_session_instance_id=expected_session_instance_id,
                expected_active_invocation_profile=expected_active_profile,
            )
            if transition is None:
                return False
            await self._session_store.apply_invocation_lifecycle_command(
                _release_invocation_command_with_cleanup_authority(
                    ReleaseInvocationCommand(
                        session_id=session_id,
                        expected_session_instance_id=expected_session_instance_id,
                        expected_run_epoch=expected_active_profile.run_epoch,
                        expected_active_profile=expected_active_profile,
                        settlement_transition=transition,
                    )
                )
            )
        except SessionRunFenced:
            # Another owner holds the session's authority now; it releases its own.
            return False
        return True

    def retain_unclaimed_environment_handoff(
        self,
        *,
        session_id: str,
        run_epoch: int,
        restore: Callable[[], Coroutine[Any, Any, None]],
        retired: Callable[[], bool],
    ) -> None:
        """Own an admitted invocation's environment handoff until it is claimed.

        ``restore`` returns the handoff to its pre-invocation owner and does
        nothing once the invocation claimed it. It runs before the invocation's
        run fence is released, whichever exit releases it, so a successor
        invocation never observes a handoff that this one left half-taken.
        ``retired`` reports whether that owner has since let the handoff go
        (for example by discarding it), which settles a failed restore.
        """

        if not callable(restore) or not callable(retired):
            raise TypeError("restore and retired must be callable.")
        key = (session_id, run_epoch)
        if key in self._unclaimed_environment_handoffs:
            raise RuntimeError("The invocation already owns an environment handoff.")
        self._unclaimed_environment_handoffs[key] = (restore, retired)

    def forget_unclaimed_environment_handoff(self, *, session_id: str, run_epoch: int) -> None:
        """Drop a handoff owner whose invocation exited without a fence release."""

        self._unclaimed_environment_handoffs.pop((session_id, run_epoch), None)

    async def release_run_fence_after_environment_cleanup(
        self,
        *,
        session_id: str,
        execution_profile: ExecutionProfileIdentity | None = None,
        invocation_context: InvocationContext | None = None,
    ) -> None:
        """Release one invocation epoch only after retained cleanup is quiescent."""

        run_epoch = (
            _current_session_run_epoch(session_id)
            if invocation_context is None
            else invocation_context.binding.run_epoch
        )
        handoff = (
            None
            if run_epoch is None
            else self._unclaimed_environment_handoffs.pop((session_id, run_epoch), None)
        )
        restore_error: BaseException | None = None
        if handoff is not None:
            restore, retired = handoff
            task = asyncio.create_task(
                restore(),
                name=f"cayu-environment-handoff-restore-{session_id}",
            )
            self._environment_handoff_restores[session_id] = (task, retired)
            task.add_done_callback(
                lambda completed, owned_session_id=session_id: (
                    self._environment_handoff_restore_completed(owned_session_id, completed)
                )
            )
            try:
                await asyncio.shield(task)
            except BaseException as exc:
                restore_error = exc
        # A restore still in flight, or one that failed, is retained cleanup,
        # so this release defers the fence instead of handing a half-restored
        # handoff to the next invocation.
        await self._release_run_fence_after_environment_cleanup(
            session_id=session_id,
            execution_profile=execution_profile,
            invocation_context=invocation_context,
        )
        if restore_error is not None:
            raise restore_error

    def _environment_handoff_restore_completed(
        self,
        session_id: str,
        task: asyncio.Task[None],
    ) -> None:
        retained = self._environment_handoff_restores.get(session_id)
        if retained is None or retained[0] is not task:
            return
        if task.cancelled() or task.exception() is not None:
            # The handoff was not positively restored. Keep it as retained
            # cleanup so the run fence is never released over it, until its
            # owner lets it go (see retire_settled_environment_handoff_restores).
            return
        del self._environment_handoff_restores[session_id]
        self._signal_environment_cleanup_state_changed(session_id)

    def retire_settled_environment_handoff_restores(self) -> None:
        """Retire failed handoff restores whose handoff its owner has let go."""

        for session_id, (task, retired) in tuple(self._environment_handoff_restores.items()):
            if task.done() and retired():
                del self._environment_handoff_restores[session_id]
                self._signal_environment_cleanup_state_changed(session_id)

    async def _release_run_fence_after_environment_cleanup(
        self,
        *,
        session_id: str,
        execution_profile: ExecutionProfileIdentity | None,
        invocation_context: InvocationContext | None,
    ) -> None:
        if invocation_context is not None:
            if type(invocation_context) is not InvocationContext:
                raise TypeError("invocation_context must be an InvocationContext.")
            if invocation_context.binding.session_id != session_id:
                raise ValueError("Cleanup context belongs to another session.")
            if (
                execution_profile is not None
                and execution_profile is not invocation_context.profile
            ):
                raise ValueError("Cleanup execution profile conflicts with its context.")
            execution_profile = invocation_context.profile

        run_epoch = _current_session_run_epoch(session_id)
        if invocation_context is not None:
            context_run_epoch = invocation_context.binding.run_epoch
            # Recovery and retained cleanup can execute while a successor epoch
            # is task-locally active. The frozen context, not that ambient
            # token, is the exact authority for the cleanup being settled.
            # _release_quiescent_invocation_fence separately refuses to mutate
            # a positively newer durable epoch.
            run_epoch = context_run_epoch
        if run_epoch is None:
            raise RuntimeError("Environment cleanup has no active session run-fence epoch.")
        terminal_event = _current_session_invocation_terminal_event(session_id)
        key = (session_id, run_epoch)
        tasks = getattr(self, "_deferred_run_fence_release_tasks", None)
        if tasks is None:
            tasks = {}
            self._deferred_run_fence_release_tasks = tasks
        events = getattr(self, "_deferred_run_fence_release_events", None)
        if events is None:
            events = {}
            self._deferred_run_fence_release_events = events
        self.retire_repaired_run_fence_releases(
            session_id=session_id,
            repaired_run_epoch=run_epoch,
        )

        setup_owner = own_setup(self._active_environment_setups, session_id, invocation_context)
        if setup_owner is not None:
            _retain_cleanup_execution_profile(setup_owner, execution_profile)
            _retain_cleanup_invocation_context(setup_owner, invocation_context)
        if session_id in self._deferred_factory_cleanup_tasks:
            self._retain_deferred_factory_cleanup_execution_profile(
                session_id,
                execution_profile,
            )
        existing = tasks.get(key)
        if existing is not None:
            if not self._has_retained_environment_cleanup(session_id, invocation_context):
                self._signal_environment_cleanup_state_changed(session_id)
            _deactivate_session_run_fence(session_id)
            return
        if not self._has_retained_environment_cleanup(session_id, invocation_context):
            await self._finish_quiescent_invocation_release(
                key,
                invocation_context=invocation_context,
                terminal_event=terminal_event,
            )
            return
        state_changed = asyncio.Event()
        events[key] = state_changed

        async def release_when_quiescent() -> None:
            while self._has_retained_environment_cleanup(session_id, invocation_context):
                state_changed.clear()
                await start_cut_copy_back(self, session_id)
                if not self._has_retained_environment_cleanup(session_id, invocation_context):
                    break
                await state_changed.wait()
            await self._release_quiescent_invocation_fence(
                session_id,
                invocation_context=invocation_context,
                terminal_event=terminal_event,
            )

        task = asyncio.create_task(
            release_when_quiescent(),
            name=f"cayu-environment-run-fence-release-{session_id}",
        )
        tasks[key] = task
        # ``asyncio.create_task`` copied the caller's exact run-fence context.
        # The retained cleanup owner now owns that token; the caller must not
        # continue to present itself as a second in-process owner.
        _deactivate_session_run_fence(session_id)
        task.add_done_callback(
            lambda completed, owned_key=key: self._harvest_deferred_run_fence_release(
                owned_key,
                completed,
            )
        )

    async def _finish_quiescent_invocation_release(
        self,
        key: _RunFenceReleaseKey,
        *,
        invocation_context: InvocationContext | None,
        terminal_event: Event | None,
    ) -> None:
        """Release the epoch even if the caller is cancelled meanwhile, then pass that on.

        The outcome is already published here, so nobody would release this epoch
        later: a run stopped between the two would leave a session that can be neither
        continued nor deleted. A caller whose cancellation arrives waits as long as one
        step of a cancelled run's cleanup may take; after that the release goes on with
        the deferred ones.
        """

        session_id, _ = key
        held_epoch = _current_session_run_epoch(session_id)
        context = copy_context()
        task = asyncio.create_task(
            self._release_quiescent_invocation_fence(
                session_id,
                invocation_context=invocation_context,
                terminal_event=terminal_event,
            ),
            name=f"cayu-run-fence-release-{session_id}",
            context=context,
        )
        outcome = await await_shielded_task_outcome(
            task,
            timeout_after_cancellation_s=DEFAULT_RECOVERY_CLEANUP_STEP_TIMEOUT_SECONDS,
        )
        if outcome.timed_out:
            self._deferred_run_fence_release_tasks[key] = task
            task.add_done_callback(
                lambda completed: self._harvest_deferred_run_fence_release(key, completed)
            )
            _deactivate_session_run_fence(session_id)
        elif held_epoch is not None and context.run(_current_session_run_epoch, session_id) is None:
            # The store retired this token in the release's copy of the context.
            _deactivate_session_run_fence(session_id)
            _deactivate_session_interaction(session_id)
        cancellation = outcome.cancellation or outcome.subsequent_cancellation
        if cancellation is not None:
            await redeliver_task_cancellation(
                outcome.cancellation_requests_consumed, cancellation=cancellation
            )
            raise cancellation from outcome.error
        if outcome.error is not None:
            raise outcome.error

    async def _release_quiescent_invocation_fence(
        self,
        session_id: str,
        *,
        invocation_context: InvocationContext | None,
        terminal_event: Event | None,
    ) -> None:
        run_epoch = (
            invocation_context.binding.run_epoch
            if invocation_context is not None
            else _current_session_run_epoch(session_id)
        )
        try:
            await self._settle_quiescent_invocation_fence(
                session_id, invocation_context=invocation_context, terminal_event=terminal_event
            )
        finally:
            # Physical execution has ended, including retained cleanup. An
            # ambiguous fence write must not advertise a living executor forever.
            if self._execution_presence_stopped is not None and run_epoch is not None:
                await self._execution_presence_stopped(session_id, run_epoch)

    async def _settle_quiescent_invocation_fence(
        self,
        session_id: str,
        *,
        invocation_context: InvocationContext | None,
        terminal_event: Event | None,
    ) -> None:
        """Release active invocation authority only after exact terminal settlement."""

        session = await self._session_store.load(session_id)
        if session is None:
            raise KeyError(f"Session not found: {session_id}")
        checkpoint = await self._session_store.load_checkpoint(session_id)
        active_profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
        if active_profile is None:
            if invocation_lifecycle_receipt_history_present(checkpoint):
                raise RuntimeError("Environment cleanup lost durable invocation profile authority.")
            await self._session_store.release_run_fence(session_id)
            return
        stale_invocation = False
        if invocation_context is not None:
            if invocation_context.binding.session_instance_id != session.instance_id:
                raise RuntimeError("Cleanup context lost exact session-incarnation authority.")
            if session.run_epoch < invocation_context.binding.run_epoch:
                raise RuntimeError("Cleanup context is ahead of durable invocation authority.")
            stale_invocation = session.run_epoch > invocation_context.binding.run_epoch
            if not stale_invocation and invocation_context.active_profile != active_profile:
                raise RuntimeError("Cleanup context lost exact active invocation authority.")
            if stale_invocation:
                # A positively newer session epoch owns every subsequent
                # cleanup decision. Even if an invalid/custom transition left
                # the older profile projection in place, the stale finalizer
                # must not inspect settlement receipts or release authority on
                # the successor's behalf.
                return
        transition = _current_session_invocation_settlement_transition(session_id)
        run_operation = _session_run_operation_from_checkpoint(checkpoint)
        # Prefer exact terminal evidence for the current durable status. An
        # older invocation's settlement receipt can legitimately remain after
        # a later run reaches its own terminal state; consulting that stale
        # receipt first would misclassify positive current evidence as an
        # authority conflict.
        if transition is None and terminal_event is None and run_operation is not None:
            if run_operation.run_epoch != active_profile.run_epoch:
                raise RuntimeError(
                    "Invocation cleanup run operation conflicts with active authority."
                )
            expected_terminal_type = {
                SessionStatus.COMPLETED: EventType.SESSION_COMPLETED,
                SessionStatus.FAILED: EventType.SESSION_FAILED,
                SessionStatus.INTERRUPTED: EventType.SESSION_INTERRUPTED,
            }.get(session.status)
            if expected_terminal_type is not None:
                evidence_records = await self._session_store.query_events(
                    EventQuery(
                        session_id=session_id,
                        event_types=TERMINAL_EVIDENCE_EVENT_TYPES,
                        order_by=EventOrder.SEQUENCE_DESC,
                        limit=TERMINAL_EVIDENCE_QUERY_LIMIT,
                    )
                )
                durable_evidence = classify_current_terminal_evidence(
                    evidence_events=tuple(record.event for record in evidence_records),
                    expected_event_type=expected_terminal_type,
                    run_operation_id=run_operation.operation_id,
                    interruption_request_id=None,
                )
                if len(durable_evidence.events) > 1:
                    raise RuntimeError(
                        "Invocation cleanup found conflicting durable terminal evidence."
                    )
                if durable_evidence.events:
                    terminal_event = durable_evidence.events[0]
        if transition is None and terminal_event is None:
            try:
                transition = await self._session_store.load_invocation_settlement_transition(
                    session_id,
                    expected_session_instance_id=session.instance_id,
                    expected_active_invocation_profile=active_profile,
                )
            except SessionRunFenced:
                # Another invocation's receipt cannot authorize this cleanup.
                return
        if (
            terminal_event is None
            and invocation_context is not None
            and transition is not None
            and transition.only_if_no_queued_messages
            and transition.to_status is not session.status
            and session.status in {SessionStatus.FAILED, SessionStatus.INTERRUPTED}
        ):
            # A successor admission can fail after conditional predecessor
            # settlement. Nested execution may already have cleared its run
            # operation before the outer recovery owner performs cleanup.
            # Locate a candidate, not authority: release_session_invocation
            # authenticates its native terminal receipt, exact incarnation,
            # epoch and active profile atomically before releasing anything.
            records = await self._session_store.query_events(
                EventQuery(
                    session_id=session_id,
                    event_types=(
                        EventType.SESSION_FAILED
                        if session.status is SessionStatus.FAILED
                        else EventType.SESSION_INTERRUPTED,
                    ),
                    order_by=EventOrder.SEQUENCE_DESC,
                    limit=1,
                )
            )
            if records:
                terminal_event = records[0].event
        if (
            terminal_event is None
            and transition is not None
            and transition.only_if_no_queued_messages
            and session.status is SessionStatus.COMPLETED
        ):
            receipt = await self._session_store.load_interaction_transition_receipt(
                session_id,
                transition=transition,
                expected_recovery_claim_id=(
                    None if invocation_context is None else invocation_context.recovery_claim_id
                ),
            )
            if (
                receipt is not None
                and receipt.transition == transition
                and not receipt.status_changed
            ):
                # A failed completion publisher can be quiescent without having
                # produced session-terminal proof. Preserve the primary failure
                # and retain this false predecessor's fence for terminal recovery.
                # A true conditional receipt still proves ordinary completion.
                return
        use_terminal_event = terminal_event is not None and (
            transition is None
            or transition.to_status is not session.status
            # Queue-conditional interaction settlement can precede a separate
            # session-only completion. Its immutable receipt may still say
            # status_changed=False; do not reinterpret it as session settlement.
            # The typed release command authenticates the exact durable terminal
            # event against this incarnation, epoch and active profile instead.
            or (
                transition.only_if_no_queued_messages
                and terminal_event.type is EventType.SESSION_COMPLETED
                and session.status is SessionStatus.COMPLETED
            )
        )
        if transition is None and not use_terminal_event:
            if stale_invocation:
                # A newer epoch won before this owner durably settled. Preserve
                # the original run-fence failure and leave successor cleanup to
                # that epoch's exact owner.
                return
            # A process-loss signal can unwind this in-process owner without a
            # terminal publication even though a recoverable provider/tool
            # operation remains durable. Absence of settlement is authority to
            # retain the fence, not authority to replace the primary signal
            # with a cleanup error. Recovery must reconstruct and rebind the
            # invocation before it can release this epoch.
            return
        command_fields: dict[str, Any]
        if use_terminal_event:
            assert terminal_event is not None
            command_fields = {"terminal_session_event": terminal_event}
        else:
            assert transition is not None
            command_fields = {"settlement_transition": transition}
        command = _release_invocation_command_with_cleanup_authority(
            ReleaseInvocationCommand(
                session_id=session.id,
                expected_session_instance_id=session.instance_id,
                expected_run_epoch=active_profile.run_epoch,
                expected_active_profile=active_profile,
                **command_fields,
            )
        )
        try:
            await self._session_store.apply_invocation_lifecycle_command(command)
        except SessionRunFenced:
            # An owed outcome keeps the fence until its finisher publishes it.
            if stale_invocation or unsettled_owed_decision(checkpoint) is not None:
                return
            raise

    def _reserve_environment_owner_admission(self, session_id: str) -> None:
        if (
            session_id in self._pending_environment_owner_admissions
            or session_id in self._active_environment_setups
        ):
            return
        owner_count = len(
            self._active_environment_setups.keys() | self._pending_environment_owner_admissions
        )
        if owner_count >= self._max_environment_lifecycle_owners:
            raise EnvironmentCapacityError(
                "Environment lifecycle owner capacity is exhausted "
                f"({owner_count}/{self._max_environment_lifecycle_owners}); "
                "retry after retained cleanup settles or increase "
                "max_environment_lifecycle_owners."
            )
        self._pending_environment_owner_admissions.add(session_id)

    def _release_pending_environment_owner_admission(self, session_id: str) -> None:
        self._pending_environment_owner_admissions.discard(session_id)

    def _promote_environment_owner_admission(
        self,
        session_id: str,
        setup_owner: _ActiveEnvironmentSetup,
    ) -> None:
        """Replace one pending capacity owner with its active setup."""

        if session_id in self._active_environment_setups:
            raise RuntimeError(f"Session {session_id!r} already owns an active environment setup.")
        self._active_environment_setups[session_id] = setup_owner
        # Promotion is synchronous: pending and active are mutually exclusive
        # representations of one lifecycle-capacity owner.
        self._release_pending_environment_owner_admission(session_id)

    async def load_workspace_instructions(
        self,
        registered_environment: runtime_records.RegisteredEnvironment | None,
    ) -> WorkspaceInstructions | None:
        if registered_environment is None:
            return None
        await registered_environment.workspace_mutation_fence.wait_until_available()
        return await load_workspace_instructions(registered_environment.environment)

    def _start_retained_cleanup(self, session_id: str, owner: _ActiveEnvironmentSetup) -> None:
        async def settle() -> _EnvironmentCleanupSettlementOutcome:
            try:
                if self._active_environment_setups.get(
                    session_id
                ) is not owner or self._retained_environment_ends.attempting(session_id):
                    return _EnvironmentCleanupSettlementOutcome()
                async with self._retained_environment_ends.attempt(session_id):
                    await self.abort_environment_setup(
                        session_id=session_id,
                        original_error=None,
                        allow_deferred_settlement=True,
                        execution_profile=owner.execution_profile,
                        invocation_context=owner.invocation_context,
                    )
            except asyncio.CancelledError as error:
                task = asyncio.current_task()
                return _EnvironmentCleanupSettlementOutcome(
                    error=error,
                    task_cancelled=task is not None and task.cancelling() > 0,
                )
            except BaseException as error:
                return _EnvironmentCleanupSettlementOutcome(error=error)
            finally:
                self._signal_environment_cleanup_state_changed(session_id)
            return _EnvironmentCleanupSettlementOutcome()

        owner.stop_cut_copy_back = False
        owner.cleanup_settlement_task = asyncio.create_task(
            settle(), name=f"cayu-environment-cleanup-{session_id}"
        )

    async def _settle_retained_environment_cleanups(
        self, saves: WorkspaceSaveRetries | None = None, *, only: Collection[str] | None = None
    ) -> None:
        """Start and poll a bounded batch of process-local cleanup owners.

        Normal runtime activity is the delivery mechanism for cleanup retained
        after an ambiguous durable write or incomplete managed teardown. A
        cleanup task remains owned by its exact setup until it reaches a
        terminal outcome; admission never cancels or waits indefinitely for
        dispatched mutation-capable work. A drain passes its ``saves`` so that a
        save that failed during the drain is harvested but not started again.
        ``only`` limits this to the named sessions.
        """

        self._harvest_deferred_factory_cleanups()
        eligible = tuple(
            (session_id, setup_owner)
            for session_id, setup_owner in self._active_environment_setups.items()
            if setup_owner.cleanup_ready_for_retry and (only is None or session_id in only)
        )

        def harvest_completed(
            setup_owner: _ActiveEnvironmentSetup,
            *,
            propagate_control_signal: bool,
        ) -> None:
            task = setup_owner.cleanup_settlement_task
            if task is None or not task.done():
                return
            try:
                outcome = task.result()
            except asyncio.CancelledError as error:
                # Cancellation before the coroutine first ran has no structured
                # outcome. It still belongs to the internal settlement task,
                # not to a later environment admission.
                outcome = _EnvironmentCleanupSettlementOutcome(
                    error=error,
                    task_cancelled=True,
                )
            if setup_owner.cleanup_settlement_task is task:
                setup_owner.cleanup_settlement_task = None
            cleanup_error = outcome.error
            if cleanup_error is None or outcome.task_cancelled:
                return
            fatal_signal = binding_finalize_fatal_signal(cleanup_error)
            if (
                fatal_signal is None
                and binding_finalize_explicit_cancellation(cleanup_error) is not None
            ):
                # The cancellation completed inside this retained owner's
                # private settlement task. It is retry state for that owner,
                # not a request to cancel whichever unrelated admission
                # happened to poll it. Direct cancellation of this admission
                # still propagates from the asyncio.wait above.
                return
            if not propagate_control_signal:
                # A control signal completed outside this admission's polling
                # window. Retain the exact owner and retry it; do not replay a
                # historical signal into an unrelated caller.
                return
            if fatal_signal is not None:
                raise cleanup_error

        # Harvest results from an earlier admission before allocating slots.
        # In particular, asyncio.run() loop shutdown may have cancelled the
        # private task after the prior admission returned.
        for _session_id, setup_owner in eligible:
            harvest_completed(
                setup_owner,
                propagate_control_signal=False,
            )

        pending_count = sum(
            setup_owner.cleanup_settlement_task is not None
            and not setup_owner.cleanup_settlement_task.done()
            for setup_owner in self._active_environment_setups.values()
        )
        available_slots = max(
            0,
            _MAX_LAZY_ENVIRONMENT_CLEANUP_SETTLEMENTS - pending_count,
        )
        polled: list[tuple[str, _ActiveEnvironmentSetup]] = []
        for session_id, setup_owner in eligible:
            task = setup_owner.cleanup_settlement_task
            if task is not None:
                polled.append((session_id, setup_owner))
                continue
            if available_slots == 0 or self._retained_environment_ends.attempting(session_id):
                continue
            if saves is not None and saves.failed(setup_owner):
                continue
            self._start_retained_cleanup(session_id, setup_owner)
            available_slots -= 1
            polled.append((session_id, setup_owner))

        # Poll the owned tasks as a group for one small admission budget. The
        # timeout never cancels them: a quick settlement preserves the previous
        # eager cleanup behavior, while one permanently unresolved provider or
        # store call adds only bounded latency to unrelated environment setup.
        tasks = tuple(
            setup_owner.cleanup_settlement_task
            for _session_id, setup_owner in polled
            if setup_owner.cleanup_settlement_task is not None
            and not setup_owner.cleanup_settlement_task.done()
        )
        tasks = (
            *tasks,
            *(task for task in self._deferred_factory_cleanup_tasks.values() if not task.done()),
            *(task for task in self._deferred_run_fence_release_tasks.values() if not task.done()),
        )
        if tasks:
            await asyncio.wait(
                tasks,
                timeout=_LAZY_ENVIRONMENT_CLEANUP_ADMISSION_BUDGET_SECONDS,
            )
        self._harvest_deferred_factory_cleanups()

        for session_id, setup_owner in polled:
            current_owner = self._active_environment_setups.get(session_id)
            if current_owner is not setup_owner:
                continue
            harvest_completed(
                setup_owner,
                propagate_control_signal=True,
            )
            # A pending or failing prefix must not starve later owners. Move
            # only the exact owner observed by this sweep; concurrent
            # replacement or successful retirement wins.
            if self._active_environment_setups.get(session_id) is setup_owner:
                del self._active_environment_setups[session_id]
                self._active_environment_setups[session_id] = setup_owner

    def _require_no_retained_cleanup_for_session(self, session_id: str) -> None:
        setup_owner = self._active_environment_setups.get(session_id)
        if setup_owner is not None and (
            setup_owner.cleanup_started or setup_owner.admission_settlement_task is not None
        ):
            raise RuntimeError(f"Session {session_id!r} still owns incomplete environment cleanup.")
        task = self._deferred_factory_cleanup_tasks.get(session_id)
        if task is not None:
            raise RuntimeError(
                f"Session {session_id!r} still owns incomplete environment factory cleanup."
            )

    def _harvest_deferred_factory_cleanups(self) -> None:
        """Release capacity only after an exact factory cleanup task succeeds."""

        for session_id, task in tuple(self._deferred_factory_cleanup_tasks.items()):
            if not task.done():
                continue
            try:
                task.result()
            except BaseException:
                # A failed settlement has not proved the external mutation or
                # ownership claim quiescent. Retain this admission and reject
                # retries in this process rather than allowing a new owner to
                # obscure an unrecovered resource.
                continue
            if self._deferred_factory_cleanup_tasks.get(session_id) is task:
                del self._deferred_factory_cleanup_tasks[session_id]
                profiles = getattr(self, "_deferred_factory_cleanup_profiles", None)
                if profiles is not None:
                    profiles.pop(session_id, None)
                self._release_pending_environment_owner_admission(session_id)
                self._signal_environment_cleanup_state_changed(session_id)

    def _retry_failed_deferred_factory_cleanups(
        self,
        *,
        attempted_sessions: set[str],
    ) -> None:
        """Dispatch at most one explicit recovery attempt per retained owner."""

        for session_id, task in tuple(self._deferred_factory_cleanup_tasks.items()):
            if session_id in attempted_sessions or not task.done():
                continue
            try:
                task.result()
            except BaseException:
                # One authenticated cleanup owner may be retained by several
                # sessions. Retrying it replaces the owner handle for all of
                # those entries, not just the one that dispatched the retry.
                shared_sessions = tuple(
                    owned_session_id
                    for owned_session_id, owned_task in self._deferred_factory_cleanup_tasks.items()
                    if owned_task is task
                )
                replacement = retry_environment_factory_cleanup_settlement_task(task)
                if replacement is not task:
                    for owned_session_id in shared_sessions:
                        if self._deferred_factory_cleanup_tasks.get(owned_session_id) is not task:
                            continue
                        self._deferred_factory_cleanup_tasks[owned_session_id] = replacement
                        replacement.add_done_callback(
                            lambda completed, owned_session_id=owned_session_id: (
                                self._deferred_factory_cleanup_completed(
                                    owned_session_id,
                                    completed,
                                )
                            )
                        )
                        attempted_sessions.add(owned_session_id)

    def _transfer_deferred_factory_cleanup(
        self,
        *,
        session_id: str,
        error: BaseException,
    ) -> None:
        """Transfer a timed-out factory release out of an active setup owner."""

        setup_owner = self._active_environment_setups.get(session_id)
        task = self._adopt_deferred_factory_cleanup(
            session_id=session_id,
            error=error,
            execution_profile=(None if setup_owner is None else setup_owner.execution_profile),
        )
        if task is None:
            return
        # This is an ownership transfer, not a new admission: replace the
        # process-local setup owner with a pending admission so the same unit
        # of capacity remains consumed until the exact task succeeds.
        self._pending_environment_owner_admissions.add(session_id)
        self._active_environment_setups.pop(session_id, None)

    async def _await_pre_exposure_admission_settlement(self, session_id: str) -> bool:
        """Bound foreground waiting; False leaves cleanup with the exact setup owner."""
        owner = self._active_environment_setups.get(session_id)
        task = None if owner is None else owner.admission_settlement_task
        if task is None:
            return True
        if task.done() and (task.cancelled() or task.exception() is not None):
            replacement = retry_environment_factory_cleanup_settlement_task(task)
            if replacement is not task:
                assert owner is not None
                owner.admission_settlement_task = replacement
                task = replacement
        outcome = await await_shielded_task_outcome(
            task,
            timeout_s=_PRE_EXPOSURE_ADMISSION_SETTLEMENT_TIMEOUT_SECONDS,
            timeout_after_cancellation_s=0,
        )
        cancellation = outcome.cancellation or outcome.subsequent_cancellation
        error = outcome.error
        if cancellation is not None or error is not None or outcome.timed_out:
            assert owner is not None
            # Retain the exact bound setup and its acquisition/mutation fences.
            # A later bounded sweep/drain resumes cleanup only after settlement.
            owner.cleanup_finished = True
        if error is not None:
            attach_environment_factory_cleanup_settlement_task(error, task)
        if cancellation is not None:
            attach_environment_factory_cleanup_settlement_task(cancellation, task)
            await redeliver_task_cancellation(
                outcome.cancellation_requests_consumed, cancellation=cancellation
            )
            if error is not None:
                raise cancellation from error
            raise cancellation
        if error is not None:
            raise error
        return not outcome.timed_out

    async def _await_exposure_cleanup(
        self, session_id: str, registered_environment: runtime_records.RegisteredEnvironment | None
    ) -> bool:
        try:
            await await_environment_exposure_settlement(registered_environment)
        except BaseException as error:
            tasks = environment_factory_cleanup_settlement_tasks(error)
            if not tasks:
                raise
            owner = self._active_environment_setups.get(session_id)
            if owner is None:
                self._adopt_deferred_factory_cleanup(session_id=session_id, error=error)
            else:
                previous = owner.admission_settlement_task
                owner.admission_settlement_task = (
                    combine_environment_factory_cleanup_settlement_tasks(
                        tasks if previous is None else (previous, *tasks),
                        task_name="cayu-retained-exposure-cleanup",
                        failure_message="Environment exposure cleanup remains pending.",
                    )
                )
                owner.cleanup_finished = True
            if isinstance(error, ExposureAdmissionSettlementPending):
                return False
            raise
        return True

    def _adopt_deferred_factory_cleanup(
        self,
        *,
        session_id: str,
        error: BaseException,
        execution_profile: ExecutionProfileIdentity | None = None,
    ) -> asyncio.Task[None] | None:
        """Retain every authenticated cleanup owner carried by one failure tree."""

        current = self._deferred_factory_cleanup_tasks.get(session_id)
        task = combine_environment_factory_cleanup_settlement_tasks(
            (
                *((current,) if current is not None else ()),
                *environment_factory_cleanup_settlement_tasks(error),
            ),
            task_name=f"cayu-environment-factory-cleanup-{session_id}",
            failure_message="Environment factory cleanup settlement tasks failed.",
        )
        if task is not None:
            self._deferred_factory_cleanup_tasks[session_id] = task
            self._retain_deferred_factory_cleanup_execution_profile(
                session_id,
                execution_profile,
            )
            task.add_done_callback(
                lambda completed, owned_session_id=session_id: (
                    self._deferred_factory_cleanup_completed(
                        owned_session_id,
                        completed,
                    )
                )
            )
        return task

    async def emit_factory_started(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment | None,
        execution_profile: ExecutionProfileIdentity | None = None,
        invocation_context: InvocationContext | None = None,
    ) -> Event | None:
        """Persist the factory acceptance boundary before provisioning begins."""

        if invocation_context is not None and (
            invocation_context.binding.session_id != session.id
            or registered_agent is not invocation_context.registered_agent
            or registered_environment is not invocation_context.registered_environment
            or execution_profile is not invocation_context.profile
        ):
            raise RuntimeError("Environment factory start lost frozen invocation authority.")
        if registered_environment is not None:
            await registered_environment.workspace_mutation_fence.wait_until_available()
        await settle_before_next_turn(self, session.id, invocation_context)
        await self._settle_retained_environment_cleanups()
        self._require_no_retained_cleanup_for_session(session.id)
        if registered_environment is None or registered_environment.factory is None:
            return None
        self._reserve_environment_owner_admission(session.id)
        environment_name = registered_environment.spec.name
        try:
            return await self._event_writer.emit(
                event_with_execution_profile_authority(
                    Event(
                        type=EventType.ENVIRONMENT_FACTORY_STARTED,
                        session_id=session.id,
                        agent_name=registered_agent.spec.name,
                        environment_name=environment_name,
                        payload=_environment_factory_base_payload(
                            session=session,
                            registered_environment=registered_environment,
                        ),
                    ),
                    execution_profile,
                )
            )
        except BaseException:
            self._release_pending_environment_owner_admission(session.id)
            raise

    async def resolve_factory(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment | None,
        started_event: Event | None,
        operation: EnvironmentFactoryOperation,
        execution_profile: ExecutionProfileIdentity | None = None,
        invocation_context: InvocationContext | None = None,
        adopted_factory_result: EnvironmentFactoryResult | None = None,
        new_terminal_invocation: bool = False,
        completion_recovery: _CompletionRecoveryAuthority | None = None,
        command_recovery: _CommandBindingRecoveryAuthority | None = None,
    ) -> EnvironmentFactoryResolutionResult:
        recovered_binding_generation = recovered_bind_id = None
        if command_recovery is None and completion_recovery is None:
            command_recovery = await self._lost_bind(
                session, invocation_context, registered_environment
            )
        if command_recovery is not None:
            if completion_recovery is not None or (
                operation is not EnvironmentFactoryOperation.RECONNECT
                or adopted_factory_result is not None
                or new_terminal_invocation
            ):
                raise RuntimeError("Command binding cleanup permits only exact reconnect.")
            command_marker = await self._validate_command_binding_recovery(
                command_recovery, session=session, invocation_context=invocation_context
            )
            recovered_binding_generation = command_marker["binding_generation_id"]
        if completion_recovery is not None:
            await self._validate_completion_recovery(
                completion_recovery, session=session, invocation_context=invocation_context
            )
            if operation is not EnvironmentFactoryOperation.RECONNECT or (
                adopted_factory_result is not None or new_terminal_invocation
            ):
                raise RuntimeError("Completion cleanup permits only exact reconnect.")
            recovered_marker = json.loads(completion_recovery.marker_bytes)
            recovered_binding_generation = recovered_marker["binding_generation_id"]
            recovered_bind_id = completion_finalization.marker_bind_id(recovered_marker)
        if invocation_context is not None and (
            invocation_context.binding.session_id != session.id
            or registered_agent is not invocation_context.registered_agent
            or registered_environment is not invocation_context.registered_environment
            or execution_profile is not invocation_context.profile
        ):
            raise RuntimeError("Environment factory resolution lost frozen invocation authority.")
        if registered_environment is None:
            if started_event is not None:
                raise AssertionError("Factory start event exists without a registered factory.")
            decision = evaluate_execution_admission(
                candidate="no_environment",
                requirements=effective_execution_requirements(session, registered_agent),
                evidence=None,
            )
            return EnvironmentFactoryResolutionResult(
                registered_environment=None,
                events=[],
                error=ExecutionAdmissionError(decision) if decision.status == "refused" else None,
            )
        if registered_environment.factory is None:
            if started_event is not None:
                raise AssertionError("Factory start event exists without a registered factory.")
            # A factory result is materialized as a concrete (factory-less)
            # registration before the session enters its ordinary run path.
            # Keep the candidate selected before allocation instead of
            # manufacturing a second post-allocation selection/preflight.
            # A concrete registration keeps the selection made before its
            # allocation.  An already-exposed registration can reach this
            # entrance only through the exact live invocation context checked
            # above (for example, after an approved tool continues into its
            # next model step), so it must not manufacture a second lifecycle.
            if registered_environment.execution_candidate is not None:
                return EnvironmentFactoryResolutionResult(
                    registered_environment=registered_environment,
                    events=[],
                )
            events: list[Event] = []
            try:
                selected = await self._select_and_preflight_environment(
                    session=session,
                    registered_agent=registered_agent,
                    registered_environment=registered_environment,
                    execution_profile=execution_profile,
                    events=events,
                    factory_candidate=None,
                    completion_recovery=completion_recovery,
                    invocation_context=invocation_context,
                )
            except Exception as exc:
                return EnvironmentFactoryResolutionResult(
                    registered_environment=registered_environment,
                    events=events,
                    error=exc,
                )
            return EnvironmentFactoryResolutionResult(
                registered_environment=selected,
                events=events,
            )
        if started_event is None:
            raise AssertionError("Registered environment factory was not started.")
        if (
            adopted_factory_result is not None
            and type(adopted_factory_result) is not EnvironmentFactoryResult
        ):
            raise TypeError("adopted_factory_result must be an EnvironmentFactoryResult.")

        factory_registration = registered_environment
        factory = registered_environment.factory
        environment_name = registered_environment.spec.name
        shared_factory = self.shared_allocations.attachment_factory(
            factory, session=session, environment_name=environment_name
        )
        if shared_factory is not None:
            # A shared-scope session attaches to its scope's allocation; the
            # scope's owner, not this session, releases it.
            factory = shared_factory
        base_payload = _environment_factory_base_payload(
            session=session,
            registered_environment=registered_environment,
        )
        events: list[Event] = []
        progress_reporter = self._progress_reporter(
            operation=EnvironmentLifecycleOperation.FACTORY,
            session_id=session.id,
            operation_scope_id=(
                f"{session.instance_id}:{session.run_epoch}"
                if invocation_context is None
                else (
                    f"{invocation_context.binding.interaction_id}:"
                    f"{invocation_context.binding.run_epoch}"
                )
            ),
            agent_name=registered_agent.spec.name,
            registered_environment=registered_environment,
            execution_profile=execution_profile,
            events=events,
        )
        phase_timer = EnvironmentPhaseTimer()

        async def invoke_factory(
            operation_factory: Callable[[], Awaitable[EnvironmentFactoryResult]],
            *,
            phase: EnvironmentLifecyclePhase,
            operation_name: str,
        ) -> EnvironmentFactoryResult:
            await _report_environment_lifecycle(
                progress_reporter,
                phase,
                EnvironmentLifecycleProgressStatus.STARTED,
            )
            if completion_recovery is not None:
                await self._validate_completion_recovery(
                    completion_recovery, session=session, invocation_context=invocation_context
                )
            if completion_recovery is None:
                from cayu.resource_access import require_dispatch

                await require_dispatch()

            async def resolve_factory() -> EnvironmentFactoryResult:
                nonlocal result
                resolved = await asked_of_environment(operation_factory(), completion_recovery)
                if type(resolved) is not EnvironmentFactoryResult:
                    raise TypeError(
                        "Environment factory resolution must return EnvironmentFactoryResult."
                    )
                # Transfer the exact returned owner before the operation boundary
                # can restore caller cancellation or progress publication can fail.
                result = resolved
                return resolved

            resolved = await _await_with_environment_lifecycle_reporter(
                progress_reporter,
                lambda: environment_operation_boundary.await_environment_operation(
                    resolve_factory,
                    operation_name=operation_name,
                    redactor=self._secret_redactor,
                ),
                phase_timer=phase_timer,
            )
            await _report_environment_lifecycle(
                progress_reporter,
                phase,
                EnvironmentLifecycleProgressStatus.COMPLETED,
            )
            return resolved

        result: EnvironmentFactoryResult | None = adopted_factory_result
        environment: Environment | None = None
        allocation_context: DurableEnvironmentAllocationContext | None = None
        # The allocation this invocation creates or reconnects to, when it is a named one.
        allocation_id: str | None = None
        allocation_checkpointed = False
        allocation_checkpoint_may_be_committed = False
        effective_operation = operation
        try:
            await self._leftover_teardown.await_settled((session.id, environment_name))
            await _report_environment_lifecycle(
                progress_reporter,
                EnvironmentLifecyclePhase.OWNERSHIP_ADMISSION,
                EnvironmentLifecycleProgressStatus.STARTED,
            )
            parent_session_id = environment_allocation_parent_session_id(session)
            source_allocation_owner_session_id = environment_allocation_source_owner_session_id(
                session,
                environment_name=environment_name,
            )
            checkpoint = await self._session_store.load_checkpoint(session.id)
            pending_disposal = (
                (checkpoint or {}).get(_PENDING_ALLOCATION_DISPOSAL_KEY, {}).get(environment_name)
            )
            if pending_disposal is not None:
                pending_reconnect, pending_owner = _factory_reconnect_state_from_checkpoint(
                    checkpoint,
                    environment_name=environment_name,
                )
                if (
                    pending_owner != session.id
                    or pending_reconnect != pending_disposal["reconnect_metadata"]
                ):
                    raise RuntimeError(
                        "Pending disposal lost its exact session allocation authority."
                    )
                disposal_request = EnvironmentFactoryRequest(
                    session_id=session.id,
                    agent_name=registered_agent.spec.name,
                    environment_name=environment_name,
                    operation=EnvironmentFactoryOperation.RECONNECT,
                    reconnect_metadata=pending_disposal["reconnect_metadata"],
                    execution_requirements=effective_execution_requirements(
                        session, registered_agent
                    ),
                )
                await _await_with_environment_lifecycle_reporter(
                    progress_reporter,
                    lambda: environment_operation_boundary.await_environment_operation(
                        lambda: factory.recover_finalization_disposal(
                            disposal_request,
                            pending_disposal["state"],
                        ),
                        operation_name="Interrupted environment disposal recovery",
                        redactor=self._secret_redactor,
                    ),
                )
                await self._retire_disposed_allocation(
                    session.id,
                    environment_name,
                    pending_disposal,
                    session_instance_id=session.instance_id,
                    run_epoch=session.run_epoch,
                )
                checkpoint = await self._session_store.load_checkpoint(session.id)
            if new_terminal_invocation and adopted_factory_result is None:
                await self._retire_terminal_allocation(
                    session=session,
                    registered_agent=registered_agent,
                    environment_name=environment_name,
                    factory=factory,
                )
                checkpoint = await self._session_store.load_checkpoint(session.id)
            elif (
                operation is EnvironmentFactoryOperation.RECONNECT
                and adopted_factory_result is None
                and completion_recovery is None
                and _allocation_replacement_enabled(factory_registration)
            ):
                # Replacement is an explicit durable transition taken only on
                # positive disposal proof; a failed reconnect never implies it.
                await self._retire_terminal_allocation(
                    session=session,
                    registered_agent=registered_agent,
                    environment_name=environment_name,
                    factory=factory,
                    reason="replacement",
                )
                checkpoint = await self._session_store.load_checkpoint(session.id)
            allocation_generation = _retired_allocation_generation(
                checkpoint, session=session, environment_name=environment_name
            )
            reconnect_metadata, allocation_owner = _factory_reconnect_state_from_checkpoint(
                checkpoint,
                environment_name=environment_name,
            )
            allocation_record = self._allocation_coordinator.record_from_checkpoint(
                checkpoint,
                environment_name=environment_name,
            )
            allocation_receipt = self._allocation_coordinator.receipt_from_checkpoint(
                checkpoint,
                environment_name=environment_name,
            )
            if allocation_record is not None and allocation_receipt is not None:
                raise ValueError(
                    "Environment allocation checkpoint contains both a pending intent "
                    "and a published receipt."
                )
            if allocation_receipt is not None and (
                allocation_receipt.intent.environment_name != environment_name
                or allocation_receipt.intent.session_id != allocation_owner
                or allocation_receipt.reconnect_metadata != reconnect_metadata
            ):
                raise ValueError(
                    "Environment allocation receipt conflicts with durable reconnect state."
                )
            if (
                operation is EnvironmentFactoryOperation.RECONNECT
                and allocation_owner != session.id
            ):
                # A failed setup has no session-owned allocation to reconnect,
                # and a fork inherits its parent's checkpoint only as context.
                # Allocation provenance is authoritative; Cayu does not scan
                # historical events to infer ownership.
                effective_operation = EnvironmentFactoryOperation.CREATE
                if completion_recovery is not None:
                    raise RuntimeError(
                        "Completion cleanup cannot provision a replacement allocation."
                    )
                if allocation_receipt is not None:
                    if allocation_owner != source_allocation_owner_session_id:
                        raise ValueError(
                            "Environment allocation owner conflicts with immutable session lineage."
                        )
                    # The copied checkpoint remains intact for the allocation
                    # coordinator's exact lineage and publication checks. Its
                    # source handle is not reconnect authority for a new child.
                    reconnect_metadata = {}
            request = EnvironmentFactoryRequest(
                session_id=session.id,
                agent_name=registered_agent.spec.name,
                environment_name=environment_name,
                interaction_id=(
                    None
                    if invocation_context is None
                    else invocation_context.binding.interaction_id
                ),
                execution_profile_fingerprint=(
                    None if execution_profile is None else execution_profile.fingerprint
                ),
                operation=effective_operation,
                parent_session_id=parent_session_id,
                causal_budget_id=session.causal_budget_id,
                labels=session.labels,
                metadata=session_user_metadata(session.metadata),
                reconnect_metadata=reconnect_metadata,
                execution_requirements=(
                    ExecutionRequirements()
                    if completion_recovery is not None
                    else effective_execution_requirements(session, registered_agent)
                ),
                replacement_predecessor=(
                    _replacement_predecessor(
                        checkpoint, session=session, environment_name=environment_name
                    )
                    if effective_operation is EnvironmentFactoryOperation.CREATE
                    else {}
                ),
                # Read per request, so a forked child names itself.
                process_local_owner=(
                    current_process_local_owner() if self._process_local_store else None
                ),
            )
            admission_candidate = (
                None
                if completion_recovery is not None
                else factory.execution_admission_candidate(request)
            )
            registered_environment = await self._select_and_preflight_environment(
                session=session,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
                execution_profile=execution_profile,
                events=events,
                factory_candidate=admission_candidate,
                completion_recovery=completion_recovery,
                invocation_context=invocation_context,
            )
            await _report_environment_lifecycle(
                progress_reporter,
                EnvironmentLifecyclePhase.OWNERSHIP_ADMISSION,
                EnvironmentLifecycleProgressStatus.COMPLETED,
            )
            if (
                effective_operation is EnvironmentFactoryOperation.RECONNECT
                and allocation_receipt is not None
            ):
                allocation_id = allocation_receipt.intent.allocation_id
            if adopted_factory_result is not None:
                if operation is not EnvironmentFactoryOperation.RECONNECT:
                    raise ValueError(
                        "An adopted egress environment can only continue a resumed session."
                    )
                if allocation_record is not None:
                    raise RuntimeError(
                        "An adopted egress environment conflicts with an incomplete "
                        "remote allocation intent."
                    )
                if allocation_owner != session.id:
                    raise RuntimeError(
                        "An adopted egress environment has no session-owned allocation checkpoint."
                    )
                effective_operation = EnvironmentFactoryOperation.RECONNECT
            elif effective_operation is EnvironmentFactoryOperation.CREATE:
                allocation_scope = factory.allocation_scope(request)
                if allocation_scope is not None and type(allocation_scope) is not (
                    EnvironmentAllocationScope
                ):
                    raise TypeError(
                        "EnvironmentFactory.allocation_scope must return "
                        "EnvironmentAllocationScope or None."
                    )
                if allocation_scope is None:
                    if allocation_record is not None:
                        raise RuntimeError(
                            "Environment factory has an incomplete remote allocation "
                            "but no longer declares its durable allocation scope."
                        )
                    if allocation_receipt is not None:
                        raise RuntimeError(
                            "Environment factory has a published remote allocation receipt "
                            "but no longer declares its durable allocation scope."
                        )
                    result = await invoke_factory(
                        lambda: factory.create(request),
                        phase=EnvironmentLifecyclePhase.FACTORY_PROVISIONING,
                        operation_name="Environment factory creation",
                    )
                else:
                    allocation_context = self._allocation_coordinator.context(
                        session_id=session.id,
                        inherited_owner_session_id=source_allocation_owner_session_id,
                        environment_name=environment_name,
                        scope=allocation_scope,
                        existing=allocation_record,
                    )
                    allocation_id = allocation_context.intent.allocation_id
                    result = await invoke_factory(
                        lambda: factory.create_recoverable(request, allocation_context),
                        phase=EnvironmentLifecyclePhase.FACTORY_PROVISIONING,
                        operation_name="Recoverable environment factory creation",
                    )
            else:
                if allocation_record is not None:
                    raise RuntimeError(
                        "Environment factory reconnect state conflicts with an incomplete "
                        "remote allocation intent."
                    )
                result = await invoke_factory(
                    lambda: factory.create(request),
                    phase=EnvironmentLifecyclePhase.FACTORY_RECONNECT,
                    operation_name="Environment factory reconnect",
                )
            if type(result) is not EnvironmentFactoryResult:
                raise TypeError(
                    "Environment factory resolution must return EnvironmentFactoryResult."
                )
            environment = copy_environment(result.environment)
            if registered_environment.factory_secret_resolution_scope == "static" and (
                environment.vault is not None or environment.proxy is not None
            ):
                raise ValueError(
                    "Static environment factory must not expose a vault or credential proxy."
                )
            if (
                effective_operation is EnvironmentFactoryOperation.CREATE
                and completion_recovery is None
                and command_recovery is None
            ):
                # Only a fresh allocation starts new work. A reconnect resumes or
                # finishes cleanup of an existing one; its calls hit the per-call
                # check, and finalization must always be able to dispose of it.
                require_materialized_workspace_observation_keyring(
                    registered_agent=registered_agent,
                    environment_name=environment_name,
                    environment=environment,
                    factory_secret_resolution_scope=(
                        registered_environment.factory_secret_resolution_scope
                    ),
                    alias_codec_configured=(
                        self._session_store.public_authority_alias_codec is not None
                    ),
                    permitted_tool_names=_ceiling_tool_names(session),
                )
            if environment.spec.name != environment_name:
                raise ValueError(
                    "Environment factory returned a different environment name: "
                    f"{environment.spec.name!r} != {environment_name!r}"
                )
            if (
                isinstance(environment.binding, DeferredWorkspaceBinding)
                and getattr(factory, "deferred_materialization", False) is not True
            ):
                # The declaration drives the manifest and crash-leftover release,
                # which run without a factory result to inspect.
                raise TypeError(
                    "An environment factory that returns a DeferredMaterialization "
                    "environment must declare deferred_materialization = True."
                )
            reconnect_metadata = copy_json_value(
                result.reconnect_metadata,
                "reconnect_metadata",
            )
            self._secret_redactor.require_no_secret_keys(
                reconnect_metadata,
                field_name="EnvironmentFactoryResult.reconnect_metadata",
                preserve_keys={"allocation_fingerprint"},
                match_short_substrings=True,
            )
            if self._secret_redactor.redact_json_values(reconnect_metadata) != (reconnect_metadata):
                raise ValueError(
                    "EnvironmentFactoryResult.reconnect_metadata contains a workload "
                    "secret and cannot be checkpointed without changing reconnect semantics."
                )
            _require_bounded_reconnect_metadata(reconnect_metadata)
            reconnect_allocation_fingerprint = _published_allocation_fingerprint(
                result, reconnect_metadata
            )
            if (
                effective_operation is EnvironmentFactoryOperation.RECONNECT
                and allocation_receipt is not None
                and reconnect_metadata != allocation_receipt.reconnect_metadata
            ):
                raise RuntimeError(
                    "Recoverable environment factory changed its immutable reconnect "
                    "identity during reconnect."
                )
            if effective_operation is EnvironmentFactoryOperation.RECONNECT:
                # A reconnect keeps the identity its allocation was checkpointed
                # with, since bindings already recorded it. An allocation
                # checkpointed without a published identity does not gain one
                # from the typed field now.
                durable_allocation_fingerprint = _checkpoint_allocation_fingerprint(
                    checkpoint,
                    environment_name=environment_name,
                    reconnect_metadata=request.reconnect_metadata,
                )
                if durable_allocation_fingerprint is None:
                    reconnect_allocation_fingerprint = _reconnect_allocation_fingerprint(
                        reconnect_metadata
                    )
                elif reconnect_allocation_fingerprint != durable_allocation_fingerprint:
                    raise RuntimeError(
                        "Environment factory changed its allocation fingerprint during reconnect."
                    )
            try:
                if allocation_context is None:
                    await self._checkpoint_factory_reconnect_metadata(
                        session_id=session.id,
                        environment_name=environment_name,
                        reconnect_metadata=reconnect_metadata,
                        allocation_fingerprint=reconnect_allocation_fingerprint,
                    )
                else:
                    if allocation_context.state is not EnvironmentAllocationState.ACKNOWLEDGED:
                        raise RuntimeError(
                            "Recoverable environment factory returned before provider "
                            "acknowledgement was durable."
                        )
                    if allocation_context.acknowledged_reconnect_metadata != reconnect_metadata:
                        raise RuntimeError(
                            "Recoverable environment factory result changed the acknowledged "
                            "reconnect identity."
                        )
                    await allocation_context.publish(
                        allocation_fingerprint=reconnect_allocation_fingerprint
                    )
            except BaseException as exc:
                # The checkpoint helper reconciles any failure after the
                # transactional write begins. Only a durable read proving the
                # expected owner and metadata absent permits the allocation to
                # be discarded.
                allocation_checkpoint_may_be_committed = (
                    _environment_factory_checkpoint_may_be_committed(exc)
                )
                raise
            allocation_checkpointed = True
            selected_candidate = registered_environment.execution_candidate
            if selected_candidate is None:
                raise RuntimeError("Allocated environment lost its selected execution candidate.")
            await self._emit_transition(
                session=session,
                agent_name=registered_agent.spec.name,
                registered_environment=registered_environment,
                execution_profile=execution_profile,
                phase=(
                    EnvironmentLifecycleTransitionPhase.RECONNECTED
                    if effective_operation is EnvironmentFactoryOperation.RECONNECT
                    else EnvironmentLifecycleTransitionPhase.ALLOCATED
                ),
                outcome=EnvironmentLifecycleTransitionOutcome.COMPLETED,
                candidate=selected_candidate,
                events=events,
                ownership="factory",
            )
            completed_event = Event(
                type=EventType.ENVIRONMENT_FACTORY_COMPLETED,
                session_id=session.id,
                agent_name=registered_agent.spec.name,
                environment_name=environment_name,
                payload={
                    **base_payload,
                    "environment_name": environment.spec.name,
                    "result_metadata": copy_json_value(
                        result.metadata,
                        "result_metadata",
                    ),
                    "reconnect_metadata": reconnect_metadata,
                    **({} if allocation_id is None else {"allocation_id": allocation_id}),
                    **_phase_timings_payload(phase_timer, include_unfinished=False),
                },
            )
            if allocation_id is not None:
                completed_event = event_with_runtime_payload_authority(
                    completed_event,
                    "allocation_id",
                )
            completed_event = event_with_execution_profile_authority(
                completed_event,
                execution_profile,
            )
            events.append(await self._event_writer.emit(completed_event))
            if result is None:
                raise RuntimeError("Environment factory did not return an owned result.")
            if environment is None:
                raise RuntimeError("Environment factory did not produce an environment.")
            await _finish_environment_lifecycle(
                progress_reporter,
                status=EnvironmentLifecycleProgressStatus.COMPLETED,
            )
            resolved_environment = runtime_records.RegisteredEnvironment(
                spec=registered_environment.spec,
                environment=environment,
                factory_backed=True,
                factory_secret_resolution_scope=registered_environment.factory_secret_resolution_scope,
                factory_execution_profile_identity=(
                    registered_environment.factory_execution_profile_identity
                ),
                execution_candidate=registered_environment.execution_candidate,
                execution_candidate_declared=(registered_environment.execution_candidate_declared),
                execution_environment_authority=(
                    registered_environment.execution_environment_authority
                ),
                unclaimed_factory_result=result,
                live_allocation_fingerprint=(
                    reconnect_allocation_fingerprint
                    or _live_allocation_fingerprint(
                        allocation_context,
                        allocation_receipt,
                    )
                ),
                allocation_generation=allocation_generation,
                registration_source=registered_environment.registration_source,
                registration_symbol=registered_environment.registration_symbol,
                workspace_mutation_fence=(
                    registered_environment.workspace_mutation_fence.child_fence()
                ),
            )
            if recovered_binding_generation is not None:
                resolved_environment = replace(
                    resolved_environment,
                    binding_generation_id=recovered_binding_generation,
                    bind_id=recovered_bind_id,
                )
            self._promote_environment_owner_admission(
                session.id,
                _ActiveEnvironmentSetup(
                    registered_environment=resolved_environment,
                    disposal_recovery_factory=factory,
                    rejected_binding_cleanup=(
                        None
                        if allocation_context is None
                        else self._new_allocation_binding_cleanup(
                            session=session,
                            factory=factory,
                            release=result.release,
                            request=request,
                            receipt=EnvironmentAllocationReceipt(
                                intent=allocation_context.intent,
                                reconnect_metadata=reconnect_metadata,
                            ),
                        )
                    ),
                    execution_profile=execution_profile,
                    invocation_context=(
                        None
                        if invocation_context is None
                        else invocation_context.with_registered_environment(
                            resolved_environment,
                            validated_profile=invocation_context.profile,
                        )
                    ),
                ),
            )
            if isinstance(environment.runner, Runner):
                # The promoted runner now covers this exact allocation at exit,
                # including when reconnect constructed a different runner.
                self._retire_preserved_factory_runners(
                    session.id, session.instance_id, environment_name, reconnect_metadata
                )
        except BaseException as exc:
            progress_failure: BaseException | None = None
            try:
                await _finish_environment_lifecycle(
                    progress_reporter,
                    status=EnvironmentLifecycleProgressStatus.FAILED,
                )
            except BaseException as progress_error:
                progress_failure = progress_error
                _add_exception_note_safely(
                    exc,
                    "Environment lifecycle failure progress publication also failed: "
                    f"{type(progress_error).__name__}.",
                )
            with _preserve_failure_progress_control(exc, progress_failure):
                self._adopt_deferred_factory_cleanup(
                    session_id=session.id,
                    error=exc,
                    execution_profile=execution_profile,
                )
                if result is not None:
                    release_action = (
                        EnvironmentFactoryReleaseAction.PRESERVE
                        if allocation_checkpointed
                        or allocation_checkpoint_may_be_committed
                        or effective_operation is EnvironmentFactoryOperation.RECONNECT
                        else EnvironmentFactoryReleaseAction.DISCARD
                    )
                    discard_fence_acquired: bool | None = None
                    discard_fence_error: BaseException | None = None
                    if (
                        release_action is EnvironmentFactoryReleaseAction.DISCARD
                        and allocation_context is not None
                    ):
                        try:
                            discard_fence_acquired = await allocation_context.mark_reaping()
                        except BaseException as fence_error:
                            # Without a durable cleanup fence, provider deletion is
                            # never safe. Preserve the exact allocation and report
                            # the fence failure alongside the original setup error.
                            discard_fence_error = fence_error
                            release_action = EnvironmentFactoryReleaseAction.PRESERVE
                        else:
                            if not discard_fence_acquired:
                                # Another worker atomically published the same
                                # acknowledged allocation before this worker could
                                # claim cleanup. Detach local handles without
                                # deleting the now-durable provider resource.
                                release_action = EnvironmentFactoryReleaseAction.PRESERVE
                    if (
                        self._process_local_store
                        and release_action is EnvironmentFactoryReleaseAction.PRESERVE
                    ):
                        self._remember_preserved_factory_runner(
                            session.id,
                            session.instance_id,
                            environment_name,
                            result.reconnect_metadata,
                            result.environment.runner,
                        )
                    try:
                        release_payload = await self._release_factory_result_with_progress(
                            result,
                            action=release_action,
                            original_error=exc,
                            session_id=session.id,
                            operation_scope_id=(
                                f"{session.instance_id}:{session.run_epoch}"
                                if invocation_context is None
                                else (
                                    f"{invocation_context.binding.interaction_id}:"
                                    f"{invocation_context.binding.run_epoch}"
                                )
                            ),
                            agent_name=registered_agent.spec.name,
                            registered_environment=registered_environment,
                            execution_profile=execution_profile,
                            events=events,
                        )
                    finally:
                        self._adopt_deferred_factory_cleanup(
                            session_id=session.id,
                            error=exc,
                        )
                    if discard_fence_acquired is not None:
                        release_payload["discard_fence_acquired"] = discard_fence_acquired
                    if discard_fence_error is not None:
                        diagnostic = exception_diagnostic(
                            discard_fence_error,
                            empty_message="environment allocation cleanup fence failed",
                            nonportable_message=(
                                "Environment allocation cleanup fence failed with a "
                                "non-portable diagnostic."
                            ),
                            redactor=self._secret_redactor,
                        )
                        release_payload.update(
                            {
                                "discard_fence_acquired": False,
                                "discard_fence_error": diagnostic.message,
                                "discard_fence_error_type": diagnostic.error_type,
                            }
                        )
                        _add_exception_note_safely(
                            exc,
                            "Environment allocation cleanup was preserved because its durable "
                            f"fence failed: {diagnostic.error_type}: {diagnostic.message}.",
                        )
                    _attach_environment_factory_release_payload(exc, release_payload)
                    if discard_fence_error is not None:
                        fatal_signal = binding_finalize_fatal_signal(discard_fence_error)
                        if fatal_signal is not None:
                            raise fatal_signal from exc
                        if binding_finalize_explicit_cancellation(discard_fence_error) is not None:
                            raise discard_fence_error from exc
                ordinary_failure = isinstance(exc, Exception) or exception_tree_contains(
                    exc, Exception
                )
                fatal_signal = binding_finalize_fatal_signal(exc)
                if fatal_signal is not None and not ordinary_failure:
                    raise
                if ordinary_failure:
                    try:
                        failed_event = Event(
                            type=EventType.ENVIRONMENT_FACTORY_FAILED,
                            session_id=session.id,
                            agent_name=registered_agent.spec.name,
                            environment_name=environment_name,
                            payload={
                                **base_payload,
                                **(
                                    {}
                                    if allocation_id is None
                                    else {"allocation_id": allocation_id}
                                ),
                                **exception_failure_payload(
                                    exc,
                                    redactor=self._secret_redactor,
                                ),
                                **_phase_timings_payload(phase_timer, include_unfinished=True),
                            },
                        )
                        if allocation_id is not None:
                            failed_event = event_with_runtime_payload_authority(
                                failed_event,
                                "allocation_id",
                            )
                        failed_event = event_with_execution_profile_authority(
                            failed_event,
                            execution_profile,
                        )
                        events.append(await self._event_writer.emit(failed_event))
                    except BaseException as publication_error:
                        raise BaseExceptionGroup(
                            "Environment factory failure publication also failed.",
                            [exc, publication_error],
                        ) from publication_error
                if fatal_signal is not None or not isinstance(exc, Exception):
                    raise
                return EnvironmentFactoryResolutionResult(
                    registered_environment=factory_registration,
                    events=events,
                    error=exc,
                )
        finally:
            self._harvest_deferred_factory_cleanups()
            if session.id not in self._deferred_factory_cleanup_tasks:
                self._release_pending_environment_owner_admission(session.id)

        return EnvironmentFactoryResolutionResult(
            registered_environment=resolved_environment,
            events=events,
        )

    async def checkpoint_preserving_runtime_state(
        self,
        session_id: str,
        checkpoint: dict[str, Any],
    ) -> None:
        await self._session_store.transform_checkpoint(
            session_id,
            self.checkpoint_transform_preserving_runtime_state(checkpoint),
        )

    async def _retire_terminal_allocation(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        environment_name: str,
        factory: EnvironmentFactory,
        reason: Literal["terminal", "replacement"] = "terminal",
    ) -> None:
        """Retire session allocation metadata only after exact provider disposal proof.

        ``terminal`` serves a new invocation after a completed or failed
        session. ``replacement`` serves an environment whose checkpoint policy
        opts into restore and additionally requires a durable workspace
        checkpoint: an in-flight or unknown workspace mutation keeps exact
        reconnect authority so recovery stays blocked rather than restored.
        """
        checkpoint = await self._session_store.load_checkpoint(session.id)
        reconnect, owner = _factory_reconnect_state_from_checkpoint(
            checkpoint, environment_name=environment_name
        )
        if owner != session.id or not reconnect:
            return
        if reason == "replacement" and not _durable_workspace_checkpoint(
            checkpoint, session=session, environment_name=environment_name
        ):
            return

        expected_receipt = self._allocation_coordinator.receipt_from_checkpoint(
            checkpoint, environment_name=environment_name
        )

        def require_exact(current: dict[str, Any] | None) -> None:
            current_reconnect, current_owner = _factory_reconnect_state_from_checkpoint(
                current, environment_name=environment_name
            )
            if current_owner != session.id or current_reconnect != reconnect:
                raise RuntimeError("Terminal allocation lost its exact reconnect authority.")
            if (
                self._allocation_coordinator.record_from_checkpoint(
                    current, environment_name=environment_name
                )
                is not None
                or (current or {}).get(_PENDING_ALLOCATION_DISPOSAL_KEY, {}).get(environment_name)
                is not None
                or completion_finalization.has_unsettled_copy_back(session.status, current)
            ):
                raise RuntimeError("Terminal allocation has unsettled lifecycle authority.")
            receipt = self._allocation_coordinator.receipt_from_checkpoint(
                current, environment_name=environment_name
            )
            if receipt != expected_receipt:
                raise RuntimeError("Terminal allocation receipt changed during verification.")
            if receipt is not None and (
                receipt.intent.session_id != session.id
                or receipt.intent.environment_name != environment_name
                or receipt.reconnect_metadata != reconnect
            ):
                raise RuntimeError("Terminal allocation conflicts with its receipt.")
            if reason == "replacement" and not _durable_workspace_checkpoint(
                current, session=session, environment_name=environment_name
            ):
                raise RuntimeError("Allocation replacement lost its durable workspace checkpoint.")

        require_exact(checkpoint)
        request = EnvironmentFactoryRequest(
            session_id=session.id,
            agent_name=registered_agent.spec.name,
            environment_name=environment_name,
            operation=EnvironmentFactoryOperation.RECONNECT,
            reconnect_metadata=reconnect,
            execution_requirements=effective_execution_requirements(session, registered_agent),
        )
        disposed = await environment_operation_boundary.await_environment_operation(
            lambda: factory.is_allocation_disposed(request),
            operation_name="Terminal environment allocation disposal verification",
            redactor=self._secret_redactor,
        )
        if type(disposed) is not bool:
            raise TypeError("Environment factory disposal verification must return a bool.")
        if not disposed:
            return

        generation = uuid4().hex

        def retire(current_session: Session, current: dict[str, Any] | None) -> dict[str, Any]:
            if (
                current_session.instance_id != session.instance_id
                or current_session.run_epoch != session.run_epoch
                or current_session.status is not SessionStatus.RUNNING
            ):
                raise SessionRunFenced(
                    "Terminal allocation retirement lost its session generation."
                )
            require_exact(current)
            copied = copy_durable_record(current or {}, "checkpoint")
            copied.setdefault(_ALLOCATION_GENERATIONS_KEY, {})[environment_name] = {
                "session_instance_id": session.instance_id,
                "reconnect_metadata": reconnect,
                "successor_generation": generation,
                **({"reason": reason} if reason == "replacement" else {}),
            }
            for key in (
                ENVIRONMENT_FACTORY_RECONNECT_CHECKPOINT_KEY,
                ENVIRONMENT_FACTORY_ALLOCATION_OWNER_CHECKPOINT_KEY,
                ENVIRONMENT_FACTORY_ALLOCATION_RECEIPTS_CHECKPOINT_KEY,
                ENVIRONMENT_FACTORY_ALLOCATION_IDENTITY_CHECKPOINT_KEY,
                ENVIRONMENT_FACTORY_ALLOCATION_IDENTITY_BINDING_CHECKPOINT_KEY,
            ):
                values = copied.get(key, {})
                values.pop(environment_name, None)
                if not values:
                    copied.pop(key, None)
            return copied

        await self._allocation_coordinator.retire_disposed(
            session_id=session.id,
            environment_name=environment_name,
            transform=retire,
            proof="attested",
        )
        self._retire_preserved_factory_runners(
            session.id, session.instance_id, environment_name, reconnect
        )

    async def _retire_disposed_allocation(
        self,
        session_id: str,
        environment_name: str,
        expected: dict[str, Any],
        *,
        session_instance_id: str,
        run_epoch: int,
    ) -> None:
        """Remove exact live reconnect authority only after confirmed disposal."""
        generation = uuid4().hex
        authority_keys = (
            _PENDING_ALLOCATION_DISPOSAL_KEY,
            ENVIRONMENT_FACTORY_RECONNECT_CHECKPOINT_KEY,
            ENVIRONMENT_FACTORY_ALLOCATION_OWNER_CHECKPOINT_KEY,
            ENVIRONMENT_FACTORY_ALLOCATION_RECEIPTS_CHECKPOINT_KEY,
            ENVIRONMENT_FACTORY_ALLOCATION_IDENTITY_CHECKPOINT_KEY,
            ENVIRONMENT_FACTORY_ALLOCATION_IDENTITY_BINDING_CHECKPOINT_KEY,
        )

        def retire(session: Session, current: dict[str, Any] | None) -> dict[str, Any]:
            if session.instance_id != session_instance_id:
                raise SessionRunFenced("Allocation disposal lost its session generation.")
            copied = copy_durable_record(current or {}, "checkpoint")
            retired = copied.get(_RETIRED_ALLOCATION_DISPOSAL_KEY, {})
            existing = retired.get(environment_name)
            if (
                type(existing) is dict
                and {
                    key: value for key, value in existing.items() if key != "allocation_fingerprint"
                }
                == expected
                and all(
                    environment_name not in copied.get(key, {})
                    for key in (
                        *authority_keys,
                        ENVIRONMENT_FACTORY_ALLOCATION_INTENTS_CHECKPOINT_KEY,
                    )
                )
            ):
                # An exact committed retirement is readback, not new authority.
                # Markerless recovery may already have advanced the run epoch.
                return copied
            if session.run_epoch != run_epoch:
                raise SessionRunFenced("Allocation disposal lost its session generation.")
            pending = copied.get(_PENDING_ALLOCATION_DISPOSAL_KEY, {})
            if pending.get(environment_name) != expected:
                raise RuntimeError("Allocation disposal lost its exact durable marker.")
            reconnect, owner = _factory_reconnect_state_from_checkpoint(
                copied,
                environment_name=environment_name,
            )
            if owner != session_id or reconnect != expected["reconnect_metadata"]:
                raise RuntimeError("Allocation disposal lost its exact reconnect authority.")
            if (
                self._allocation_coordinator.record_from_checkpoint(
                    copied,
                    environment_name=environment_name,
                )
                is not None
            ):
                raise RuntimeError("Allocation disposal conflicts with a pending allocation.")
            receipt = self._allocation_coordinator.receipt_from_checkpoint(
                copied,
                environment_name=environment_name,
            )
            if receipt is not None and (
                receipt.intent.session_id != session_id
                or receipt.intent.environment_name != environment_name
                or receipt.reconnect_metadata != reconnect
            ):
                raise RuntimeError("Allocation disposal conflicts with its receipt.")
            copied.setdefault(_ALLOCATION_GENERATIONS_KEY, {})[environment_name] = {
                "session_instance_id": session_instance_id,
                "reconnect_metadata": reconnect,
                "successor_generation": generation,
            }
            # Keep the identity this allocation's bindings recorded. Once the
            # identity record and receipt are gone, the reconnect metadata may
            # not carry it, for example when a wrapping factory nests it.
            allocation_fingerprint = _checkpoint_allocation_fingerprint(
                copied,
                environment_name=environment_name,
                reconnect_metadata=reconnect,
            ) or _live_allocation_fingerprint(None, receipt)
            copied.setdefault(_RETIRED_ALLOCATION_DISPOSAL_KEY, {})[environment_name] = (
                expected
                if allocation_fingerprint is None
                else {**expected, "allocation_fingerprint": allocation_fingerprint}
            )
            for key in authority_keys:
                values = copied.get(key, {})
                values.pop(environment_name, None)
                if not values:
                    copied.pop(key, None)
            return copied

        await self._allocation_coordinator.retire_disposed(
            session_id=session_id,
            environment_name=environment_name,
            transform=retire,
            proof="finalized",
        )
        self._retire_preserved_factory_runners(
            session_id, session_instance_id, environment_name, expected["reconnect_metadata"]
        )

    async def _finalize_binding_with_disposal_checkpoint(
        self,
        registered_environment: runtime_records.RegisteredEnvironment,
        binding: WorkspaceBinding,
        bound_workspace: BoundWorkspace,
        *,
        outcome: str | None,
        metadata: dict[str, Any] | None,
        turn: CompletedProducerTurn | None = None,
    ) -> WorkspaceSnapshot | None:
        session_id = None if metadata is None else metadata.get("session_id")
        if type(session_id) is not str:
            raise RuntimeError("Binding finalization lost its session identity.")
        if (
            outcome == "interrupted"
            and not registered_environment.preserve_factory_allocation
            and binding._completion_requires_successful_finalization(bound_workspace)
        ):
            # A stop does not cut a completed turn short: its work is final. Neither does an
            # abort keep the sandbox of a run that is stored as failed.
            outcome = await decided_outcome(self._session_store, session_id, registered_environment)
        setup_owner = self._active_environment_setups.get(session_id)
        if setup_owner is not None and setup_owner.pending_disposal_retirement is not None:
            return await finish_disposal(self._session_store, session_id, setup_owner)
        await self._leftover_teardown.await_settled((session_id, registered_environment.spec.name))
        pending_disposal: dict[str, Any] | None = None
        disposal_context: InvocationContext | None = None
        completed_disposal: dict[str, Any] | None = None

        async def checkpoint_disposal(state: dict[str, Any]) -> None:
            nonlocal pending_disposal, disposal_context, completed_disposal
            checkpoint = await self._session_store.load_checkpoint(session_id)
            expected = completion_finalization.pending_completion_finalization_from_checkpoint(
                checkpoint
            )
            if expected is None and outcome == "completed":
                raise RuntimeError("Completion disposal lost its durable marker.")
            if (
                expected is not None
                and expected["environment_name"] != registered_environment.spec.name
            ):
                raise RuntimeError("Disposal checkpoint names another environment.")
            owner = self._active_environment_setups.get(session_id)
            context = None if owner is None else owner.invocation_context
            factory = None if owner is None else owner.disposal_recovery_factory
            if context is None or factory is None:
                raise RuntimeError("Allocation disposal lost its invocation owner.")
            if (
                type(factory).recover_finalization_disposal
                is EnvironmentFactory.recover_finalization_disposal
            ):
                raise RuntimeError("Allocation disposal requires a factory recovery hook.")
            state = copy_durable_json_object(state, "completion disposal state")

            def advance(current: dict[str, Any] | None) -> dict[str, Any]:
                updated = copy_durable_record(current or {}, "checkpoint")
                if expected is not None:
                    marker = (
                        completion_finalization.pending_completion_finalization_from_checkpoint(
                            current
                        )
                    )
                    if not completion_finalization.same_completion_marker(marker, expected):
                        raise RuntimeError("Disposal checkpoint lost its finalization authority.")
                    assert marker is not None
                    existing = marker.get("disposal_state")
                    if existing is not None and existing != state:
                        raise RuntimeError("Completion disposal authority changed.")
                    marker["disposal_state"] = state
                    updated[
                        completion_finalization.PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY
                    ] = marker
                    completion_finalization.pending_completion_finalization_from_checkpoint(updated)
                return updated

            if expected is None or expected["outcome"] != "completed":
                # Non-completion teardown must retire live reconnect authority.
                # A terminal binding marker does not replace allocation retirement:
                # retain both exact authorities atomically before physical disposal.
                environment_name = registered_environment.spec.name
                reconnect, allocation_owner = _factory_reconnect_state_from_checkpoint(
                    checkpoint,
                    environment_name=environment_name,
                )
                retired = (
                    (checkpoint or {})
                    .get(_RETIRED_ALLOCATION_DISPOSAL_KEY, {})
                    .get(environment_name)
                )
                if retired is not None and retired.get("state") == state:
                    # A retry after retirement must not revive old live authority.
                    return
                if allocation_owner != session_id:
                    raise RuntimeError("Allocation disposal lost its allocation owner.")
                pending = {
                    "reconnect_metadata": reconnect,
                    "state": copy_durable_json_object(state, "allocation disposal state"),
                }

                def retain(session: Session, current: dict[str, Any] | None) -> dict[str, Any]:
                    if (
                        session.instance_id != context.binding.session_instance_id
                        or session.run_epoch != cleanup_run_epoch(owner, context)
                    ):
                        raise SessionRunFenced("Allocation disposal lost its session generation.")
                    current_reconnect, current_owner = _factory_reconnect_state_from_checkpoint(
                        current,
                        environment_name=environment_name,
                    )
                    if current_reconnect != reconnect or current_owner != session_id:
                        raise RuntimeError("Allocation disposal reconnect authority changed.")
                    copied = advance(current)
                    values = copied.setdefault(_PENDING_ALLOCATION_DISPOSAL_KEY, {})
                    if environment_name in values and values[environment_name] != pending:
                        raise RuntimeError("Allocation disposal marker changed.")
                    values[environment_name] = pending
                    return copied

                await self._session_store.transform_checkpoint(session_id, retain)
                pending_disposal = pending
                disposal_context = context
                return

            def retain_completion(
                _session: Session, current: dict[str, Any] | None
            ) -> dict[str, Any]:
                if (
                    _session.instance_id != context.binding.session_instance_id
                    or _session.run_epoch != cleanup_run_epoch(owner, context)
                ):
                    raise SessionRunFenced("Completion disposal lost its session generation.")
                return advance(current)

            await self._session_store.transform_checkpoint(session_id, retain_completion)
            completed_disposal = state

        token = (
            finalization_disposal_checkpoint.set(asked_of_session(checkpoint_disposal))
            if registered_environment.factory_backed
            else None
        )
        try:
            snapshot = None
            async with (
                claiming_copy_back(self, session_id, setup_owner),
                copying_back(turn, binding, bound_workspace),
            ):
                snapshot = await _finalize_binding_after_mutation_quiescence(
                    registered_environment,
                    binding,
                    bound_workspace,
                    outcome=outcome,
                    metadata=metadata,
                )
            if completed_disposal is not None:
                await self._allocation_coordinator.record_finalized_disposal(
                    session_id=session_id,
                    environment_name=registered_environment.spec.name,
                    state=completed_disposal,
                )
            if pending_disposal is not None:
                assert disposal_context is not None

                async def retire_disposal() -> WorkspaceSnapshot | None:
                    # Recovery may have authenticated this exact owner under a
                    # newer epoch while the retirement checkpoint was unavailable.
                    context = (
                        disposal_context if setup_owner is None else setup_owner.invocation_context
                    )
                    assert context is not None
                    assert pending_disposal is not None
                    await self._retire_disposed_allocation(
                        session_id,
                        registered_environment.spec.name,
                        pending_disposal,
                        session_instance_id=context.binding.session_instance_id,
                        run_epoch=cleanup_run_epoch(setup_owner, context),
                    )
                    if setup_owner is not None:
                        setup_owner.pending_disposal_retirement = None
                        setup_owner.cleanup_requires_finalize_retry = False
                    return snapshot

                # Binding effects are settled and its private authority may be
                # gone. Retain only the durable bookkeeping before awaiting it.
                if setup_owner is not None:
                    setup_owner.pending_disposal_retirement = retire_disposal
                    setup_owner.cleanup_requires_finalize_retry = True
                return await retire_disposal()
            return snapshot
        finally:
            if token is not None:
                finalization_disposal_checkpoint.reset(token)

    async def recover_completion_disposal(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment,
        execution_profile: ExecutionProfileIdentity,
        marker: dict[str, Any],
        completion_recovery: _CompletionRecoveryAuthority,
        invocation_context: InvocationContext,
    ) -> bool:
        await self._validate_completion_recovery(
            completion_recovery, session=session, invocation_context=invocation_context
        )
        if (
            registered_agent is not invocation_context.registered_agent
            or registered_environment is not invocation_context.registered_environment
            or execution_profile is not invocation_context.profile
        ):
            raise SessionRunFenced("Completion disposal lost its registered collaborators.")
        retained = self._active_environment_setups.get(session.id)
        if retained is not None:
            if (
                own_marker(marker, retained) is None
                or retained.execution_profile is None
                or retained.execution_profile.fingerprint != execution_profile.fingerprint
            ):
                raise SessionRunFenced("Completion cleanup has a different retained owner.")
            # A dispatched cleanup may already have captured the old context,
            # even before it claims the owner. Let it quiesce before transferring
            # authority, and retry only if it left this exact owner retained.
            while (
                settlement := retained.cleanup_settlement_task
            ) is not None and not settlement.done():
                outcome = await asyncio.shield(settlement)
                if outcome.error is not None and (
                    binding_finalize_fatal_signal(outcome.error) is not None
                ):
                    raise outcome.error
                if self._active_environment_setups.get(session.id) is retained:
                    await self._validate_completion_recovery(
                        completion_recovery, session=session, invocation_context=invocation_context
                    )
            current_owner = self._active_environment_setups.get(session.id)
            if current_owner is not None and (
                current_owner is not retained or not retained.cleanup_ready_for_retry
            ):
                raise SessionRunFenced("Completion cleanup has a different retained owner.")
            if current_owner is retained:
                # Recovery owns a newer epoch, but the exact retained binding still
                # owns disposal. Authenticate that handle under the recovery context
                # before any retry checkpoints its session generation.
                retained.invocation_context = _authenticated_invocation_context(
                    active_profile=invocation_context.active_profile,
                    binding=invocation_context.binding,
                    validated_profile=execution_profile,
                    registered_agent=registered_agent,
                    registered_provider=invocation_context.registered_provider,
                    registered_environment=retained.registered_environment,
                    runtime_hooks=invocation_context.runtime_hooks,
                    loop_policies=invocation_context.loop_policies,
                    request_loop_policies=invocation_context.request_loop_policies,
                    budget_policy=invocation_context.budget_policy,
                    tool_capability_ceiling=invocation_context.tool_capability_ceiling,
                    targeted_tool_grants=invocation_context.targeted_tool_grants,
                    recovery_claim_id=invocation_context.recovery_claim_id,
                    work_attempt=invocation_context.work_attempt,
                )
                retained.execution_profile = execution_profile
                # The original owner can settle without reconnecting. Await its
                # existing owned task; never interpret marker absence alone as proof
                # or rebuild an already-finalized binding from the old marker.
                await self._settle_retained_environment_cleanups()
            settlement = retained.cleanup_settlement_task
            if settlement is None:
                raise RuntimeError("Retained completion cleanup remains pending.") from (
                    retained.cleanup_error
                )
            outcome = await asyncio.shield(settlement)
            if outcome.error is not None:
                if outcome.task_cancelled or (
                    binding_finalize_fatal_signal(outcome.error) is None
                    and binding_finalize_explicit_cancellation(outcome.error) is not None
                ):
                    raise RuntimeError("Retained completion cleanup was interrupted.") from (
                        outcome.error
                    )
                raise outcome.error
            checkpoint = await self._session_store.load_checkpoint(session.id)
            left = completion_finalization.pending_completion_finalization_from_checkpoint(
                checkpoint
            )
            if self._active_environment_setups.get(session.id) is not None or (
                # One that is only kept for its task is what the recovery settles next.
                left is not None
                and completion_finalization.settled_by_ended_marker(left)
                != {"bind_id": completion_finalization.marker_bind_id(marker), "copied": True}
            ):
                raise RuntimeError("Retained completion cleanup has not fully settled.")
            return True
        state = marker.get("disposal_state")
        if state is None:
            return False
        self._require_no_retained_cleanup_for_session(session.id)
        factory = registered_environment.factory
        if factory is None:
            raise RuntimeError("Completion disposal recovery requires its factory.")
        checkpoint = await self._session_store.load_checkpoint(session.id)
        if (
            completion_finalization.pending_completion_finalization_from_checkpoint(checkpoint)
            != marker
        ):
            raise RuntimeError("Completion disposal recovery lost its exact marker.")
        reconnect_metadata, allocation_owner = _factory_reconnect_state_from_checkpoint(
            checkpoint,
            environment_name=registered_environment.spec.name,
        )
        environment_name = registered_environment.spec.name
        pending_disposal = (
            (checkpoint or {}).get(_PENDING_ALLOCATION_DISPOSAL_KEY, {}).get(environment_name)
        )
        if marker["outcome"] != "completed":
            retired = (
                (checkpoint or {}).get(_RETIRED_ALLOCATION_DISPOSAL_KEY, {}).get(environment_name)
            )
            if retired is not None and retired.get("state") == state:
                # Physical disposal and exact retirement already committed. A
                # lost acknowledgement must not reconnect the released lifetime.
                if (
                    pending_disposal is not None
                    or allocation_owner is not None
                    or reconnect_metadata
                    or self._allocation_coordinator.record_from_checkpoint(
                        checkpoint, environment_name=environment_name
                    )
                    is not None
                    or self._allocation_coordinator.receipt_from_checkpoint(
                        checkpoint, environment_name=environment_name
                    )
                    is not None
                ):
                    raise RuntimeError("Retired completion disposal conflicts with live authority.")
                return True
            if pending_disposal != {"reconnect_metadata": reconnect_metadata, "state": state}:
                raise RuntimeError("Completion disposal lost its pending allocation retirement.")
        if allocation_owner != session.id:
            raise RuntimeError("Completion disposal recovery lost its allocation owner.")
        record = self._allocation_coordinator.record_from_checkpoint(
            checkpoint,
            environment_name=registered_environment.spec.name,
        )
        receipt = self._allocation_coordinator.receipt_from_checkpoint(
            checkpoint,
            environment_name=registered_environment.spec.name,
        )
        if record is not None or (
            receipt is not None
            and (
                receipt.intent.session_id != session.id
                or receipt.intent.environment_name != registered_environment.spec.name
                or receipt.reconnect_metadata != reconnect_metadata
            )
        ):
            raise RuntimeError("Completion disposal conflicts with its allocation receipt.")
        request = EnvironmentFactoryRequest(
            session_id=session.id,
            agent_name=registered_agent.spec.name,
            environment_name=registered_environment.spec.name,
            execution_profile_fingerprint=execution_profile.fingerprint,
            operation=EnvironmentFactoryOperation.RECONNECT,
            parent_session_id=environment_allocation_parent_session_id(session),
            causal_budget_id=session.causal_budget_id,
            labels=session.labels,
            metadata=session_user_metadata(session.metadata),
            reconnect_metadata=reconnect_metadata,
            execution_requirements=ExecutionRequirements(),
        )
        await environment_operation_boundary.await_environment_operation(
            lambda: factory.recover_finalization_disposal(request, state),
            operation_name="Environment completion disposal recovery",
            redactor=self._secret_redactor,
        )
        self._retire_preserved_factory_runners(
            session.id, session.instance_id, environment_name, reconnect_metadata
        )
        if marker["outcome"] != "completed":
            assert pending_disposal is not None
            await self._retire_disposed_allocation(
                session.id,
                environment_name,
                pending_disposal,
                session_instance_id=session.instance_id,
                run_epoch=session.run_epoch,
            )
        else:
            await self._allocation_coordinator.record_finalized_disposal(
                session_id=session.id, environment_name=environment_name, state=state
            )
            await stopped_turn.record_finished_copy_back(
                self,
                session.id,
                binding_generation_id=marker["binding_generation_id"],
                outcome=marker["outcome"],
                registered_environment=registered_environment,
                invocation_context=invocation_context,
                execution_profile=execution_profile,
                released=True,
            )
        return True

    async def checkpoint_completion_finalization(
        self,
        *,
        session: Session,
        registered_environment: runtime_records.RegisteredEnvironment,
        execution_profile: ExecutionProfileIdentity,
        task_id: str | None,
        outcome: Literal["completed", "failed", "interrupted"] = "completed",
        turn_completed: bool = False,
        refresh: bool = False,
    ) -> dict[str, Any]:
        """Persist exact private retry state before completion can be published."""

        marker = self._completion_finalization_marker(
            registered_environment=registered_environment,
            execution_profile=execution_profile,
            task_id=task_id,
            outcome=outcome,
        )
        if turn_completed:
            marker[completion_finalization.TURN_COMPLETED_KEY] = True

        binding = registered_environment.environment.binding
        bound = registered_environment.bound_workspace
        if binding is None or bound is None:
            raise RuntimeError("Completion finalization checkpoint requires a bound workspace.")

        def checkpoint_marker(
            current_session: Session,
            checkpoint: dict[str, Any] | None,
        ) -> dict[str, Any]:
            if (
                current_session.instance_id != session.instance_id
                or current_session.run_epoch != session.run_epoch
            ):
                raise RuntimeError(
                    "Session changed before completion finalization was checkpointed."
                )
            copied = {} if checkpoint is None else copy_durable_record(checkpoint, "checkpoint")
            existing = completion_finalization.pending_completion_finalization_from_checkpoint(
                copied
            )
            if existing is None and refresh:
                return copied
            if existing is not None:
                for field_name in (
                    "version",
                    "outcome",
                    "environment_name",
                    "binding_generation_id",
                    "execution_profile_fingerprint",
                    "task_id",
                ):
                    if existing.get(field_name) != marker.get(field_name):
                        raise RuntimeError("Completion finalization recovery authority changed.")
                if completion_finalization.marker_bind_id(existing) != marker["bind_id"]:
                    raise RuntimeError("Completion finalization recovery authority changed.")
            if existing is not None and "disposal_state" in existing:
                marker["disposal_state"] = copy_json_value(
                    existing["disposal_state"], "completion disposal state"
                )
            return completion_finalization.checkpoint_with_owed_copy_back(
                copied, copy_json_value(marker, "pending completion finalization")
            )

        await self._session_store.transform_checkpoint(session.id, checkpoint_marker)
        self.note_completion_marker(session.id, marker)
        return copy_json_value(marker, "pending completion finalization")

    def note_completion_marker(
        self, session_id: str, marker: dict[str, Any]
    ) -> CopyBackClaim | None:
        """Remember which stored ``marker`` the session's binding owes."""

        return note_marker_recorded(self._active_environment_setups.get(session_id), marker)

    def prepare_completion_finalization_transition(
        self,
        *,
        registered_environment: runtime_records.RegisteredEnvironment,
        execution_profile: ExecutionProfileIdentity,
        task_id: str | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Prepare the marker installed by the atomic no-queued-input boundary."""

        marker = self._completion_finalization_marker(
            registered_environment=registered_environment,
            execution_profile=execution_profile,
            task_id=task_id,
        )
        mutation = RuntimePublicationMutation(
            operations=(
                RuntimePublicationCheckpointOperation(
                    key=completion_finalization.PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY,
                    expected_value_digest=None,
                    action="set",
                    value=marker,
                ),
            )
        )
        return (
            copy_json_value(marker, "pending completion finalization"),
            mutation.model_dump(mode="json"),
        )

    def _completion_finalization_marker(
        self,
        *,
        registered_environment: runtime_records.RegisteredEnvironment,
        execution_profile: ExecutionProfileIdentity,
        task_id: str | None,
        outcome: Literal["completed", "failed", "interrupted"] = "completed",
    ) -> dict[str, Any]:
        binding = registered_environment.environment.binding
        bound = registered_environment.bound_workspace
        bind_id = registered_environment.bind_id
        if binding is None or bound is None or bind_id is None:
            raise RuntimeError("Completion finalization checkpoint requires a bound workspace.")
        binding_state = binding._completion_finalization_recovery_state(bound)
        if binding_state is None:
            raise RuntimeError(
                "Completion-critical workspace binding has no durable recovery state."
            )
        marker = {
            "version": 1,
            "outcome": outcome,
            "task_id": None if task_id is None else require_clean_nonblank(task_id, "task_id"),
            "environment_name": require_clean_nonblank(
                registered_environment.spec.name,
                "environment_name",
            ),
            "binding_generation_id": require_clean_nonblank(
                registered_environment.binding_generation_id,
                "binding_generation_id",
            ),
            "bind_id": require_clean_nonblank(bind_id, "bind_id"),
            "execution_profile_fingerprint": require_clean_nonblank(
                execution_profile.fingerprint,
                "execution_profile_fingerprint",
            ),
            "binding_state": copy_durable_json_object(
                binding_state,
                "completion finalization binding state",
            ),
        }
        completion_finalization.pending_completion_finalization_from_checkpoint(
            {completion_finalization.PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY: marker}
        )
        return marker

    async def _clear_abandoned_completion_finalization(self, session_id: str) -> None:
        checkpoint = await self._session_store.load_checkpoint(session_id)
        marker = completion_finalization.pending_completion_finalization_from_checkpoint(checkpoint)
        owner = self._active_environment_setups.get(session_id)
        await settle_unsaved_bind(self, session_id, owner)
        if marker is not None and (owner is None or own_marker(marker, owner) is not None):
            await settle_ended_marker(self, session_id, marker, saved=False)

    async def clear_completion_finalization(
        self,
        *,
        session_id: str,
        expected_marker: dict[str, Any],
        copied: bool = True,
    ) -> None:
        """Clear the exact marker once its copy-back finished, or can never finish."""

        expected = completion_finalization.pending_completion_finalization_from_checkpoint(
            {
                completion_finalization.PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY: expected_marker
            }
        )
        if expected is None:  # pragma: no cover - constructed immediately above
            raise AssertionError("Completion finalization marker is unavailable.")

        def clear_marker(
            _session: Session,
            checkpoint: dict[str, Any] | None,
        ) -> dict[str, Any] | None:
            return completion_finalization.checkpoint_without_marker(
                checkpoint, expected, copied=copied
            )

        await self._session_store.transform_checkpoint(session_id, clear_marker)
        await self.workspace_claims.let_go(session_id, settled=True)

    async def complete_completion_finalization(
        self,
        *,
        session: Session,
        expected_marker: dict[str, Any],
        completion_decision: InvocationTerminalDecision | None = None,
    ) -> Session:
        """Commit success and its owed publication after the exact workspace commit."""

        expected = completion_finalization.pending_completion_finalization_from_checkpoint(
            {
                completion_finalization.PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY: expected_marker
            }
        )
        if expected is None:  # pragma: no cover - constructed immediately above
            raise AssertionError("Completion finalization marker is unavailable.")

        def complete_and_clear(
            current_session: Session,
            checkpoint: dict[str, Any] | None,
        ) -> dict[str, Any] | None:
            if (
                current_session.instance_id != session.instance_id
                or current_session.run_epoch != session.run_epoch
            ):
                raise SessionRunFenced("Completion finalization lost its exact session authority.")
            current = completion_finalization.pending_completion_finalization_from_checkpoint(
                checkpoint
            )
            if not completion_finalization.same_completion_marker(current, expected):
                raise RuntimeError("Completion finalization marker changed before commit.")
            if completion_decision is not None:
                copied = checkpoint_with_completion_decision(
                    checkpoint,
                    decision=completion_decision,
                    session=current_session,
                    execution_profile_fingerprint=expected["execution_profile_fingerprint"],
                )
            else:
                copied = copy_durable_record(checkpoint, "checkpoint")
            return completion_finalization.checkpoint_with_settled_copy_back(copied, expected)

        with _invocation_lifecycle_authority_mutation_scope():
            completed = await self._session_store.transition_status_and_checkpoint(
                session.id,
                from_statuses={SessionStatus.RUNNING},
                to_status=SessionStatus.COMPLETED,
                checkpoint_transform=complete_and_clear,
            )
        await self.workspace_claims.let_go(session.id, settled=True)
        return completed

    def checkpoint_transform_preserving_runtime_state(
        self,
        checkpoint: dict[str, Any],
    ) -> CheckpointTransform:
        """Build one atomic transform retaining environment-owned checkpoint state."""

        copied_checkpoint = copy_durable_record(checkpoint, "checkpoint")
        runtime_keys = (
            _PENDING_ALLOCATION_DISPOSAL_KEY,
            _RETIRED_ALLOCATION_DISPOSAL_KEY,
            _ALLOCATION_GENERATIONS_KEY,
            ENVIRONMENT_FACTORY_RECONNECT_CHECKPOINT_KEY,
            ENVIRONMENT_FACTORY_ALLOCATION_OWNER_CHECKPOINT_KEY,
            ENVIRONMENT_FACTORY_ALLOCATION_INTENTS_CHECKPOINT_KEY,
            ENVIRONMENT_FACTORY_ALLOCATION_RECEIPTS_CHECKPOINT_KEY,
            ENVIRONMENT_FACTORY_ALLOCATION_IDENTITY_CHECKPOINT_KEY,
            ENVIRONMENT_FACTORY_ALLOCATION_IDENTITY_BINDING_CHECKPOINT_KEY,
            completion_finalization.PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY,
            completion_finalization.UNSAVED_BIND_CHECKPOINT_KEY,
        )

        def transform(session: Session, current: dict[str, Any] | None) -> dict[str, Any]:
            replacement = copy_durable_record(copied_checkpoint, "checkpoint")
            if current is not None:
                for key in runtime_keys:
                    if key in replacement:
                        continue
                    state = current.get(key)
                    if state is not None:
                        if type(state) is not dict:
                            raise ValueError(f"{key} checkpoint state must be an object.")
                        replacement[key] = copy_json_value(state, key)
            transformed = self._checkpoint_transform(replacement)(session, current)
            if transformed is None:
                raise RuntimeError(
                    "Checkpoint preservation transform unexpectedly deleted the checkpoint."
                )
            return transformed

        return transform

    async def emit_binding_started(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment | None,
        execution_profile: ExecutionProfileIdentity | None = None,
        invocation_context: InvocationContext | None = None,
    ) -> Event | None:
        """Persist the binding acceptance boundary before workspace setup begins."""

        if invocation_context is not None and (
            invocation_context.binding.session_id != session.id
            or registered_agent is not invocation_context.registered_agent
            or registered_environment is not invocation_context.registered_environment
            or execution_profile is not invocation_context.profile
        ):
            raise RuntimeError("Environment binding start lost frozen invocation authority.")
        await settle_before_next_turn(self, session.id, invocation_context)
        await self._settle_retained_environment_cleanups()
        self._require_no_retained_cleanup_for_session(session.id)
        if (
            registered_environment is None
            or registered_environment.bound_workspace is not None
            or registered_environment.environment.binding is None
        ):
            return None
        self._reserve_environment_owner_admission(session.id)
        if isinstance(registered_environment.environment.binding, DeferredWorkspaceBinding):
            # The deferred binding binds when its runner materializes; its
            # binding events are emitted then, not for the session-start placeholder.
            return None
        environment_name = _environment_name(registered_environment)
        try:
            return await self._event_writer.emit(
                _event_with_binding_generation_authority(
                    event_with_execution_profile_authority(
                        Event(
                            type=EventType.ENVIRONMENT_BINDING_STARTED,
                            session_id=session.id,
                            agent_name=registered_agent.spec.name,
                            environment_name=environment_name,
                            payload=_binding_base_payload(
                                registered_environment,
                                session_id=session.id,
                                public_authority_alias_codec=(
                                    self._session_store.public_authority_alias_codec
                                ),
                                redactor=self._secret_redactor,
                            ),
                        ),
                        execution_profile,
                    )
                )
            )
        except BaseException:
            self._release_pending_environment_owner_admission(session.id)
            raise

    async def _record_retained_cleanup_owner(
        self,
        *,
        session_id: str,
        operation_scope_id: str,
        agent_name: str | None,
        registered_environment: runtime_records.RegisteredEnvironment,
        execution_profile: ExecutionProfileIdentity | None,
        events: list[Event],
    ) -> None:
        reporter = self._progress_reporter(
            operation=EnvironmentLifecycleOperation.RETAINED_CLEANUP,
            session_id=session_id,
            operation_scope_id=operation_scope_id,
            agent_name=agent_name,
            registered_environment=registered_environment,
            execution_profile=execution_profile,
            events=events,
        )
        await _report_environment_lifecycle(
            reporter,
            EnvironmentLifecyclePhase.RETAINED_CLEANUP,
            EnvironmentLifecycleProgressStatus.STARTED,
        )
        await _finish_environment_lifecycle(
            reporter,
            status=EnvironmentLifecycleProgressStatus.RETAINED,
            phase=EnvironmentLifecyclePhase.RETAINED_CLEANUP,
            retained_owner=True,
        )

    async def _release_factory_result_with_progress(
        self,
        result: EnvironmentFactoryResult,
        *,
        action: EnvironmentFactoryReleaseAction,
        original_error: BaseException,
        session_id: str,
        operation_scope_id: str,
        agent_name: str | None,
        registered_environment: runtime_records.RegisteredEnvironment,
        execution_profile: ExecutionProfileIdentity | None,
        events: list[Event],
        on_quiescent: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        reporter = self._progress_reporter(
            operation=EnvironmentLifecycleOperation.RELEASE,
            session_id=session_id,
            operation_scope_id=operation_scope_id,
            agent_name=agent_name,
            registered_environment=registered_environment,
            execution_profile=execution_profile,
            events=events,
        )
        progress_error: BaseException | None = None
        try:
            await _report_environment_lifecycle(
                reporter,
                EnvironmentLifecyclePhase.ENVIRONMENT_RELEASE,
                EnvironmentLifecycleProgressStatus.STARTED,
            )
        except BaseException as exc:
            # The exact release owner must still run even when the diagnostic
            # start cannot be persisted.
            progress_error = exc
            reporter = None
        try:
            payload = await _await_with_environment_lifecycle_reporter(
                reporter,
                lambda: _release_unclaimed_factory_result(
                    result,
                    action=action,
                    original_error=original_error,
                    redactor=self._secret_redactor,
                    on_quiescent=on_quiescent,
                ),
            )
        except BaseException as exc:
            completed_payload = _environment_factory_release_payload(original_error)
            completed = completed_payload is not None and completed_payload.get("completed") is True
            retained = (
                not completed
                and environment_factory_cleanup_settlement_task(original_error) is not None
            )
            terminal_failure: BaseException | None = None
            try:
                if reporter is None or not reporter.finished:
                    await _finish_environment_lifecycle(
                        reporter,
                        status=(
                            EnvironmentLifecycleProgressStatus.COMPLETED
                            if completed
                            else EnvironmentLifecycleProgressStatus.RETAINED
                            if retained
                            else EnvironmentLifecycleProgressStatus.FAILED
                        ),
                        phase=EnvironmentLifecyclePhase.ENVIRONMENT_RELEASE,
                        retained_owner=retained,
                    )
                if retained:
                    await self._record_retained_cleanup_owner(
                        session_id=session_id,
                        operation_scope_id=operation_scope_id,
                        agent_name=agent_name,
                        registered_environment=registered_environment,
                        execution_profile=execution_profile,
                        events=events,
                    )
                await self._emit_release_transition(
                    session_id=session_id,
                    agent_name=agent_name,
                    registered_environment=registered_environment,
                    execution_profile=execution_profile,
                    events=events,
                    action=action,
                    outcome=(
                        EnvironmentLifecycleTransitionOutcome.RELEASED
                        if completed
                        else EnvironmentLifecycleTransitionOutcome.DEFERRED
                        if retained
                        else EnvironmentLifecycleTransitionOutcome.FAILED
                    ),
                    retained=retained,
                )
            except BaseException as terminal_progress_error:
                terminal_failure = terminal_progress_error
                _add_exception_note_safely(
                    exc,
                    "Environment release lifecycle failure publication also failed: "
                    f"{type(terminal_progress_error).__name__}.",
                )
            if progress_error is not None:
                _add_exception_note_safely(
                    exc,
                    "Environment release lifecycle start publication failed: "
                    f"{type(progress_error).__name__}.",
                )
            failures = [exc] if progress_error is None else [progress_error, exc]
            if terminal_failure is not None:
                failures.append(terminal_failure)
            with _preserve_failure_progress_control(
                original_error,
                BaseExceptionGroup("Environment release and diagnostics failed.", failures),
            ):
                raise

        # The release callback has reached its positive settlement boundary.
        # Record that fact before diagnostic publication so a later control
        # signal cannot make terminal cleanup dispatch the same release again.
        _attach_environment_factory_release_payload(original_error, payload)
        completed = payload.get("completed") is True
        retained = not completed and (
            action is EnvironmentFactoryReleaseAction.PRESERVE
            or environment_factory_cleanup_settlement_task(original_error) is not None
        )
        try:
            if reporter is None or not reporter.finished:
                await _finish_environment_lifecycle(
                    reporter,
                    status=(
                        EnvironmentLifecycleProgressStatus.COMPLETED
                        if completed
                        else EnvironmentLifecycleProgressStatus.RETAINED
                        if retained
                        else EnvironmentLifecycleProgressStatus.FAILED
                    ),
                    phase=EnvironmentLifecyclePhase.ENVIRONMENT_RELEASE,
                    retained_owner=retained,
                )
            if retained:
                await self._record_retained_cleanup_owner(
                    session_id=session_id,
                    operation_scope_id=operation_scope_id,
                    agent_name=agent_name,
                    registered_environment=registered_environment,
                    execution_profile=execution_profile,
                    events=events,
                )
            await self._emit_release_transition(
                session_id=session_id,
                agent_name=agent_name,
                registered_environment=registered_environment,
                execution_profile=execution_profile,
                events=events,
                action=action,
                outcome=(
                    EnvironmentLifecycleTransitionOutcome.RELEASED
                    if completed
                    else EnvironmentLifecycleTransitionOutcome.DEFERRED
                    if retained
                    else EnvironmentLifecycleTransitionOutcome.FAILED
                ),
                retained=retained,
            )
        except BaseException as terminal_progress_error:
            if progress_error is None:
                progress_error = terminal_progress_error
            else:
                fatal_signal = binding_finalize_fatal_signal(terminal_progress_error)
                cancellation = (
                    terminal_progress_error
                    if isinstance(terminal_progress_error, asyncio.CancelledError)
                    else binding_finalize_explicit_cancellation(terminal_progress_error)
                )
                if fatal_signal is not None or cancellation is not None:
                    signal = fatal_signal or cancellation
                    assert signal is not None
                    _add_exception_note_safely(
                        signal,
                        "Environment release terminal publication was interrupted after "
                        "release-start publication failed.",
                    )
                    prior_failures = BaseExceptionGroup(
                        "Environment binding and release-start publication failed before "
                        "release terminal publication was interrupted.",
                        [original_error, progress_error],
                    )
                    # Propagate the new control signal itself so Task.cancel()
                    # retains normal asyncio task-cancellation semantics. The
                    # exact earlier binding and diagnostic failures remain its
                    # ordered cause instead of replacing that signal.
                    raise signal from prior_failures
                _add_exception_note_safely(
                    progress_error,
                    "Environment release terminal progress publication also failed: "
                    f"{type(terminal_progress_error).__name__}.",
                )
        if progress_error is not None:
            _add_exception_note_safely(
                original_error,
                "Environment release progress publication failed after cleanup settlement: "
                f"{type(progress_error).__name__}.",
            )
            fatal_signal = binding_finalize_fatal_signal(progress_error)
            if fatal_signal is not None:
                raise fatal_signal from original_error
            if binding_finalize_explicit_cancellation(progress_error) is not None:
                raise progress_error from original_error
        return payload

    def _new_allocation_binding_cleanup(
        self,
        *,
        session: Session,
        factory: EnvironmentFactory,
        release: Callable[[EnvironmentFactoryReleaseAction], Awaitable[None]] | None,
        request: EnvironmentFactoryRequest,
        receipt: EnvironmentAllocationReceipt,
    ) -> Callable[[], Awaitable[None]]:
        """Keep CREATE authority with its live owner until binding adopts it."""
        record: EnvironmentAllocationRecord | None = None
        release_task: asyncio.Task[None] | None = None
        release_settled = False

        async def cleanup() -> None:
            nonlocal record, release_task, release_settled
            if release is not None and not release_settled:
                if release_task is None:

                    async def detach() -> None:
                        await release(EnvironmentFactoryReleaseAction.PRESERVE)

                    release_task = asyncio.create_task(detach())
                # A host-only handoff cannot stand in for the whole discard.
                # Retain this continuation until every detach owner settles.
                await _settle_environment_factory_release(release_task)
                release_settled = True
            if record is None:
                record = await self._allocation_coordinator.reclaim_rejected_binding_publication(
                    session=session, receipt=receipt
                )
            current = await self._allocation_coordinator.load_record(
                session_id=session.id, environment_name=request.environment_name
            )
            if (
                current is None
                or current.intent != receipt.intent
                or current.reconnect_metadata != receipt.reconnect_metadata
                or current.state
                not in {
                    EnvironmentAllocationState.REAPING,
                    EnvironmentAllocationState.REAPED,
                }
            ):
                raise RuntimeError("Rejected binding cleanup lost its exact allocation.")
            if current.state is EnvironmentAllocationState.REAPED:
                return
            allocation = self._allocation_coordinator.context(
                session_id=session.id,
                inherited_owner_session_id=None,
                environment_name=request.environment_name,
                scope=receipt.intent.scope,
                existing=current,
            )
            await factory.reap_allocation(request, allocation)
            current = await self._allocation_coordinator.load_record(
                session_id=session.id, environment_name=request.environment_name
            )
            if (
                current is None
                or current.intent != receipt.intent
                or current.reconnect_metadata != receipt.reconnect_metadata
                or current.state is not EnvironmentAllocationState.REAPED
            ):
                raise RuntimeError("Rejected binding allocation cleanup remains pending.")

        def start() -> asyncio.Task[None]:
            nonlocal release_task
            if release_task is not None and not release_settled:
                replacement = retry_environment_factory_cleanup_settlement_task(release_task)
                if replacement is not release_task:
                    release_task = replacement
                else:
                    for task in _environment_factory_release_retryable_handoffs(release_task):
                        retry_environment_factory_cleanup_settlement_task(task)
            task = asyncio.create_task(cleanup())
            register_environment_factory_cleanup_retry(task, start)
            return task

        async def settle() -> None:
            task = start()
            try:
                await asyncio.shield(task)
            except BaseException as exc:
                attach_environment_factory_cleanup_settlement_task(exc, task)
                raise

        return settle

    async def _release_unexposed_factory_environment(
        self,
        registered_environment: runtime_records.RegisteredEnvironment,
        *,
        error: BaseException,
        action: EnvironmentFactoryReleaseAction = EnvironmentFactoryReleaseAction.PRESERVE,
        session_id: str,
        operation_scope_id: str,
        agent_name: str | None,
        execution_profile: ExecutionProfileIdentity | None,
        events: list[Event],
        release_failed_binding_reservations: Callable[[], None] | None = None,
        rejected_binding_cleanup: Callable[[], Awaitable[None]] | None = None,
    ) -> tuple[runtime_records.RegisteredEnvironment, dict[str, Any] | None]:
        result = registered_environment.unclaimed_factory_result
        if result is None:
            return registered_environment, None
        if rejected_binding_cleanup is not None:
            action = EnvironmentFactoryReleaseAction.DISCARD

            async def release_and_reap(action: EnvironmentFactoryReleaseAction) -> None:
                await rejected_binding_cleanup()

            result = replace(result, release=release_and_reap)
            # A failed source reservation has no release callback of its own.
            # Still retain failed/timed-out reaping as a public drain owner.
            if release_failed_binding_reservations is None:

                def release_failed_binding_reservations() -> None:
                    pass

        # Existing allocations remain reconnectable. A fresh failed binding
        # instead revokes its exact receipt before provider-owned reaping.
        release_payload = await self._release_factory_result_with_progress(
            result,
            action=action,
            original_error=error,
            session_id=session_id,
            operation_scope_id=operation_scope_id,
            agent_name=agent_name,
            registered_environment=registered_environment,
            execution_profile=execution_profile,
            events=events,
            on_quiescent=(release_failed_binding_reservations),
        )
        _attach_environment_factory_release_payload(error, release_payload)
        return (
            replace(
                registered_environment,
                unclaimed_factory_result=None,
            ),
            release_payload,
        )

    async def _retire_rejected_unbound_allocation(
        self,
        *,
        session: Session,
        registered_environment: runtime_records.RegisteredEnvironment,
        error: BaseException,
    ) -> bool:
        """Retire exact reconnect authority only after destructive release succeeds."""

        result = registered_environment.unclaimed_factory_result
        if result is None:
            return False
        environment_name = registered_environment.spec.name
        expected_reconnect = copy_json_value(
            result.reconnect_metadata,
            "reconnect_metadata",
        )
        retired_marker = {
            "reason": "admission_refusal",
            "reconnect_metadata": expected_reconnect,
        }
        refused_allocation_fingerprint = _published_allocation_fingerprint(
            result, expected_reconnect
        )
        if refused_allocation_fingerprint is not None:
            retired_marker["allocation_fingerprint"] = refused_allocation_fingerprint

        authority_keys = (
            ENVIRONMENT_FACTORY_RECONNECT_CHECKPOINT_KEY,
            ENVIRONMENT_FACTORY_ALLOCATION_OWNER_CHECKPOINT_KEY,
            ENVIRONMENT_FACTORY_ALLOCATION_IDENTITY_CHECKPOINT_KEY,
            ENVIRONMENT_FACTORY_ALLOCATION_IDENTITY_BINDING_CHECKPOINT_KEY,
        )

        def authority_retired(checkpoint: dict[str, Any]) -> bool:
            for key in authority_keys:
                values = checkpoint.get(key, {})
                if type(values) is not dict:
                    raise ValueError(f"{key} checkpoint state must be an object.")
                if environment_name in values:
                    return False
            return True

        def retire(
            current_session: Session,
            checkpoint: dict[str, Any] | None,
        ) -> dict[str, Any]:
            if (
                current_session.instance_id != session.instance_id
                or current_session.run_epoch != session.run_epoch
            ):
                raise SessionRunFenced("Rejected environment cleanup lost its session generation.")
            copied = copy_durable_record(checkpoint or {}, "checkpoint")
            retired = copied.get(_RETIRED_ALLOCATION_DISPOSAL_KEY)
            if retired is None:
                retired = {}
            elif type(retired) is not dict:
                raise ValueError("Retired allocation disposal state must be an object.")
            existing = retired.get(environment_name)
            if existing == retired_marker and authority_retired(copied):
                # The exact transform committed and only its acknowledgement was lost.
                return copied
            # A predecessor's tombstone may remain after a new CREATE, even when
            # the factory reuses reconnect metadata. Validate the live authority.
            reconnect, owner = _factory_reconnect_state_from_checkpoint(
                copied,
                environment_name=environment_name,
            )
            if owner != session.id or reconnect != expected_reconnect:
                raise RuntimeError("Rejected environment cleanup lost exact reconnect authority.")
            if (
                self._allocation_coordinator.record_from_checkpoint(
                    copied,
                    environment_name=environment_name,
                )
                is not None
                or self._allocation_coordinator.receipt_from_checkpoint(
                    copied,
                    environment_name=environment_name,
                )
                is not None
            ):
                raise RuntimeError(
                    "Rejected recoverable allocation requires provider-owned reaping."
                )
            retired[environment_name] = retired_marker
            copied[_RETIRED_ALLOCATION_DISPOSAL_KEY] = retired
            for key in authority_keys:
                values = copied.get(key, {})
                if type(values) is not dict:
                    raise ValueError(f"{key} checkpoint state must be an object.")
                values.pop(environment_name, None)
                if not values:
                    copied.pop(key, None)
            return copied

        async def retirement_committed() -> bool:
            checkpoint = await self._session_store.load_checkpoint(session.id)
            if checkpoint is None:
                return False
            retired = checkpoint.get(_RETIRED_ALLOCATION_DISPOSAL_KEY)
            return (
                type(retired) is dict
                and retired.get(environment_name) == retired_marker
                and authority_retired(checkpoint)
            )

        try:
            await self._session_store.transform_checkpoint(session.id, retire)
        except BaseException as cleanup_error:
            current_task = asyncio.current_task()
            caller_cancellation = (
                cleanup_error
                if isinstance(cleanup_error, asyncio.CancelledError)
                and current_task is not None
                and current_task.cancelling() > 0
                else None
            )
            outcome = await await_shielded_task_outcome(
                asyncio.create_task(retirement_committed()),
                cancellation=caller_cancellation,
            )
            cancellation = outcome.cancellation or outcome.subsequent_cancellation
            if outcome.error is not None:
                _add_exception_note_safely(
                    error,
                    "Rejected environment reconnect retirement acknowledgement "
                    f"could not be reconciled: {type(outcome.error).__name__}.",
                )
            elif outcome.result:
                if cancellation is None:
                    return True
            else:
                _add_exception_note_safely(
                    error,
                    "Rejected environment was released but its reconnect authority "
                    f"could not be retired: {type(cleanup_error).__name__}.",
                )
            restore_task_cancellation_requests(
                outcome.cancellation_requests_consumed,
                cancellation=cancellation,
            )
            fatal_signal = binding_finalize_fatal_signal(cleanup_error)
            if fatal_signal is not None:
                raise fatal_signal from error
            if cancellation is not None:
                raise cancellation from error
            if not isinstance(cleanup_error, Exception):
                raise
            return False
        return True

    async def bind(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment | None,
        started_event: Event | None,
        execution_profile: ExecutionProfileIdentity | None = None,
        invocation_context: InvocationContext | None = None,
        completion_recovery: _CompletionRecoveryAuthority | None = None,
        command_recovery: _CommandBindingRecoveryAuthority | None = None,
    ) -> EnvironmentBindingResult:
        if command_recovery is None and completion_recovery is None:
            command_recovery = await self._lost_bind(
                session, invocation_context, registered_environment
            )
        if command_recovery is not None:
            if completion_recovery is not None:
                raise RuntimeError("Binding recovery cannot combine distinct authorities.")
            await self._validate_command_binding_recovery(
                command_recovery, session=session, invocation_context=invocation_context
            )
        if completion_recovery is not None:
            await self._validate_completion_recovery(
                completion_recovery, session=session, invocation_context=invocation_context
            )
        result = await self.workspace_claims.during(
            self._bind_workspace,
            session=session,
            registered_agent=registered_agent,
            registered_environment=registered_environment,
            started_event=started_event,
            execution_profile=execution_profile,
            invocation_context=invocation_context,
            completion_recovery=completion_recovery,
            command_recovery=command_recovery,
        )
        if (
            result.error is None
            and result.registered_environment is not None
            and result.registered_environment.environment_exposure is not None
        ):
            if invocation_context is None or execution_profile is None:
                raise RuntimeError(
                    "Environment exposure reuse requires frozen invocation authority."
                )
            await refresh_and_require_environment_exposed(
                result.registered_environment,
                session=session,
                invocation_context=invocation_context,
                registered_agent=registered_agent,
                execution_profile=execution_profile,
                redactor=self._secret_redactor,
            )
            return result
        if result.error is None and result.registered_environment is not None:
            from cayu.workspaces.checkpoint_lifecycle import ensure_workspace_checkpoint

            try:
                await ensure_workspace_checkpoint(
                    self._session_store, session, result.registered_environment
                )
                candidate = result.registered_environment.execution_candidate
                if candidate is None:
                    raise RuntimeError(
                        "Environment binding completed without a selected execution candidate."
                    )
                await self._emit_transition(
                    session=session,
                    agent_name=registered_agent.spec.name,
                    registered_environment=result.registered_environment,
                    execution_profile=execution_profile,
                    phase=EnvironmentLifecycleTransitionPhase.BOUND,
                    outcome=EnvironmentLifecycleTransitionOutcome.COMPLETED,
                    candidate=candidate,
                    events=result.events,
                    ownership=(
                        "binding"
                        if result.registered_environment.environment.binding is not None
                        else "runtime"
                    ),
                )
                if completion_recovery is not None:
                    # Binding reconstructed only the recorded finalization owner.
                    # No execution exposure may escape this cleanup entrance.
                    exposed = result.registered_environment
                else:
                    exposed = await self._admit_and_expose_environment(
                        session=session,
                        registered_agent=registered_agent,
                        registered_environment=result.registered_environment,
                        execution_profile=execution_profile,
                        invocation_context=invocation_context,
                        events=result.events,
                    )
            except BaseException as exc:
                registered_environment = result.registered_environment
                cleanup_error: BaseException | None = None
                if registered_environment.bound_workspace is not None:
                    setup_owner = self._active_environment_setups.get(session.id)
                    if setup_owner is not None:
                        # Exposure advances cleanup ownership before publication.
                        # Return that exact registration even if publication fails.
                        registered_environment = setup_owner.registered_environment
                    # Final observation may have dispatched a probe after
                    # binding completed. Retain its owner even if exposure
                    # failed (and possibly without a factory).
                    settlement = combine_environment_factory_cleanup_settlement_tasks(
                        environment_factory_cleanup_settlement_tasks(exc),
                        task_name=f"cayu-pre-exposure-probe-settlement-{session.id}",
                        failure_message="Final admission probes failed to settle.",
                    )
                    if settlement is not None:
                        if setup_owner is None:
                            raise RuntimeError(
                                "Bound admission failure lost its cleanup owner."
                            ) from exc
                        setup_owner.admission_settlement_task = settlement
                elif registered_environment.unclaimed_factory_result is None:
                    # A static runner need not have a workspace binding or a
                    # factory result. Retain only the collector's authenticated
                    # settlement, not ownership of the caller's runner itself.
                    settlement = self._adopt_deferred_factory_cleanup(
                        session_id=session.id,
                        error=exc,
                        execution_profile=execution_profile,
                    )
                    if settlement is not None:
                        self._pending_environment_owner_admissions.add(session.id)
                if (
                    registered_environment.bound_workspace is None
                    and registered_environment.unclaimed_factory_result is not None
                ):
                    factory_result_owner = registered_environment
                    release_action = EnvironmentFactoryReleaseAction.PRESERVE
                    if (
                        isinstance(exc, Exception)
                        and registered_environment.environment.binding is None
                        # A recoverable process-external allocation always
                        # carries this exact lifecycle fingerprint. Its provider
                        # reaper, never generic result release, owns deletion.
                        and registered_environment.live_allocation_fingerprint is None
                    ):
                        release_action = EnvironmentFactoryReleaseAction.DISCARD
                    try:
                        (
                            registered_environment,
                            release_payload,
                        ) = await self._release_unexposed_factory_environment(
                            registered_environment,
                            error=exc,
                            action=release_action,
                            session_id=session.id,
                            operation_scope_id=(
                                f"{session.instance_id}:{session.run_epoch}"
                                if invocation_context is None
                                else (
                                    f"{invocation_context.binding.interaction_id}:"
                                    f"{invocation_context.binding.run_epoch}"
                                )
                            ),
                            agent_name=registered_agent.spec.name,
                            execution_profile=execution_profile,
                            events=result.events,
                        )
                        if (
                            release_action is EnvironmentFactoryReleaseAction.DISCARD
                            and release_payload is not None
                            and release_payload.get("completed") is True
                        ):
                            await self._retire_rejected_unbound_allocation(
                                session=session,
                                registered_environment=factory_result_owner,
                                error=exc,
                            )
                    except BaseException as release_error:
                        cleanup_error = release_error
                    finally:
                        self._transfer_deferred_factory_cleanup(
                            session_id=session.id,
                            error=exc,
                        )
                        setup_owner = self._active_environment_setups.get(session.id)
                        if setup_owner is not None:
                            cleanup_control_signal = (
                                None
                                if cleanup_error is None
                                else binding_finalize_fatal_signal(cleanup_error)
                                or binding_finalize_explicit_cancellation(cleanup_error)
                            )
                            if isinstance(exc, Exception) and cleanup_control_signal is None:
                                # The ordinary-error return publishes the
                                # released environment to its caller, so move
                                # the private cleanup context to that same
                                # exact representation.
                                _advance_cleanup_environment(
                                    setup_owner,
                                    registered_environment,
                                )
                            # A control-signal unwind still holds the
                            # predecessor context. In both cases the tombstone,
                            # not the environment object's result field, proves
                            # that release already ran.
                            setup_owner.cleanup_started = True
                            setup_owner.prebind_release_tombstone = True
                if cleanup_error is not None:
                    cleanup_cancellation = binding_finalize_explicit_cancellation(cleanup_error)
                    if cleanup_cancellation is cleanup_error:
                        # Preserve the ordinary admission failure as the cause,
                        # while retaining the standard task-cancellation shape
                        # expected by asyncio callers.
                        raise cleanup_cancellation from exc
                    combined_error = BaseExceptionGroup(
                        "Environment admission and post-refusal cleanup both failed.",
                        [exc, cleanup_error],
                    )
                    fatal_signal = binding_finalize_fatal_signal(combined_error)
                    cancellation = binding_finalize_explicit_cancellation(combined_error)
                    if fatal_signal is not None or cancellation is not None:
                        raise combined_error from (fatal_signal or cancellation)
                    exc = combined_error
                fatal_signal = binding_finalize_fatal_signal(exc)
                if fatal_signal is not None or not isinstance(exc, Exception):
                    raise
                return EnvironmentBindingResult(
                    registered_environment=registered_environment,
                    events=result.events,
                    error=exc,
                )
            adopted = exposed
            if exposed.unclaimed_factory_result is not None:
                adopted = replace(exposed, unclaimed_factory_result=None)
                self._active_environment_setups.pop(session.id, None)
            elif exposed.preserve_factory_allocation:
                adopted = replace(exposed, preserve_factory_allocation=False)
                setup_owner = self._active_environment_setups.get(session.id)
                if setup_owner is not None:
                    _advance_cleanup_environment(setup_owner, adopted)
            result = EnvironmentBindingResult(
                registered_environment=adopted,
                events=result.events,
            )
        return result

    async def _bind_workspace(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment | None,
        started_event: Event | None,
        execution_profile: ExecutionProfileIdentity | None = None,
        invocation_context: InvocationContext | None = None,
        completion_recovery: _CompletionRecoveryAuthority | None = None,
        command_recovery: _CommandBindingRecoveryAuthority | None = None,
    ) -> EnvironmentBindingResult:
        if invocation_context is not None and (
            invocation_context.binding.session_id != session.id
            or registered_agent is not invocation_context.registered_agent
            or registered_environment is not invocation_context.registered_environment
            or execution_profile is not invocation_context.profile
        ):
            raise RuntimeError("Environment binding lost frozen invocation authority.")
        if registered_environment is None:
            if started_event is not None:
                raise AssertionError("Binding start event exists without an environment.")
            return EnvironmentBindingResult(registered_environment=None, events=[])
        try:
            await registered_environment.workspace_mutation_fence.wait_until_available()
        except Exception as exc:
            return EnvironmentBindingResult(
                registered_environment=registered_environment,
                events=[],
                error=exc,
            )
        fork_workspace_error = (
            None
            if completion_recovery is not None or command_recovery is not None
            else self.fork_workspaces.bind(session, registered_environment)
        )
        if fork_workspace_error is not None:
            return EnvironmentBindingResult(
                registered_environment=registered_environment, events=[], error=fork_workspace_error
            )
        if registered_environment.bound_workspace is not None:
            if started_event is not None:
                raise AssertionError("Binding start event exists for an already-bound workspace.")
            setup_owner = self._active_environment_setups.get(session.id)
            if setup_owner is not None:
                _advance_cleanup_environment(setup_owner, registered_environment)
            return EnvironmentBindingResult(
                registered_environment=registered_environment,
                events=[],
            )
        binding = registered_environment.environment.binding
        if binding is None:
            if started_event is not None:
                raise AssertionError("Binding start event exists without a workspace binding.")
            return EnvironmentBindingResult(
                registered_environment=registered_environment,
                events=[],
            )
        deferred_binding = isinstance(binding, DeferredWorkspaceBinding)
        if started_event is None and not deferred_binding:
            raise AssertionError("Registered workspace binding was not started.")
        if started_event is not None and deferred_binding:
            raise AssertionError("A deferred binding records its start at materialization.")

        environment_name = _environment_name(registered_environment)
        events: list[Event] = []
        progress_reporter = self._progress_reporter(
            operation=EnvironmentLifecycleOperation.BINDING,
            session_id=session.id,
            operation_scope_id=(
                f"{session.instance_id}:{session.run_epoch}"
                if invocation_context is None
                else (
                    f"{invocation_context.binding.interaction_id}:"
                    f"{invocation_context.binding.run_epoch}"
                )
            ),
            agent_name=registered_agent.spec.name,
            registered_environment=registered_environment,
            execution_profile=execution_profile,
            events=events,
        )
        phase_timer = EnvironmentPhaseTimer()
        base_payload = _binding_base_payload(
            registered_environment,
            session_id=session.id,
            public_authority_alias_codec=(self._session_store.public_authority_alias_codec),
            redactor=self._secret_redactor,
        )
        setup_owner = self._active_environment_setups.get(session.id)
        if setup_owner is None:
            setup_owner = _ActiveEnvironmentSetup(
                registered_environment=registered_environment,
                execution_profile=execution_profile,
                invocation_context=invocation_context,
            )
            self._active_environment_setups[session.id] = setup_owner
        else:
            _retain_cleanup_execution_profile(setup_owner, execution_profile)
            _retain_cleanup_invocation_context(setup_owner, invocation_context)
        self._release_pending_environment_owner_admission(session.id)
        release_failed_binding_reservations: Callable[[], None] | None = None
        returned_bound: BoundWorkspace | None = None
        bind_id = name_bind(f"bind_{uuid4().hex}")
        try:
            await _report_environment_lifecycle(
                progress_reporter,
                EnvironmentLifecyclePhase.OWNERSHIP_ADMISSION,
                EnvironmentLifecycleProgressStatus.STARTED,
            )
            await _report_environment_lifecycle(
                progress_reporter,
                EnvironmentLifecyclePhase.OWNERSHIP_ADMISSION,
                EnvironmentLifecycleProgressStatus.COMPLETED,
            )
            recovery_marker = None
            if command_recovery is not None:
                recovery_marker = await self._validate_command_binding_recovery(
                    command_recovery, session=session, invocation_context=invocation_context
                )
            elif completion_recovery is not None:
                await self._validate_completion_recovery(
                    completion_recovery, session=session, invocation_context=invocation_context
                )
                recovery_marker = json.loads(completion_recovery.marker_bytes)
            if recovery_marker is not None:
                bind_id = name_bind(completion_finalization.marker_bind_id(recovery_marker))
                bound = await _await_with_environment_lifecycle_reporter(
                    progress_reporter,
                    lambda: environment_operation_boundary.await_environment_operation(
                        lambda: asked_of_environment(
                            binding._recover_completion_finalization(
                                registered_environment.environment.workspace,
                                registered_environment.environment.runner,
                                session_id=session.id,
                                agent_name=registered_agent.spec.name,
                                environment_name=environment_name,
                                recovery_state=recovery_marker["binding_state"],
                            ),
                            completion_recovery,
                        ),
                        operation_name="Environment workspace completion recovery",
                        redactor=self._secret_redactor,
                    ),
                    phase_timer=phase_timer,
                )
            elif registered_environment.unclaimed_factory_result is not None:
                attempt = _EnvironmentLifecycleBindAttempt()
                try:
                    bound = await _await_with_environment_lifecycle_reporter(
                        progress_reporter,
                        lambda: environment_operation_boundary.await_environment_operation(
                            lambda: binding._bind_for_environment_lifecycle(
                                registered_environment.environment.workspace,
                                registered_environment.environment.runner,
                                session_id=session.id,
                                agent_name=registered_agent.spec.name,
                                environment_name=environment_name,
                                _attempt=attempt,
                            ),
                            operation_name="Environment workspace binding",
                            redactor=self._secret_redactor,
                        ),
                        phase_timer=phase_timer,
                    )
                finally:
                    release_failed_binding_reservations = attempt.release_failed_reservations
                    setup_owner.release_failed_binding_reservations = (
                        release_failed_binding_reservations
                    )
            else:

                async def bind_registered_workspace() -> BoundWorkspace:
                    nonlocal returned_bound
                    # Retain the exact handle before the operation boundary can
                    # restore caller cancellation and discard its return value.
                    returned_bound = await binding.bind(
                        registered_environment.environment.workspace,
                        registered_environment.environment.runner,
                        session_id=session.id,
                        agent_name=registered_agent.spec.name,
                        environment_name=environment_name,
                    )
                    return returned_bound

                bound = await _await_with_environment_lifecycle_reporter(
                    progress_reporter,
                    lambda: environment_operation_boundary.await_environment_operation(
                        bind_registered_workspace,
                        operation_name="Environment workspace binding",
                        redactor=self._secret_redactor,
                    ),
                    phase_timer=phase_timer,
                )
        except BaseException as exc:
            if returned_bound is not None:
                bound_environment = copy_environment(registered_environment.environment)
                bound_environment.workspace = returned_bound.workspace
                bound_environment.runner = returned_bound.runner
                _advance_cleanup_environment(
                    setup_owner,
                    replace(
                        registered_environment,
                        environment=bound_environment,
                        bound_workspace=returned_bound,
                        bind_id=bind_id,
                        binding_payload=copy_json_value(base_payload, "binding_payload"),
                    ),
                )
            progress_failure: BaseException | None = None
            try:
                await _finish_environment_lifecycle(
                    progress_reporter,
                    status=EnvironmentLifecycleProgressStatus.FAILED,
                )
            except BaseException as progress_error:
                progress_failure = progress_error
                _add_exception_note_safely(
                    exc,
                    "Environment binding lifecycle failure publication also failed: "
                    f"{type(progress_error).__name__}.",
                )
            with _preserve_failure_progress_control(exc, progress_failure):
                cleanup_status = binding_cleanup_status(exc)
                retry_error: BaseException | None = None
                if cleanup_status is not None:
                    cleanup_status.retry_attempted = True
                    retry_operation = cleanup_status.retry
                    try:
                        await environment_operation_boundary.await_environment_operation(
                            retry_operation,
                            operation_name="Environment binding cleanup retry",
                            redactor=self._secret_redactor,
                        )
                    except asyncio.CancelledError as cleanup_exc:
                        cleanup_status.retry_error = cleanup_exc
                        retry_error = cleanup_exc
                    except BaseException as cleanup_exc:
                        cleanup_status.retry_error = cleanup_exc
                        retry_error = cleanup_exc
                    finally:
                        # The callback is binding-owned authority needed only for this
                        # retry. Do not leave it reachable from an exception that may
                        # cross the lifecycle boundary.
                        cleanup_status.retry = (
                            environment_operation_boundary.completed_environment_operation
                        )
                        del retry_operation
                ordinary_failure = isinstance(exc, Exception) or exception_tree_contains(
                    exc, Exception
                )
                fatal_signal = binding_finalize_fatal_signal(exc)
                if fatal_signal is not None and not ordinary_failure:
                    raise
                propagated_error: BaseException = exc
                if retry_error is not None:
                    propagated_error = BaseExceptionGroup(
                        "Binding and binding-owned cleanup both failed.",
                        [exc, retry_error],
                    )
                    if cleanup_status is not None:
                        attach_binding_cleanup_status(propagated_error, cleanup_status)
                try:
                    (
                        registered_environment,
                        _release_payload,
                    ) = await self._release_unexposed_factory_environment(
                        registered_environment,
                        error=exc,
                        session_id=session.id,
                        operation_scope_id=(
                            f"{session.instance_id}:{session.run_epoch}"
                            if invocation_context is None
                            else (
                                f"{invocation_context.binding.interaction_id}:"
                                f"{invocation_context.binding.run_epoch}"
                            )
                        ),
                        agent_name=registered_agent.spec.name,
                        execution_profile=execution_profile,
                        events=events,
                        release_failed_binding_reservations=(release_failed_binding_reservations),
                        rejected_binding_cleanup=(
                            None if setup_owner is None else setup_owner.rejected_binding_cleanup
                        ),
                    )
                finally:
                    self._transfer_deferred_factory_cleanup(
                        session_id=session.id,
                        error=exc,
                    )
                    completed_release = _environment_factory_release_payload(exc)
                    if (
                        completed_release is not None
                        and completed_release.get("completed") is True
                        and setup_owner is not None
                    ):
                        _advance_cleanup_environment(
                            setup_owner,
                            replace(
                                registered_environment,
                                unclaimed_factory_result=None,
                            ),
                        )
                        setup_owner.cleanup_started = True
                        setup_owner.prebind_release_tombstone = True
                    if (
                        session.id in self._deferred_factory_cleanup_tasks
                        and setup_owner is not None
                    ):
                        # Main retains this tombstone so terminalization cannot
                        # reuse its stale pre-bind factory result. The deferred
                        # task remains the mutation owner, while both records share
                        # one session identity for admission accounting.
                        _advance_cleanup_environment(
                            setup_owner,
                            replace(
                                registered_environment,
                                unclaimed_factory_result=None,
                            ),
                        )
                        setup_owner.cleanup_started = True
                        setup_owner.prebind_release_tombstone = True
                        self._active_environment_setups[session.id] = setup_owner
                # Retain a cleanup tombstone until the run finalizer executes. A
                # caller cancellation is terminalized after this method unwinds,
                # and that terminal path still holds its pre-bind environment
                # snapshot. Removing the owner here would make that stale snapshot
                # look authoritative and release the same factory result twice.
                # A successful static bind instead retains its exact bound owner
                # for terminal finalization, even when cancellation hid its result.
                setup_owner = self._active_environment_setups.get(session.id)
                if (
                    setup_owner is not None
                    and setup_owner.registered_environment.bound_workspace is None
                ):
                    _advance_cleanup_environment(setup_owner, registered_environment)
                    setup_owner.cleanup_started = True
                    setup_owner.prebind_release_tombstone = True
                if ordinary_failure:
                    failure_payload = {
                        **base_payload,
                        **exception_failure_payload(
                            exc,
                            redactor=self._secret_redactor,
                        ),
                        **_phase_timings_payload(phase_timer, include_unfinished=True),
                    }
                    try:
                        events.append(
                            await self._event_writer.emit(
                                _event_with_binding_generation_authority(
                                    event_with_execution_profile_authority(
                                        Event(
                                            type=EventType.ENVIRONMENT_BINDING_FAILED,
                                            session_id=session.id,
                                            agent_name=registered_agent.spec.name,
                                            environment_name=environment_name,
                                            payload=failure_payload,
                                        ),
                                        execution_profile,
                                    ),
                                )
                            )
                        )
                    except BaseException as publication_error:
                        publication_failure = BaseExceptionGroup(
                            "Binding failure publication also failed.",
                            [propagated_error, publication_error],
                        )
                        if cleanup_status is not None:
                            attach_binding_cleanup_status(publication_failure, cleanup_status)
                        raise publication_failure from (
                            fatal_signal or binding_finalize_cancellation(exc) or publication_error
                        )
                if fatal_signal is not None or not isinstance(exc, Exception):
                    if retry_error is not None:
                        raise propagated_error from (
                            fatal_signal or binding_finalize_cancellation(exc)
                        )
                    raise
                if retry_error is not None:
                    # The bind error itself was ordinary, so its failure is now
                    # recorded. A control signal raised by the binding-owned
                    # cleanup retry still belongs to the caller and must not be
                    # downgraded to an ordinary binding failure.
                    retry_fatal_signal = binding_finalize_fatal_signal(retry_error)
                    if retry_fatal_signal is not None:
                        raise propagated_error from retry_fatal_signal
                    if binding_finalize_explicit_cancellation(retry_error) is not None:
                        raise propagated_error from retry_error
                return EnvironmentBindingResult(
                    registered_environment=registered_environment,
                    events=events,
                    error=exc,
                )

        bound_environment = copy_environment(registered_environment.environment)
        bound_environment.workspace = bound.workspace
        bound_environment.runner = bound.runner
        bound_registered_environment = runtime_records.RegisteredEnvironment(
            spec=registered_environment.spec,
            environment=bound_environment,
            factory_backed=registered_environment.factory_backed,
            factory_secret_resolution_scope=registered_environment.factory_secret_resolution_scope,
            runner_execution_profile_identity=(
                registered_environment.runner_execution_profile_identity
            ),
            factory_execution_profile_identity=(
                registered_environment.factory_execution_profile_identity
            ),
            bound_workspace=bound,
            binding_payload=copy_json_value(base_payload, "binding_payload"),
            execution_candidate=registered_environment.execution_candidate,
            execution_candidate_declared=registered_environment.execution_candidate_declared,
            execution_environment_authority=(
                registered_environment.execution_environment_authority
            ),
            retained_factory_result=(registered_environment.unclaimed_factory_result),
            preserve_factory_allocation=(
                registered_environment.unclaimed_factory_result is not None
            ),
            live_allocation_fingerprint=(registered_environment.live_allocation_fingerprint),
            allocation_generation=registered_environment.allocation_generation,
            registration_source=registered_environment.registration_source,
            registration_symbol=registered_environment.registration_symbol,
            binding_generation_id=registered_environment.binding_generation_id,
            bind_id=bind_id,
            workspace_mutation_fence=(registered_environment.workspace_mutation_fence),
        )
        # Binding owns the live handles from this point. Record that transfer
        # before publishing it so cancellation or an event-store failure cannot
        # leave cleanup using the stale pre-bound value.
        setup_owner.release_failed_binding_reservations = None
        _advance_cleanup_environment(setup_owner, bound_registered_environment)
        if command_recovery is not None:
            setup_owner.copy_back_claim.unsaved_bind = bound_registered_environment.bind_id
        elif completion_recovery is None:
            await record_bind(self, session, bound_registered_environment, execution_profile)
        await _report_environment_lifecycle(
            progress_reporter,
            EnvironmentLifecyclePhase.EXECUTION_READY_PUBLICATION,
            EnvironmentLifecycleProgressStatus.STARTED,
        )
        if not deferred_binding:
            events.append(
                await self._event_writer.emit(
                    _event_with_binding_generation_authority(
                        event_with_execution_profile_authority(
                            Event(
                                type=EventType.ENVIRONMENT_BINDING_COMPLETED,
                                session_id=session.id,
                                agent_name=registered_agent.spec.name,
                                environment_name=environment_name,
                                payload={
                                    **base_payload,
                                    **_bound_workspace_payload(
                                        bound,
                                        registered_environment=registered_environment,
                                        session_id=session.id,
                                        public_authority_alias_codec=(
                                            self._session_store.public_authority_alias_codec
                                        ),
                                    ),
                                    **_phase_timings_payload(phase_timer, include_unfinished=False),
                                },
                            ),
                            execution_profile,
                        )
                    )
                )
            )
        if isinstance(binding, DeferredWorkspaceBinding):
            events.append(
                await self._attach_deferred_materialization(
                    binding,
                    session=session,
                    registered_agent=registered_agent,
                    registered_environment=bound_registered_environment,
                    environment_name=environment_name,
                    binding_generation_id=base_payload["binding_generation_id"],
                    execution_profile=execution_profile,
                    session_start_events=events,
                    base_payload=base_payload,
                )
            )
        await _report_environment_lifecycle(
            progress_reporter,
            EnvironmentLifecyclePhase.EXECUTION_READY_PUBLICATION,
            EnvironmentLifecycleProgressStatus.COMPLETED,
        )
        await _finish_environment_lifecycle(
            progress_reporter,
            status=EnvironmentLifecycleProgressStatus.COMPLETED,
        )
        return EnvironmentBindingResult(
            registered_environment=bound_registered_environment,
            events=events,
        )

    async def _attach_deferred_materialization(
        self,
        binding: DeferredWorkspaceBinding,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment,
        environment_name: str | None,
        binding_generation_id: str,
        execution_profile: ExecutionProfileIdentity | None,
        session_start_events: list[Event],
        base_payload: dict[str, Any],
    ) -> Event:
        """Record that the runner is deferred, then own its materialization.

        Materialization events reach the live run stream through the triggering
        tool call's event sink, or through the session-start events when
        session-start admission needs live evidence. The runtime's own live
        admission runs on the created runner before copy-in.
        """

        agent_name = registered_agent.spec.name

        def event(event_type: EventType, payload: dict[str, Any]) -> Event:
            built = _event_with_binding_generation_authority(
                event_with_execution_profile_authority(
                    Event(
                        type=event_type,
                        session_id=session.id,
                        agent_name=agent_name,
                        environment_name=environment_name,
                        payload={
                            "environment_name": environment_name,
                            "binding_generation_id": binding_generation_id,
                            **payload,
                        },
                    ),
                    execution_profile,
                )
            )
            if built.payload.get("trigger_tool_call_id") is not None:
                # The tool round, not provider output, names the triggering call.
                built = event_with_runtime_payload_authority(built, "trigger_tool_call_id")
            return built

        event_types = {
            "started": EventType.ENVIRONMENT_MATERIALIZATION_STARTED,
            "completed": EventType.ENVIRONMENT_MATERIALIZATION_COMPLETED,
            "failed": EventType.ENVIRONMENT_MATERIALIZATION_FAILED,
        }

        def publish(persisted: Event) -> None:
            trigger = current_materialization_trigger()
            if trigger is not None and trigger.event_sink is not None:
                trigger.event_sink(persisted)
            else:
                session_start_events.append(persisted)

        def binding_event(
            event_type: EventType,
            bound: BoundWorkspace | None,
            phase_timings: object = None,
            error_type: object = None,
        ) -> Event:
            payload = copy_json_value(base_payload, "binding_payload")
            if type(error_type) is str and error_type:
                payload["error_type"] = error_type[:128]
            if bound is not None:
                payload.update(
                    _bound_workspace_payload(
                        bound,
                        registered_environment=registered_environment,
                        session_id=session.id,
                        public_authority_alias_codec=(
                            self._session_store.public_authority_alias_codec
                        ),
                    )
                )
            if isinstance(phase_timings, list) and phase_timings:
                payload["phase_timings"] = copy_json_value(phase_timings, "phase_timings")
            return _event_with_binding_generation_authority(
                event_with_execution_profile_authority(
                    Event(
                        type=event_type,
                        session_id=session.id,
                        agent_name=agent_name,
                        environment_name=environment_name,
                        payload=payload,
                    ),
                    execution_profile,
                )
            )

        async def observe(kind: str, payload: dict[str, Any], bound: BoundWorkspace | None) -> None:
            if kind == "bound":
                await record_bind(self, session, registered_environment, execution_profile)
                return
            if kind == "binding_failed":
                publish(
                    await self._event_writer.emit(
                        binding_event(
                            EventType.ENVIRONMENT_BINDING_FAILED,
                            None,
                            payload.get("phase_timings"),
                            payload.get("error_type"),
                        )
                    )
                )
                return
            if kind in {"binding_started", "binding_completed"}:
                # The same binding events an eager bind records, now that the
                # deferred binding really binds.
                publish(
                    await self._event_writer.emit(
                        binding_event(
                            EventType.ENVIRONMENT_BINDING_STARTED
                            if kind == "binding_started"
                            else EventType.ENVIRONMENT_BINDING_COMPLETED,
                            bound,
                            payload.get("phase_timings"),
                        )
                    )
                )
                return
            publish(await self._event_writer.emit(event(event_types[kind], payload)))

        async def admit(runner: Runner) -> None:
            await self._admit_materialized_runner(
                runner,
                session=session,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
                execution_profile=execution_profile,
                publish=publish,
            )

        binding.materialization.attach_observer(asked_of_session(observe))
        binding.materialization.attach_admission(asked_of_session(admit))
        return await self._event_writer.emit(event(EventType.ENVIRONMENT_DEFERRED, {}))

    async def _admit_materialized_runner(
        self,
        runner: Runner,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment,
        execution_profile: ExecutionProfileIdentity | None,
        publish: Callable[[Event], None],
    ) -> None:
        """Run the bind-time live admission check against a materialized runner."""

        candidate = registered_environment.execution_candidate
        if candidate is None:
            raise RuntimeError("Deferred materialization lost its selected execution candidate.")
        requirements = effective_execution_requirements(session, registered_agent)
        final: ExecutionAdmissionCandidate | None = None
        collected: ExecutionAdmissionCandidate | None = None
        if registered_environment.execution_candidate_declared:
            observer = runner.execution_admission_observer(requirements)
            collected = await environment_operation_boundary.await_environment_operation(
                observer.collect,
                operation_name="Deferred environment admission evidence collection",
                redactor=self._secret_redactor,
            )
            final = None if collected is None else _copy_execution_admission_candidate(collected)
        selected_authority = registered_environment.execution_environment_authority
        if not registered_environment.execution_candidate_declared:
            # Same rule as an eager bind: an undeclared candidate has no live
            # evidence to compare, so admission evaluates requirements alone.
            decision = evaluate_execution_admission(
                candidate=candidate,
                requirements=requirements,
                evidence=None,
                stage="pre_exposure",
            )
        elif final is None:
            decision = _structured_execution_refusal(
                candidate=candidate,
                requirements=requirements,
                evidence=None,
                code="missing_final_evidence" if collected is None else "malformed_evidence",
            )
        elif (
            selected_authority is not None
            and runner.execution_environment_authority() is not selected_authority
        ):
            decision = _structured_execution_refusal(
                candidate=candidate,
                requirements=requirements,
                evidence=final.evidence,
                code="environment_authority_mismatch",
            )
        else:
            decision = evaluate_execution_admission(
                candidate=candidate,
                requirements=requirements,
                evidence=final.evidence,
                stage="pre_exposure",
            )
        transitions: list[Event] = []
        await self._emit_transition(
            session=session,
            agent_name=registered_agent.spec.name,
            registered_environment=registered_environment,
            execution_profile=execution_profile,
            phase=EnvironmentLifecycleTransitionPhase.FINAL_EVIDENCE,
            outcome=EnvironmentLifecycleTransitionOutcome.OBSERVED,
            candidate=candidate,
            events=transitions,
            evidence=None if final is None else final.evidence,
        )
        await self._emit_transition(
            session=session,
            agent_name=registered_agent.spec.name,
            registered_environment=registered_environment,
            execution_profile=execution_profile,
            phase=EnvironmentLifecycleTransitionPhase.ADMISSION,
            outcome=(
                EnvironmentLifecycleTransitionOutcome.REFUSED
                if decision.status == "refused"
                else EnvironmentLifecycleTransitionOutcome.ADMITTED
            ),
            candidate=candidate,
            events=transitions,
            decision=decision,
        )
        for transition in transitions:
            publish(transition)
        if decision.status == "refused":
            raise ExecutionAdmissionError(decision)

        # Publication is asynchronous. Recheck the same observation without
        # refreshing its TTL before handing the runner back for copy-in and use.
        rechecked = evaluate_execution_admission(
            candidate=decision.candidate,
            requirements=decision.requirements,
            evidence=decision.evidence,
            stage="pre_exposure",
        )
        if rechecked.status == "refused":
            refused: list[Event] = []
            await self._emit_transition(
                session=session,
                agent_name=registered_agent.spec.name,
                registered_environment=registered_environment,
                execution_profile=execution_profile,
                phase=EnvironmentLifecycleTransitionPhase.ADMISSION,
                outcome=EnvironmentLifecycleTransitionOutcome.REFUSED,
                candidate=candidate,
                events=refused,
                decision=rechecked,
            )
            for transition in refused:
                publish(transition)
            raise ExecutionAdmissionError(rechecked)

    def sessions_with_environment_work(
        self, environment_name: str
    ) -> tuple[frozenset[str], frozenset[str]]:
        """Return sessions whose environment setup or cleanup this process still owns.

        The first set holds sessions known to use ``environment_name``. The
        second holds sessions with retained cleanup whose environment this
        owner does not record (deferred factory cleanups, run-fence releases
        and pending owner admissions); callers decide them from the session.
        """

        named = frozenset(
            session_id
            for session_id, owner in self._active_environment_setups.items()
            if owner.registered_environment.spec.name == environment_name
        )
        unattributed = frozenset(
            {
                *self._pending_environment_owner_admissions,
                *self._deferred_factory_cleanup_tasks,
                *(session_id for session_id, _ in self._deferred_run_fence_release_tasks),
            }
        ).difference(self._active_environment_setups)
        return named, unattributed

    def binds_source_workspace(self, workspace_id: str) -> bool:
        """Whether a session environment this process still owns is bound to ``workspace_id``.

        An owner retained for a finalize retry keeps its binding, and the retry
        copies back into that source workspace, so the source must outlive it.
        """

        return self.shared_allocations.binds_source_workspace(workspace_id) or any(
            (bound := owner.registered_environment.bound_workspace) is not None
            and bound.source_workspace is not None
            and bound.source_workspace.id == workspace_id
            for owner in self._active_environment_setups.values()
        )

    def _settling_retained_work(self) -> tuple[asyncio.Future[Any], ...]:
        """Retained work that settles by itself; a drain waits without cancelling it."""

        return (
            *self._retained_environment_ends.settling(),
            *self._leftover_teardown.settling(),
            *(
                task
                for task, _retired in self._environment_handoff_restores.values()
                if not task.done()
            ),
        )

    async def drain_retained_cleanups(self, *, timeout_s: float = 10.0) -> bool:
        """Settle retained cleanup owners without cancelling dispatched work."""

        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be a finite positive number.")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + float(timeout_s)
        # An explicit drain is the operator recovery boundary for a cleanup
        # that stopped automatic retries after a permanent or ambiguous
        # provider failure. Retry each authenticated owner once; a later drain
        # call may request another attempt without creating a busy loop.
        attempted_factory_recoveries: set[str] = set()
        saves = WorkspaceSaveRetries(self._active_environment_setups.values())
        while True:
            self._harvest_deferred_factory_cleanups()
            self._retry_failed_deferred_factory_cleanups(
                attempted_sessions=attempted_factory_recoveries,
            )
            self.retire_settled_environment_handoff_restores()
            retained = tuple(
                owner
                for owner in self._active_environment_setups.values()
                if owner.cleanup_ready_for_retry
            )
            settling = self._settling_retained_work()
            if (
                not retained
                and not self._deferred_factory_cleanup_tasks
                and not self._deferred_run_fence_release_tasks
                and not settling
            ):
                return True
            remaining = deadline - loop.time()
            if remaining <= 0:
                return False
            if not retained and settling:
                await asyncio.wait(settling, timeout=remaining)
                continue
            if (
                not retained
                and not self._deferred_factory_cleanup_tasks
                and self._environment_handoff_restores
            ):
                # Only failed handoff restores remain. They settle once their
                # owner lets the handoff go (a parked-allocation discard), not
                # by waiting here, so report the cleanup as still retained.
                return False
            # A retained mutation fence is part of the cleanup owner's
            # authority. Explicit operator drain is therefore also a valid
            # positive-settlement entrance; polling guarded finalization alone
            # cannot start the runner-owned probe.
            seen_fences: set[int] = set()
            fence_unavailable = False
            for owner in retained:
                fence = owner.registered_environment.workspace_mutation_fence
                fence_identity = id(fence)
                if fence_identity in seen_fences:
                    continue
                seen_fences.add(fence_identity)
                remaining = deadline - loop.time()
                if remaining <= 0:
                    return False
                try:
                    async with asyncio.timeout(remaining):
                        await fence.wait_until_available()
                except WorkspaceMutationSettlementError:
                    fence_unavailable = True
                except TimeoutError:
                    return False
            try:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    return False
                async with asyncio.timeout(remaining):
                    await self._settle_retained_environment_cleanups(saves)
            except TimeoutError:
                # The timeout callback can win the scheduling race after the
                # exact owners have retired but before this coroutine returns.
                # Re-read authoritative state rather than reporting a stale
                # timeout for cleanup that has already converged.
                return (
                    not any(
                        owner.cleanup_ready_for_retry
                        for owner in self._active_environment_setups.values()
                    )
                    and not self._deferred_factory_cleanup_tasks
                    and not self._deferred_run_fence_release_tasks
                    and not self._settling_retained_work()
                )
            if (
                not any(
                    owner.cleanup_ready_for_retry
                    for owner in self._active_environment_setups.values()
                )
                and not self._deferred_factory_cleanup_tasks
                and not self._deferred_run_fence_release_tasks
            ):
                continue
            if fence_unavailable:
                return False
            if (
                not any(
                    owner.cleanup_ready_for_retry
                    for owner in self._active_environment_setups.values()
                )
                and self._deferred_factory_cleanup_tasks
                and all(task.done() for task in self._deferred_factory_cleanup_tasks.values())
            ):
                # Every explicit recovery attempt in this drain call reached a
                # terminal failure. Retain ownership and return control so an
                # operator can correct provider state before retrying.
                return False
            if (
                not any(
                    owner.cleanup_ready_for_retry
                    for owner in self._active_environment_setups.values()
                )
                and not self._deferred_factory_cleanup_tasks
                and self._deferred_run_fence_release_tasks
                and all(task.done() for task in self._deferred_run_fence_release_tasks.values())
                and any(
                    task.cancelled() or task.exception() is not None
                    for task in self._deferred_run_fence_release_tasks.values()
                )
            ):
                # Cleanup is quiescent, but the durable fence could not be
                # advanced. Worker-startup recovery remains the safe retry
                # boundary; an explicit drain must not report success.
                return False
            owners = self._active_environment_setups
            if (
                saves.only_failed_remain(owners.values())
                and not self._deferred_factory_cleanup_tasks
                and all(key[0] in owners for key in self._deferred_run_fence_release_tasks)
                and not self._settling_retained_work()
            ):
                # Only workspaces this drain already failed to save again remain.
                # A later drain or startup recovery retries; shutdown need not wait.
                return False
            # Retry unavailable cleanup without turning the explicit drain path
            # into a busy loop. In-flight mutation tasks remain singly owned.
            await asyncio.sleep(min(0.05, max(0.0, deadline - loop.time())))

    async def finalize_terminal_event(
        self,
        *,
        event: Event,
        session: Session,
        registered_environment: runtime_records.RegisteredEnvironment | None,
        execution_profile: ExecutionProfileIdentity | None = None,
        invocation_context: InvocationContext | None = None,
    ) -> EnvironmentBindingFinalizeResult:
        if invocation_context is not None:
            if invocation_context.binding.session_id != session.id:
                raise ValueError("Terminal cleanup context belongs to another session.")
            if registered_environment is not invocation_context.registered_environment:
                raise RuntimeError(
                    "Terminal cleanup substituted the frozen registered environment."
                )
            if (
                execution_profile is not None
                and execution_profile is not invocation_context.profile
            ):
                raise RuntimeError("Terminal cleanup substituted its execution profile.")
            execution_profile = invocation_context.profile
        setup_owner = own_setup(self._active_environment_setups, session.id, invocation_context)
        if setup_owner is not None:
            _retain_cleanup_execution_profile(setup_owner, execution_profile)
            _retain_cleanup_invocation_context(setup_owner, invocation_context)
        if session.id in self._deferred_factory_cleanup_tasks:
            self._retain_deferred_factory_cleanup_execution_profile(
                session.id,
                execution_profile,
            )
        owns_cleanup = setup_owner is not None and not setup_owner.cleanup_started
        owns_prebind_tombstone = setup_owner is not None and setup_owner.prebind_release_tombstone
        try:
            try:
                finalized = await self._finalize_terminal_event_once(
                    event=event,
                    session=session,
                    registered_environment=registered_environment,
                    execution_profile=execution_profile,
                    invocation_context=invocation_context,
                )
                if owns_cleanup and not still_to_be_tried(setup_owner):
                    await settle_unsaved_bind(self, session.id, setup_owner)
                return finalized
            finally:
                # Diagnostics can be interrupted after the session detached.
                # End its scope even then; remaining attachments defer release.
                await self._end_shared_allocation_owner(session, event)
        except BaseException as exc:
            if owns_cleanup and setup_owner is not None and setup_owner.cleanup_started:
                setup_owner.cleanup_error = exc
                if (
                    not setup_owner.cleanup_release_safe
                    and setup_owner.pending_finalize_failure_event is None
                    and setup_owner.cleanup_retry_outcome is not None
                ):
                    # Bare fatal control-flow signals bypass ordinary failure
                    # publication. Keep the exact handle and let a later
                    # bounded sweep retry finalization to a positive terminal
                    # boundary instead of retaining it forever.
                    setup_owner.cleanup_requires_finalize_retry = True
            raise
        finally:
            # `cleanup_started` is a claim, not proof of quiescence. Only the
            # call that observed and claimed the unstarted owner may publish
            # completion; a concurrent duplicate terminalizer must not make an
            # abort release binding ownership while the first call is awaiting.
            if owns_cleanup and setup_owner is not None:
                setup_owner.cleanup_finished = True
            if (
                owns_prebind_tombstone
                and setup_owner is not None
                and self._active_environment_setups.get(session.id) is setup_owner
            ):
                del self._active_environment_setups[session.id]
            self.fork_workspaces.unbind(session.id)
            self._signal_environment_cleanup_state_changed(session.id)
            await self.workspace_claims.let_go(session.id, owner=setup_owner)

    async def _end_shared_allocation_owner(self, session: Session, event: Event) -> None:
        """Release the allocations this session's run owned as a shared scope's owner."""

        try:
            await self.shared_allocations.end_owner(
                session.id,
                outcome=_binding_outcome_for_terminal_event(event.type),
                run_epoch=session.run_epoch,
            )
        except Exception as error:
            # The allocation stays retained for a retry; the session's own
            # terminal outcome is unaffected.
            logger.warning(
                "Releasing shared environment allocations owned by session %s failed (%s).",
                session.id,
                type(error).__name__,
            )

    async def _finalize_terminal_event_once(
        self,
        *,
        event: Event,
        session: Session,
        registered_environment: runtime_records.RegisteredEnvironment | None,
        execution_profile: ExecutionProfileIdentity | None,
        invocation_context: InvocationContext | None = None,
    ) -> EnvironmentBindingFinalizeResult:
        if not await self._await_pre_exposure_admission_settlement(session.id):
            # Failure/interruption can be published while its exact bound
            # cleanup remains retained. No binding finalization or release may
            # precede positive admission-work settlement.
            return EnvironmentBindingFinalizeResult(event=event, events=[])
        if not await self._await_exposure_cleanup(session.id, registered_environment):
            return EnvironmentBindingFinalizeResult(event=event, events=[])
        setup_owner = own_setup(self._active_environment_setups, session.id, invocation_context)
        if execution_profile is None and setup_owner is not None:
            execution_profile = setup_owner.execution_profile
        if setup_owner is not None:
            if setup_owner.cleanup_started:
                stops = _binding_outcome_for_terminal_event(event.type) == "interrupted"
                finalize_error = setup_owner.cleanup_error
                if finalize_error is None:
                    if stops and setup_owner.cleanup_finished:
                        await clear_finished_copy_back(self, session.id, setup_owner)
                elif stops and copied_back_by_a_retry(setup_owner):
                    setup_owner.stop_cut_copy_back = True
                elif not cancelled_finalization_retained_for_retry(setup_owner):
                    if not stops or not failed_finalization_retained_for_retry(setup_owner):
                        raise finalize_error
                    # The copy-back failed before the stop won. It stays owed, and the
                    # stop says so instead of being lost to that failure.
                    terminal_payload = copy_json_value(event.payload, "payload")
                    terminal_payload["binding_finalize_error"] = _binding_finalize_error_payload(
                        finalize_error,
                        outcome=setup_owner.cleanup_retry_outcome or "interrupted",
                        redactor=self._secret_redactor,
                        registered_environment=setup_owner.registered_environment,
                    )
                    event = _copy_event_with_payload(event, terminal_payload)
                else:
                    setup_owner.stop_cut_copy_back = stops
                return EnvironmentBindingFinalizeResult(event=event, events=[])
            setup_owner.cleanup_started = True
            registered_environment = setup_owner.registered_environment
        events: list[Event] = []
        if (
            registered_environment is not None
            and registered_environment.unclaimed_factory_result is not None
        ):
            setup_error = RuntimeError(
                "Environment setup ended before the factory result was adopted."
            )
            try:
                (
                    registered_environment,
                    release_payload,
                ) = await self._release_unexposed_factory_environment(
                    registered_environment,
                    error=setup_error,
                    session_id=session.id,
                    operation_scope_id=(
                        f"{session.instance_id}:{session.run_epoch}"
                        if event.interaction_id is None
                        else f"{event.interaction_id}:{session.run_epoch}"
                    ),
                    agent_name=event.agent_name,
                    execution_profile=execution_profile,
                    events=events,
                    release_failed_binding_reservations=(
                        None
                        if setup_owner is None
                        else setup_owner.release_failed_binding_reservations
                    ),
                )
            finally:
                self._transfer_deferred_factory_cleanup(
                    session_id=session.id,
                    error=setup_error,
                )
            if release_payload is not None:
                terminal_payload = copy_json_value(event.payload, "payload")
                terminal_payload["environment_factory_release"] = release_payload
                event = _copy_event_with_payload(event, terminal_payload)
        if registered_environment is None or registered_environment.bound_workspace is None:
            return EnvironmentBindingFinalizeResult(event=event, events=events)
        binding = registered_environment.environment.binding
        if binding is None:
            return EnvironmentBindingFinalizeResult(event=event, events=events)
        bound_workspace = registered_environment.bound_workspace

        terminal_outcome = _binding_outcome_for_terminal_event(event.type)
        if (
            setup_owner is None
            and terminal_outcome == "interrupted"
            and await settle_swept_copy_back(self, session.id, registered_environment)
        ):
            return EnvironmentBindingFinalizeResult(event=event, events=events)
        turn = CompletedProducerTurn(self._session_store, event)
        preserve_factory_allocation = registered_environment.preserve_factory_allocation
        parked_factory_result = registered_environment.retained_factory_result
        park_for_egress_adoption = parks_for_egress_adoption(
            self, registered_environment, execution_profile
        )
        parking: EgressAllocationParking | None = None
        if park_for_egress_adoption:
            handler = self._egress_authority_adoption_handler
            fingerprint = registered_environment.live_allocation_fingerprint
            if parked_factory_result is None or handler is None or fingerprint is None:
                raise AssertionError("Egress parking lost its preflight authority.")
            parking = EgressAllocationParking(
                handler,
                session_id=session.id,
                environment_name=_environment_name(registered_environment),
                fingerprint=fingerprint,
                factory_result=parked_factory_result,
                max_parked_allocations=self._max_environment_lifecycle_owners,
            )
        outcome = (
            _PARKED_COMPLETED_OUTCOME
            if park_for_egress_adoption and terminal_outcome == "completed"
            else _EGRESS_AUTHORITY_PARKED_OUTCOME
            if park_for_egress_adoption
            else "interrupted"
            if preserve_factory_allocation
            else terminal_outcome
        )
        environment_name = _environment_name(registered_environment)
        finalize_metadata = {
            "event_type": str(event.type),
            "session_id": session.id,
        }
        if setup_owner is not None:
            setup_owner.cleanup_retry_outcome = outcome
            setup_owner.completed_turn = turn
            setup_owner.egress_parking = parking
            setup_owner.cleanup_retry_metadata = copy_json_value(
                finalize_metadata,
                "binding finalize metadata",
            )
        base_payload = {
            **_binding_base_payload(
                registered_environment,
                session_id=session.id,
                public_authority_alias_codec=(self._session_store.public_authority_alias_codec),
                redactor=self._secret_redactor,
            ),
            **_bound_workspace_payload(
                bound_workspace,
                registered_environment=registered_environment,
                session_id=session.id,
                public_authority_alias_codec=(self._session_store.public_authority_alias_codec),
            ),
            # The private parking outcome steers binding teardown, but the
            # durable event continues to describe the invocation's real
            # terminal result.  Parking is represented separately as the
            # allocation action.
            "outcome": terminal_outcome,
        }
        if park_for_egress_adoption or preserve_factory_allocation:
            action = "park" if park_for_egress_adoption else "preserve"
            base_payload["terminal_outcome"] = terminal_outcome
            base_payload["factory_allocation_action"] = action
        progress_reporter = self._progress_reporter(
            operation=EnvironmentLifecycleOperation.FINALIZATION,
            session_id=session.id,
            operation_scope_id=(
                f"{session.instance_id}:{session.run_epoch}"
                if event.interaction_id is None
                else f"{event.interaction_id}:{session.run_epoch}"
            ),
            agent_name=event.agent_name,
            registered_environment=registered_environment,
            execution_profile=execution_profile,
            events=events,
        )
        phase_timer = EnvironmentPhaseTimer()
        start_publication_error: BaseException | None = None
        try:
            events.append(
                await self._event_writer.emit(
                    _event_with_binding_generation_authority(
                        event_with_execution_profile_authority(
                            Event(
                                type=EventType.ENVIRONMENT_BINDING_FINALIZE_STARTED,
                                session_id=session.id,
                                agent_name=event.agent_name,
                                environment_name=environment_name,
                                payload=base_payload,
                            ),
                            execution_profile,
                        ),
                    )
                )
            )
        except BaseException as exc:
            start_publication_error = exc

        final_revision: WorkspaceRevisionObservation | None = None
        finalization_delta: dict[str, Any] | None = None
        terminal_marker: dict[str, Any] | None = None
        completes_stopped_turn = False
        finalization_succeeded = False
        try:
            if (
                terminal_outcome in ("failed", "interrupted")
                and execution_profile is not None
                and binding._completion_requires_successful_finalization(bound_workspace)
            ):
                existing_marker = (
                    completion_finalization.pending_completion_finalization_from_checkpoint(
                        await self._session_store.load_checkpoint(session.id)
                    )
                )
                if terminal_outcome == "interrupted" and stopped_turn.owes_completed_copy_back(
                    existing_marker, registered_environment
                ):
                    # A stop landed after the turn completed and before its copy-back
                    # began. This finalization does that copy-back, so it clears its marker.
                    terminal_marker = existing_marker
                    completes_stopped_turn = True
                elif (
                    (
                        (existing_marker is None and not had_marker(setup_owner))
                        # The transition to ``failed`` stored it. Recovery clears it itself.
                        or (
                            owes_failed_finalization(existing_marker, registered_environment)
                            and event.payload.get("completion_finalization_recovery") is not True
                        )
                    )
                    and not preserve_factory_allocation
                    and not park_for_egress_adoption
                    and marks_end(registered_environment, terminal_outcome)
                ):
                    # Failed/interrupted copy-back owns output just as completed copy-back
                    # does. Retain its original binding before effects. A marker that was
                    # stored for it before is gone because it was settled: don't owe it again.
                    terminal_marker = await self.checkpoint_completion_finalization(
                        session=session,
                        registered_environment=registered_environment,
                        execution_profile=execution_profile,
                        task_id=None,
                        outcome="failed" if terminal_outcome == "failed" else "interrupted",
                        turn_completed=await turn.resolve(),
                    )
            await _report_environment_lifecycle(
                progress_reporter,
                EnvironmentLifecyclePhase.FINAL_TARGET_OBSERVATION,
                EnvironmentLifecycleProgressStatus.STARTED,
                phase_timer=phase_timer,
            )
            final_revision = await environment_operation_boundary.await_environment_operation(
                lambda: _observe_final_workspace_revision(
                    registered_environment,
                    binding,
                    bound_workspace,
                    operation_registry=self._final_workspace_observation_operations,
                ),
                operation_name="Final workspace revision observation",
                redactor=self._secret_redactor,
            )
            await _report_environment_lifecycle(
                progress_reporter,
                EnvironmentLifecyclePhase.FINAL_TARGET_OBSERVATION,
                EnvironmentLifecycleProgressStatus.COMPLETED,
                phase_timer=phase_timer,
            )
            finalization_delta = await _final_workspace_delta_payload(
                session_store=self._session_store,
                session_id=session.id,
                binding_generation_id=registered_environment.binding_generation_id,
                final_observation=final_revision,
            )

            async def finalize_binding() -> WorkspaceSnapshot | None:
                nonlocal finalization_succeeded
                final_snapshot_value = await self._finalize_binding_with_disposal_checkpoint(
                    registered_environment,
                    binding,
                    bound_workspace,
                    outcome=outcome,
                    metadata=finalize_metadata,
                    turn=turn,
                )
                # Retain settlement before the operation boundary can restore
                # caller cancellation and discard the successful return value.
                finalization_succeeded = True
                if setup_owner is not None:
                    setup_owner.cleanup_release_safe = True
                    setup_owner.cleanup_requires_finalize_retry = False
                    # A lost clear acknowledgement must retry the clear, not finalize
                    # an already disposed binding a second time.
                    if not setup_owner.copy_back_claim.settled:
                        setup_owner.pending_completion_marker_clear = terminal_marker
                return copy_workspace_snapshot(final_snapshot_value)

            (
                final_snapshot,
                parking_cancellation,
                parking_cancellation_requests,
            ) = await _await_with_environment_lifecycle_reporter(
                progress_reporter,
                lambda: environment_operation_boundary.await_environment_operation(
                    lambda: finalize_allocation(parking, finalize_binding),
                    operation_name="Environment binding finalization",
                    redactor=self._secret_redactor,
                ),
                phase_timer=phase_timer,
            )
        except (BaseExceptionGroup, Exception, asyncio.CancelledError) as exc:
            progress_failure: BaseException | None = None
            try:
                await _finish_environment_lifecycle(
                    progress_reporter,
                    status=EnvironmentLifecycleProgressStatus.FAILED,
                )
            except BaseException as progress_error:
                progress_failure = progress_error
                _add_exception_note_safely(
                    exc,
                    "Environment finalization lifecycle failure publication also failed: "
                    f"{type(progress_error).__name__}.",
                )
            if start_publication_error is not None:
                exc = BaseExceptionGroup(
                    "Binding finalization and start-event publication failed.",
                    [start_publication_error, exc],
                )
            with _preserve_failure_progress_control(exc, progress_failure):
                if setup_owner is not None:
                    setup_owner.cleanup_error = exc
                finalize_error_payload = _binding_finalize_error_payload(
                    exc,
                    outcome=terminal_outcome,
                    redactor=self._secret_redactor,
                    registered_environment=registered_environment,
                )
                final_revision_payload = (
                    None
                    if final_revision is None
                    else _final_workspace_revision_payload(
                        final_revision,
                        registered_environment=registered_environment,
                        session_id=session.id,
                        redactor=self._secret_redactor,
                        public_authority_alias_codec=(
                            self._session_store.public_authority_alias_codec
                        ),
                        finalization_delta=finalization_delta,
                    )
                )
                error_payload = {
                    **base_payload,
                    **finalize_error_payload,
                    **turn.saved_payload(),
                    **_phase_timings_payload(phase_timer, include_unfinished=True),
                }
                if final_revision_payload is not None:
                    error_payload["final_revision"] = final_revision_payload
                pending_failure_event = _event_with_binding_generation_authority(
                    event_with_execution_profile_authority(
                        Event(
                            type=EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED,
                            session_id=session.id,
                            agent_name=event.agent_name,
                            environment_name=environment_name,
                            payload=error_payload,
                        ),
                        execution_profile,
                    ),
                )
                if setup_owner is not None:
                    # Retain the stable event identity until persistence or
                    # reconciliation positively proves the failure durable. A
                    # retry must not create a second diagnostic for the same
                    # failed finalization attempt.
                    setup_owner.pending_finalize_failure_event = pending_failure_event
                try:
                    persistence = await _persist_binding_finalize_failure_event(
                        self._event_writer,
                        pending_failure_event,
                    )
                    failure_event = persistence.event
                    persist_cancellation = persistence.cancellation
                except BaseException as diagnostic_error:
                    attach_binding_finalize_safe_payload(exc, finalize_error_payload)
                    diagnostic = exception_diagnostic(
                        diagnostic_error,
                        empty_message="binding finalization failure publication failed",
                        nonportable_message=(
                            "Binding finalization failure publication failed with a "
                            "non-portable diagnostic."
                        ),
                        redactor=self._secret_redactor,
                    )
                    _add_exception_note_safely(
                        exc,
                        "Binding finalization durable failure publication also failed: "
                        f"{diagnostic.error_type}: {diagnostic.message}.",
                    )
                    fatal_signal = binding_finalize_fatal_signal(diagnostic_error)
                    if fatal_signal is not None:
                        raise fatal_signal from diagnostic_error
                    cancellation = (
                        diagnostic_error
                        if isinstance(diagnostic_error, asyncio.CancelledError)
                        else binding_finalize_explicit_cancellation(diagnostic_error)
                    )
                    if cancellation is not None:
                        aggregate = append_binding_finalize_cancellation(exc, cancellation)
                        aggregate.add_note(
                            "Binding finalization durable failure publication also failed."
                        )
                        raise aggregate from diagnostic_error
                    raise exc from diagnostic_error
                if setup_owner is not None:
                    setup_owner.cleanup_release_safe = True
                    setup_owner.pending_finalize_failure_event = None
                    if (
                        not finalization_succeeded
                        and binding._completion_requires_successful_finalization(bound_workspace)
                    ):
                        # The target may hold the only copy of successful tool
                        # mutations. Keep its exact owner for a later bounded retry
                        # after the failure evidence is durable.
                        setup_owner.cleanup_requires_finalize_retry = True
                        setup_owner.cleanup_settlement_deferred = True
                if persist_cancellation is not None:
                    aggregate = append_binding_finalize_cancellation(
                        exc,
                        persist_cancellation,
                    )
                    if persistence.cancellation_requests_consumed:
                        retain_workspace_observation_pending_cancellation_requests(
                            aggregate,
                            persistence.cancellation_requests_consumed,
                        )
                    restore_workspace_observation_cancellation_requests(
                        persistence.cancellation_requests_consumed
                    )
                    raise aggregate from persist_cancellation
                try:
                    fanout_task = asyncio.create_task(
                        self._event_writer.fan_out_persisted([failure_event])
                    )
                    failure_event = (await asyncio.shield(fanout_task))[0]
                except asyncio.CancelledError as cancellation:
                    attach_binding_finalize_safe_payload(exc, finalize_error_payload)
                    raise append_binding_finalize_cancellation(exc, cancellation) from cancellation
                except BaseException as diagnostic_error:
                    attach_binding_finalize_safe_payload(exc, finalize_error_payload)
                    diagnostic = exception_diagnostic(
                        diagnostic_error,
                        empty_message="binding finalization diagnostic fan-out failed",
                        nonportable_message=(
                            "Binding finalization diagnostic fan-out failed with a "
                            "non-portable diagnostic."
                        ),
                        redactor=self._secret_redactor,
                    )
                    _add_exception_note_safely(
                        exc,
                        "Binding finalization diagnostic fan-out failed: "
                        f"{diagnostic.error_type}: {diagnostic.message}.",
                    )
                    fatal_signal = binding_finalize_fatal_signal(diagnostic_error)
                    if fatal_signal is not None:
                        raise fatal_signal from diagnostic_error
                    cancellation = binding_finalize_explicit_cancellation(diagnostic_error)
                    if cancellation is not None:
                        aggregate = append_binding_finalize_cancellation(exc, cancellation)
                        aggregate.add_note(
                            "Binding finalization durable failure publication also failed."
                        )
                        raise aggregate from diagnostic_error
                    raise exc from diagnostic_error
                events.append(failure_event)
                release_deferred = bool(
                    setup_owner is not None
                    and (
                        setup_owner.cleanup_requires_finalize_retry
                        or setup_owner.pending_completion_marker_clear is not None
                        or setup_owner.cleanup_settlement_deferred
                    )
                )
                try:
                    await self._emit_release_transition(
                        session_id=session.id,
                        agent_name=event.agent_name,
                        registered_environment=registered_environment,
                        execution_profile=execution_profile,
                        events=events,
                        action=(
                            EnvironmentFactoryReleaseAction.PRESERVE
                            if preserve_factory_allocation
                            else EnvironmentFactoryReleaseAction.DISCARD
                        ),
                        outcome=(
                            EnvironmentLifecycleTransitionOutcome.DEFERRED
                            if release_deferred
                            else EnvironmentLifecycleTransitionOutcome.FAILED
                        ),
                        retained=release_deferred,
                        ownership="binding",
                    )
                except BaseException as release_publication_error:
                    _add_exception_note_safely(
                        exc,
                        "Environment release transition publication also failed: "
                        f"{type(release_publication_error).__name__}.",
                    )
                    fatal_signal = binding_finalize_fatal_signal(release_publication_error)
                    if fatal_signal is not None:
                        raise fatal_signal from exc
                    cancellation = (
                        release_publication_error
                        if isinstance(release_publication_error, asyncio.CancelledError)
                        else binding_finalize_explicit_cancellation(release_publication_error)
                    )
                    if cancellation is not None:
                        attach_binding_finalize_safe_payload(
                            cancellation,
                            finalize_error_payload,
                        )
                        _add_exception_note_safely(
                            cancellation,
                            "Environment release transition publication was cancelled "
                            "after binding finalization failed.",
                        )
                        # Keep caller cancellation as the propagated signal so the
                        # task remains cancelled, while retaining the authoritative
                        # finalization failure as its exact cause.
                        raise cancellation from exc
                if not isinstance(exc, Exception):
                    raise
                terminal_payload = copy_json_value(event.payload, "payload")
                terminal_payload["binding_finalize_error"] = finalize_error_payload
                if final_revision_payload is not None:
                    terminal_payload["final_revision"] = final_revision_payload
                return EnvironmentBindingFinalizeResult(
                    event=copy_event(event).model_copy(
                        update={"payload": terminal_payload},
                        deep=True,
                    ),
                    events=events,
                )

        progress_publication_error: BaseException | None = None
        try:
            # Finalization has settled; progress publication must not rearm binding effects.
            await _finish_environment_lifecycle(
                progress_reporter,
                status=EnvironmentLifecycleProgressStatus.COMPLETED,
            )
        except BaseException as exc:
            progress_publication_error = exc
        completion_publication_error: BaseException | None = None
        try:
            retained_allocation = park_for_egress_adoption or preserve_factory_allocation
            await self._emit_release_transition(
                session_id=session.id,
                agent_name=event.agent_name,
                registered_environment=registered_environment,
                execution_profile=execution_profile,
                events=events,
                action=(
                    EnvironmentFactoryReleaseAction.PRESERVE
                    if retained_allocation
                    else EnvironmentFactoryReleaseAction.DISCARD
                ),
                outcome=(
                    EnvironmentLifecycleTransitionOutcome.DEFERRED
                    if retained_allocation
                    else EnvironmentLifecycleTransitionOutcome.RELEASED
                ),
                retained=retained_allocation,
                ownership="binding",
            )
            events.append(
                await self._event_writer.emit(
                    _event_with_binding_generation_authority(
                        event_with_execution_profile_authority(
                            Event(
                                type=EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED,
                                session_id=session.id,
                                agent_name=event.agent_name,
                                environment_name=environment_name,
                                payload={
                                    **base_payload,
                                    **turn.saved_payload(),
                                    **(
                                        {
                                            "outcome": "completed",
                                            "terminal_outcome": terminal_outcome,
                                        }
                                        if completes_stopped_turn
                                        else {}
                                    ),
                                    "final_snapshot": _final_workspace_snapshot_payload(
                                        final_snapshot,
                                        registered_environment=registered_environment,
                                    ),
                                    "source_publication_receipt": (
                                        _source_publication_receipt_payload(
                                            final_snapshot,
                                            binding=binding,
                                            destination_workspace_id=base_payload.get(
                                                "source_workspace_id"
                                            ),
                                            workload_workspace_id=base_payload.get(
                                                "bound_workspace_id"
                                            ),
                                            expected_destination_workspace_id=(
                                                _workspace_object_id(
                                                    bound_workspace.source_workspace
                                                )
                                            ),
                                            expected_workload_workspace_id=(
                                                _workspace_object_id(bound_workspace.workspace)
                                            ),
                                        )
                                    ),
                                    "final_git_receipt": _final_git_receipt_payload(
                                        final_snapshot,
                                        registered_environment=registered_environment,
                                        binding=binding,
                                        destination_workspace_id=base_payload.get(
                                            "source_workspace_id"
                                        ),
                                        workload_workspace_id=base_payload.get(
                                            "bound_workspace_id"
                                        ),
                                        expected_destination_workspace_id=(
                                            _workspace_object_id(bound_workspace.source_workspace)
                                        ),
                                        expected_workload_workspace_id=(
                                            _workspace_object_id(bound_workspace.workspace)
                                        ),
                                    ),
                                    "final_revision": _final_workspace_revision_payload(
                                        final_revision,
                                        registered_environment=registered_environment,
                                        session_id=session.id,
                                        redactor=self._secret_redactor,
                                        public_authority_alias_codec=(
                                            self._session_store.public_authority_alias_codec
                                        ),
                                        finalization_delta=finalization_delta,
                                    ),
                                    **_phase_timings_payload(phase_timer, include_unfinished=False),
                                },
                            ),
                            execution_profile,
                        )
                    )
                )
            )
        except BaseException as exc:
            completion_publication_error = exc
        publication_failures = tuple(
            (phase, error)
            for phase, error in (
                ("finalize_started_event", start_publication_error),
                ("finalize_completed_progress", progress_publication_error),
                ("finalize_completed_event", completion_publication_error),
            )
            if error is not None
        )
        if publication_failures:
            terminal_payload = copy_json_value(event.payload, "payload")
            terminal_payload["binding_finalize_publication_error"] = (
                _binding_finalize_publication_failure_payload(
                    publication_failures,
                    outcome=turn.saved_payload().get("outcome", terminal_outcome),
                    redactor=self._secret_redactor,
                )
            )
            terminal_payload["final_revision"] = _final_workspace_revision_payload(
                final_revision,
                registered_environment=registered_environment,
                session_id=session.id,
                redactor=self._secret_redactor,
                public_authority_alias_codec=(self._session_store.public_authority_alias_codec),
                finalization_delta=finalization_delta,
            )
            event = _copy_event_with_payload(event, terminal_payload)
        # Diagnostic publication cannot retain replay authority for settled effects.
        if terminal_marker is not None:
            await self.clear_completion_finalization(
                session_id=session.id, expected_marker=terminal_marker
            )
            if setup_owner is not None:
                setup_owner.pending_completion_marker_clear = None
        return EnvironmentBindingFinalizeResult(
            event=event,
            events=events,
            cancellation=parking_cancellation,
            cancellation_requests_consumed=parking_cancellation_requests,
        )

    async def abort_environment_setup(
        self,
        *,
        session_id: str,
        original_error: BaseException | None,
        only_if_finalized: bool = False,
        allow_deferred_settlement: bool = False,
        execution_profile: ExecutionProfileIdentity | None = None,
        invocation_context: InvocationContext | None = None,
    ) -> None:
        """Release a live setup when no terminal event can own its cleanup."""

        setup_owner = own_setup(self._active_environment_setups, session_id, invocation_context)
        if only_if_finalized and (setup_owner is None or not setup_owner.cleanup_finished):
            return
        if invocation_context is None and setup_owner is not None:
            invocation_context = setup_owner.invocation_context
        if invocation_context is not None:
            if invocation_context.binding.session_id != session_id:
                raise ValueError("Environment abort context belongs to another session.")
            if (
                execution_profile is not None
                and execution_profile is not invocation_context.profile
            ):
                raise RuntimeError("Environment abort substituted its execution profile.")
            execution_profile = invocation_context.profile
        operation_scope_id = (
            (f"{invocation_context.binding.interaction_id}:{invocation_context.binding.run_epoch}")
            if invocation_context is not None
            else (
                setup_owner.registered_environment.binding_generation_id
                if setup_owner is not None
                else session_id
            )
        )
        cleanup_progress: RuntimeEnvironmentLifecycleProgressReporter | None = None
        progress_start_error: BaseException | None = None
        cleanup_events: list[Event] = []
        cleanup_operation = EnvironmentLifecycleOperation.RETAINED_CLEANUP
        cleanup_phase = EnvironmentLifecyclePhase.RETAINED_CLEANUP
        if (
            setup_owner is not None
            and setup_owner.cleanup_started
            and setup_owner.cleanup_finished
            and setup_owner.cleanup_error is None
            and not setup_owner.cleanup_settlement_deferred
            and not setup_owner.cleanup_requires_finalize_retry
            and setup_owner.pending_completion_marker_clear is None
            and setup_owner.pending_finalize_failure_event is None
        ):
            cleanup_operation = EnvironmentLifecycleOperation.RELEASE
            cleanup_phase = EnvironmentLifecyclePhase.ENVIRONMENT_RELEASE
        if (
            setup_owner is not None
            and setup_owner.registered_environment.unclaimed_factory_result is None
        ):
            cleanup_progress = self._progress_reporter(
                operation=cleanup_operation,
                session_id=session_id,
                operation_scope_id=operation_scope_id,
                agent_name=(
                    None
                    if invocation_context is None
                    else invocation_context.registered_agent.spec.name
                ),
                registered_environment=setup_owner.registered_environment,
                execution_profile=execution_profile,
                events=cleanup_events,
            )
            try:
                await _report_environment_lifecycle(
                    cleanup_progress,
                    cleanup_phase,
                    EnvironmentLifecycleProgressStatus.STARTED,
                )
            except BaseException as exc:
                # Cleanup remains mandatory even when its diagnostic start
                # cannot be published. Surface that failure only after the
                # exact owner has reached a safe settlement boundary.
                progress_start_error = exc
                cleanup_progress = None
        try:
            try:
                await _await_with_environment_lifecycle_reporter(
                    cleanup_progress,
                    lambda: self._abort_environment_setup_once(
                        session_id=session_id,
                        operation_scope_id=operation_scope_id,
                        original_error=original_error,
                        allow_deferred_settlement=allow_deferred_settlement,
                        execution_profile=execution_profile,
                        invocation_context=invocation_context,
                    ),
                )
            except BaseException as exc:
                retained = self._has_retained_environment_cleanup(session_id)
                progress_failure = progress_start_error
                if cleanup_progress is not None:
                    try:
                        await _finish_environment_lifecycle(
                            cleanup_progress,
                            status=(
                                EnvironmentLifecycleProgressStatus.RETAINED
                                if retained
                                else EnvironmentLifecycleProgressStatus.FAILED
                            ),
                            phase=cleanup_phase,
                            retained_owner=retained,
                        )
                        if (
                            retained
                            and cleanup_operation is EnvironmentLifecycleOperation.RELEASE
                            and setup_owner is not None
                        ):
                            await self._record_retained_cleanup_owner(
                                session_id=session_id,
                                operation_scope_id=operation_scope_id,
                                agent_name=(
                                    None
                                    if invocation_context is None
                                    else invocation_context.registered_agent.spec.name
                                ),
                                registered_environment=setup_owner.registered_environment,
                                execution_profile=execution_profile,
                                events=cleanup_events,
                            )
                    except BaseException as progress_error:
                        progress_failure = progress_error
                        _add_exception_note_safely(
                            exc,
                            "Environment retained-cleanup lifecycle failure publication "
                            f"also failed: {type(progress_error).__name__}.",
                        )
                if progress_start_error is not None:
                    _add_exception_note_safely(
                        exc,
                        "Environment retained-cleanup lifecycle start publication failed: "
                        f"{type(progress_start_error).__name__}.",
                    )
                    # The start signal precedes cleanup. Keep that ordering
                    # so a new signal delivered by cleanup remains authoritative.
                    with _preserve_failure_progress_control(
                        original_error if original_error is not None else exc,
                        progress_start_error,
                    ):
                        raise
                with _preserve_failure_progress_control(exc, progress_failure):
                    raise
            retained = self._has_retained_environment_cleanup(session_id)
            if cleanup_progress is not None:
                await _finish_environment_lifecycle(
                    cleanup_progress,
                    status=(
                        EnvironmentLifecycleProgressStatus.RETAINED
                        if retained
                        else EnvironmentLifecycleProgressStatus.COMPLETED
                    ),
                    phase=cleanup_phase,
                    retained_owner=retained,
                )
                if (
                    retained
                    and cleanup_operation is EnvironmentLifecycleOperation.RELEASE
                    and setup_owner is not None
                ):
                    await self._record_retained_cleanup_owner(
                        session_id=session_id,
                        operation_scope_id=operation_scope_id,
                        agent_name=(
                            None
                            if invocation_context is None
                            else invocation_context.registered_agent.spec.name
                        ),
                        registered_environment=setup_owner.registered_environment,
                        execution_profile=execution_profile,
                        events=cleanup_events,
                    )
            if progress_start_error is not None:
                raise progress_start_error
        finally:
            self.fork_workspaces.unbind(session_id)
            self._signal_environment_cleanup_state_changed(session_id)
            await self.workspace_claims.let_go(session_id, owner=setup_owner, from_abort=True)

    def retire_failed_recovery_bind(self, session_id: str) -> None:
        """Drop what a failed bind left for a terminal event that recovery won't publish."""

        owner = self._active_environment_setups.get(session_id)
        if (
            owner is not None
            and owner.prebind_release_tombstone
            and session_id not in self._deferred_factory_cleanup_tasks
        ):
            del self._active_environment_setups[session_id]

    async def _abort_environment_setup_once(
        self,
        *,
        session_id: str,
        operation_scope_id: str,
        original_error: BaseException | None,
        allow_deferred_settlement: bool = False,
        execution_profile: ExecutionProfileIdentity | None = None,
        invocation_context: InvocationContext | None = None,
    ) -> None:
        """Perform one exact-owner setup cleanup attempt."""

        if not await self._await_pre_exposure_admission_settlement(session_id):
            return
        setup_owner = own_setup(self._active_environment_setups, session_id, invocation_context)
        if setup_owner is None:
            if session_id in self._deferred_factory_cleanup_tasks:
                self._retain_deferred_factory_cleanup_execution_profile(
                    session_id,
                    execution_profile,
                )
            # A stream may be abandoned after the durable started event but
            # before factory creation or binding mutation begins.
            if session_id not in self._deferred_factory_cleanup_tasks:
                self._release_pending_environment_owner_admission(session_id)
            return
        _retain_cleanup_execution_profile(setup_owner, execution_profile)
        _retain_cleanup_invocation_context(setup_owner, invocation_context)
        if not await self._await_exposure_cleanup(session_id, setup_owner.registered_environment):
            return
        if setup_owner.cleanup_started and not setup_owner.cleanup_finished:
            return
        if setup_owner.cleanup_settlement_started:
            return
        if self._active_environment_setups.get(session_id) is not setup_owner:
            return
        setup_owner.cleanup_settlement_started = True
        registered_environment = setup_owner.registered_environment
        binding = registered_environment.environment.binding
        bound_workspace = registered_environment.bound_workspace
        if setup_owner.cleanup_started:
            if binding is None or bound_workspace is None:
                self._active_environment_setups.pop(session_id, None)
                return
            if (
                setup_owner.pending_disposal_retirement is None
                and setup_owner.environment_end_reason is not None
                and release_is_retained(setup_owner, claimed=True)
            ):
                # No retry can succeed and nothing can still change the bound
                # copy: retire the owner instead of retrying its cleanup.
                try:
                    await self._retained_environment_ends.retire(session_id, setup_owner)
                finally:
                    if self._active_environment_setups.get(session_id) is setup_owner:
                        setup_owner.cleanup_settlement_started = False
                return
            if (
                setup_owner.cleanup_error is not None
                and not setup_owner.cleanup_settlement_deferred
            ):
                if (
                    setup_owner.cleanup_release_safe
                    and setup_owner.pending_completion_marker_clear is None
                    and setup_owner.unrecorded_copy_back is None
                    and setup_owner.pending_disposal_retirement is None
                ):
                    try:
                        released = _abandon_binding_after_mutation_quiescence(
                            registered_environment,
                            binding,
                            bound_workspace,
                            egress_parking=setup_owner.egress_parking,
                        )
                        if released is _BINDING_ABANDON_BLOCKED_BY_MUTATION_FENCE:
                            setup_owner.cleanup_settlement_started = False
                            return
                    except BaseException as abandon_error:
                        setup_owner.cleanup_settlement_started = False
                        if original_error is None or abandon_error is original_error:
                            raise
                        raise BaseExceptionGroup(
                            "Environment binding abandonment failed after terminal cleanup.",
                            [original_error, abandon_error],
                        ) from abandon_error
                    if released is not False:
                        if self._active_environment_setups.get(session_id) is setup_owner:
                            del self._active_environment_setups[session_id]
                        return
                    setup_owner.cleanup_requires_finalize_retry = True
                # Preserve the authoritative terminal exception during its
                # unwind. The next ordinary lifecycle entry delivers one
                # bounded retry through `_settle_retained_environment_cleanups`.
                setup_owner.cleanup_settlement_deferred = True
                setup_owner.cleanup_settlement_started = False
                return
            if setup_owner.cleanup_settlement_deferred and not allow_deferred_settlement:
                setup_owner.cleanup_settlement_started = False
                return
            settlement_error: BaseException | None = None

            async def retry_binding_finalize() -> BaseException | None:
                nonlocal settlement_error
                cancellation: asyncio.CancelledError | None = None
                required = True
                try:
                    if setup_owner.cleanup_requires_finalize_retry:
                        # Read before the copy: a failure here has nothing to repeat.
                        required = await stopped_turn.is_stopping(self._session_store, session_id)
                        checkpoint = await self._session_store.load_checkpoint(session_id)
                        # A later run of the session may have stored one of its own.
                        marker = own_marker(
                            completion_finalization.pending_completion_finalization_from_checkpoint(
                                checkpoint
                            ),
                            setup_owner,
                        )

                        async def finalize_again() -> FinalizedAllocation:
                            finalized = await finalize_allocation(
                                setup_owner.egress_parking,
                                lambda: self._finalize_binding_with_disposal_checkpoint(
                                    registered_environment,
                                    binding,
                                    bound_workspace,
                                    outcome=setup_owner.cleanup_retry_outcome,
                                    metadata=setup_owner.cleanup_retry_metadata,
                                    turn=setup_owner.completed_turn,
                                ),
                            )
                            # The effect settled, even if the caller is cancelled now. A
                            # failed acknowledgement clear must retain this exact marker,
                            # not redispatch finalize.
                            setup_owner.cleanup_requires_finalize_retry = False
                            if not setup_owner.copy_back_claim.settled:
                                setup_owner.pending_completion_marker_clear = marker
                                setup_owner.unrecorded_copy_back = stopped_turn.owed_generation(
                                    setup_owner, marker
                                )
                            return finalized

                        (
                            _,
                            cancellation,
                            requests,
                        ) = await environment_operation_boundary.await_environment_operation(
                            finalize_again,
                            operation_name="Environment binding cleanup retry",
                            redactor=self._secret_redactor,
                        )
                    # Before the clear: recovery must not repeat this copy-back.
                    await stopped_turn.record_retried_copy_back(
                        self, session_id, setup_owner, invocation_context, required
                    )
                    await settle_unsaved_bind(self, session_id, setup_owner)
                    marker = setup_owner.pending_completion_marker_clear
                    if marker is not None:
                        await settle_ended_marker(self, session_id, marker, saved=True)
                        setup_owner.pending_completion_marker_clear = None
                except BaseException as retry_error:
                    setup_owner.cleanup_error = retry_error
                    setup_owner.finalize_retry_failures += 1
                    return retry_error
                setup_owner.cleanup_requires_finalize_retry = False
                if cancellation is not None:
                    # The runner held it back until its sandbox had an owner. Nothing
                    # is awaited from here on, so it can't interrupt the cleanup.
                    restore_workspace_observation_cancellation_requests(requests)
                    settlement_error = settlement_error or cancellation
                return None

            pending_failure_event = setup_owner.pending_finalize_failure_event
            retry_error: BaseException | None = None
            if (
                not setup_owner.cleanup_release_safe
                and pending_failure_event is None
                and (
                    setup_owner.cleanup_requires_finalize_retry
                    or setup_owner.pending_completion_marker_clear is not None
                    or setup_owner.unrecorded_copy_back is not None
                )
            ):
                retry_error = await retry_binding_finalize()
                if retry_error is None:
                    setup_owner.cleanup_release_safe = True
                else:
                    setup_owner.cleanup_settlement_started = False
                    if original_error is None or retry_error is original_error:
                        raise retry_error
                    raise BaseExceptionGroup(
                        "Environment binding fatal cleanup retry failed.",
                        [original_error, retry_error],
                    ) from retry_error
            if not setup_owner.cleanup_release_safe and pending_failure_event is not None:
                try:
                    persistence = await _persist_binding_finalize_failure_event(
                        self._event_writer,
                        pending_failure_event,
                    )
                    failure_event = persistence.event
                    persist_cancellation = persistence.cancellation
                    setup_owner.cleanup_release_safe = True
                    setup_owner.pending_finalize_failure_event = None
                    if binding._completion_requires_successful_finalization(bound_workspace):
                        # The target may hold the only copy of successful tool
                        # mutations. Keep its exact owner for a later bounded retry
                        # after the failure evidence is durable.
                        setup_owner.cleanup_requires_finalize_retry = True
                        setup_owner.cleanup_settlement_deferred = True
                    fanout_outcome = await await_shielded_task_outcome(
                        asyncio.create_task(self._event_writer.fan_out_persisted([failure_event])),
                        cancellation=persist_cancellation,
                    )
                    if fanout_outcome.cancellation is not None:
                        restore_workspace_observation_cancellation_requests(
                            persistence.cancellation_requests_consumed
                            + fanout_outcome.cancellation_requests_consumed
                        )
                    settlement_error = _environment_cleanup_settlement_error(
                        fanout_error=fanout_outcome.error,
                        cancellation=fanout_outcome.cancellation,
                    )
                except BaseException as exc:
                    settlement_error = exc
            if not setup_owner.cleanup_release_safe:
                setup_owner.cleanup_settlement_started = False
                if settlement_error is None:
                    # No positive terminal or durable-failure evidence exists
                    # from which this lifecycle owner can safely retire.
                    return
                if original_error is None or settlement_error is original_error:
                    raise settlement_error
                raise BaseExceptionGroup(
                    "Environment binding failure evidence remains non-durable.",
                    [original_error, settlement_error],
                ) from settlement_error

            if (
                setup_owner.cleanup_requires_finalize_retry
                or setup_owner.pending_completion_marker_clear is not None
                or setup_owner.unrecorded_copy_back is not None
            ):
                retry_error = await retry_binding_finalize()
            if retry_error is None:
                try:
                    # `False` is an explicit refusal: a composite binding still
                    # owns an executable resource and must retain this handle.
                    released = _abandon_binding_after_mutation_quiescence(
                        registered_environment,
                        binding,
                        bound_workspace,
                        egress_parking=setup_owner.egress_parking,
                    )
                    if released is _BINDING_ABANDON_BLOCKED_BY_MUTATION_FENCE:
                        setup_owner.cleanup_settlement_started = False
                        return
                except BaseException as abandon_error:
                    setup_owner.cleanup_settlement_started = False
                    if original_error is None or abandon_error is original_error:
                        raise
                    raise BaseExceptionGroup(
                        "Environment binding abandonment failed after terminal cleanup.",
                        [original_error, abandon_error],
                    ) from abandon_error
                if released is False:
                    setup_owner.cleanup_requires_finalize_retry = True
                    retry_error = await retry_binding_finalize()
                    if retry_error is None:
                        try:
                            released = _abandon_binding_after_mutation_quiescence(
                                registered_environment,
                                binding,
                                bound_workspace,
                                egress_parking=setup_owner.egress_parking,
                            )
                            if released is _BINDING_ABANDON_BLOCKED_BY_MUTATION_FENCE:
                                setup_owner.cleanup_settlement_started = False
                                return
                        except BaseException as abandon_error:
                            setup_owner.cleanup_settlement_started = False
                            if original_error is None or abandon_error is original_error:
                                raise
                            raise BaseExceptionGroup(
                                "Environment binding abandonment failed after cleanup retry.",
                                [original_error, abandon_error],
                            ) from abandon_error
                        if released is False:
                            retry_error = RuntimeError(
                                "Environment binding refused abandonment after successful "
                                "cleanup retry."
                            )
                            setup_owner.cleanup_requires_finalize_retry = True
                            setup_owner.cleanup_error = retry_error

            if retry_error is not None:
                setup_owner.cleanup_settlement_started = False
                if settlement_error is not None and settlement_error is not retry_error:
                    retry_error = BaseExceptionGroup(
                        "Environment binding durability settlement and cleanup retry failed.",
                        [settlement_error, retry_error],
                    )
                if original_error is None or retry_error is original_error:
                    raise retry_error
                raise BaseExceptionGroup(
                    "Environment binding cleanup remains incomplete.",
                    [original_error, retry_error],
                ) from retry_error
            if self._active_environment_setups.get(session_id) is setup_owner:
                del self._active_environment_setups[session_id]
            if settlement_error is not None:
                if original_error is None or settlement_error is original_error:
                    raise settlement_error
                raise BaseExceptionGroup(
                    "Environment binding failure evidence committed after a control signal.",
                    [original_error, settlement_error],
                ) from settlement_error
            return
        setup_owner.cleanup_started = True
        setup_owner.cleanup_finished = False
        if original_error is None:
            original_error = RuntimeError("Environment setup ended without terminal cleanup.")
        if registered_environment.unclaimed_factory_result is not None:
            cleanup_events: list[Event] = []
            try:
                try:
                    await self._release_unexposed_factory_environment(
                        registered_environment,
                        error=original_error,
                        session_id=session_id,
                        operation_scope_id=operation_scope_id,
                        agent_name=(
                            None
                            if setup_owner.invocation_context is None
                            else setup_owner.invocation_context.registered_agent.spec.name
                        ),
                        execution_profile=execution_profile,
                        events=cleanup_events,
                        release_failed_binding_reservations=(
                            setup_owner.release_failed_binding_reservations
                        ),
                    )
                finally:
                    self._transfer_deferred_factory_cleanup(
                        session_id=session_id,
                        error=original_error,
                    )
            except BaseException as cleanup_error:
                if cleanup_error is original_error:
                    raise
                raise BaseExceptionGroup(
                    "Environment factory cleanup failed while aborting setup.",
                    [original_error, cleanup_error],
                ) from cleanup_error
            finally:
                if self._active_environment_setups.get(session_id) is setup_owner:
                    del self._active_environment_setups[session_id]
            return
        if binding is None or bound_workspace is None:
            self._active_environment_setups.pop(session_id, None)
            return
        setup_owner.cleanup_retry_outcome = "interrupted"
        setup_owner.cleanup_retry_metadata = {
            "event_type": "environment_setup_aborted",
            "session_id": session_id,
        }
        setup_owner.completed_turn = stopped_turn.TurnBeforeStop(self._session_store, session_id)
        cleanup_error: BaseException | None = None
        try:
            await environment_operation_boundary.await_environment_operation(
                lambda: self._finalize_binding_with_disposal_checkpoint(
                    registered_environment,
                    binding,
                    bound_workspace,
                    outcome="interrupted",
                    metadata=setup_owner.cleanup_retry_metadata,
                    turn=setup_owner.completed_turn,
                ),
                operation_name="Environment binding cleanup finalization",
                redactor=self._secret_redactor,
            )
            await stopped_turn.record_aborted_setup_copy_back(
                self, session_id, setup_owner, invocation_context
            )
        except BaseException as exc:
            cleanup_error = exc
            setup_owner.cleanup_error = exc
            diagnostic = exception_diagnostic(
                cleanup_error,
                empty_message="environment binding cleanup failed",
                nonportable_message=(
                    "Environment binding cleanup failed with a non-portable diagnostic."
                ),
                redactor=self._secret_redactor,
            )
            _add_exception_note_safely(
                original_error,
                "Environment binding cleanup failed while aborting setup: "
                f"{diagnostic.error_type}: {diagnostic.message}.",
            )
        if setup_owner.copy_back_claim.kept and isinstance(cleanup_error, Exception):
            # Its files may exist nowhere else. A drain retries, and reports them as owed.
            setup_owner.cleanup_release_safe = setup_owner.cleanup_finished = True
            setup_owner.cleanup_settlement_deferred = True
            setup_owner.cleanup_requires_finalize_retry = True
            setup_owner.cleanup_settlement_started = False
            return
        await settle_unsaved_bind(self, session_id, setup_owner)
        # This non-terminal abort has no surviving public retry handle. Once
        # the finalize attempt is quiescent, exact-owner abandonment is the
        # authoritative retirement path even when that attempt failed.
        setup_owner.cleanup_release_safe = True
        setup_owner.cleanup_finished = True
        abandon_error: BaseException | None = None
        released = True
        try:
            # Finalize success makes abandonment a no-op. A retirement
            # checkpoint failure must keep its owner until bookkeeping settles;
            # other failures release the exact bound generation here.
            release_outcome = (
                False
                if setup_owner.pending_disposal_retirement is not None
                else _abandon_binding_after_mutation_quiescence(
                    registered_environment,
                    binding,
                    bound_workspace,
                )
            )
            if release_outcome is _BINDING_ABANDON_BLOCKED_BY_MUTATION_FENCE:
                setup_owner.cleanup_settlement_started = False
                return
            released = release_outcome is not False
        except BaseException as exc:
            setup_owner.cleanup_settlement_started = False
            abandon_error = exc
            diagnostic = exception_diagnostic(
                abandon_error,
                empty_message="environment binding abandonment failed",
                nonportable_message=(
                    "Environment binding abandonment failed with a non-portable diagnostic."
                ),
            )
            _add_exception_note_safely(
                original_error,
                "Environment binding abandonment failed while aborting setup: "
                f"{diagnostic.error_type}: {diagnostic.message}.",
            )
        if (
            abandon_error is None
            and released
            and self._active_environment_setups.get(session_id) is setup_owner
        ):
            del self._active_environment_setups[session_id]
        elif abandon_error is not None or not released:
            setup_owner.cleanup_settlement_started = False
            setup_owner.cleanup_finished = True
            # This abort already performed the first cleanup and abandonment
            # attempt. The next ordinary lifecycle entry should execute the
            # retained retry, not spend one request merely arming it.
            setup_owner.cleanup_settlement_deferred = True
            setup_owner.cleanup_requires_finalize_retry = not released
            if cleanup_error is None and not released:
                cleanup_error = RuntimeError(
                    "Environment binding retained ownership after aborted setup cleanup."
                )
                setup_owner.cleanup_error = cleanup_error
        failures = [
            error for error in (original_error, cleanup_error, abandon_error) if error is not None
        ]
        unique_failures: list[BaseException] = []
        for error in failures:
            if all(error is not existing for existing in unique_failures):
                unique_failures.append(error)
        if cleanup_error is None and abandon_error is None:
            return
        if len(unique_failures) == 1:
            raise unique_failures[0]
        raise BaseExceptionGroup(
            "Environment binding cleanup failed while aborting setup.",
            unique_failures,
        ) from (abandon_error or cleanup_error)

    async def require_live_allocation_fingerprint(
        self,
        *,
        session_id: str,
        environment_name: str,
    ) -> str:
        """Load the session-owned pre-cutover backend identity from durable state."""

        checkpoint = await self._session_store.load_checkpoint(session_id)
        reconnect_metadata, allocation_owner = _factory_reconnect_state_from_checkpoint(
            checkpoint,
            environment_name=environment_name,
        )
        if allocation_owner != session_id:
            raise RuntimeError(
                "Egress authority adoption has no session-owned environment allocation."
            )
        fingerprint = _checkpoint_allocation_fingerprint(
            checkpoint,
            environment_name=environment_name,
            reconnect_metadata=reconnect_metadata,
        )
        if fingerprint is None:
            raise RuntimeError(
                "Egress authority adoption has no durable pre-cutover allocation identity."
            )
        return fingerprint

    async def durable_live_allocation_fingerprint(
        self,
        *,
        session_id: str,
        environment_name: str,
    ) -> str | None:
        """Reconstruct the session-owned allocation identity without reconnecting it."""

        checkpoint = await self._session_store.load_checkpoint(session_id)
        reconnect_metadata, allocation_owner = _factory_reconnect_state_from_checkpoint(
            checkpoint,
            environment_name=environment_name,
        )
        if allocation_owner != session_id:
            raise RuntimeError(
                "Environment recovery has no session-owned durable allocation identity."
            )
        allocation_record = self._allocation_coordinator.record_from_checkpoint(
            checkpoint,
            environment_name=environment_name,
        )
        allocation_receipt = self._allocation_coordinator.receipt_from_checkpoint(
            checkpoint,
            environment_name=environment_name,
        )
        if allocation_record is not None:
            raise RuntimeError(
                "Environment recovery conflicts with an incomplete allocation intent."
            )
        if allocation_receipt is not None and (
            allocation_receipt.intent.environment_name != environment_name
            or allocation_receipt.intent.session_id != session_id
            or allocation_receipt.reconnect_metadata != reconnect_metadata
        ):
            raise RuntimeError(
                "Environment allocation receipt conflicts with durable reconnect state."
            )
        return _checkpoint_allocation_fingerprint(
            checkpoint,
            environment_name=environment_name,
            reconnect_metadata=reconnect_metadata,
        ) or _live_allocation_fingerprint(None, allocation_receipt)

    async def _checkpoint_factory_reconnect_metadata(
        self,
        *,
        session_id: str,
        environment_name: str,
        reconnect_metadata: dict[str, Any],
        allocation_fingerprint: str | None,
    ) -> None:
        def record(session: Session, current: dict[str, Any] | None) -> dict[str, Any] | None:
            # Change only what the transform is given. A copy loaded earlier could
            # undo newer writes, and holds entries the store hides from transforms.
            checkpoint = {} if current is None else copy_durable_record(current, "checkpoint")
            reconnects = checkpoint_object_map(
                checkpoint, ENVIRONMENT_FACTORY_RECONNECT_CHECKPOINT_KEY
            )
            reconnects[environment_name] = copy_durable_metadata(
                reconnect_metadata, "reconnect_metadata"
            )
            checkpoint[ENVIRONMENT_FACTORY_RECONNECT_CHECKPOINT_KEY] = reconnects
            owners = checkpoint_object_map(
                checkpoint, ENVIRONMENT_FACTORY_ALLOCATION_OWNER_CHECKPOINT_KEY
            )
            owners[environment_name] = session_id
            checkpoint[ENVIRONMENT_FACTORY_ALLOCATION_OWNER_CHECKPOINT_KEY] = owners
            set_checkpoint_allocation_identity(
                checkpoint,
                environment_name=environment_name,
                allocation_fingerprint=allocation_fingerprint,
                reconnect_metadata=reconnects[environment_name],
            )
            return self._checkpoint_transform(checkpoint)(session, current)

        try:
            await self._session_store.transform_checkpoint(session_id, record)
        except BaseException as exc:
            current_task = asyncio.current_task()
            caller_cancellation = (
                exc
                if isinstance(exc, asyncio.CancelledError)
                and current_task is not None
                and current_task.cancelling() > 0
                else None
            )
            outcome = await await_shielded_task_outcome(
                asyncio.create_task(
                    self._factory_checkpoint_matches(
                        session_id=session_id,
                        environment_name=environment_name,
                        reconnect_metadata=reconnect_metadata,
                        allocation_fingerprint=allocation_fingerprint,
                    )
                ),
                cancellation=caller_cancellation,
            )
            if outcome.cancellation is not None:
                restore_task_cancellation_requests(
                    outcome.cancellation_requests_consumed, cancellation=outcome.cancellation
                )
            try:
                if outcome.cancellation is not None:
                    # Drain the restored delivery without dropping caller-owned request counts.
                    await asyncio.sleep(0)
            finally:
                # Always propagate the reconciled failure, not the restored delivery.
                checkpoint_may_be_committed = outcome.error is not None or bool(outcome.result)
                if outcome.error is not None:
                    fatal_signal = binding_finalize_fatal_signal(outcome.error)
                    if fatal_signal is not None:
                        _mark_environment_factory_checkpoint_may_be_committed(fatal_signal)
                        _add_exception_note_safely(
                            fatal_signal,
                            "The environment factory checkpoint write also failed; "
                            "its commit outcome could not be reconciled.",
                        )
                        raise fatal_signal from exc
                    _add_exception_note_safely(
                        exc,
                        "Could not reconcile whether the environment factory checkpoint "
                        "committed; the allocation will be preserved.",
                    )
                propagated_error: BaseException = exc
                if outcome.cancellation is not None and outcome.cancellation is not exc:
                    propagated_error = BaseExceptionGroup(
                        "Environment factory checkpoint write failed during caller cancellation.",
                        [exc, outcome.cancellation],
                    )
                if checkpoint_may_be_committed:
                    _mark_environment_factory_checkpoint_may_be_committed(propagated_error)
                if outcome.error is not None:
                    raise propagated_error from outcome.error
                if propagated_error is exc:
                    raise exc
                raise propagated_error from exc

    async def _factory_checkpoint_matches(
        self,
        *,
        session_id: str,
        environment_name: str,
        reconnect_metadata: dict[str, Any],
        allocation_fingerprint: str | None,
    ) -> bool:
        checkpoint = await self._session_store.load_checkpoint(session_id)
        persisted_metadata, allocation_owner = _factory_reconnect_state_from_checkpoint(
            checkpoint,
            environment_name=environment_name,
        )
        identities = (checkpoint or {}).get(ENVIRONMENT_FACTORY_ALLOCATION_IDENTITY_CHECKPOINT_KEY)
        persisted_fingerprint = (
            identities.get(environment_name) if type(identities) is dict else None
        )
        return (
            allocation_owner == session_id
            and persisted_metadata == reconnect_metadata
            and persisted_fingerprint == allocation_fingerprint
        )


def exception_failure_payload(
    error: BaseException,
    *,
    diagnostic: ExceptionDiagnostic | None = None,
    redactor: SecretRedactor | None = None,
) -> dict[str, Any]:
    """Return portable, workload-secret-safe terminal evidence."""

    resolved_redactor = redactor or SecretRedactor()
    if diagnostic is None:
        diagnostic = exception_diagnostic(error, redactor=resolved_redactor)
    elif type(diagnostic) is not ExceptionDiagnostic:
        raise TypeError("diagnostic must be an ExceptionDiagnostic.")
    if isinstance(error, BaseExceptionGroup) and diagnostic.durable_value_error_code is None:
        # A group's message names only its child count; keep the leaf errors.
        suffix = exception_detail_suffix(exception_detail(error, redactor=resolved_redactor))
        if suffix:
            diagnostic = replace(diagnostic, message=diagnostic.message + suffix)
    fallback = _redact_and_bound_failure_payload(
        diagnostic.payload_fields(),
        redactor=resolved_redactor,
    )
    failure_code = failure_code_of(error)
    if failure_code is not None:
        fallback["failure_code"] = failure_code.value

    safe_payload = binding_finalize_safe_payload(error)
    if safe_payload is None and isinstance(error, BaseExceptionGroup):
        safe_payload = next(
            (
                payload
                for child in iter_exception_tree(error)
                if child is not error
                and (payload := binding_finalize_safe_payload(child)) is not None
            ),
            None,
        )
    if safe_payload is not None:
        return _redact_and_bound_failure_payload(
            safe_payload,
            redactor=resolved_redactor,
        )

    payload = dict(fallback)
    try:
        if isinstance(error, ExecutionAdmissionError):
            payload["execution_admission"] = error.decision.model_dump(mode="json")
    except BaseException:
        return fallback
    try:
        toolchain_error = _toolchain_failure_payload(error)
    except BaseException:
        toolchain_error = None
    if toolchain_error is not None:
        payload["toolchain_error"] = toolchain_error
    try:
        cleanup_payload = binding_cleanup_payload(
            error,
            redactor=resolved_redactor,
        )
    except BaseException:
        cleanup_payload = None
    if cleanup_payload is not None:
        payload["binding_cleanup"] = cleanup_payload
    factory_release = _environment_factory_release_payload(error)
    if factory_release is not None:
        payload["environment_factory_release"] = factory_release
    try:
        portable = copy_durable_json_object(payload, "failure_payload")
    except BaseException:
        return fallback
    return _redact_and_bound_failure_payload(
        portable,
        redactor=resolved_redactor,
    )


def _toolchain_failure_payload(error: BaseException) -> dict[str, object] | None:
    """Return a toolchain refusal's stable code, path count and path fingerprint.

    Only Cayu's own toolchain error types qualify. Their paths stay private;
    the fingerprint lets an operator match a refusal against a known path set.
    """

    from cayu.environments.coding_toolchains import CodingToolchainError
    from cayu.environments.docker_toolchains import DockerCodingToolchainError

    roots = iter_exception_tree(error) if isinstance(error, BaseExceptionGroup) else (error,)
    for root in roots:
        # A wrapper raised from the refusal keeps it as its direct cause.
        candidate: BaseException | None = root
        for _ in range(4):
            if candidate is None:
                break
            if type(candidate) in (CodingToolchainError, DockerCodingToolchainError):
                assert isinstance(candidate, CodingToolchainError)
                return candidate.diagnostic()
            candidate = candidate.__cause__
    return None


def _attach_environment_factory_release_payload(
    error: BaseException,
    payload: dict[str, Any],
) -> None:
    _attach_runtime_exception_payload(
        error,
        attribute_name=_ENVIRONMENT_FACTORY_RELEASE_ERROR_ATTRIBUTE,
        payload=payload,
    )


def _environment_factory_release_payload(
    error: BaseException,
) -> dict[str, Any] | None:
    return _runtime_exception_payload(
        error,
        attribute_name=_ENVIRONMENT_FACTORY_RELEASE_ERROR_ATTRIBUTE,
    )


def _redact_and_bound_failure_payload(
    value: dict[str, Any],
    *,
    redactor: SecretRedactor,
) -> dict[str, Any]:
    redacted = redactor.redact_json_values(
        value,
        preserve_string_fields={"outcome", "phase"},
    )
    if type(redacted) is not dict:
        raise AssertionError("Failure payload redaction returned a non-object.")

    def bound(item: Any) -> Any:
        if type(item) is str:
            return redactor.redact_text_bounded(
                item,
                max_bytes=FAILURE_DIAGNOSTIC_TEXT_MAX_BYTES,
            )
        if item is None or type(item) in {bool, int, float}:
            return item
        if type(item) is list:
            return [bound(child) for child in item]
        if type(item) is dict:
            return {key: bound(child) for key, child in item.items()}
        raise AssertionError("Failure payload contains non-JSON-compatible data.")

    bounded = bound(redacted)
    if type(bounded) is not dict:
        raise AssertionError("Failure payload bounding returned a non-object.")
    return bounded


def _copy_event_with_payload(event: Event, payload: dict[str, Any]) -> Event:
    return copy_event(event).model_copy(update={"payload": payload}, deep=True)


async def _reconcile_binding_finalize_failure_event(
    writer: RuntimeEventWriter,
    event: Event,
    *,
    persistence_error: BaseException,
    cancellation: asyncio.CancelledError | None,
) -> tuple[bool, asyncio.CancelledError | None, int]:
    outcome = await await_shielded_task_outcome(
        asyncio.create_task(writer.is_persisted(event)),
        cancellation=cancellation,
    )
    cancellation = outcome.cancellation
    if outcome.error is None:
        return (
            bool(outcome.result),
            cancellation,
            outcome.cancellation_requests_consumed,
        )
    fatal_signal = binding_finalize_fatal_signal(outcome.error)
    if fatal_signal is not None:
        raise fatal_signal
    if cancellation is not None:
        _add_exception_note_safely(
            persistence_error,
            "Could not reconcile whether the binding finalization failure event committed.",
        )
        raise BaseExceptionGroup(
            "Binding finalization failure reconciliation failed after caller cancellation.",
            [persistence_error, cancellation],
        ) from outcome.error
    raise persistence_error from outcome.error


@dataclass(frozen=True, slots=True)
class _BindingFinalizeFailurePersistence:
    """Durable failure event plus cancellation consumed while proving it."""

    event: Event
    cancellation: asyncio.CancelledError | None
    cancellation_requests_consumed: int

    def __iter__(self) -> Iterator[Event | asyncio.CancelledError | None]:
        # Preserve the established private two-value unpacking contract while
        # runtime callers consume the exact cancellation count by name.
        yield self.event
        yield self.cancellation


async def _persist_binding_finalize_failure_event(
    writer: RuntimeEventWriter,
    event: Event,
) -> _BindingFinalizeFailurePersistence:
    outcome = await await_shielded_task_outcome(asyncio.create_task(writer.persist(event)))
    persistence_error = outcome.error
    cancellation = outcome.cancellation
    if persistence_error is None:
        return _BindingFinalizeFailurePersistence(
            event=event,
            cancellation=cancellation,
            cancellation_requests_consumed=outcome.cancellation_requests_consumed,
        )
    fatal_signal = binding_finalize_fatal_signal(persistence_error)
    if fatal_signal is not None:
        raise fatal_signal
    (
        persisted,
        cancellation,
        reconciliation_cancellation_requests_consumed,
    ) = await _reconcile_binding_finalize_failure_event(
        writer,
        event,
        persistence_error=persistence_error,
        cancellation=cancellation,
    )
    if persisted:
        return _BindingFinalizeFailurePersistence(
            event=event,
            cancellation=cancellation,
            cancellation_requests_consumed=(
                outcome.cancellation_requests_consumed
                + reconciliation_cancellation_requests_consumed
            ),
        )
    if cancellation is not None:
        raise BaseExceptionGroup(
            "Binding finalization failure publication failed after caller cancellation.",
            [persistence_error, cancellation],
        ) from persistence_error
    raise persistence_error


def _environment_cleanup_settlement_error(
    *,
    fanout_error: BaseException | None,
    cancellation: asyncio.CancelledError | None,
) -> BaseException | None:
    """Preserve every signal observed while delivering settled failure evidence."""

    if fanout_error is None:
        return cancellation
    if cancellation is None:
        return fanout_error
    return BaseExceptionGroup(
        "Environment binding failure evidence fan-out failed after caller cancellation.",
        [fanout_error, cancellation],
    )


async def _finalize_binding_after_mutation_quiescence(
    registered_environment: runtime_records.RegisteredEnvironment,
    binding: WorkspaceBinding,
    bound_workspace: BoundWorkspace,
    *,
    outcome: str | None,
    metadata: dict[str, Any] | None,
) -> WorkspaceSnapshot | None:
    registered_environment.workspace_mutation_fence.require_available_nowait()
    return await asked_of_environment(
        binding.finalize(bound_workspace, outcome=outcome, metadata=metadata), binding
    )


async def _observe_final_workspace_revision(
    registered_environment: runtime_records.RegisteredEnvironment,
    binding: WorkspaceBinding,
    bound_workspace: BoundWorkspace,
    *,
    operation_registry: BoundedInvocationOperationRegistry,
) -> WorkspaceRevisionObservation:
    # A terminal revision is authoritative only after every earlier workspace
    # mutation has positively settled.  Check before dispatching the observer;
    # the binding-finalization boundary repeats this guard before its own
    # potentially mutating synchronization step.
    registered_environment.workspace_mutation_fence.require_available_nowait()
    workspace = bound_workspace.workspace or bound_workspace.source_workspace
    workspace_id = (
        "workspace-unavailable"
        if workspace is None
        else require_clean_nonblank(workspace.id, "workspace.id")
    )
    expected_identity = WorkspaceIdentity(
        workspace_id=workspace_id,
        observer=type(binding).__name__,
    )

    def failed(detail_code: str) -> WorkspaceRevisionObservation:
        return WorkspaceRevisionObservation(
            identity=expected_identity,
            status=WorkspaceRevisionObservationStatus.FAILED,
            detail_code=detail_code,
        )

    if not operation_registry.reserve():
        return failed("final_revision_observer_capacity_exhausted")
    try:
        observation_task = asyncio.create_task(
            capture_awaitable_outcome(lambda: binding.observe_revision(bound_workspace))
        )
    except BaseException:
        operation_registry.release_reservation()
        raise
    operation_registry.track(observation_task)
    try:
        observation_outcome = await await_shielded_task_outcome(
            observation_task,
            timeout_s=_FINAL_WORKSPACE_OBSERVATION_TIMEOUT_SECONDS,
            timeout_after_cancellation_s=0.0,
        )
    except BaseException:
        if not observation_task.done():
            registered_environment.workspace_mutation_fence.retain_final_observer(observation_task)
        raise
    if observation_task.done():
        operation_registry.release(observation_task)
    observed: object = None
    observer_error = observation_outcome.error
    if observer_error is None:
        captured = observation_outcome.result
        if type(captured) is not CapturedAwaitableOutcome:
            observer_error = RuntimeError(
                "Final workspace revision observer returned an invalid owned outcome."
            )
        else:
            observed = captured.result
            observer_error = captured.error
    observer_settlement_unproven = observer_error is not None and (
        exception_tree_contains(
            observer_error,
            asyncio.CancelledError,
        )
    )
    if observer_settlement_unproven:
        # A terminal observer coroutine may still have cancellation-opaque
        # work in a thread, executor, subprocess, SDK, or remote service. A
        # cancelled task is therefore retained as fail-closed evidence even
        # when caller cancellation arrived in the same scheduling turn.
        registered_environment.workspace_mutation_fence.retain_final_observer(observation_task)
    if observation_outcome.cancellation is not None and not observation_task.done():
        registered_environment.workspace_mutation_fence.retain_final_observer(observation_task)
    if observation_outcome.cancellation is not None:
        restore_workspace_observation_cancellation_requests(
            observation_outcome.cancellation_requests_consumed
        )
    raise_workspace_observation_concurrent_control(
        cancellation=observation_outcome.cancellation,
        error=observer_error,
        operation="Final workspace revision observation",
        cancellation_requests_pending=(observation_outcome.cancellation_requests_consumed),
    )
    if observation_outcome.timed_out:
        if observation_task.done():
            operation_registry.release(observation_task)
            return failed("final_revision_observer_timeout")
        # Do not cancel an opaque observer: cancellation of its coroutine does
        # not stop a thread, executor job, subprocess, or remote request. Keep
        # the exact task behind the environment fence until it really settles.
        registered_environment.workspace_mutation_fence.retain_final_observer(observation_task)
        raise WorkspaceMutationSettlementError(
            "Final workspace revision observation did not settle after its deadline."
        ) from None
    if observer_error is not None:
        if exception_tree_contains(
            observer_error,
            (GeneratorExit, KeyboardInterrupt, SystemExit),
        ):
            raise observer_error
        if observer_settlement_unproven:
            raise WorkspaceMutationSettlementError(
                "Final workspace revision observation did not prove mutation quiescence."
            ) from None
        return failed("final_revision_observer_failed")
    try:
        return copy_bounded_workspace_revision_observation(
            observed,
            expected_identity=expected_identity,
            limits=WorkspaceRevisionObservationLimits(),
        )
    except WorkspaceRevisionObservationLimitExceeded:
        return WorkspaceRevisionObservation(
            identity=expected_identity,
            status=WorkspaceRevisionObservationStatus.TRUNCATED,
            detail_code="final_revision_observer_limit_exceeded",
        )
    except Exception:
        return failed("final_revision_observer_failed")


async def _final_workspace_delta_payload(
    *,
    session_store: SessionStore,
    session_id: str,
    binding_generation_id: str,
    final_observation: WorkspaceRevisionObservation,
) -> dict[str, Any]:
    """Compare final state with the latest durable tool-window endpoint."""

    baseline_payload: dict[str, Any] | None = None
    try:
        records = await session_store.query_events(
            EventQuery(
                session_id=session_id,
                event_type=EventType.WORKSPACE_REVISION_OBSERVED,
                order_by=EventOrder.SEQUENCE_DESC,
                limit=16,
            )
        )
        for record in records:
            candidate = record.event.payload
            if (
                candidate.get("phase") == "after"
                and candidate.get("binding_generation_id") == binding_generation_id
                and candidate.get("workspace_id") == final_observation.identity.workspace_id
                and candidate.get("observer") == final_observation.identity.observer
            ):
                baseline_payload = candidate
                break
    except Exception:
        baseline_payload = None

    attribution = WorkspaceMutationAttributionConfidence.UNATTRIBUTED_FINALIZATION_CHANGE.value
    if baseline_payload is None:
        return {
            "attribution_confidence": attribution,
            "status": WorkspaceRevisionDeltaStatus.INCOMPLETE.value,
            "before_revision": None,
            "after_revision": final_observation.revision,
            "paths": [],
            "retained_paths": 0,
            "total_paths": 0,
            "truncated": False,
            "head_changed": False,
            "branch_changed": False,
            "detail_code": "finalization_baseline_unavailable",
        }

    before_revision = baseline_payload.get("revision")
    if type(before_revision) is not str or not before_revision.strip():
        before_revision = None
    try:
        raw_paths = baseline_payload.get("paths")
        total_paths = baseline_payload.get("total_paths")
        if (
            baseline_payload.get("status") != WorkspaceRevisionObservationStatus.SUPPORTED.value
            or type(raw_paths) is not list
            or type(total_paths) is not int
            or total_paths != len(raw_paths)
        ):
            raise ValueError("Finalization baseline is incomplete.")
        baseline = WorkspaceRevisionObservation(
            identity=final_observation.identity,
            status=WorkspaceRevisionObservationStatus.SUPPORTED,
            revision=before_revision,
            head_revision=baseline_payload.get("head_revision"),
            branch=baseline_payload.get("branch"),
            path_scope=baseline_payload.get("path_scope", "complete"),
            paths=tuple(WorkspacePathRevision.model_validate(path) for path in raw_paths),
            total_paths=total_paths,
        )
        delta = compare_workspace_revisions(baseline, final_observation)
    except Exception:
        changed = (
            before_revision is not None
            and final_observation.revision is not None
            and before_revision != final_observation.revision
        )
        return {
            "attribution_confidence": attribution,
            "status": (
                WorkspaceRevisionDeltaStatus.TRUNCATED.value
                if changed
                else WorkspaceRevisionDeltaStatus.INCOMPLETE.value
            ),
            "before_revision": before_revision,
            "after_revision": final_observation.revision,
            "paths": [],
            "retained_paths": 0,
            "total_paths": 0,
            "truncated": changed,
            "head_changed": False,
            "branch_changed": False,
            "detail_code": "finalization_baseline_evidence_incomplete",
        }

    retained_paths = delta.paths[:_MAX_RETAINED_FINAL_WORKSPACE_OBSERVATIONS]
    return {
        "attribution_confidence": attribution,
        "status": delta.status.value,
        "before_revision": delta.before_revision,
        "after_revision": delta.after_revision,
        "paths": [
            {
                "path_sha256": hashlib.sha256(f"{session_id}\0{path.path}".encode()).hexdigest(),
                "change": path.change,
            }
            for path in retained_paths
        ],
        "retained_paths": len(retained_paths),
        "total_paths": delta.total_paths,
        "truncated": len(retained_paths) < delta.total_paths,
        "head_changed": delta.head_changed,
        "branch_changed": delta.branch_changed,
        "detail_code": delta.detail_code,
    }


def _ceiling_tool_names(session: Session) -> frozenset[str] | None:
    """Tools this session may dispatch, or ``None`` when no ceiling is recorded."""

    try:
        return frozenset(tool_capability_ceiling_from_session_metadata(session.metadata).tool_names)
    except (TypeError, ValueError):
        return None


class _BindingAbandonBlockedByMutationFence:
    """Private result distinct from every valid binding abandonment result."""


_BINDING_ABANDON_BLOCKED_BY_MUTATION_FENCE = _BindingAbandonBlockedByMutationFence()


def _abandon_binding_after_mutation_quiescence(
    registered_environment: runtime_records.RegisteredEnvironment,
    binding: WorkspaceBinding,
    bound_workspace: BoundWorkspace,
    *,
    egress_parking: EgressAllocationParking | None = None,
) -> bool | None | _BindingAbandonBlockedByMutationFence:
    try:
        registered_environment.workspace_mutation_fence.require_available_nowait()
    except WorkspaceMutationSettlementError:
        # Keep the runtime-owned guard state structurally separate from an
        # extension binding that happens to raise the same public exception.
        return _BINDING_ABANDON_BLOCKED_BY_MUTATION_FENCE
    released = binding.abandon(bound_workspace)
    if released is not False and egress_parking is not None:
        egress_parking.binding_released()
    return released


def _binding_finalize_error_payload(
    error: BaseException,
    *,
    outcome: str,
    redactor: Any,
    registered_environment: runtime_records.RegisteredEnvironment | None,
) -> dict[str, Any]:
    details = binding_finalize_error_details(error, redactor=redactor)
    failures = binding_finalize_failure_payload(error, redactor=redactor)
    if failures is None:
        failures = [{"phase": "workspace_finalize", **details}]
    payload: dict[str, Any] = {**details, "outcome": outcome, "failures": failures}
    if (
        invocation_secrets.registered_environment_secret_resolution_scope(registered_environment)
        != "static"
    ):
        # Tool-local secret registries may already be sealed or unavailable in
        # recovery. Like final revisions, binding diagnostics can contain
        # workspace-derived secrets that the application redactor cannot know.
        for diagnostic in (payload, *failures):
            diagnostic["error"] = "binding finalize failed"
            error_class = getattr(builtins, diagnostic["error_type"], None)
            if not (
                isinstance(error_class, type) and issubclass(error_class, BaseException)
            ) and diagnostic["error_type"] not in {
                "CancelledError",
                "SyncBindingSourceConflictError",
            }:
                # Extension-defined type names can also contain resolved values.
                diagnostic["error_type"] = "Exception"
    if binding_finalize_workspace_output_committed(error):
        # The binding's output phase finished; only a later phase failed.
        payload["workspace_output_committed"] = True
    return payload


def _binding_finalize_publication_failure_payload(
    failures: tuple[tuple[str, BaseException], ...],
    *,
    outcome: str,
    redactor: Any,
) -> dict[str, Any]:
    errors = [error for _phase, error in failures]
    combined_error: BaseException = errors[0]
    if len(errors) > 1:
        combined_error = BaseExceptionGroup(
            "Binding finalization lifecycle publication failed.",
            errors,
        )
    fatal_signal = binding_finalize_fatal_signal(combined_error)
    if fatal_signal is not None:
        raise fatal_signal
    cancellation = binding_finalize_explicit_cancellation(combined_error)
    if cancellation is not None:
        if combined_error is cancellation:
            raise cancellation
        raise combined_error from cancellation
    return {
        "outcome": outcome,
        "failures": [
            {
                "phase": phase,
                **binding_finalize_error_details(error, redactor=redactor),
            }
            for phase, error in failures
        ],
    }


def _environment_factory_base_payload(
    *,
    session: Session,
    registered_environment: runtime_records.RegisteredEnvironment,
) -> dict[str, Any]:
    factory = registered_environment.factory
    if factory is None:
        raise AssertionError("Environment factory payload requires a registered factory.")
    environment_name = registered_environment.spec.name
    rebuild_record = declared_rebuild_record(factory)
    return {
        "factory_type": type(factory).__name__,
        "requested_environment_name": environment_name,
        "parent_session_id": environment_allocation_parent_session_id(session),
        "causal_budget_id": session.causal_budget_id,
        "labels": copy_label_map(session.labels, "labels"),
        # A factory's opt-in description of itself, so another process of the
        # application can recreate it (cayu.environments.rebuild).
        **({} if rebuild_record is None else {"environment_rebuild": rebuild_record.to_payload()}),
    }


def _binding_base_payload(
    registered_environment: runtime_records.RegisteredEnvironment,
    *,
    session_id: str,
    public_authority_alias_codec: PublicAuthorityAliasCodec | None,
    redactor: SecretRedactor,
) -> dict[str, Any]:
    if registered_environment.binding_payload is not None:
        payload = copy_json_value(registered_environment.binding_payload, "binding_payload")
        payload["binding_generation_id"] = registered_environment.binding_generation_id
        return payload
    binding = registered_environment.environment.binding
    return {
        "binding_type": _durable_environment_binding_type(
            binding,
            registered_environment=registered_environment,
            session_id=session_id,
            public_authority_alias_codec=public_authority_alias_codec,
            redactor=redactor,
        ),
        "binding_generation_id": registered_environment.binding_generation_id,
        "configured_workspace_id": _durable_environment_workspace_id(
            _workspace_object_id(registered_environment.environment.workspace),
            registered_environment=registered_environment,
            session_id=session_id,
            public_authority_alias_codec=public_authority_alias_codec,
        ),
        "has_configured_runner": registered_environment.environment.runner is not None,
    }


def _event_with_binding_generation_authority(event: Event) -> Event:
    """Mark one generated binding owner as structural runtime authority."""

    if "binding_generation_id" not in event.payload:
        raise ValueError("Binding lifecycle event is missing its generation authority.")
    return event_with_runtime_payload_authority(event, "binding_generation_id")


def _bound_workspace_payload(
    bound: BoundWorkspace,
    *,
    registered_environment: runtime_records.RegisteredEnvironment,
    session_id: str,
    public_authority_alias_codec: PublicAuthorityAliasCodec | None,
) -> dict[str, Any]:
    snapshot = bound.snapshot
    bound_snapshot = _workspace_snapshot_payload(snapshot)
    if bound_snapshot is not None:
        assert snapshot is not None
        bound_snapshot["workspace_id"] = _durable_environment_workspace_id(
            snapshot.workspace_id,
            registered_environment=registered_environment,
            session_id=session_id,
            public_authority_alias_codec=public_authority_alias_codec,
        )
    return {
        "source_workspace_id": _durable_environment_workspace_id(
            _workspace_object_id(bound.source_workspace),
            registered_environment=registered_environment,
            session_id=session_id,
            public_authority_alias_codec=public_authority_alias_codec,
        ),
        "bound_workspace_id": _durable_environment_workspace_id(
            _workspace_object_id(bound.workspace),
            registered_environment=registered_environment,
            session_id=session_id,
            public_authority_alias_codec=public_authority_alias_codec,
        ),
        "bound_path": bound.path,
        "bound_metadata": copy_durable_metadata(bound.metadata, "bound_metadata"),
        "bound_snapshot": bound_snapshot,
        "has_bound_runner": bound.runner is not None,
    }


def _workspace_object_id(workspace: Any) -> str | None:
    if workspace is None:
        return None
    workspace_id = getattr(workspace, "id", None)
    return workspace_id if isinstance(workspace_id, str) else None


def _durable_environment_workspace_id(
    workspace_id: str | None,
    *,
    registered_environment: runtime_records.RegisteredEnvironment,
    session_id: str,
    public_authority_alias_codec: PublicAuthorityAliasCodec | None,
) -> str | None:
    if workspace_id is None:
        return None
    workspace_id = require_clean_nonblank(workspace_id, "workspace_id")
    if (
        invocation_secrets.registered_environment_secret_resolution_scope(registered_environment)
        == "static"
    ):
        return workspace_id
    if not isinstance(public_authority_alias_codec, PublicAuthorityAliasCodec):
        return "workspace-authority-unavailable"
    return public_authority_alias_codec.encode(
        workspace_id,
        field_name=_WORKSPACE_OBSERVATION_WORKSPACE_ALIAS_FIELD,
        session_id=session_id,
    )


def _durable_environment_binding_type(
    binding: WorkspaceBinding | None,
    *,
    registered_environment: runtime_records.RegisteredEnvironment,
    session_id: str,
    public_authority_alias_codec: PublicAuthorityAliasCodec | None,
    redactor: SecretRedactor,
) -> str | None:
    if binding is None:
        return None
    binding_type = type(binding).__name__
    if _runtime_owned_workspace_observer_name(binding) == binding_type:
        return binding_type
    dynamic = (
        invocation_secrets.registered_environment_secret_resolution_scope(registered_environment)
        != "static"
    )
    if not dynamic and redactor.redact_text(binding_type) == binding_type:
        return binding_type
    if not isinstance(public_authority_alias_codec, PublicAuthorityAliasCodec):
        return "workspace-observer-unavailable"
    return public_authority_alias_codec.encode(
        binding_type,
        field_name=_WORKSPACE_OBSERVATION_OBSERVER_ALIAS_FIELD,
        session_id=session_id,
    )


def _environment_name(
    registered_environment: runtime_records.RegisteredEnvironment | None,
) -> str | None:
    if registered_environment is None:
        return None
    return registered_environment.spec.name


async def _release_unclaimed_factory_result(
    result: EnvironmentFactoryResult,
    *,
    action: EnvironmentFactoryReleaseAction,
    original_error: BaseException,
    redactor: SecretRedactor | None = None,
    on_quiescent: Callable[[], None] | None = None,
) -> dict[str, Any]:
    if redactor is not None and not isinstance(redactor, SecretRedactor):
        raise TypeError("redactor must be a SecretRedactor.")
    resolved_redactor = redactor or SecretRedactor()
    if on_quiescent is not None and not callable(on_quiescent):
        raise TypeError("on_quiescent must be callable or None.")
    payload: dict[str, Any] = {
        "action": action.value,
        "callback_provided": result.release is not None,
    }
    pre_release_settlement = combine_environment_factory_cleanup_settlement_tasks(
        environment_factory_cleanup_settlement_tasks(original_error),
        task_name="cayu-environment-pre-release-settlement",
        failure_message="Environment operations failed to settle before release.",
    )
    pre_release_owner = [] if pre_release_settlement is None else [pre_release_settlement]

    async def settle_before_release() -> None:
        if not pre_release_owner:
            return
        await asyncio.shield(pre_release_owner[0])

    if result.release is not None:
        release = result.release

        def retry_release_attempt() -> asyncio.Task[None]:
            if not pre_release_owner:
                raise RuntimeError("Environment release has no prerequisite settlement owner.")
            current = pre_release_owner[0]
            if current.done():
                try:
                    current.result()
                except BaseException:
                    replacement = retry_environment_factory_cleanup_settlement_task(current)
                    if replacement is current:
                        raise RuntimeError(
                            "Environment prerequisite settlement is not retryable."
                        ) from None
                    pre_release_owner[0] = replacement
            return start_release_attempt()

        def start_release_attempt() -> asyncio.Task[None]:
            state = {"release_dispatched": False}

            async def run_release() -> None:
                await settle_before_release()
                state["release_dispatched"] = True
                await environment_operation_boundary.await_environment_operation(
                    lambda: release(action),
                    operation_name="Environment factory release",
                    redactor=resolved_redactor,
                )

            attempt = asyncio.create_task(run_release())

            def retain_prerequisite_retry(completed: asyncio.Task[None]) -> None:
                if state["release_dispatched"] or not pre_release_owner:
                    return
                try:
                    completed.result()
                except BaseException:
                    prerequisite = pre_release_owner[0]
                    can_retry = not prerequisite.done()
                    if prerequisite.done():
                        try:
                            prerequisite.result()
                        except BaseException:
                            can_retry = environment_factory_cleanup_retry_available(prerequisite)
                        else:
                            can_retry = True
                    if can_retry:
                        register_environment_factory_cleanup_retry(
                            completed,
                            retry_release_attempt,
                        )

            attempt.add_done_callback(retain_prerequisite_retry)
            return attempt

        release_attempt = start_release_attempt()
        factory_cleanup_quiescent = False

        def retire_after_factory_quiescence() -> None:
            nonlocal factory_cleanup_quiescent
            factory_cleanup_quiescent = True
            if on_quiescent is not None:
                on_quiescent()

        def retry_release_settlement() -> asyncio.Task[None]:
            nonlocal release_attempt
            replacement = retry_environment_factory_cleanup_settlement_task(release_attempt)
            if replacement is not release_attempt:
                release_attempt = replacement
            else:
                for task in _environment_factory_release_retryable_handoffs(release_attempt):
                    retry_environment_factory_cleanup_settlement_task(task)
            return start_release_settlement(release_attempt)

        def retain_successor_retry(
            settlement: asyncio.Task[None],
            owned_release_attempt: asyncio.Task[None],
        ) -> None:
            try:
                settlement.result()
            except BaseException:
                try:
                    owned_release_attempt.result()
                except BaseException:
                    release_succeeded = False
                else:
                    release_succeeded = True
                if (
                    factory_cleanup_quiescent
                    or release_succeeded
                    or environment_factory_cleanup_retry_available(owned_release_attempt)
                    or _environment_factory_release_retryable_handoffs(owned_release_attempt)
                ):
                    register_environment_factory_cleanup_retry(
                        settlement,
                        retry_release_settlement,
                    )

        def start_release_settlement(
            owned_release_attempt: asyncio.Task[None],
        ) -> asyncio.Task[None]:
            async def settle_release() -> None:
                await _settle_environment_factory_release(
                    owned_release_attempt,
                    on_quiescent=retire_after_factory_quiescence,
                )

            settlement = asyncio.create_task(settle_release())
            settlement.add_done_callback(
                lambda completed: retain_successor_retry(completed, owned_release_attempt)
            )
            return settlement

        release_requires_settlement = on_quiescent is not None or bool(pre_release_owner)
        release_task = (
            start_release_settlement(release_attempt)
            if release_requires_settlement
            else release_attempt
        )
        try:
            cancellation = await _await_bounded_environment_factory_release(
                release_task,
                timeout_s=result.release_timeout_s,
                timeout_handoff_task=(release_task if release_requires_settlement else None),
            )
        except BaseException as cleanup_error:
            if release_requires_settlement:
                # The complete release settlement remains the reservation owner whether it
                # failed immediately or is still running after a timeout.
                attach_environment_factory_cleanup_settlement_task(
                    original_error,
                    environment_factory_cleanup_settlement_task(cleanup_error) or release_task,
                )
            elif release_task.done() and _environment_factory_cleanup_handoffs(cleanup_error)[0]:
                # Prompt callback failures need the same grouped successor
                # settlement as callbacks that outlive the release bound.
                attach_environment_factory_cleanup_settlement_task(
                    original_error,
                    start_release_settlement(release_attempt),
                )
            elif (
                settlement_task := environment_factory_cleanup_settlement_task(cleanup_error)
            ) is not None:
                attach_environment_factory_cleanup_settlement_task(
                    original_error,
                    settlement_task,
                )
            else:
                # A dispatched callback failure is not permission to invoke
                # that callback again from a stale terminal-cleanup snapshot.
                # Retain its exact failed attempt; only an authenticated retry
                # handoff may make that unresolved release retryable.
                attach_environment_factory_cleanup_settlement_task(
                    original_error,
                    release_task,
                )
            diagnostic = exception_diagnostic(
                cleanup_error,
                empty_message="environment factory release failed",
                nonportable_message=(
                    "Environment factory release failed with a non-portable diagnostic."
                ),
                redactor=resolved_redactor,
            )
            payload.update(
                {
                    "completed": False,
                    **diagnostic.payload_fields(),
                    "timeout_s": result.release_timeout_s,
                }
            )
            _add_exception_note_safely(
                original_error,
                "Environment factory result release failed after "
                f"{action.value}: {diagnostic.error_type}: {diagnostic.message}.",
            )
            fatal_signal = binding_finalize_fatal_signal(cleanup_error)
            if fatal_signal is not None:
                if fatal_signal is cleanup_error:
                    raise
                raise fatal_signal from cleanup_error
            if binding_finalize_explicit_cancellation(cleanup_error) is not None:
                raise cleanup_error
            primary_cancellation = binding_finalize_explicit_cancellation(original_error)
            if primary_cancellation is not None:
                # An ordinary release failure must not replace the cancellation
                # that entered this cleanup. Keep its exact failure as causal
                # evidence while preserving normal CancelledError handling.
                raise primary_cancellation from failure_control_cause(
                    [original_error, cleanup_error], primary_cancellation
                )
            current_task = asyncio.current_task()
            if current_task is not None and current_task.cancelling():
                # A caller may be carrying an already-delivered signal through
                # cleanup. Retain this failure for that owner, but do not turn
                # cancellation debt into a new, synthetic control signal.
                raise
        else:
            payload["completed"] = True
            if cancellation is not None:
                # Release settlement is authoritative even though caller
                # cancellation must still propagate. Checkpoint it on the
                # original failure before the outer publication layer sees the
                # control signal and before terminal cleanup can redispatch.
                _attach_environment_factory_release_payload(original_error, payload)
                raise cancellation
        return payload
    if action is EnvironmentFactoryReleaseAction.PRESERVE:
        payload.update(
            {
                "completed": False,
                "error": "Durable factory result has no release callback.",
                "error_type": "MissingEnvironmentFactoryRelease",
            }
        )
        _add_exception_note_safely(
            original_error,
            "Environment factory result has durable reconnect state but no release callback; "
            "the runtime left the live allocation untouched rather than closing it terminally.",
        )
        if on_quiescent is not None:

            async def missing_release() -> None:
                raise RuntimeError(
                    "Environment factory result cannot settle failed binding ownership "
                    "without a release callback."
                )

            missing_release_task = asyncio.create_task(missing_release())
            attach_environment_factory_cleanup_settlement_task(
                original_error,
                missing_release_task,
            )
        return payload

    cleanup_errors: list[tuple[str, Exception]] = []

    def retry_fallback_release() -> asyncio.Task[None]:
        if not pre_release_owner:
            raise RuntimeError("Environment fallback release has no prerequisite owner.")
        current = pre_release_owner[0]
        if current.done():
            try:
                current.result()
            except BaseException:
                replacement = retry_environment_factory_cleanup_settlement_task(current)
                if replacement is current:
                    raise RuntimeError(
                        "Environment fallback prerequisite is not retryable."
                    ) from None
                pre_release_owner[0] = replacement
        return start_fallback_release()

    def start_fallback_release() -> asyncio.Task[None]:
        state = {"release_dispatched": False}

        async def run_fallback_release() -> None:
            kept: list[asyncio.Task[None]] = []
            await settle_before_release()
            state["release_dispatched"] = True
            runner = result.environment.runner
            if runner is not None:
                try:
                    await environment_operation_boundary.await_environment_operation(
                        runner.close,
                        operation_name="Environment runner fallback release",
                        redactor=resolved_redactor,
                    )
                except Exception as cleanup_error:
                    cleanup_errors.append(("runner", keep_cleanup_owners(cleanup_error, into=kept)))

            binding = result.environment.binding
            close = getattr(binding, "close", None)
            if callable(close):
                try:

                    async def close_binding() -> None:
                        close_result = close()
                        if inspect.isawaitable(close_result):
                            await close_result

                    await environment_operation_boundary.await_environment_operation(
                        close_binding,
                        operation_name="Environment binding fallback release",
                        redactor=resolved_redactor,
                    )
                except Exception as cleanup_error:
                    cleanup_errors.append(
                        ("binding", keep_cleanup_owners(cleanup_error, into=kept))
                    )
            if kept:  # Settle after every handed-off teardown; keep each one's own retry.
                await asyncio.wait(kept)
                keep_cleanup_owners(kept, into=original_error)
            if not cleanup_errors and on_quiescent is not None:
                on_quiescent()

        task = asyncio.create_task(run_fallback_release())

        def retain_prerequisite_retry(completed: asyncio.Task[None]) -> None:
            if state["release_dispatched"] or not pre_release_owner:
                return
            try:
                completed.result()
            except BaseException:
                prerequisite = pre_release_owner[0]
                can_retry = not prerequisite.done()
                if prerequisite.done():
                    try:
                        prerequisite.result()
                    except BaseException:
                        can_retry = environment_factory_cleanup_retry_available(prerequisite)
                    else:
                        can_retry = True
                if can_retry:
                    register_environment_factory_cleanup_retry(
                        completed,
                        retry_fallback_release,
                    )

        task.add_done_callback(retain_prerequisite_retry)
        return task

    fallback_task = start_fallback_release()
    try:
        cancellation = await _await_bounded_environment_factory_release(
            fallback_task,
            timeout_s=result.release_timeout_s,
            timeout_handoff_task=(fallback_task if pre_release_owner else None),
        )
    except BaseException as cleanup_error:
        attach_environment_factory_cleanup_settlement_task(
            original_error,
            (
                None
                if pre_release_owner
                else environment_factory_cleanup_settlement_task(cleanup_error)
            )
            or fallback_task,
        )
        diagnostic = exception_diagnostic(
            cleanup_error,
            empty_message="environment factory fallback release failed",
            nonportable_message=(
                "Environment factory fallback release failed with a non-portable diagnostic."
            ),
            redactor=resolved_redactor,
        )
        payload.update(
            {
                "completed": False,
                **diagnostic.payload_fields(),
                "timeout_s": result.release_timeout_s,
            }
        )
        if (
            binding_finalize_fatal_signal(cleanup_error) is not None
            or binding_finalize_explicit_cancellation(cleanup_error) is not None
        ):
            # Preserve explicit controls, not just their diagnostic summary.
            # The waiter already classified child-only cancellation separately.
            raise
        current_task = asyncio.current_task()
        if current_task is not None and current_task.cancelling():
            raise
        return payload
    payload["completed"] = not cleanup_errors
    if cleanup_errors:
        diagnostics = [
            (phase, exception_diagnostic(error, redactor=resolved_redactor))
            for phase, error in cleanup_errors
        ]
        details = bound_diagnostic_text(
            "; ".join(
                f"{phase}: {diagnostic.error_type}: {diagnostic.message}"
                for phase, diagnostic in diagnostics
            )
        )
        payload["error"] = details
        payload["error_type"] = diagnostics[0][1].error_type
        _add_exception_note_safely(
            original_error,
            f"Environment factory fallback release incomplete after {action.value}: {details}.",
        )
    if cancellation is not None:
        if payload["completed"] is True:
            _attach_environment_factory_release_payload(original_error, payload)
        elif cleanup_errors:
            # The bounded waiter completed, but individual fallback steps may
            # have failed. Carry their originals through the release boundary
            # alongside the actually delivered caller signal.
            raise BaseExceptionGroup(
                "Environment fallback release failed after caller cancellation.",
                [cancellation, *(error for _phase, error in cleanup_errors)],
            )
        raise cancellation
    return payload


def _add_exception_note_safely(error: BaseException, note: str) -> None:
    """Attach runtime-owned portable context without invoking subclass accessors."""

    try:
        BaseException.add_note(error, bound_diagnostic_text(note))
    except BaseException:
        return


async def _await_bounded_environment_factory_release(
    task: asyncio.Task[None],
    *,
    timeout_s: float,
    timeout_handoff_task: asyncio.Task[None] | None = None,
) -> asyncio.CancelledError | None:
    """Finish a factory release despite cancellation, within its declared bound."""

    cancellation: asyncio.CancelledError | None = None
    current_task = asyncio.current_task()
    cancellation_baseline = 0 if current_task is None else current_task.cancelling()

    def release_result() -> None:
        try:
            task.result()
        except asyncio.CancelledError as child_cancellation:
            if current_task is None or current_task.cancelling() <= cancellation_baseline:
                raise unexpected_child_cancellation_error(
                    child_cancellation, operation="Environment factory release"
                ) from None
            raise

    deadline = asyncio.get_running_loop().time() + timeout_s
    try:
        while not task.done():
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                error = TimeoutError(
                    f"Environment factory result release did not complete within {timeout_s:g} seconds."
                )
                attach_environment_factory_cleanup_settlement_task(
                    error,
                    timeout_handoff_task or _defer_timed_out_environment_factory_release(task),
                )
                raise error
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=remaining)
            except asyncio.CancelledError as exc:
                if task.cancelled() and (
                    current_task is None or current_task.cancelling() <= cancellation_baseline
                ):
                    release_result()
                cancellation = exc
                if task.done():
                    release_result()
            except TimeoutError as exc:
                if task.done():
                    release_result()
                    break
                error = TimeoutError(
                    f"Environment factory result release did not complete within {timeout_s:g} seconds."
                )
                attach_environment_factory_cleanup_settlement_task(
                    error,
                    timeout_handoff_task or _defer_timed_out_environment_factory_release(task),
                )
                raise error from exc
        release_result()
    except BaseException as error:
        if cancellation is None or error is cancellation:
            raise
        # Only a signal delivered while this waiter owns the await is current.
        # Preserve a simultaneous/later failure and its exact settlement handoff.
        failure = BaseExceptionGroup(
            "Environment release failed after caller cancellation.",
            [cancellation, error],
        )
        if (settlement := environment_factory_cleanup_settlement_task(error)) is not None:
            attach_environment_factory_cleanup_settlement_task(failure, settlement)
        raise failure from None
    return cancellation


def _environment_factory_cleanup_handoffs(
    error: BaseException,
) -> tuple[tuple[asyncio.Task[None], ...], tuple[BaseException, ...]]:
    """Split grouped cleanup failures into owned successors and unresolved leaves."""

    pending = [error]
    tasks: list[asyncio.Task[None]] = []
    failures: list[BaseException] = []
    while pending:
        candidate = pending.pop()
        task = environment_factory_cleanup_settlement_task(candidate)
        if task is not None:
            tasks.append(task)
            continue
        if isinstance(candidate, BaseExceptionGroup):
            children = exception_group_children(candidate)
            if children is not None:
                pending.extend(reversed(children))
                continue
        failures.append(candidate)
    return tuple(dict.fromkeys(tasks)), tuple(failures)


def _environment_factory_release_retryable_handoffs(
    release_task: asyncio.Task[None],
) -> tuple[asyncio.Task[None], ...]:
    """Find retryable cleanup owners below one completed public release call."""

    pending = [release_task]
    seen: set[asyncio.Task[None]] = set()
    retryable: list[asyncio.Task[None]] = []
    while pending:
        task = pending.pop()
        if task in seen or not task.done():
            continue
        seen.add(task)
        try:
            task.result()
        except BaseException as error:
            nested, _ = _environment_factory_cleanup_handoffs(error)
        else:
            continue
        for nested_task in nested:
            if environment_factory_cleanup_retry_available(nested_task):
                retryable.append(nested_task)
            else:
                pending.append(nested_task)
    return tuple(dict.fromkeys(retryable))


def _defer_timed_out_environment_factory_release(
    release_task: asyncio.Task[None],
) -> asyncio.Task[None]:
    """Follow a timed-out release through any later cleanup-owner handoff."""

    return asyncio.create_task(
        _settle_environment_factory_release(release_task),
        name="cayu-timed-out-environment-factory-release-settlement",
    )


async def _settle_environment_factory_release(
    release_task: asyncio.Task[None],
    *,
    on_quiescent: Callable[[], None] | None = None,
) -> None:
    """Follow one release through authenticated successor cleanup owners.

    This task is the lifecycle's cleanup owner, not an interruptible waiter.
    Cancellation stops neither opaque factory work nor its successor owners, so
    the task completes from their authoritative outcome. If cancellation races
    a failure, preserve both without turning the owner into a cancelled task;
    once every owner and ``on_quiescent`` succeed, the cleanup is settled.
    """

    pending = [(release_task, False)]
    seen: set[asyncio.Task[None]] = set()
    active: set[asyncio.Task[None]] = set()
    failures: list[BaseException] = []
    cancellation: asyncio.CancelledError | None = None
    while pending:
        task, exiting = pending.pop()
        if exiting:
            active.remove(task)
            continue
        if task in seen:
            continue
        seen.add(task)
        active.add(task)
        pending.append((task, True))
        outcome = await await_shielded_task_outcome(task)
        error = outcome.error
        cancellation = cancellation or outcome.cancellation
        if error is None:
            continue
        nested, unresolved = _environment_factory_cleanup_handoffs(error)
        if any(task in active for task in nested):
            # Only a handoff to an ancestor in the active chain is cyclic;
            # completed shared dependencies need not be settled again.
            # A cyclic owner supplies no new proof of quiescence. Preserve its
            # original failure so lifecycle capacity remains fenced.
            failures.append(_environment_factory_cleanup_failure(error))
        pending.extend((task, False) for task in nested if task not in seen)
        failures.extend(_environment_factory_cleanup_failure(failure) for failure in unresolved)
    if failures:
        failure: BaseException = (
            failures[0]
            if len(failures) == 1
            else BaseExceptionGroup(
                "Environment factory cleanup settlement chain failed.",
                failures,
            )
        )
        if cancellation is not None:
            raise BaseExceptionGroup(
                "Environment factory cleanup settlement failed after cancellation.",
                [cancellation, failure],
            ) from failure
        raise failure
    if on_quiescent is not None:
        try:
            on_quiescent()
        except BaseException as failure:
            if cancellation is not None:
                raise BaseExceptionGroup(
                    "Environment factory ownership release failed after cancellation.",
                    [cancellation, failure],
                ) from failure
            raise


def _environment_factory_cleanup_failure(error: BaseException) -> BaseException:
    """Classify child-only cancellation without claiming caller cancellation."""

    if isinstance(error, asyncio.CancelledError):
        return unexpected_child_cancellation_error(
            error,
            operation="Environment factory cleanup settlement",
        )
    return error
