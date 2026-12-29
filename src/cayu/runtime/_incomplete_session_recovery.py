"""Recover incomplete sessions under shared claim and finalization authority."""

from __future__ import annotations

import base64
import binascii
import contextlib
import functools
import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from itertools import takewhile
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID, uuid4, uuid5

from cayu._application_provider_registry import ProviderNotRegistered
from cayu._validation import (
    canonical_durable_json_bytes,
    copy_durable_json_value,
    copy_durable_metadata,
    copy_durable_record,
    copy_json_value,
    require_clean_nonblank,
)
from cayu.approvals.actors import resolution_actor_payload
from cayu.approvals.tools import (
    PendingToolApproval,
    ToolApprovalDecision,
    ToolApprovalRequest,
)
from cayu.approvals.user_input import (
    PENDING_USER_INPUT_CHECKPOINT_KEY,
    USER_INPUT_RESOLUTION_INTENT_CHECKPOINT_KEY,
    PendingUserInput,
    UserInputPauseState,
    _user_input_lifecycle_authority_from_owned_checkpoint,
    ambiguous_pending_user_input_from_checkpoint,
    pause_belongs_to_invocation,
    pending_user_input_interruption_payload,
    public_pending_user_input_event_payload,
    user_input_lifecycle_authority_from_checkpoint,
)
from cayu.approvals.wakes import (
    PENDING_WAKE_CHECKPOINT_KEY,
    WAKE_SCHEDULED_INTERRUPTION_TYPE,
    PendingSessionWake,
    pending_session_wake_digest,
    pending_session_wake_from_checkpoint,
    public_pending_wake_payload,
)
from cayu.budgets.base import (
    BudgetPolicy,
    copy_budget_policy,
)
from cayu.collaboration.access import CollaborationAccessContext
from cayu.context.structured_output_checks import StructuredOutputChecks
from cayu.deadlines import (
    ExecutionDeadlineExceeded,
    task_event_deadline_from_metadata,
    waiting_for_a_person_counts,
)
from cayu.environments.factory import EnvironmentFactoryOperation
from cayu.events import (
    Event,
    EventType,
    copy_event,
    event_with_runtime_generated_id,
    event_with_runtime_nested_payload_authority,
    event_with_runtime_payload_authority,
)
from cayu.execution_profiles import (
    ExecutionProfileComponentClass,
    ExecutionProfileIdentity,
)
from cayu.messages import detach_message
from cayu.observability.hooks import RuntimeHookPhase
from cayu.providers.base import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.providers.operations import ProviderOperationAdapter, ProviderOperationMode
from cayu.providers.retry_policy import RetryPolicy
from cayu.releases import release_event_fields
from cayu.resource_access import ResourceAccessPolicy, resource_recovery
from cayu.runtime import _approval_support as approval_support
from cayu.runtime import (
    _closed_subagent_calls,
    _owed_copy_back,
    _sandbox_discard,
    _unsaved_bind,
)
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime import _tool_call_replay as tool_call_replay
from cayu.runtime import _tool_execution as tool_execution
from cayu.runtime import _tool_round_recovery as tool_round_recovery
from cayu.runtime._abandoned_session_recovery import (
    orphan_reconciliation_mark,
    reconciles_orphan,
)
from cayu.runtime._abandoned_tool_result_publication import (
    AbandonedToolResults,
    publish_abandoned_tool_results,
)
from cayu.runtime._completed_producer_turn import recovery_saved_completed_turn
from cayu.runtime._completion_recovery_check import CopyBackAlreadyFinished
from cayu.runtime._continuation_task_failure import (
    ApprovalTaskFailureIdentity,
    approval_task_failure_payload,
    approval_task_recovery_terminalization_request,
    closed_approval_failure_identity,
    closed_approval_failure_is_unfinished,
    closed_approval_task_id,
    load_direct_task_failure_replay,
    load_durable_approval_failure_event,
    provider_operation_task_failure_payload,
    runtime_task_terminalization_idempotency_key,
)
from cayu.runtime._delegated_event_stream import _close_delegated_event_stream
from cayu.runtime._diagnostics import (
    ExceptionDiagnostic,
    bound_diagnostic_text,
    exception_diagnostic,
    task_failure_payload_from_diagnostic,
)
from cayu.runtime._durable_subagents import (
    durable_subagent_submission_from_checkpoint,
    durable_subagent_submission_receipt_from_checkpoint,
    durable_subagent_submission_seed_from_checkpoint,
    durable_subagent_submissions_from_checkpoint,
    require_durable_subagent_intent_matches_seed,
    require_durable_subagent_receipt_matches_intent,
    require_durable_subagent_receipt_matches_seed,
)
from cayu.runtime._durable_tool_round import (
    DeferredInteractionInput,
)
from cayu.runtime._environment_lifecycle import (
    EnvironmentBindingFinalizeResult,
    EnvironmentLifecycle,
)
from cayu.runtime._event_writer import (
    RuntimeEventWriter,
)
from cayu.runtime._execution_profile_continuation import ExecutionProfileContinuation
from cayu.runtime._failure_ownership import live_failure_owner, recovering_now
from cayu.runtime._foreground_child_stop import round_outlived_interaction
from cayu.runtime._foreground_subagent_recovery import ForegroundSubagentRecoveryRequired
from cayu.runtime._held_tool_call_stop import TakenRounds, taken_calls
from cayu.runtime._interruption_coordinator import (
    _PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY,
    _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY,
)
from cayu.runtime._invocation_lifecycle import (
    InvocationContext,
    reconstruct_invocation_context,
)
from cayu.runtime._model_completion_contracts import (
    ModelCompletionBoundaryReconciliation,
    ModelCompletionManualRecoveryRequired,
    model_completion_recovery_context_from_stage,
)
from cayu.runtime._model_completion_recovery import (
    ModelCompletionRecovery,
)
from cayu.runtime._orphan_final_answer import complete_orphaned_final_answer
from cayu.runtime._pending_profile_adoption import CLOSED_APPROVAL_REPLAY_DEFERRED_CLASSES
from cayu.runtime._pending_tool_round_recovery import (
    PendingToolRoundRecovery,
    RegisteredAgentResolver,
    RegisteredEnvironmentResolver,
    _environment_name,
    _matches_recoverable_subagent_child,
)
from cayu.runtime._provider_disposition_recovery import (
    ProviderDispositionRecovery,
)
from cayu.runtime._recovery_admission import (
    RecoveryAdmission,
    RecoveryMutationHook,
    _RecoveryInvocationSemantics,
)
from cayu.runtime._recovery_claims import (
    _IncompleteRecoveryClaim,
    _IncompleteRecoveryClaimLost,
)
from cayu.runtime._recovery_ownership import (
    RecoveryOwnership,
)
from cayu.runtime._recovery_requests import (
    ProviderOperationFailureRequest,
    RecoveryInterruptionRequest,
    RecoverySessionRunRequest,
    RecoveryTaskEventRequest,
    RecoveryTerminalEventRequest,
)
from cayu.runtime._run_limits import (
    ModelCompletionBudgetSettlementPending,
    RunLimitController,
    SessionUsageTracker,
    recovered_call_settlement,
)
from cayu.runtime._session_abandonment import (
    EXPIRED_APPROVAL_DENIAL_REASON,
    STRANDED_APPROVAL_DENIAL_REASON,
    InterruptionUnfinished,
    StagedRetirementConflict,
    _repair_actions,
    abandoned_session_from_checkpoint,
    abandoned_session_record,
    has_stored_opaque_difference,
    held_work,
    stranded_approval_denial,
    stranded_approval_failure_event,
)
from cayu.runtime._session_control import (
    SessionControl,
)
from cayu.runtime._session_engine import SessionEngine
from cayu.runtime._session_finalization import (
    SessionFinalization,
    _checkpoint_with_pending_session_interrupt,
    _provider_operation_owns_model_completion,
    _recovery_task_event,
)
from cayu.runtime._session_task_lifecycle import SessionTaskLifecycle
from cayu.runtime._stopped_turn_copy_back import (
    copied_back_outcome,
    copy_back_is_done,
    record_stopped_turn_copy_back,
)
from cayu.runtime._structured_output_tool_round import has_recoverable_structured_output_round
from cayu.runtime._task_store_operation_boundary import (
    task_store_interrupted_handoff_capability_is_complete,
)
from cayu.runtime._terminal_event_publication import (
    TerminalEventPublication,
    _bind_terminal_event_to_run_operation,
)
from cayu.runtime._terminal_evidence_finalization import (
    _RECOVERY_RESUMABLE_SESSION_STATUSES,
    TerminalEvidenceFinalization,
)
from cayu.runtime._terminal_evidence_reader import (
    _provider_cancellation_interrupt_payload,
)
from cayu.runtime._tool_completion import (
    load_recorded_tool_completion_policy,
    pending_round_has_completion_success,
    recorded_terminal_tool_completion_payload,
    recorded_tool_completion_result,
    tool_completion_requires_execution,
)
from cayu.runtime._tool_effect_preparation_recovery import (
    settle_prepared_tool_effects,
)
from cayu.runtime._tool_effect_state import (
    ToolEffectReconciliationRequired,
    ToolEffectStateOwner,
)
from cayu.runtime._tool_invocation.admission import (
    ToolApprovalRequired,
)
from cayu.runtime._transcript_view import DurableTranscript
from cayu.runtime._unreplayable_tool_round import (
    checkpoint_without_pending_tool_round,
    pop_abandoned_round_model_step_pointer,
    retain_abandoned_unreplayable_tool_round,
)
from cayu.runtime._user_input_recovery_evidence import UserInputRecoveryEvidence
from cayu.runtime._work_attempt_invocation import WorkAttemptInvocationAuthority
from cayu.runtime._work_attempt_session_mutation import record_work_attempt_execution_stop
from cayu.runtime._workspace_observation_recovery import (
    WorkspaceObservationRecovery,
)
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
from cayu.runtime.loop_policies import LoopPolicy
from cayu.runtime.provider_operations import (
    ProviderOperationEvidenceError,
    ProviderOperationPendingDisposition,
    ProviderOperationResolutionAction,
    ProviderOperationResolutionResult,
    ProviderOperationUnavailableReason,
    RecoverableProviderOperation,
    RecoverableProviderOperationStart,
    checkpoint_with_provider_operation_disposition_execution_owner,
    checkpoint_without_pending_provider_operation_disposition,
    load_pending_provider_operation_disposition,
    load_recoverable_provider_operation,
    load_recoverable_provider_operation_start,
    provider_operation_duplicate_request_risk,
    provider_operation_resolution_outcome_event_id,
)
from cayu.runtime.tool_completion import ToolCompletionResult
from cayu.sessions import _completion_finalization as completion_finalization
from cayu.sessions import _model_completion_publication as model_completion_publication
from cayu.sessions import _pending_approval_reader as pending_approval_reader
from cayu.sessions import _pending_tool_round as pending_rounds
from cayu.sessions import _pending_tool_round_reader as pending_round_reader
from cayu.sessions import _staged_tool_terminal_reader as staged_terminal_reader
from cayu.sessions._abandonment_checkpoint import ABANDONED_SESSION_CHECKPOINT_KEY
from cayu.sessions._checkpoint_mutations import (
    SessionRuntimePublicationConflict,
    runtime_publication_checkpoint_value_digest,
)
from cayu.sessions._checkpoint_preservation import _invocation_lifecycle_authority_read_scope
from cayu.sessions._durable_operation_ownership import DurableOperationOwnership
from cayu.sessions._execution_profile_checkpoint import (
    EXECUTION_PROFILE_METADATA_KEY,
    ActiveInvocationExecutionProfile,
    active_invocation_execution_profile_from_checkpoint,
    active_invocation_execution_profile_is_released,
    active_invocation_execution_profile_matches_session_epoch,
    execution_profile_from_session_metadata,
)
from cayu.sessions._invocation_lifecycle import (
    invocation_lifecycle_receipt_history_present,
    require_invocation_rebind_lineage,
    require_released_invocation_command_authority,
)
from cayu.sessions._invocation_scope import (
    _activate_session_interaction,
    _deactivate_session_interaction,
)
from cayu.sessions._invocation_terminal_decision import (
    InvocationTerminalDecision,
    InvocationTerminalOutcome,
    invocation_terminal_decision_from_checkpoint,
    invocation_terminal_decision_matches_active_profile,
    invocation_terminal_decision_matches_recovery_profile,
    settled_invocation_terminal_decision_from_checkpoint,
)
from cayu.sessions._model_stage import ActiveModelCompletionStage, ModelCompletionStage
from cayu.sessions._paired_writes import OUTCOME_SESSION_STATUS, owed_decision_of_status
from cayu.sessions._runtime_publication import RuntimePublicationReceipt
from cayu.sessions._terminal_evidence import (
    _INTERRUPTION_TYPE_OPERATOR_REQUESTED,
    _INTERRUPTION_TYPE_RUNTIME_INTERRUPTED,
    _INTERRUPTION_TYPE_TOOL_APPROVAL_REQUIRED,
    _INTERRUPTION_TYPE_USER_INPUT_REQUIRED,
    INTERRUPTION_REASON_PRODUCER_COMPLETED,
    _session_run_operation_from_checkpoint,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.interactions import (
    INTERACTION_LIFECYCLE_EVENT_TYPES,
)
from cayu.sessions.invocation import (
    SessionExecutionSource,
    SessionInvocationBinding,
    inherited_session_invocation,
)
from cayu.sessions.pending_action_contracts import PendingActionQuery
from cayu.sessions.pending_actions import round_evidence_record, unresolved_round_call_ids
from cayu.sessions.queries import MAX_SESSION_LIST_CURSOR_BYTES, SessionOrder, SessionQuery
from cayu.sessions.records import (
    CheckpointTransform,
    EventRecord,
    PendingActionKind,
    Session,
    SessionStatus,
    SessionStatusConflict,
    _queued_dispatch_session_instance_fingerprint,
)
from cayu.sessions.recovery import (
    MAX_INCOMPLETE_SESSIONS_RECOVERY_CURSOR_BYTES,
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
    IncompleteSessionRecoveryResult,
    IncompleteSessionsRecoveryPage,
    IncompleteSessionsRecoveryRequest,
    SessionRunEnding,
    _active_unexpired_incomplete_recovery_claim_id,
    _incomplete_recovery_claim_from_checkpoint,
)
from cayu.sessions.store import SessionStore
from cayu.tasks.cancellation import _task_cancellation_requested
from cayu.tasks.dispatch import (
    _new_prepared_subagent_dispatch_envelope,
    _require_dispatch_task_authority,
    _task_matches_queued_dispatch,
)
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import Task, TaskStatus, copy_task
from cayu.tasks.store import TaskStore
from cayu.tasks.terminalization import TaskTerminalizationRequest, TaskTerminalKind
from cayu.vaults.redaction import SecretRedactor
from cayu.workspaces.observation_recovery import (
    await_workspace_observation_store_read,
    workspace_observations_from_checkpoint,
)

# A failed session's retained round: the events that say a call started or how it ended.
_FAILED_ROUND_LEDGER_EVENT_TYPES = (
    EventType.TOOL_CALL_STARTED,
    EventType.TOOL_CALL_COMPLETED,
    EventType.TOOL_CALL_FAILED,
    EventType.TOOL_CALL_BLOCKED,
    EventType.TOOL_CALL_APPROVAL_DENIED,
)
_FAILED_ROUND_LEDGER_PAGE = 100

_COMPLETION_FINALIZATION_TASK_EVENT_NAMESPACE = UUID("ae86f400-31e6-4cd2-95f3-7d6f115c21a1")

_PROVIDER_OPERATION_UNAVAILABLE_INTERRUPT_NAMESPACE = UUID("c7b311fa-d36b-4ecb-a93a-c96e4c047f01")

_STRANDED_APPROVAL_DENIAL_NAMESPACE = UUID("951440b9-3a08-4b67-b436-b5310cc4c832")

_INCOMPLETE_RECOVERY_CURSOR_VERSION = 1

_INCOMPLETE_RECOVERY_MAX_STORE_PAGES = 10

_INCOMPLETE_RECOVERY_STATUS_ORDER = (
    # Process the target status before states recovery can move into it, so a
    # continuation page cannot rediscover a session this sweep interrupted.
    SessionStatus.INTERRUPTED,
    SessionStatus.INTERRUPTING,
    SessionStatus.RUNNING,
    SessionStatus.PENDING,
    SessionStatus.FAILED,
    SessionStatus.COMPLETED,
)

_UNREPLAYABLE_TOOL_ROUND_ARCHIVE_SESSION_STATUSES = frozenset(
    {
        SessionStatus.INTERRUPTING,
        SessionStatus.INTERRUPTED,
        SessionStatus.FAILED,
    }
)


class _UnregisteredProvider(ModelProvider):
    """Stands in for the provider an abandoned session recorded, gone from this app.

    Finishing an abandonment publishes terminal evidence and releases the environment
    binding; it calls no model. Any call that would reach the provider is refused.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        del request
        raise ProviderNotRegistered(self.name)


@dataclass(frozen=True)
class _ClosedApprovalAwaitingModel:
    """A tool approval whose round closed durably with no model step after it."""

    close_event: Event
    close_sequence: int
    receipt: RuntimePublicationReceipt
    identity: ApprovalTaskFailureIdentity

    @property
    def task_id(self) -> str | None:
        return closed_approval_task_id(self.receipt.intent)


# The coordinator's closed-approval failure path (``_finish_closed_approval_failure``).
_ClosedApprovalFailure = Callable[..., AsyncGenerator[Event, None]]
_OwedApprovalHooks = Callable[[Session], Awaitable[list[Event]]]


_RetainedWork = tuple[
    PendingToolApproval | None,
    PendingUserInput | None,
    pending_rounds.PendingToolRound | None,
    PendingSessionWake | None,
]


@dataclass(frozen=True)
class _OrphanedModelCall:
    """A model call a lost run left unfinished, which abandoning settles."""

    stage: ModelCompletionStage
    # Whether the call reached its provider.
    dispatched: bool
    # Whether a background provider operation runs the call, and the operation and
    # its registered provider when the operation has a durable identity to cancel.
    background: bool = False
    operation: RecoverableProviderOperation | None = None
    provider: runtime_records.RegisteredProvider | None = None

    @property
    def answered(self) -> bool:
        """Whether the provider's answer is recorded, though not yet published."""

        return self.stage.state == "completed"

    @staticmethod
    def identity(call: _OrphanedModelCall | None) -> tuple[Any, ...] | None:
        if call is None:
            return None
        return (
            call.stage.stage_id,
            call.stage.preparation_digest,
            call.stage.state,
            call.dispatched,
            call.background,
            None if call.operation is None else call.operation.state.operation_id,
        )

    def record(self, *, cancellation: str | None) -> dict[str, Any]:
        """The abandonment record's account of the call and how it was settled."""

        intent = self.stage.intent
        outcome = (
            "cancelled"
            if cancellation == "cancelled"
            else "unknown"
            if self.dispatched
            else "not_dispatched"
        )
        if self.answered:
            # An auxiliary call recovery recorded as unknown is published as unknown.
            publication = self.stage.publication
            outcome = (
                "unknown"
                if publication is not None
                and publication.events
                and publication.events[0].payload.get("auxiliary_outcome") == "outcome_unknown"
                else "published"
            )
        record: dict[str, Any] = {
            "stage_id": self.stage.stage_id,
            # An auxiliary call runs within its parent's model step.
            "model_step_id": str(
                intent.get("model_step_id", self.stage.logical_step_id)
                if self.stage.purpose == "auxiliary-inference"
                else self.stage.logical_step_id
            ),
            "model_attempt_id": str(intent.get("model_attempt_id", "")),
            "provider_name": str(intent.get("provider_name", "")),
            "dispatched": self.dispatched,
            "purpose": self.stage.purpose,
            "outcome": outcome,
        }
        if self.background:
            record["provider_operation"] = {
                "operation_id": (
                    None if self.operation is None else self.operation.state.operation_id
                ),
                "cancellation": cancellation or "not_requested",
            }
        return record


@dataclass
class _ProviderDispositionAdmission:
    """The resolution this recovery actually claimed, if any."""

    pending: ProviderOperationPendingDisposition | None = None


@dataclass(frozen=True)
class _OrphanedDisposition:
    """A provider-operation disposition a lost run accepted and didn't finish."""

    pending: ProviderOperationPendingDisposition
    result: ProviderOperationResolutionResult

    @staticmethod
    def identity(
        disposition: _OrphanedDisposition | None,
    ) -> ProviderOperationPendingDisposition | None:
        return None if disposition is None else disposition.pending

    def record(self) -> dict[str, Any]:
        return {
            "stage_id": self.pending.stage_id,
            "resolution_id": self.pending.resolution_id,
            "action": self.pending.action.value,
        }


if TYPE_CHECKING:
    from cayu._application_environment_maintenance import SessionEnvironments
    from cayu.runtime._external_execution_to_wait import _ExternalExecutionToWait
    from cayu.runtime._held_tool_calls import HeldToolCalls


def _recovered_wake_payload(wake: PendingSessionWake) -> dict[str, Any]:
    """Restore the scheduled interruption without answering the parked call."""

    continuation = wake.continuation
    return {
        "model_step_id": continuation.model_step_id,
        "model_attempt_id": continuation.model_attempt_id,
        "tool_round_id": continuation.tool_round_id,
        "interruption_type": WAKE_SCHEDULED_INTERRUPTION_TYPE,
        "wake_id": wake.wake_id,
        "tool_call_id": continuation.tool_call_id,
        "source_run_epoch": continuation.source_run_epoch,
        "pause_digest": pending_session_wake_digest(wake),
        "wake": public_pending_wake_payload(wake),
        "continuation": public_pending_user_input_event_payload(continuation),
    }


def _require_undecided_orphan(
    session: Session, checkpoint: dict[str, Any] | None, *, owes_nothing: str | None = None
) -> dict[str, Any] | None:
    """Leave an elected terminal outcome to the invocation's own recovery path.

    ``owes_nothing`` names the one published stop that proved it owes no copy-back.
    """

    settled = settled_invocation_terminal_decision_from_checkpoint(checkpoint)
    if (
        invocation_terminal_decision_from_checkpoint(checkpoint) is not None
        or (
            _stop_followed_its_close(session, checkpoint)
            and (settled is None or settled.terminal_event_id != owes_nothing)
        )
        or (
            # A stop that waits for a copy-back, which its environment has to make.
            session.status is SessionStatus.INTERRUPTING
            and completion_finalization.PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY
            in (checkpoint or {})
        )
    ):
        raise SessionStatusConflict(
            "A terminal outcome has already been elected; recover the session with its "
            "environment and provider registered."
        )
    return checkpoint


def owes_interruption(checkpoint: dict[str, Any] | None) -> bool:
    """Whether the interruption of an interrupted session is stored but not finished.

    An ending of another kind on top of it would contradict it.
    """

    return (
        _PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY in (checkpoint or {})
        or _session_run_operation_from_checkpoint(checkpoint) is not None
    )


_RECORDED_STOP_ENVIRONMENT_CLASSES = frozenset(
    {
        ExecutionProfileComponentClass.EXECUTION_ENVIRONMENT,
        ExecutionProfileComponentClass.EGRESS_AUTHORITY,
    }
)


def _records_stop_of_invocation(
    session: Session,
    checkpoint: dict[str, Any] | None,
    active_profile: ActiveInvocationExecutionProfile | None,
) -> bool:
    """Whether an interrupting session holds its own invocation's decided stop.

    The stop must still close that invocation's open interaction. One decided after the
    interaction closed is recovered only under the profile that decided it.
    """

    decision = invocation_terminal_decision_from_checkpoint(checkpoint)
    return (
        session.status is SessionStatus.INTERRUPTING
        and active_profile is not None
        and decision is not None
        and decision.outcome is InvocationTerminalOutcome.INTERRUPTED
        and decision.interaction_event_id is not None
        and decision.interaction_id == active_profile.interaction_id
        and invocation_terminal_decision_matches_recovery_profile(
            decision,
            session_id=session.id,
            session_instance_id=session.instance_id,
            current_run_epoch=session.run_epoch,
            interaction_id=active_profile.interaction_id,
            execution_profile_fingerprint=active_profile.profile.fingerprint,
        )
    )


def _stop_followed_its_close(session: Session, checkpoint: dict[str, Any] | None) -> bool:
    """Whether an unfinished stop was decided once its turn's interaction had closed."""

    decision = invocation_terminal_decision_from_checkpoint(
        checkpoint
    ) or settled_invocation_terminal_decision_from_checkpoint(checkpoint)
    return (
        session.status is SessionStatus.INTERRUPTING
        and decision is not None
        and decision.interaction_event_id is None
    )


def _closed_interaction_of_stop(
    session: Session,
    checkpoint: dict[str, Any] | None,
    active_profile: ActiveInvocationExecutionProfile | None,
) -> str | None:
    """The interaction event that closed before this invocation's unfinished stop.

    The stop may be decided only, or already published with just the terminal status
    missing.
    """

    decision = invocation_terminal_decision_from_checkpoint(
        checkpoint
    ) or settled_invocation_terminal_decision_from_checkpoint(checkpoint)
    if (
        session.status is not SessionStatus.INTERRUPTING
        or active_profile is None
        or decision is None
        or decision.outcome is not InvocationTerminalOutcome.INTERRUPTED
        or decision.interaction_event_id is not None
        or not invocation_terminal_decision_matches_recovery_profile(
            decision,
            session_id=session.id,
            session_instance_id=session.instance_id,
            current_run_epoch=session.run_epoch,
            interaction_id=active_profile.interaction_id,
            execution_profile_fingerprint=active_profile.profile.fingerprint,
        )
    ):
        return None
    return decision.predecessor_interaction_event_id


logger = logging.getLogger(__name__)


class _RecoveryPreflightMutationRequired(RuntimeError):
    """Internal sentinel proving that recovery reached its first write boundary."""


IncompleteRecoveryScopeHook = Callable[[str], Awaitable[None]]
AbandonedModelRecoveryHook = Callable[[Session, InvocationContext], Awaitable[tuple[Event, ...]]]

# Checks a tool-approval decision's human review against a checkpoint; accepted
# requests skip the content check (RecoveryCoordinator.require_tool_approval_review).
ToolApprovalReviewCheck = Callable[..., None]
IncompleteRecoveryResultHook = Callable[
    [IncompleteSessionRecoveryResult, InvocationContext | None],
    Awaitable[IncompleteSessionRecoveryResult],
]


def _incomplete_recovery_request_fingerprint(
    request: IncompleteSessionsRecoveryRequest,
) -> str:
    material = {
        "statuses": sorted(status.value for status in request.statuses),
        "inactive_for_seconds": request.inactive_for_seconds,
        "reason": request.reason,
        "metadata": request.metadata,
    }
    return sha256(
        canonical_durable_json_bytes(material, "incomplete sessions recovery cursor")
    ).hexdigest()


def _encode_incomplete_recovery_cursor(
    *,
    status: SessionStatus,
    session_cursor: str | None,
    request: IncompleteSessionsRecoveryRequest,
) -> str:
    if status not in request.statuses:
        raise ValueError("Recovery cursor status is not part of the request.")
    encoded_session_cursor: str | None = None
    if session_cursor is not None:
        session_cursor = require_clean_nonblank(session_cursor, "session cursor")
        session_cursor_bytes = session_cursor.encode("utf-8")
        if len(session_cursor_bytes) > MAX_SESSION_LIST_CURSOR_BYTES:
            raise ValueError(
                "Session-store recovery cursor exceeds its "
                f"{MAX_SESSION_LIST_CURSOR_BYTES}-byte contract."
            )
        encoded_session_cursor = base64.urlsafe_b64encode(session_cursor_bytes).decode("ascii")
    material = {
        "version": _INCOMPLETE_RECOVERY_CURSOR_VERSION,
        "status": status.value,
        "session_cursor_b64": encoded_session_cursor,
        "request_fingerprint": _incomplete_recovery_request_fingerprint(request),
    }
    encoded = base64.urlsafe_b64encode(
        canonical_durable_json_bytes(material, "incomplete sessions recovery cursor")
    ).decode("ascii")
    if len(encoded.encode("ascii")) > MAX_INCOMPLETE_SESSIONS_RECOVERY_CURSOR_BYTES:
        raise RuntimeError("Incomplete-session recovery cursor exceeds its byte limit.")
    return encoded


def _decode_incomplete_recovery_cursor(
    cursor: str,
    *,
    request: IncompleteSessionsRecoveryRequest,
) -> tuple[SessionStatus, str | None]:
    try:
        if len(cursor.encode("utf-8")) > MAX_INCOMPLETE_SESSIONS_RECOVERY_CURSOR_BYTES:
            raise ValueError("Incomplete-session recovery cursor exceeds its byte limit.")
        encoded_cursor = cursor.encode("ascii")
        raw = base64.b64decode(
            encoded_cursor,
            altchars=b"-_",
            validate=True,
        )
        if base64.urlsafe_b64encode(raw) != encoded_cursor:
            raise ValueError("Non-canonical incomplete-session recovery cursor.")
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeError, binascii.Error, ValueError) as exc:
        raise ValueError("Invalid incomplete-session recovery cursor.") from exc
    expected_keys = {
        "version",
        "status",
        "session_cursor_b64",
        "request_fingerprint",
    }
    if type(decoded) is not dict or set(decoded) != expected_keys:
        raise ValueError("Invalid incomplete-session recovery cursor.")
    if (
        type(decoded["version"]) is not int
        or decoded["version"] != _INCOMPLETE_RECOVERY_CURSOR_VERSION
    ):
        raise ValueError("Unsupported incomplete-session recovery cursor version.")
    try:
        status = SessionStatus(decoded["status"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid incomplete-session recovery cursor status.") from exc
    if status not in request.statuses:
        raise ValueError("Incomplete-session recovery cursor does not match the request.")
    if type(decoded["request_fingerprint"]) is not str or decoded[
        "request_fingerprint"
    ] != _incomplete_recovery_request_fingerprint(request):
        raise ValueError("Incomplete-session recovery cursor does not match the request.")
    encoded_session_cursor = decoded["session_cursor_b64"]
    session_cursor: str | None = None
    if encoded_session_cursor is not None:
        if type(encoded_session_cursor) is not str:
            raise ValueError("Invalid incomplete-session recovery cursor.")
        try:
            encoded_session_cursor_bytes = encoded_session_cursor.encode("ascii")
            session_cursor_bytes = base64.b64decode(
                encoded_session_cursor_bytes,
                altchars=b"-_",
                validate=True,
            )
            if base64.urlsafe_b64encode(session_cursor_bytes) != encoded_session_cursor_bytes:
                raise ValueError("Non-canonical session-store recovery cursor.")
            if len(session_cursor_bytes) > MAX_SESSION_LIST_CURSOR_BYTES:
                raise ValueError("Session-store recovery cursor exceeds its byte limit.")
            session_cursor = require_clean_nonblank(
                session_cursor_bytes.decode("utf-8"),
                "session cursor",
            )
        except (UnicodeError, binascii.Error, ValueError) as exc:
            raise ValueError("Invalid incomplete-session recovery cursor.") from exc
    return status, session_cursor


def _require_recovery_max_steps(
    pending: pending_rounds.PendingToolRound | PendingUserInput | PendingToolApproval,
) -> int | None:
    if pending.max_steps is None and pending.max_steps_unbounded is not True:
        raise ValueError("Recovery requires recorded invocation max_steps.")
    return pending.max_steps


def _releasing_workspace_claims(recover: Callable[..., Awaitable[Any]]) -> Callable[..., Any]:
    """Once a recovery is through, release the workspaces that a lost worker had."""

    @functools.wraps(recover)
    async def recover_and_release(
        self: IncompleteSessionRecovery, *, session: Session, **arguments: Any
    ) -> IncompleteSessionRecoveryResult:
        result = await recover(self, session=session, **arguments)
        # A plan changes nothing.
        if not arguments.get("read_only_environment"):
            await self._environment_lifecycle.workspace_claims.after_recovery(session.id)
        return result

    return recover_and_release


class IncompleteSessionRecovery:
    """Recover incomplete sessions under shared claim and finalization authority."""

    def __init__(
        self,
        *,
        clock: Callable[[], datetime],
        deferred_input: DeferredInteractionInput,
        effective_retry_policy: Callable[[RetryPolicy | None], RetryPolicy],
        engine: SessionEngine,
        session_tasks: SessionTaskLifecycle,
        environment_lifecycle: EnvironmentLifecycle,
        event_writer: RuntimeEventWriter,
        held_calls: HeldToolCalls,
        execution_profile_continuation: ExecutionProfileContinuation,
        loop_policies: tuple[LoopPolicy, ...],
        model_completion_recovery: ModelCompletionRecovery,
        pending_tool_round_recovery: PendingToolRoundRecovery,
        provider_disposition: ProviderDispositionRecovery,
        recovery_admission: RecoveryAdmission,
        recovery_ownership: RecoveryOwnership,
        require_participant_execution: Callable[
            [Session, CollaborationAccessContext | None], Awaitable[None]
        ],
        resolve_budget_policy: Callable[[], BudgetPolicy | None],
        resolve_registered_agent: RegisteredAgentResolver,
        resolve_registered_environment: RegisteredEnvironmentResolver,
        session_environments: SessionEnvironments,
        resolve_registered_provider: Callable[[str], runtime_records.RegisteredProvider],
        runtime_hooks: tuple[runtime_records.RegisteredRuntimeHook, ...],
        secret_redactor: SecretRedactor,
        structured_output_checks: StructuredOutputChecks,
        session_control: SessionControl[SessionUsageTracker],
        session_finalization: SessionFinalization,
        session_store: SessionStore,
        resource_access_policy: ResourceAccessPolicy | None,
        run_limit_controller: RunLimitController,
        task_store: TaskStore | None,
        user_input_evidence: UserInputRecoveryEvidence,
        workspace_observation_recovery: WorkspaceObservationRecovery,
        terminal_finalization: TerminalEvidenceFinalization,
        unregistered_fork_refusal: Callable[[Session], str | None] | None = None,
    ) -> None:
        self._unregistered_fork_refusal = unregistered_fork_refusal
        self._held_calls = held_calls
        self._clock = clock
        self._deferred_input = deferred_input
        self._effective_retry_policy = effective_retry_policy
        self._engine = engine
        self._session_tasks = session_tasks
        self._committed_outcome_listing_unsupported = False
        self._environment_lifecycle = environment_lifecycle
        self._event_writer = event_writer
        self._execution_profile_continuation = execution_profile_continuation
        self._loop_policies = loop_policies
        self._model_completion_recovery = model_completion_recovery
        self._pending_tool_round_recovery = pending_tool_round_recovery
        self._provider_disposition = provider_disposition
        self._recovery_admission = recovery_admission
        self._recovery_ownership = recovery_ownership
        self._require_participant_execution = require_participant_execution
        self._resolve_budget_policy = resolve_budget_policy
        self._resolve_registered_agent = resolve_registered_agent
        self._resolve_registered_environment = resolve_registered_environment
        self._session_environments = session_environments
        self._resolve_registered_provider = resolve_registered_provider
        self._runtime_hooks = runtime_hooks
        self._secret_redactor = secret_redactor
        self._structured_output_checks = structured_output_checks
        self._session_control = session_control
        self._session_finalization = session_finalization
        self._session_store = session_store
        self._resource_access_policy = resource_access_policy
        self._run_limit_controller = run_limit_controller
        self._task_store = task_store
        self._user_input_evidence = user_input_evidence
        self._workspace_observation_recovery = workspace_observation_recovery
        self.terminal_finalization = terminal_finalization
        self._finish_closed_approval_failure: _ClosedApprovalFailure | None = None
        self._terminal_events: TerminalEventPublication | None = None

    def bind_closed_approval_failure(
        self,
        finish: _ClosedApprovalFailure,
        *,
        terminal_events: TerminalEventPublication,
    ) -> None:
        """Settle a closed approval's failure, and its hooks, through their owners."""

        self._finish_closed_approval_failure = finish
        self._terminal_events = terminal_events

    def session_is_inactive(self, session: Session, *, inactive_for_seconds: int) -> bool:
        """Apply the recovery grace window using the configured runtime clock."""
        return (self._clock() - session.updated_at).total_seconds() >= inactive_for_seconds

    async def _automatic_provider_disposition_task_context(
        self,
        pending: ProviderOperationPendingDisposition,
    ) -> tuple[str | None, bool]:
        """Resolve direct task authority or require an elected typed continuation.

        Generic session recovery carries no task-worker credential. It may finish
        an ordinary workerless attachment, but it must never consume or bypass an
        interrupted-handoff generation owned by an elected worker. A terminal
        task likewise requires its exact receipt-authenticated typed replay.
        """

        stage = await self._session_store.load_model_completion_stage(
            pending.session_id,
            pending.stage_id,
        )
        if stage is None:
            raise RuntimeError("Resolved provider-operation stage is missing.")
        recovery_context = model_completion_recovery_context_from_stage(stage)
        if recovery_context is None:
            raise RuntimeError(
                "Provider-operation disposition requires durable model-completion context."
            )
        task_id = recovery_context.task_id
        if task_id is None:
            return None, False
        if self._task_store is None:
            raise RuntimeError("Attached provider disposition requires a task store.")
        task = await self._task_store.load_task(task_id)
        session = await self._session_store.load(pending.session_id)
        if task is None or session is None:
            raise RuntimeError("Attached provider disposition lost its task or session.")
        if task.session_id != session.id or task.session_instance_id != session.instance_id:
            raise RuntimeError("Attached provider disposition changed task-session identity.")
        if task.status is TaskStatus.FAILED:
            direct_failure = await load_direct_task_failure_replay(
                self._task_store,
                task_id=task_id,
                session_id=session.id,
                session_instance_id=session.instance_id,
                expected_error=provider_operation_task_failure_payload(session_id=session.id),
                claimed_terminalization_idempotency_key=(
                    runtime_task_terminalization_idempotency_key(
                        task_id=task_id,
                        session_id=session.id,
                        kind=TaskTerminalKind.FAILED,
                    )
                ),
            )
            return task_id, direct_failure is None
        if task.status is not TaskStatus.RUNNING or task.worker_id is not None:
            return task_id, True
        try:
            await self._task_store.load_direct_attached_task_resume(
                task_id,
                session_id=session.id,
                session_instance_id=session.instance_id,
            )
        except (KeyError, NotImplementedError, ValueError):
            return task_id, True
        return task_id, False

    async def recover_incomplete_session(
        self,
        request: IncompleteSessionRecoveryRequest,
        *,
        before_mutation: RecoveryMutationHook | None = None,
        participant_context: CollaborationAccessContext | None = None,
        retain_open_interaction_invocation: bool = False,
        retain_invocation_context: Callable[[InvocationContext], None] | None = None,
        preserve_interaction_id: str | None = None,
        _work_attempt: WorkAttemptInvocationAuthority | None = None,
        execution_to_wait: _ExternalExecutionToWait | None = None,
        abandon_unknown_tool_effects: bool = False,
        open_below: Sequence[dict[str, Any]] | None = None,
        recover_abandoned_model: AbandonedModelRecoveryHook | None = None,
    ) -> IncompleteSessionRecoveryResult:
        """Repair incomplete state, including an exact post-close child continuation.

        Closed tools are never replayed. A retained foreground action-close
        marker can authorize the next model step only after profile admission
        and a fenced recovery claim; uncertain model work retains its own gate.
        """
        if _work_attempt is not None:
            if type(_work_attempt) is not WorkAttemptInvocationAuthority:
                raise TypeError("Governed recovery requires authenticated work-attempt authority.")
            admission = _work_attempt.admission
            if (
                before_mutation is None
                or preserve_interaction_id != admission.interaction_id
                or request.session_id != admission.session_id
            ):
                raise ValueError("Governed recovery conflicts with its exact claim boundary.")
        if retain_invocation_context is not None and not retain_open_interaction_invocation:
            raise ValueError("Invocation context retention requires an open recovery invocation.")
        if preserve_interaction_id is not None:
            require_clean_nonblank(preserve_interaction_id, "preserve_interaction_id")
            if before_mutation is None or retain_open_interaction_invocation:
                raise ValueError(
                    "Execution-owner replacement requires an exact claim hook and full cleanup."
                )
        retained_invocation_context: InvocationContext | None = None

        def retain_context(context: InvocationContext) -> None:
            nonlocal retained_invocation_context
            retained_invocation_context = context
            if retain_invocation_context is not None:
                retain_invocation_context(context)

        session = await self._session_store.load(request.session_id)
        if session is None:
            raise KeyError(f"Session not found: {request.session_id}") from None
        if _work_attempt is not None:
            admitted = _work_attempt.admission
            profile = execution_profile_from_session_metadata(session.metadata)
            if (
                SessionInvocationBinding(
                    id=session.id,
                    session_instance_id=session.instance_id,
                    invocation=session.invocation,
                )
                != admitted.session_invocation
                or profile is None
                or profile.fingerprint != admitted.source_execution_profile_fingerprint
            ):
                raise ValueError("Governed recovery session authority changed before admission.")
        disposition = _ProviderDispositionAdmission()
        recovered = await self.recover_incomplete_session_scoped(
            disposition_admission=disposition,
            execution_to_wait=execution_to_wait,
            abandon_unknown_tool_effects=abandon_unknown_tool_effects,
            open_below=open_below,
            recover_abandoned_model=recover_abandoned_model,
            participant_context=participant_context,
            _work_attempt=_work_attempt,
            preserve_interaction_id=preserve_interaction_id,
            session=session,
            inactive_for_seconds=request.inactive_for_seconds,
            reason=request.reason,
            metadata=request.metadata,
            before_mutation=before_mutation,
            retain_open_interaction_invocation=retain_open_interaction_invocation,
            retain_invocation_context=(
                retain_context if retain_open_interaction_invocation else None
            ),
        )
        return await self._finish_provider_operation_disposition_after_recovery(
            recovered,
            admission=disposition,
            before_mutation=before_mutation,
            invocation_context=retained_invocation_context,
        )

    async def interrupt_incomplete_session_for_manual_tool_recovery(
        self,
        request: IncompleteSessionRecoveryRequest,
    ) -> IncompleteSessionRecoveryResult:
        """Fence a stale run and retain its pending tool effect for a typed decision."""

        session = await self._session_store.load(request.session_id)
        if session is None:
            raise KeyError(f"Session not found: {request.session_id}") from None
        return await self.recover_incomplete_session_scoped(
            session=session,
            inactive_for_seconds=request.inactive_for_seconds,
            reason=request.reason,
            metadata=request.metadata,
            interrupt_for_manual_tool_recovery=True,
        )

    async def _finish_provider_operation_disposition_after_recovery(
        self,
        recovered: IncompleteSessionRecoveryResult,
        *,
        admission: _ProviderDispositionAdmission,
        before_mutation: RecoveryMutationHook | None = None,
        invocation_context: InvocationContext | None = None,
    ) -> IncompleteSessionRecoveryResult:
        # SKIPPED_ACTIVE can mean either a refused claim or a claimed
        # interruption ready to continue. Only the latter may dispatch.
        if admission.pending is None:
            return recovered
        if IncompleteSessionRecoveryAction.PENDING_ALLOCATION_CLEANUP in recovered.actions:
            return recovered
        pending_resolution = await load_pending_provider_operation_disposition(
            self._session_store,
            recovered.session_id,
        )
        if pending_resolution is None:
            return recovered
        pending, result = pending_resolution
        if pending != admission.pending:
            return recovered
        (
            task_id,
            requires_typed_continuation,
        ) = await self._automatic_provider_disposition_task_context(pending)
        if requires_typed_continuation:
            return recovered
        if before_mutation is not None:
            await before_mutation()
        disposition_events = [
            event
            async for event in self._provider_disposition.finish_pending_provider_operation_disposition(
                pending=pending,
                result=result,
                invocation_context=invocation_context,
                task_id=task_id,
            )
        ]
        current = await self._recovery_ownership.require_session(recovered.session_id)
        retained_actions = tuple(
            action
            for action in recovered.actions
            if action
            not in {
                IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,
                IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,
            }
        )
        return recovered.model_copy(
            update={
                "status": current.status,
                "actions": (
                    *retained_actions,
                    IncompleteSessionRecoveryAction.REPAIRED_PROVIDER_OPERATION_RESOLUTION,
                ),
                "events": (*recovered.events, *disposition_events),
                "message": "Finished the accepted provider-operation resolution.",
            }
        )

    async def _pending_durable_subagent_recovery_guard(
        self,
        *,
        session: Session,
        checkpoint: dict[str, Any] | None,
        previous_status: SessionStatus,
    ) -> IncompleteSessionRecoveryResult | None:
        """Keep one prepared child under its queue owner instead of abandoning it."""

        if session.status is not SessionStatus.PENDING or session.run_epoch != 0:
            return None
        intents = durable_subagent_submissions_from_checkpoint(checkpoint)
        subagent = session.metadata.get("subagent")
        if not intents:
            if type(subagent) is dict and subagent.get("mode") == "durable":
                raise RuntimeError("Pending durable subagent has no prepared execution intent.")
            return None
        if len(intents) != 1:
            raise RuntimeError("Pending durable subagent has ambiguous execution intents.")
        intent = intents[0]
        idempotency_key = intent.idempotency_key
        if (
            type(subagent) is not dict
            or subagent.get("mode") != "durable"
            or subagent.get("idempotency_key") != idempotency_key
        ):
            raise RuntimeError("Pending durable subagent has conflicting spawn metadata.")
        parent = await self._session_store.load(intent.parent_session_id)
        if parent is None:
            raise RuntimeError("Pending durable subagent has no durable parent session.")
        parent_checkpoint = await self._session_store.load_checkpoint(parent.id)
        parent_intent = durable_subagent_submission_from_checkpoint(
            parent_checkpoint,
            idempotency_key=idempotency_key,
        )
        parent_seed = durable_subagent_submission_seed_from_checkpoint(
            parent_checkpoint,
            idempotency_key=idempotency_key,
        )
        parent_receipt = durable_subagent_submission_receipt_from_checkpoint(
            parent_checkpoint,
            idempotency_key=idempotency_key,
        )
        if parent_intent is not None and parent_seed is not None and parent_receipt is None:
            require_durable_subagent_intent_matches_seed(parent_intent, parent_seed)
            parent_authority_matches = parent_intent == intent
        elif parent_intent is None and parent_receipt is not None:
            require_durable_subagent_receipt_matches_intent(parent_receipt, intent)
            if parent_seed is not None:
                require_durable_subagent_intent_matches_seed(intent, parent_seed)
                require_durable_subagent_receipt_matches_seed(parent_receipt, parent_seed)
            parent_authority_matches = True
        else:
            raise RuntimeError(
                "Pending durable subagent has incomplete parent submission authority."
            )
        if (
            not parent_authority_matches
            or intent.child_session_id != session.id
            or intent.parent_session_instance_fingerprint
            != _queued_dispatch_session_instance_fingerprint(parent)
            or session.parent_session_id != parent.id
            or session.causal_budget_id != intent.causal_budget_id
            or session.agent_name != intent.agent_name
            or session.provider_name != intent.child_provider_name
            or session.model != intent.child_model
            or session.runtime_name != intent.child_runtime_name
            or session.runtime_version != intent.child_runtime_version
            or session.environment_name != intent.environment_name
            or session.invocation
            != inherited_session_invocation(
                parent.invocation,
                source=SessionExecutionSource.SUBAGENT,
            )
            or execution_profile_from_session_metadata(session.metadata)
            != intent.child_execution_profile
            or session.metadata.get("subagent") != intent.request.metadata.get("subagent")
        ):
            raise RuntimeError(
                "Pending durable subagent conflicts with its prepared execution authority."
            )

        if self._task_store is None:
            return IncompleteSessionRecoveryResult(
                session_id=session.id,
                previous_status=previous_status,
                status=session.status,
                actions=(IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,),
                events=(),
                message=(
                    "Prepared durable subagent requires its task store for reconciliation; "
                    "generic abandonment recovery skipped."
                ),
            )
        task = await self._task_store.load_task(intent.queue_task_id)
        if task is None:
            return IncompleteSessionRecoveryResult(
                session_id=session.id,
                previous_status=previous_status,
                status=session.status,
                actions=(IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,),
                events=(),
                message=(
                    "Prepared durable subagent is awaiting recoverable parent queue "
                    "publication; generic abandonment recovery skipped."
                ),
            )
        envelope = _new_prepared_subagent_dispatch_envelope(
            intent=intent,
            session_instance_fingerprint=_queued_dispatch_session_instance_fingerprint(session),
        )
        if not _task_matches_queued_dispatch(
            task,
            task_type=intent.queue_task_type,
            parent_task_id=intent.parent_task_id,
            envelope=envelope,
        ):
            raise RuntimeError("Pending durable subagent queue task has conflicting authority.")
        parent_binding = await self._session_store.load_invocation_snapshot(parent.id)
        if parent_binding is None:
            raise RuntimeError("Pending durable subagent parent invocation is unavailable.")
        _require_dispatch_task_authority(
            task,
            envelope=envelope,
            session_binding=parent_binding,
            task_type=intent.queue_task_type,
        )
        if task.status is TaskStatus.COMPLETED:
            raise RuntimeError("Pending durable subagent conflicts with a terminal queue task.")
        if task.status in {TaskStatus.FAILED, TaskStatus.CANCELLED}:
            # Exact queue authority proves that no worker can admit this child.
            # Let ordinary claimed recovery durably close the pristine pending
            # session rather than preserving it as live work forever.
            return None
        return IncompleteSessionRecoveryResult(
            session_id=session.id,
            previous_status=previous_status,
            status=session.status,
            actions=(IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,),
            events=(),
            message=(
                "Prepared durable subagent remains owned by its exact nonterminal queue task; "
                "generic abandonment recovery skipped."
            ),
        )

    async def recover_incomplete_sessions(
        self,
        request: IncompleteSessionsRecoveryRequest,
        *,
        before_recovery: IncompleteRecoveryScopeHook | None = None,
        before_mutation: IncompleteRecoveryScopeHook | None = None,
        after_recovery: IncompleteRecoveryScopeHook | None = None,
        reconcile_result: IncompleteRecoveryResultHook | None = None,
        recover_abandoned_model: AbandonedModelRecoveryHook | None = None,
    ) -> IncompleteSessionsRecoveryPage:
        """Fault-isolate one bounded, resumable recovery page."""
        requested_statuses = tuple(
            status for status in _INCOMPLETE_RECOVERY_STATUS_ORDER if status in request.statuses
        )
        start_index = 0
        initial_session_cursor: str | None = None
        if request.cursor is not None:
            cursor_status, initial_session_cursor = _decode_incomplete_recovery_cursor(
                request.cursor,
                request=request,
            )
            start_index = requested_statuses.index(cursor_status)

        results: list[IncompleteSessionRecoveryResult] = []
        result_session_ids: set[str] = set()
        inspected_session_count = 0
        store_page_count = 0

        def continuation_after_status(status_index: int) -> str | None:
            next_index = status_index + 1
            if next_index >= len(requested_statuses):
                return None
            return _encode_incomplete_recovery_cursor(
                status=requested_statuses[next_index],
                session_cursor=None,
                request=request,
            )

        for status_index in range(start_index, len(requested_statuses)):
            status = requested_statuses[status_index]
            terminal_status = status in _RECOVERY_RESUMABLE_SESSION_STATUSES
            cursor = initial_session_cursor if status_index == start_index else None
            seen_cursors = set() if cursor is None else {cursor}
            while (
                len(results) < request.limit and inspected_session_count < request.inspection_limit
            ):
                inspection_remaining = request.inspection_limit - inspected_session_count
                result_remaining = request.limit - len(results)
                # SessionStore cursors are opaque. Never stop partway through a
                # store page and try to synthesize a cursor from a Session:
                # custom stores may not use Cayu's built-in cursor encoding.
                # With at most one result per candidate and a page no larger
                # than the remaining result capacity, either bound can be
                # reached only on the final candidate in this store page.
                query_limit = min(1000, inspection_remaining, result_remaining)
                page = await self._session_store.list_sessions(
                    SessionQuery(
                        status=status,
                        inactive_for_seconds=request.inactive_for_seconds,
                        limit=query_limit,
                        cursor=cursor,
                        order_by=SessionOrder.UPDATED_AT_DESC,
                    )
                )
                store_page_count += 1
                if not page.sessions:
                    if page.next_cursor is not None:
                        raise RuntimeError(
                            "Session store returned an empty recovery page with a cursor."
                        )
                    if store_page_count >= _INCOMPLETE_RECOVERY_MAX_STORE_PAGES:
                        return IncompleteSessionsRecoveryPage(
                            results=tuple(results),
                            inspected_session_count=inspected_session_count,
                            next_cursor=continuation_after_status(status_index),
                        )
                    break
                if len(page.sessions) > query_limit:
                    raise RuntimeError(
                        "Session store returned more recovery candidates than requested."
                    )
                encoded_page_cursor: str | None = None
                if page.next_cursor is not None:
                    if page.next_cursor in seen_cursors:
                        raise RuntimeError(
                            "Session store returned a repeated cursor during "
                            "incomplete-session recovery."
                        )
                    encoded_page_cursor = _encode_incomplete_recovery_cursor(
                        status=status,
                        session_cursor=page.next_cursor,
                        request=request,
                    )

                for candidate_index, candidate in enumerate(page.sessions):
                    inspected_session_count += 1
                    if candidate.id in result_session_ids:
                        result = None
                    else:
                        result = await self._recover_incomplete_session_fault_isolated(
                            session=candidate,
                            request=request,
                            before_recovery=before_recovery,
                            before_mutation=before_mutation,
                            after_recovery=after_recovery,
                            reconcile_result=reconcile_result,
                            recover_abandoned_model=recover_abandoned_model,
                        )
                    if result is not None and not (
                        terminal_status
                        and result.actions == (IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,)
                    ):
                        results.append(result)
                        result_session_ids.add(result.session_id)

                    result_limit_reached = len(results) >= request.limit
                    inspection_limit_reached = inspected_session_count >= request.inspection_limit
                    if not result_limit_reached and not inspection_limit_reached:
                        continue

                    if candidate_index + 1 < len(page.sessions):
                        raise RuntimeError(
                            "Incomplete-session recovery reached a page bound before "
                            "consuming the store page."
                        )
                    next_cursor = (
                        encoded_page_cursor
                        if encoded_page_cursor is not None
                        else continuation_after_status(status_index)
                    )
                    return IncompleteSessionsRecoveryPage(
                        results=tuple(results),
                        inspected_session_count=inspected_session_count,
                        next_cursor=next_cursor,
                    )

                if store_page_count >= _INCOMPLETE_RECOVERY_MAX_STORE_PAGES:
                    next_cursor = (
                        encoded_page_cursor
                        if encoded_page_cursor is not None
                        else continuation_after_status(status_index)
                    )
                    return IncompleteSessionsRecoveryPage(
                        results=tuple(results),
                        inspected_session_count=inspected_session_count,
                        next_cursor=next_cursor,
                    )
                if page.next_cursor is None:
                    break
                seen_cursors.add(page.next_cursor)
                cursor = page.next_cursor

            initial_session_cursor = None

        return IncompleteSessionsRecoveryPage(
            results=tuple(results),
            inspected_session_count=inspected_session_count,
            next_cursor=None,
        )

    async def terminalize_zero_work_interruption(
        self,
        *,
        session: Session,
        inactive_for_seconds: int | None,
        commit: bool = False,
        recovery_ownership: DurableOperationOwnership | None = None,
    ) -> IncompleteSessionRecoveryResult | None:
        from cayu.runtime._zero_work_interruption import ZeroWorkInterruptionRequest

        if session.status not in {SessionStatus.INTERRUPTING, SessionStatus.INTERRUPTED}:
            return None
        if self._session_control.has_active_tasks(session.id):
            return None
        if self._task_store is not None and await self._task_store.list_tasks(
            TaskQuery(session_id=session.id, limit=1)
        ):
            return None
        checkpoint = await self._session_store.load_checkpoint(session.id)
        request = ZeroWorkInterruptionRequest(
            session, checkpoint, inactive_for_seconds, commit, recovery_ownership
        )
        try:
            publication = await self._session_store._terminalize_zero_work_interruption(request)
        except Exception:
            if not commit:
                raise
            readback = await self._session_store._terminalize_zero_work_interruption(
                ZeroWorkInterruptionRequest(
                    session, checkpoint, inactive_for_seconds, False, recovery_ownership
                )
            )
            if readback is None or not readback.replayed:
                raise
            publication = readback
        if publication is None:
            return None
        return IncompleteSessionRecoveryResult(
            session_id=session.id,
            previous_status=session.status,
            status=publication.session.status,
            actions=(IncompleteSessionRecoveryAction.TERMINALIZED_ZERO_WORK,),
            events=publication.events,
            message="Terminalized proven zero work without reconstructing an executable profile.",
        )

    async def environment_rebuild_required(self, session: Session) -> str | None:
        """The rebuild kind recovery would need for ``session``; calls nothing."""

        return await self._session_environments.rebuild_required(session)

    async def preflight_incomplete_session(
        self,
        *,
        session: Session,
        inactive_for_seconds: int | None,
        participant_context: CollaborationAccessContext | None = None,
        on_unvalidated_recorded_stop: Callable[[], None] | None = None,
    ) -> IncompleteSessionRecoveryResult | None:
        """Validate one recovery path without acquiring claims or mutating state.

        ``None`` means the exact current state reached the coordinator's guarded
        mutation boundary. A returned result is a read-only disposition such as
        an active owner, a pending approval, or already-complete terminal state.
        The sentinel is raised only by the same ``before_mutation`` hook used by
        verifier-aware recovery admission, so registration and execution-profile
        incompatibilities are reported before an operator plan can authorize a
        write. Historical accounting defers this sentinel until continuation
        preflight; profile rejection diagnostics are not published by planning.
        ``on_unvalidated_recorded_stop`` reports that recovery would publish a
        decided stop although the registered profile no longer matches.
        """

        if type(session) is not Session:
            raise TypeError("session must be a Session.")

        async def prevent_mutation() -> None:
            raise _RecoveryPreflightMutationRequired

        try:
            return await self.recover_incomplete_session_scoped(
                session=session.model_copy(deep=True),
                inactive_for_seconds=inactive_for_seconds,
                reason="operator_recovery_plan_preflight",
                metadata={"source": "registered_application_recovery_plan"},
                before_mutation=prevent_mutation,
                record_profile_rejection=False,
                # Planning never calls a rebuilder or creates anything.
                read_only_environment=True,
                participant_context=participant_context,
                on_unvalidated_recorded_stop=on_unvalidated_recorded_stop,
            )
        except _RecoveryPreflightMutationRequired:
            return None

    async def recover_committed_outcomes(
        self,
        *,
        inactive_for_seconds: int,
        repair_without_inactivity: bool = False,
    ) -> list[IncompleteSessionRecoveryResult]:
        """Finish terminal sessions whose terminal decision is still unsettled.

        The sweep over running and interrupting sessions never sees them: their
        completed, failed or interrupted transition committed, but the process
        stopped before their task, terminal events or fence release caught up.
        The worker sweep may discover fresh exact decisions too: native invocation
        reservation protects live publishers before that committed work is repaired.
        Stores without native execution retain the requested inactivity guard.
        """

        results: list[IncompleteSessionRecoveryResult] = []
        for status in OUTCOME_SESSION_STATUS.values():
            cursor: str | None = None
            while True:
                try:
                    list_owed = self._session_store.list_sessions_with_unsettled_invocation_terminal_decision
                    page = await list_owed(
                        SessionQuery(
                            status=status,
                            inactive_for_seconds=None
                            if repair_without_inactivity
                            else inactive_for_seconds,
                            order_by=SessionOrder.CREATED_AT_ASC,
                            limit=1000,
                            cursor=cursor,
                        )
                    )
                except NotImplementedError:
                    if not self._committed_outcome_listing_unsupported:
                        self._committed_outcome_listing_unsupported = True
                        logger.warning(
                            "This SessionStore cannot list unsettled terminal decisions, so the "
                            "sweep does not finish terminal turns whose process stopped early; "
                            "implement list_sessions_with_unsettled_invocation_terminal_decision."
                        )
                    return results
                for session in page.sessions:
                    result = await self.recover_committed_outcome(
                        session,
                        inactive_for_seconds=inactive_for_seconds,
                        repair_without_inactivity=repair_without_inactivity,
                    )
                    if result is not None:
                        results.append(result)
                if page.next_cursor is None or page.next_cursor == cursor:
                    break
                cursor = page.next_cursor
        return results

    async def recover_committed_outcome(
        self,
        session: Session,
        *,
        inactive_for_seconds: int,
        repair_without_inactivity: bool = False,
    ) -> IncompleteSessionRecoveryResult | None:
        """Finish one terminal session that still owes its terminal decision.

        Returns ``None`` when the session owes no decision of its status, or a
        live owner is still publishing it.
        """

        checkpoint = await self._session_store.load_checkpoint(session.id)
        if owed_decision_of_status(checkpoint, session.status) is None:
            # An election that precedes its transition has its own owner.
            return None
        if repair_without_inactivity:
            owner = await self.execution_owner(session)
            if owner == "live":
                return None
            if owner == "lost" or self._session_store.supports_session_execution:
                # The exact committed decision above is positive
                # settlement evidence even when a terminal status
                # hides execution presence. Native reservation still
                # refuses a live publisher or recovery claim.
                inactive_for_seconds = 0
        ended = await self._recover_incomplete_session_fault_isolated(
            session=session,
            request=IncompleteSessionsRecoveryRequest(
                statuses={session.status},
                inactive_for_seconds=inactive_for_seconds,
                reason="committed_outcome_recovered",
            ),
            before_recovery=None,
            before_mutation=None,
            after_recovery=None,
            reconcile_result=None,
            recover_abandoned_model=None,
        )
        return await self.with_files_out_of_reach(ended)

    async def with_files_out_of_reach(
        self, ended: IncompleteSessionRecoveryResult
    ) -> IncompleteSessionRecoveryResult:
        """``ended``, saying when a failed run's files may be lost."""

        return await _sandbox_discard.with_files_out_of_reach(
            self._environment_lifecycle, self._event_writer, ended
        )

    async def _recover_incomplete_session_fault_isolated(
        self,
        *,
        session: Session,
        request: IncompleteSessionsRecoveryRequest,
        before_recovery: IncompleteRecoveryScopeHook | None,
        before_mutation: IncompleteRecoveryScopeHook | None,
        after_recovery: IncompleteRecoveryScopeHook | None,
        reconcile_result: IncompleteRecoveryResultHook | None,
        recover_abandoned_model: AbandonedModelRecoveryHook | None,
    ) -> IncompleteSessionRecoveryResult:
        retained_invocation_context: InvocationContext | None = None

        def retain_invocation_context(context: InvocationContext) -> None:
            nonlocal retained_invocation_context
            if (
                retained_invocation_context is not None
                and retained_invocation_context is not context
            ):
                raise RuntimeError("Batch recovery produced conflicting live invocation authority.")
            retained_invocation_context = context

        try:
            if session.runtime_name == "external_agent":
                raise ValueError("External sessions require recover_external_agent_run.")
            # A fork controller's fork asleep on an open wake, owing no terminal
            # decision, whose body agent isn't registered (its agent is no longer
            # enrolled) is left exactly as it is, with the reason, before any
            # recovery work could be fenced on its open sleep. Every other state
            # of such a fork goes through recovery as usual.
            refusal = (
                None
                if self._unregistered_fork_refusal is None
                else self._unregistered_fork_refusal(session)
            )
            sleeping = None
            if refusal is not None and session.status is SessionStatus.INTERRUPTED:
                sleeping = await self._session_store.load_checkpoint(session.id)
            if (
                refusal is not None
                and PENDING_WAKE_CHECKPOINT_KEY in (sleeping or {})
                and owed_decision_of_status(sleeping, session.status) is None
            ):
                return IncompleteSessionRecoveryResult(
                    session_id=session.id,
                    previous_status=session.status,
                    status=session.status,
                    actions=(IncompleteSessionRecoveryAction.SKIPPED_UNREGISTERED_AGENT,),
                    events=(),
                    message=f"{refusal} Session left untouched.",
                )
            if before_recovery is not None:
                await before_recovery(session.id)
            try:
                disposition = _ProviderDispositionAdmission()
                with recovering_now(session.id, request.inactive_for_seconds):
                    result = await self.recover_incomplete_session_scoped(
                        disposition_admission=disposition,
                        session=session,
                        inactive_for_seconds=request.inactive_for_seconds,
                        reason=request.reason,
                        metadata=request.metadata,
                        recover_abandoned_model=recover_abandoned_model,
                        before_mutation=(
                            None if before_mutation is None else lambda: before_mutation(session.id)
                        ),
                        retain_open_interaction_invocation=(reconcile_result is not None),
                        retain_invocation_context=(
                            retain_invocation_context if reconcile_result is not None else None
                        ),
                    )
                result = await self._finish_provider_operation_disposition_after_recovery(
                    result,
                    admission=disposition,
                    before_mutation=(
                        None if before_mutation is None else lambda: before_mutation(session.id)
                    ),
                    invocation_context=retained_invocation_context,
                )
                return (
                    result
                    if reconcile_result is None
                    else await reconcile_result(result, retained_invocation_context)
                )
            finally:
                if after_recovery is not None:
                    await after_recovery(session.id)
        except Exception as exc:
            diagnostic = exception_diagnostic(
                exc,
                empty_message="recovery failed",
                nonportable_message="Recovery failed with a non-portable diagnostic.",
                redactor=self._secret_redactor,
            )
            # The settlement has already warned, once, about a call its ledger cannot settle.
            known = isinstance(exc, ModelCompletionBudgetSettlementPending) and exc.reported
            logger.log(
                logging.INFO if known else logging.WARNING,
                "Recovery failed for session %s (agent %s): error_type=%s error=%s",
                session.id,
                session.agent_name,
                diagnostic.error_type,
                diagnostic.message,
            )
            try:
                reloaded = await self._session_store.load(session.id)
            except Exception:
                reloaded = None
            way_on = await _owed_copy_back.way_on_after_failed_recovery(
                self._session_store, session.id
            )
            return IncompleteSessionRecoveryResult(
                session_id=session.id,
                previous_status=session.status,
                status=session.status if reloaded is None else reloaded.status,
                actions=(IncompleteSessionRecoveryAction.FAILED,),
                message=bound_diagnostic_text(
                    f"Recovery failed: {diagnostic.error_type}: {diagnostic.message}"
                )
                + (f" {way_on}" if way_on else ""),
            )

    @resource_recovery
    @_releasing_workspace_claims
    async def recover_incomplete_session_scoped(
        self,
        *,
        session: Session,
        inactive_for_seconds: int | None,
        reason: str,
        metadata: dict[str, Any],
        before_mutation: RecoveryMutationHook | None = None,
        record_profile_rejection: bool = True,
        retain_open_interaction_invocation: bool = False,
        retain_invocation_context: Callable[[InvocationContext], None] | None = None,
        provider_disposition_task_id: str | None = None,
        provider_disposition_task_worker_id: str | None = None,
        provider_disposition_task_handoff_id: str | None = None,
        provider_disposition_after_admission: RecoveryMutationHook | None = None,
        disposition_admission: _ProviderDispositionAdmission | None = None,
        participant_context: CollaborationAccessContext | None = None,
        interrupt_for_manual_tool_recovery: bool = False,
        preserve_interaction_id: str | None = None,
        _work_attempt: WorkAttemptInvocationAuthority | None = None,
        execution_to_wait: _ExternalExecutionToWait | None = None,
        recover_abandoned_model: AbandonedModelRecoveryHook | None = None,
        abandon_unknown_tool_effects: bool = False,
        open_below: Sequence[dict[str, Any]] | None = None,
        read_only_environment: bool = False,
        on_unvalidated_recorded_stop: Callable[[], None] | None = None,
    ) -> IncompleteSessionRecoveryResult:
        from cayu.runtime._abandoned_session_recovery import require_abandoned_execution_matches

        if session.runtime_name == "external_agent":
            del session
            raise ValueError("External sessions require recover_external_agent_run.")
        require_abandoned_execution_matches(session)
        reason = require_clean_nonblank(reason, "reason")
        metadata = copy_durable_metadata(metadata)
        previous_status = session.status

        if self._session_control.has_active_tasks(session.id):
            return IncompleteSessionRecoveryResult(
                session_id=session.id,
                previous_status=previous_status,
                status=session.status,
                actions=(IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,),
                events=(),
                message="Session has active work in this CayuApp process; recovery skipped.",
            )

        if inactive_for_seconds is not None and self._session_store.supports_session_execution:
            execution = await self._session_store.inspect_session_execution(session.id)
            if execution.state == "executing":
                if execution.lease_expires_at is None:
                    raise RuntimeError("Executing session presence lacks its lease expiry.")
                return IncompleteSessionRecoveryResult(
                    session_id=session.id,
                    previous_status=previous_status,
                    status=session.status,
                    actions=(IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,),
                    execution_lease_expires_at=execution.lease_expires_at,
                    message=(
                        "Session execution owner lease is active until "
                        f"{execution.lease_expires_at.isoformat()}; retry recovery after expiry."
                    ),
                )

        # Finishing an interruption someone already asked for runs nothing of the turn.
        if execution_to_wait is None and session.status is not SessionStatus.INTERRUPTING:
            from cayu.external_wait_tasks import turn_held_by_task_wait

            held_by = await turn_held_by_task_wait(
                self._session_store, self._task_store, session.id
            )
            if held_by is not None:
                # Only the external wait's own recovery may bring this turn to the
                # wait or stop it; plain recovery would leave it to run again blind.
                return IncompleteSessionRecoveryResult(
                    session_id=session.id,
                    previous_status=previous_status,
                    status=session.status,
                    actions=(IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,),
                    events=(),
                    message=(
                        f"Session's turn died before parking on its external wait inside "
                        f"task {held_by}; a worker that hosts the waits recovers it."
                    ),
                )

        mutation_admitted = False

        async def admit_once() -> None:
            nonlocal mutation_admitted
            if mutation_admitted or before_mutation is None:
                return
            await before_mutation()
            mutation_admitted = True

        async def recover_owned(
            target: Session,
            *,
            initial_checkpoint: dict[str, Any] | None = None,
            initial_checkpoint_loaded: bool = False,
        ) -> IncompleteSessionRecoveryResult:
            hook_events: list[Event] = []
            result = await self._recover_incomplete_session_owned(
                approval_hook_events=hook_events,
                recover_abandoned_model=recover_abandoned_model,
                abandon_unknown_tool_effects=abandon_unknown_tool_effects,
                open_below=open_below,
                execution_to_wait=execution_to_wait,
                _work_attempt=_work_attempt,
                preserve_interaction_id=preserve_interaction_id,
                session=target,
                inactive_for_seconds=inactive_for_seconds,
                reason=reason,
                metadata=metadata,
                previous_status=previous_status,
                before_mutation=admit_once,
                record_profile_rejection=record_profile_rejection,
                retain_open_interaction_invocation=retain_open_interaction_invocation,
                retain_invocation_context=retain_invocation_context,
                provider_disposition_task_id=provider_disposition_task_id,
                provider_disposition_task_worker_id=provider_disposition_task_worker_id,
                provider_disposition_task_handoff_id=provider_disposition_task_handoff_id,
                provider_disposition_after_admission=provider_disposition_after_admission,
                disposition_admission=disposition_admission,
                participant_context=participant_context,
                interrupt_for_manual_tool_recovery=interrupt_for_manual_tool_recovery,
                on_unvalidated_recorded_stop=on_unvalidated_recorded_stop,
                initial_checkpoint=initial_checkpoint,
                initial_checkpoint_loaded=initial_checkpoint_loaded,
            )
            if not hook_events:
                return result
            return result.model_copy(
                update={
                    "actions": (
                        IncompleteSessionRecoveryAction.FAILED,
                        *(
                            action
                            for action in result.actions
                            if action is not IncompleteSessionRecoveryAction.SKIPPED_TERMINAL
                        ),
                    ),
                    "events": (*hook_events, *result.events),
                    "message": "Ran the hooks that the failure after the closed tool approval "
                    f"still had. {result.message}",
                }
            )

        # All recovery entrances retain the same environment scope and admission
        # while completing a decided failure and its saved binding cleanup.
        async with self._session_environments.recovery_scope(
            session, read_only=read_only_environment
        ):
            source_checkpoint = await self._session_store.load_checkpoint(session.id)
            checkpoint_mutated = False
            if taken_calls(source_checkpoint):
                await admit_once()
                await self._held_calls.withdraw_taken(session.id)
                checkpoint_mutated = True
            source_failure = invocation_terminal_decision_from_checkpoint(source_checkpoint) or (
                settled_invocation_terminal_decision_from_checkpoint(source_checkpoint)
            )
            closed_round = (
                await self._close_round_its_interaction_left(
                    session=session,
                    inactive_for_seconds=inactive_for_seconds,
                    before_mutation=admit_once,
                    checkpoint=source_checkpoint,
                    checkpoint_loaded=not checkpoint_mutated,
                )
                if execution_to_wait is None and not interrupt_for_manual_tool_recovery
                else None
            )
            if closed_round is None:
                result = await recover_owned(
                    session,
                    initial_checkpoint=source_checkpoint,
                    initial_checkpoint_loaded=(
                        not checkpoint_mutated and execution_to_wait is None
                    ),
                )
            elif closed_round.actions != (IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND,):
                return closed_round
            else:
                rest = await recover_owned(
                    await self._recovery_ownership.require_session(session.id)
                )
                skipped = IncompleteSessionRecoveryAction.SKIPPED_TERMINAL
                result = rest.model_copy(
                    update={
                        "actions": (
                            *closed_round.actions,
                            *(action for action in rest.actions if action is not skipped),
                        ),
                        "events": (*closed_round.events, *rest.events),
                        "message": closed_round.message,
                    }
                )
            current = await self._recovery_ownership.require_session(session.id)
            if (
                source_failure is None
                or current.instance_id != session.instance_id
                or not await self.has_unfinished_linked_failure_binding(
                    current, expected_failure=source_failure
                )
            ):
                return result
            from cayu.runtime._abandoned_session_recovery import _without_abandoned_execution

            # The old task/run has settled and released. Its takeover token must
            # not carry authority into the independently claimed binding cleanup.
            with _without_abandoned_execution():
                cleanup = await recover_owned(current)
            events = {event.id: event for event in result.events}
            events.update({event.id: event for event in cleanup.events})
            return cleanup.model_copy(
                update={
                    "previous_status": previous_status,
                    "actions": tuple(dict.fromkeys((*result.actions, *cleanup.actions))),
                    "events": tuple(events.values()),
                }
            )

    async def save_files_of_lost_run(
        self,
        ended: IncompleteSessionRecoveryResult,
        *,
        reason: str,
        metadata: dict[str, Any],
        before_mutation: RecoveryMutationHook | None,
    ) -> IncompleteSessionRecoveryResult:
        """Copy back what a lost run left, once recovery has ended it and settled its turn.

        If that fails, the session has still ended and keeps what it waits for. It owes the
        files then, and nothing goes on from it before they are saved or given up.
        """

        from cayu.runtime._abandoned_session_recovery import abandoned_execution_takeover

        ended = await self.with_files_out_of_reach(ended)
        if (
            ended.previous_status in _RECOVERY_RESUMABLE_SESSION_STATUSES
            or ended.status not in _RECOVERY_RESUMABLE_SESSION_STATUSES
        ):
            return ended
        session = await self._recovery_ownership.require_session(ended.session_id)
        if (
            session.status is not ended.status
            # The continuation that takes it over saves its files itself, after this.
            or abandoned_execution_takeover(session)
            or not completion_finalization.lost_run_owes_files(
                session.status, await self._session_store.load_checkpoint(session.id)
            )
        ):
            return ended
        try:
            environment = self._resolve_registered_environment(session.environment_name)
            agent = self._resolve_registered_agent(session.agent_name)
        except KeyError:
            return ended  # A recovery where it is registered saves them.
        if (
            environment is not None
            and _sandbox_discard.requested_discard(session) is None
            and await self._pending_tool_round_recovery.recoverable_allocation_is_disposed(
                session=session, registered_agent=agent, registered_environment=environment
            )
        ):
            gone = "The sandbox of its lost run is gone, and the files in it are lost."
            return ended.model_copy(
                update={"message": f"{ended.message} {gone} {_owed_copy_back.GO_ON_WITHOUT_FILES}"}
            )
        try:
            # The row that was just checked: a turn that began since is not this one's to end.
            saved = await self.recover_incomplete_session_scoped(
                session=session,
                inactive_for_seconds=0,
                reason=reason,
                metadata=metadata,
                before_mutation=before_mutation,
            )
        except Exception as error:
            diagnostic = exception_diagnostic(error, redactor=self._secret_redactor)
            way_on = await _owed_copy_back.way_on_after_failed_recovery(
                self._session_store, session.id
            )
            logger.warning(
                "Session %s: the files of its lost run could not be saved (%s).",
                session.id,
                diagnostic.error_type,
            )
            return ended.model_copy(
                update={
                    "actions": (*ended.actions, IncompleteSessionRecoveryAction.FAILED),
                    "message": bound_diagnostic_text(
                        f"{ended.message} The files of its lost run could not be saved. "
                        f"{way_on} {diagnostic.error_type}: {diagnostic.message}"
                    ),
                }
            )
        skipped = IncompleteSessionRecoveryAction.SKIPPED_TERMINAL
        actions = (*ended.actions, *(action for action in saved.actions if action is not skipped))
        events = {event.id: event for event in (*ended.events, *saved.events)}
        return ended.model_copy(
            update={
                "status": saved.status,
                "actions": tuple(dict.fromkeys(actions)),
                "events": tuple(events.values()),
                "message": f"{ended.message} {saved.message}",
            }
        )

    async def has_unfinished_linked_failure_binding(
        self,
        session: Session,
        *,
        expected_failure: InvocationTerminalDecision | None = None,
    ) -> bool:
        """Select saved cleanup of an exact settled failure; never execute its work."""
        if (
            not self._session_store.supports_session_execution
            or session.status is not SessionStatus.FAILED
        ):
            return False
        with _invocation_lifecycle_authority_read_scope():
            checkpoint = await self._session_store.load_checkpoint(session.id)
        decision = settled_invocation_terminal_decision_from_checkpoint(checkpoint)
        profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
        if (
            decision is None
            or (expected_failure is not None and decision != expected_failure)
            or decision.schema_version != 1
            or decision.outcome is not InvocationTerminalOutcome.FAILED
            or decision.runtime_task_failure_id is None
            or decision.task_id is None
            or profile is None
            or not invocation_terminal_decision_matches_active_profile(
                decision,
                session_id=session.id,
                session_instance_id=session.instance_id,
                run_epoch=decision.run_epoch,
                interaction_id=profile.interaction_id,
                execution_profile_fingerprint=profile.profile.fingerprint,
            )
        ):
            return False
        require_invocation_rebind_lineage(
            checkpoint,
            session_instance_id=session.instance_id,
            original=profile.model_copy(update={"run_epoch": decision.run_epoch}),
            current=profile,
        )
        if active_invocation_execution_profile_is_released(
            profile, session_id=session.id, run_epoch=session.run_epoch
        ):
            require_released_invocation_command_authority(
                session,
                checkpoint,
                session_id=session.id,
                session_instance_id=session.instance_id,
                active_profile=profile,
            )
        elif await self.execution_owner(session) != "lost":
            return False
        try:
            environment = self._resolve_registered_environment(session.environment_name)
        except KeyError:
            return False
        marker = completion_finalization.pending_completion_finalization_from_checkpoint(checkpoint)
        if marker is not None:
            # Cleanup that died after disposal and retirement leaves only its marker:
            # the allocation is gone, but the marker and the run fence still need clearing.
            return (
                marker["outcome"] == "failed"
                and marker["task_id"] in (None, decision.task_id)
                and marker["environment_name"] == session.environment_name
                and marker["execution_profile_fingerprint"] == profile.profile.fingerprint
            )
        return (
            await self._environment_lifecycle.prepare_terminal_binding_finalization(
                session=session,
                execution_profile=profile.profile,
                registered_environment=environment,
            )
            is not None
        )

    async def _model_call_was_sent(
        self, session: Session, active: ActiveModelCompletionStage | None
    ) -> bool:
        """Whether the active model stage is more than an undispatched preparation."""

        return active is not None and (
            active.stage.state != "in_flight"
            or await self._session_store.load_model_completion_stage_dispatch(
                session.id, active.stage.stage_id
            )
            is not None
        )

    async def decided_stop_model_call(
        self, session: Session, checkpoint: dict[str, Any] | None
    ) -> ModelCompletionStage | None:
        """The unanswered model call that is all a decided, unpublished stop left open.

        Publishing that stop settles the call as interrupted with an unknown outcome,
        so recovery owes it only its budget. A background provider operation keeps its
        own cancellation, compaction and auxiliary calls their own recovery, and retained
        human or tool work is settled first by the paths that own it.
        """

        profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
        if not _records_stop_of_invocation(session, checkpoint, profile):
            return None
        active = await self._session_store.load_active_model_completion_stage(session.id)
        if (
            active is None
            or active.stage.state != "in_flight"
            or active.stage.purpose != "assistant-turn"
            or not await self._model_call_was_sent(session, active)
            or await _provider_operation_owns_model_completion(self._session_store, active)
            or any(self._retained_work_from_checkpoint(checkpoint, session=session))
        ):
            return None
        return active.stage

    async def publishes_decided_stop(
        self, session: Session, checkpoint: dict[str, Any] | None
    ) -> bool:
        """Whether recovery can publish a decided stop over its unanswered model call.

        Not while the budget ledger cannot settle that call: it is unreachable, or it holds
        the reservation in another state or, without a recorded charge, not at all.
        """

        stage = await self.decided_stop_model_call(session, checkpoint)
        if stage is None:
            return False
        try:
            await self._require_settleable(session, stage)
        except ModelCompletionBudgetSettlementPending:
            return False
        return True

    async def _require_settleable(self, session: Session, stage: ModelCompletionStage) -> None:
        """Refuse, before anything is written, a call whose budget the ledger cannot settle."""

        with recovered_call_settlement(session.id):
            await self._model_completion_recovery.settle_abandoned_dispatch_budget(
                session, stage, accept_published_charges=True, inspect_only=True
            )

    async def _unsettleable_decided_stop(
        self, session: Session, checkpoint: dict[str, Any] | None
    ) -> ModelCompletionBudgetSettlementPending | None:
        """Why a decided stop cannot be published now, found out before taking over its run.

        A sweep repeats this for as long as the ledger cannot settle the call, so the
        attempt must leave no epoch and no event behind. It is returned, not raised: only
        the session store's clock says whether this attempt may take over the run at all.
        """

        stage = await self.decided_stop_model_call(session, checkpoint)
        if stage is None:
            return None
        try:
            await self._require_settleable(session, stage)
        except ModelCompletionBudgetSettlementPending as unsettled:
            return unsettled
        return None

    async def _recover_incomplete_session_owned(
        self,
        *,
        session: Session,
        approval_hook_events: list[Event],
        inactive_for_seconds: int | None,
        reason: str,
        metadata: dict[str, Any],
        previous_status: SessionStatus,
        before_mutation: RecoveryMutationHook | None,
        retain_open_interaction_invocation: bool,
        retain_invocation_context: Callable[[InvocationContext], None] | None,
        record_profile_rejection: bool = True,
        provider_disposition_task_id: str | None = None,
        provider_disposition_task_worker_id: str | None = None,
        provider_disposition_task_handoff_id: str | None = None,
        provider_disposition_after_admission: RecoveryMutationHook | None = None,
        disposition_admission: _ProviderDispositionAdmission | None = None,
        participant_context: CollaborationAccessContext | None = None,
        interrupt_for_manual_tool_recovery: bool = False,
        preserve_interaction_id: str | None = None,
        _work_attempt: WorkAttemptInvocationAuthority | None = None,
        execution_to_wait: _ExternalExecutionToWait | None = None,
        recover_abandoned_model: AbandonedModelRecoveryHook | None = None,
        abandon_unknown_tool_effects: bool = False,
        open_below: Sequence[dict[str, Any]] | None = None,
        on_unvalidated_recorded_stop: Callable[[], None] | None = None,
        initial_checkpoint: dict[str, Any] | None = None,
        initial_checkpoint_loaded: bool = False,
    ) -> IncompleteSessionRecoveryResult:

        external_recovery_record = None
        external_recovery_cleanup = False
        if execution_to_wait is not None:
            from cayu.runtime._external_execution_to_wait import _ExternalExecutionToWait

            if type(execution_to_wait) is not _ExternalExecutionToWait:
                raise PermissionError("External recovery requires its registered runtime owner.")
            (
                external_recovery_record,
                external_recovery_cleanup,
            ) = await execution_to_wait.inspect_recovery(session)

        if (provider_disposition_task_id is None) != (
            provider_disposition_task_worker_id is None
        ) or (
            provider_disposition_task_handoff_id is not None
            and provider_disposition_task_worker_id is None
        ):
            raise ValueError(
                "Typed provider recovery requires task and worker identities; handoff "
                "authority additionally requires both."
            )

        async def admit_before_mutation() -> None:
            if before_mutation is not None:
                await before_mutation()

        zero_work = await self.terminalize_zero_work_interruption(
            session=session,
            inactive_for_seconds=inactive_for_seconds,
        )
        if zero_work is not None:
            await admit_before_mutation()
            committed = await self.terminalize_zero_work_interruption(
                session=session,
                inactive_for_seconds=inactive_for_seconds,
                commit=True,
            )
            if committed is not None:
                return committed
            raise RuntimeError("Zero-work interruption authority changed before publication.")

        checkpoint = (
            initial_checkpoint
            if initial_checkpoint_loaded and execution_to_wait is None
            else await self._session_store.load_checkpoint(session.id)
        )
        # A published linked failure reads as terminal to the public projection while
        # its owner may still be fanning it out or running AFTER_SESSION_FAILED hooks.
        # Replaying it would release that live owner's invocation.
        failure_owner = await live_failure_owner(
            self._session_store, session, environment_lifecycle=self._environment_lifecycle
        )
        if failure_owner is not None:
            lease = failure_owner.lease_expires_at
            return IncompleteSessionRecoveryResult(
                session_id=session.id,
                previous_status=previous_status,
                status=session.status,
                actions=(
                    IncompleteSessionRecoveryAction.SKIPPED_ACTIVE
                    if lease is None
                    else IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,
                ),
                execution_lease_expires_at=lease,
                message=(
                    "Another application in this process is still cleaning up the "
                    "session's environment."
                    if lease is None
                    else "Session execution owner is still finishing its failure; its lease "
                    f"is active until {lease.isoformat()}."
                ),
            )
        recovered_runtime_failure = (
            await self._session_tasks.recover_committed_runtime_task_failure(
                session,
                checkpoint,
                previous_status,
                admit_before_mutation,
            )
        )
        if recovered_runtime_failure is not None:
            # Failure replay publishes the task-owned outcome, but has no live
            # run whose finally block releases its invocation. Close that exact
            # original epoch through its exact native settlement receipt. A new
            # recovery epoch would invalidate the immutable task-failure identity.
            failure_profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
            current_failure = await self._recovery_ownership.require_session(session.id)
            if (
                failure_profile is not None
                and current_failure.instance_id == session.instance_id
                and current_failure.run_epoch == session.run_epoch
                and current_failure.status is SessionStatus.FAILED
                and not active_invocation_execution_profile_is_released(
                    failure_profile,
                    session_id=current_failure.id,
                    run_epoch=current_failure.run_epoch,
                )
            ):
                await self._environment_lifecycle.release_settled_invocation(
                    session_id=current_failure.id,
                    expected_session_instance_id=current_failure.instance_id,
                    expected_active_profile=failure_profile,
                )
            return recovered_runtime_failure
        recovered_completion = await self._session_tasks.recover_committed_completion(
            session,
            checkpoint,
            previous_status,
            admit_before_mutation,
        )
        if recovered_completion is not None:
            return recovered_completion
        from cayu.runtime._producer_completion_replay import producer_completion_requires_execution

        if session.status is SessionStatus.RUNNING and producer_completion_requires_execution(
            checkpoint
        ):
            # Historical model publication permits neither policy execution nor
            # destructive fallback cleanup under an unauthenticated caller.
            # Refuse before claiming a replacement epoch; explicit stop/cleanup
            # retains its separate owner and does not require answer replay.
            await self._require_participant_execution(session, participant_context)
        pending_completion_finalization = (
            completion_finalization.pending_completion_finalization_from_checkpoint(checkpoint)
        )
        ambiguous_user_input = ambiguous_pending_user_input_from_checkpoint(checkpoint)
        if ambiguous_user_input is not None:
            return IncompleteSessionRecoveryResult(
                session_id=session.id,
                previous_status=previous_status,
                status=session.status,
                actions=(IncompleteSessionRecoveryAction.AMBIGUOUS_PENDING_USER_INPUT,),
                events=(),
                message=(
                    "Session has a historical user-input pause without exact authority; "
                    "explicitly interrupt the session before starting new work."
                ),
            )
        pending_provider_interrupt = _provider_cancellation_interrupt_payload(checkpoint)
        active_invocation_profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
        stop_owes_copy_back = (
            pending_completion_finalization is not None
            and session.status is SessionStatus.INTERRUPTING
            and session.status
            in completion_finalization.completion_finalization_statuses(
                pending_completion_finalization
            )
        )
        if stop_owes_copy_back:
            # The lost worker or an earlier recovery did not finish it. It goes with the
            # stop, whose own checks apply.
            pending_completion_finalization = None
        if active_invocation_profile is None and invocation_lifecycle_receipt_history_present(
            checkpoint
        ):
            raise RuntimeError(
                "Incomplete-session recovery lost durable invocation profile authority."
            )
        pending_provider_disposition = await load_pending_provider_operation_disposition(
            self._session_store,
            session.id,
            checkpoint=checkpoint,
        )
        pending_provider_disposition_effect_is_durable = False
        if pending_provider_disposition is not None:
            # A durable disposition records intent, not current permission to
            # execute its fallback or terminal hooks after reconstruction.
            await self._require_participant_execution(session, participant_context)
            (
                pending_disposition_record,
                pending_disposition_result,
            ) = pending_provider_disposition
            pending_provider_disposition_effect_is_durable = (
                await self._provider_disposition.provider_operation_disposition_effect_is_durable(
                    pending=pending_disposition_record,
                    result=pending_disposition_result,
                )
            )
        if active_invocation_profile is not None and not (
            active_invocation_execution_profile_matches_session_epoch(
                active_invocation_profile,
                session_id=session.id,
                run_epoch=session.run_epoch,
            )
        ):
            current = await self._recovery_ownership.require_session(session.id)
            if (
                current.instance_id == session.instance_id
                and current.run_epoch != session.run_epoch
            ):
                # A competing owner advanced between the session and
                # checkpoint reads. Do not reinterpret that newer profile
                # or acquire another epoch from the stale snapshot. For an
                # external wait, the adapter separately reconciles the exact
                # native ticket.
                return IncompleteSessionRecoveryResult(
                    session_id=session.id,
                    previous_status=previous_status,
                    status=current.status,
                    actions=(IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,),
                    events=(),
                    message=(
                        "Another owner advanced the session's recovery."
                        if external_recovery_record is None
                        else "Another owner advanced external wait recovery."
                    ),
                )
            raise RuntimeError(
                "Active invocation execution profile does not match the recovery epoch."
            )
        pending_allocations = tuple(
            name
            for name in await self._environment_lifecycle.pending_allocation_names(
                session, checkpoint=checkpoint
            )
            if not _sandbox_discard.removes_allocation(
                self._environment_lifecycle, checkpoint, name
            )
        )
        unsettled_environment_lifecycle = await self._environment_lifecycle.has_unsettled_progress(
            session_id=session.id,
            interaction_id=(
                None
                if active_invocation_profile is None
                else active_invocation_profile.interaction_id
            ),
        )
        durable_child_guard = await self._pending_durable_subagent_recovery_guard(
            session=session,
            checkpoint=checkpoint,
            previous_status=previous_status,
        )
        if durable_child_guard is not None:
            return durable_child_guard
        retained_work = self._retained_work_from_checkpoint(checkpoint, session=session)
        pending_approval, pending_user_input, pending_tool_round, pending_wake = retained_work
        from cayu.sessions._foreground_child_checkpoint import (
            FOREGROUND_CHILD_POST_ACTION_CONTINUATION_KEY,
            post_action_continuation_from_checkpoint,
        )

        post_action_transfer: CheckpointTransform | None = None
        post_action_round: pending_rounds.PendingToolRound | None = None
        post_action = post_action_continuation_from_checkpoint(checkpoint)
        if post_action is not None:
            latest_model = await self._session_store.query_events(
                EventQuery(
                    session_id=session.id,
                    event_type=EventType.MODEL_STARTED,
                    order_by=EventOrder.SEQUENCE_DESC,
                    limit=1,
                )
            )
            # Once a later model attempt is durable, its normal recovery owner
            # takes over. A retained close marker must never rewind that work.
            if (
                session.status is not SessionStatus.RUNNING
                or await self._session_store.load_active_model_completion_stage(session.id)
                is not None
                or (
                    latest_model
                    and latest_model[0].event.payload.get("model_step_id")
                    != post_action.pending_tool_round.get("model_step_id")
                )
            ):
                post_action = None
        if post_action is not None:
            if (
                post_action.wait.child_session_id != session.id
                or post_action.wait.child_session_instance_id != session.instance_id
            ):
                raise RuntimeError("Post-action continuation targets another child session.")
            # A stopped parent can be deleted, which detaches this session from it.
            if session.parent_session_id is not None:
                parent = await self._session_store.load(post_action.wait.parent_effect.session_id)
                if (
                    parent is None
                    or parent.id != session.parent_session_id
                    or parent.instance_id != post_action.wait.parent_effect.session_instance_id
                ):
                    raise RuntimeError("Post-action continuation lost its parent incarnation.")
                parent_effect = await ToolEffectStateOwner(self._session_store).resolve_call(
                    parent,
                    tool_round_id=post_action.wait.parent_effect.tool_round_id,
                    tool_call_id=post_action.wait.parent_effect.tool_call_id,
                )
                if parent_effect is None or parent_effect.intent != post_action.wait.parent_effect:
                    raise RuntimeError("Post-action continuation lost its exact parent effect.")
            close_receipt = await self._session_store.load_runtime_publication_receipt(
                session.id, post_action.close_publication_id
            )
            expected_kind = (
                "approval-close"
                if post_action.action_kind == "tool_approval"
                else "user-input-close"
            )
            if (
                close_receipt is None
                or close_receipt.kind != expected_kind
                or close_receipt.session_id != session.id
                or close_receipt.publication_id != post_action.close_publication_id
                or close_receipt.intent.get("post_action_continuation_digest")
                != runtime_publication_checkpoint_value_digest(post_action.model_dump(mode="json"))
                or close_receipt.interaction_id != post_action.wait.child_interaction_id
                or any(
                    close_receipt.intent.get(field) != post_action.pending_tool_round.get(field)
                    for field in ("tool_round_id", "model_step_id", "model_attempt_id")
                )
                or post_action.continuation_revision != post_action.wait.revision
                or close_receipt.intent.get(
                    "approval_id" if expected_kind == "approval-close" else "input_id"
                )
                != post_action.action_id
            ):
                raise RuntimeError("Post-action continuation lacks exact close authority.")
            if pending_tool_round is not None:
                raise RuntimeError("Post-action continuation conflicts with a live tool round.")
            marker_value = post_action.model_dump(mode="json")
            restored = copy_json_value(post_action.pending_tool_round, "post_action.pending_round")

            def claim_post_action(
                current_session: Session, current: dict[str, Any] | None
            ) -> dict[str, Any] | None:
                if (
                    current_session.instance_id != session.instance_id
                    or current_session.run_epoch != session.run_epoch
                    or current is None
                    or current.get(FOREGROUND_CHILD_POST_ACTION_CONTINUATION_KEY) != marker_value
                    or pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY in current
                ):
                    raise _IncompleteRecoveryClaimLost(
                        "Post-action continuation was already claimed or changed."
                    )
                updated = copy_json_value(current, "post_action.claimed_checkpoint")
                if post_action_round is None:
                    # Settlement under a different runtime owns no next model step.
                    updated.pop(FOREGROUND_CHILD_POST_ACTION_CONTINUATION_KEY)
                    return updated
                # Keep the marker across claim acknowledgement loss or process
                # death before the next model dispatch. The closed round is not
                # pending work and must never be republished or replayed.
                return updated

            # Inspect the completed round without publishing pending work.
            # Its exact marker is checked inside the admitted epoch claim below;
            # recovery planning must remain entirely read-only.
            post_action_transfer = claim_post_action
            post_action_round = pending_round_reader.pending_tool_round_from_checkpoint(
                {pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY: restored},
                redactor=self._secret_redactor,
                consume_on_rejection=True,
                runtime_session=session,
            )
            if (
                post_action_round is None
                or active_invocation_profile is None
                or post_action_round.execution_profile_fingerprint
                != active_invocation_profile.profile.fingerprint
                or post_action.wait.child_interaction_id != active_invocation_profile.interaction_id
            ):
                raise RuntimeError("Post-action continuation conflicts with its invocation.")
        workspace_observations = workspace_observations_from_checkpoint(checkpoint)
        self._workspace_observation_recovery.validate_workspace_observation_recovery_authority(
            session=session,
            observations=workspace_observations,
            pending_round=pending_tool_round,
            execution_profile_snapshot=active_invocation_profile,
        )
        deferred_input = await self._session_store.load_deferred_interaction_input(session.id)
        active_model_completion = await self._session_store.load_active_model_completion_stage(
            session.id
        )
        terminal_repair_required = False
        # A closed approval's failure that is not published yet: its task may still run.
        approval_failure_unpublished = False
        # The hooks that a published one still owes; they run only once recovery may write.
        owed_approval_hooks: _OwedApprovalHooks | None = None
        terminal_binding_finalization = None
        left_behind_marker: dict[str, Any] | None = None
        # What a run that was lost before its end left without a marker.
        lost_marker: dict[str, Any] | None = None
        if session.status in _RECOVERY_RESUMABLE_SESSION_STATUSES:
            terminal_repair = await self.terminal_finalization.repair_required(
                session=session,
                checkpoint=checkpoint,
            )
            terminal_repair_required = terminal_repair
            owed_terminal_decision = owed_decision_of_status(checkpoint, session.status)
            has_pending_work = (
                execution_to_wait is not None
                or pending_approval is not None
                or pending_user_input is not None
                or pending_tool_round is not None
                or deferred_input is not None
                or active_model_completion is not None
                or bool(workspace_observations)
                or pending_provider_disposition is not None
                or pending_completion_finalization is not None
                or unsettled_environment_lifecycle
                or bool(pending_allocations)
            )
            abandoned = (
                session.status is SessionStatus.FAILED
                and abandoned_session_from_checkpoint(checkpoint) is not None
            )
            if (
                session.status is SessionStatus.FAILED
                and not abandoned
                and owed_terminal_decision is None
                and active_invocation_profile is not None
            ):
                failed_approval = await self._closed_approval_awaiting_model(
                    session, interaction_id=active_invocation_profile.interaction_id
                )
                if failed_approval is not None:
                    approval_failure_unpublished = await closed_approval_failure_is_unfinished(
                        self._session_store,
                        session=session,
                        identity=failed_approval.identity,
                        closure_event=failed_approval.close_event,
                    )
                    if not approval_failure_unpublished:
                        owed_approval_hooks = await self._owed_approval_failure_hooks(
                            session, checkpoint, failed_approval
                        )
                    else:
                        # A generic failure event would replace the approval's own and
                        # leave its task running, with nothing left to finish it by.
                        terminal_repair_required = False
            if not has_pending_work and active_invocation_profile is not None:
                # Invocation release does not dispose a saved environment.
                # Inspect that exact binding even when an unavailable-environment
                # repair released the run before its registration returned.
                try:
                    registered_for_binding = self._resolve_registered_environment(
                        session.environment_name
                    )
                except KeyError:
                    if (
                        not abandoned
                        and owed_terminal_decision is None
                        and not active_invocation_execution_profile_is_released(
                            active_invocation_profile,
                            session_id=session.id,
                            run_epoch=session.run_epoch,
                        )
                    ):
                        raise
                    # Decided outcomes need no executable reconstruction. The
                    # unavailable binding stays recorded; a later explicit
                    # recovery with its registration can still finalize it.
                else:
                    terminal_binding_finalization = (
                        await self._environment_lifecycle.prepare_terminal_binding_finalization(
                            session=session,
                            execution_profile=active_invocation_profile.profile,
                            registered_environment=registered_for_binding,
                        )
                    )
                if terminal_binding_finalization is not None:
                    pending_completion_finalization = terminal_binding_finalization.marker()
                    has_pending_work = True
            if pending_completion_finalization is None:
                lost_marker = await _unsaved_bind.lost_run_marker(
                    self._session_store, session, checkpoint
                )
                if lost_marker is None:
                    left_behind_marker = await _sandbox_discard.left_behind_marker(
                        self._environment_lifecycle, session, checkpoint
                    )
                if lost_marker is not None or left_behind_marker is not None:
                    pending_completion_finalization = lost_marker or left_behind_marker
                    has_pending_work = True
            if (
                owed_terminal_decision is not None
                and pending_completion_finalization is None
                and not unsettled_environment_lifecycle
                and not pending_allocations
            ):
                # Only after saved cleanup ownership has been inspected may the
                # decided outcome publish and release without reconstruction.
                await admit_before_mutation()
                if not terminal_repair and active_invocation_profile is not None:
                    return await self._settle_terminal_invocation_closure_owned(
                        session=session,
                        inactive_for_seconds=inactive_for_seconds,
                        previous_status=previous_status,
                        execution_profile_snapshot=active_invocation_profile,
                    )
                return await self.terminal_finalization.repair_owned(
                    session=session,
                    inactive_for_seconds=inactive_for_seconds,
                    previous_status=previous_status,
                    required_run_epoch=session.run_epoch,
                )
            if not terminal_repair and not has_pending_work:
                # Owed hooks run under a claim also when another application released the
                # run: only a claim keeps a new turn out while an old failure's hook runs.
                if active_invocation_profile is not None and (
                    owed_approval_hooks is not None
                    or not active_invocation_execution_profile_is_released(
                        active_invocation_profile,
                        session_id=session.id,
                        run_epoch=session.run_epoch,
                    )
                ):
                    await admit_before_mutation()
                    return await self._settle_terminal_invocation_closure_owned(
                        session=session,
                        inactive_for_seconds=inactive_for_seconds,
                        previous_status=previous_status,
                        execution_profile_snapshot=active_invocation_profile,
                        owed_hooks=owed_approval_hooks,
                        hook_events=approval_hook_events,
                    )
                return IncompleteSessionRecoveryResult(
                    session_id=session.id,
                    previous_status=previous_status,
                    status=session.status,
                    actions=(IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,),
                    events=(),
                    message="Session is terminal and has durable terminal evidence.",
                )
            if terminal_repair and not has_pending_work and active_invocation_profile is None:
                # A session that never acquired invocation authority can repair
                # its durable terminal evidence directly.  Once an invocation
                # profile exists, continue through registration/profile
                # validation and context reconstruction below so the matching
                # interaction settlement cannot be published from durable
                # session fields alone.
                await admit_before_mutation()
                return await self.terminal_finalization.repair_owned(
                    session=session,
                    inactive_for_seconds=inactive_for_seconds,
                    previous_status=previous_status,
                )

        try:
            registered_agent = self._resolve_registered_agent(session.agent_name)
        except KeyError:
            if terminal_repair_required:
                await admit_before_mutation()
                return await self.terminal_finalization.repair_owned(
                    session=session,
                    inactive_for_seconds=inactive_for_seconds,
                    previous_status=previous_status,
                )
            return IncompleteSessionRecoveryResult(
                session_id=session.id,
                previous_status=previous_status,
                status=session.status,
                actions=(IncompleteSessionRecoveryAction.SKIPPED_UNREGISTERED_AGENT,),
                events=(),
                message=f"Agent not registered: {session.agent_name!r}; session left untouched."
                + (
                    " It still owes the failure of its closed tool approval: recover it in an "
                    "application that registers this agent."
                    if approval_failure_unpublished
                    else ""
                ),
            )
        if (
            execution_to_wait is not None
            and not external_recovery_cleanup
            and session.status is SessionStatus.INTERRUPTING
        ):
            # Its stop is recorded and only has to be settled, which ordinary recovery does.
            # A turn that went on here couldn't end, and would leave the session running.
            from cayu.sessions.external_waits import ExternalWaitUnavailable

            raise ExternalWaitUnavailable("The session is being stopped; recover it once it is.")
        budgeted_recovery = None
        if (
            execution_to_wait is not None
            and external_recovery_record is not None
            and not external_recovery_cleanup
            # A turn that is parked already was accepted whole, whatever its last step was.
            and external_recovery_record.ticket.state == "ARMING"
            and session.status in {SessionStatus.INTERRUPTED, SessionStatus.FAILED}
        ):
            # Before the claim, which would leave the session running, and before what
            # only a turn that goes on needs: its environment, provider and profile.
            budgeted_recovery = await execution_to_wait.require_recoverable_result(
                session, checkpoint, external_recovery_record, registered_agent
            )
        orphaned_work_without_environment = False
        try:
            registered_environment = self._resolve_registered_environment(session.environment_name)
        except KeyError:
            if terminal_repair_required:
                await admit_before_mutation()
                return await self.terminal_finalization.repair_owned(
                    session=session,
                    inactive_for_seconds=inactive_for_seconds,
                    previous_status=previous_status,
                )
            from cayu.runtime._abandoned_session_recovery import (
                abandoned_attached_task_takeover,
                abandoned_execution_takeover,
            )

            attached_takeover = abandoned_attached_task_takeover(session)
            # Only the exact native lost-owner entrance may settle retained gates
            # without their environment. Public recovery keeps its ordinary
            # reconstruction contract, and no executable work is resumed here.
            retained = pending_approval or pending_user_input or pending_tool_round
            pending_children = (
                await self._pending_foreground_children_at_human_gate(
                    session=session,
                    checkpoint=checkpoint,
                    pending=retained,
                    registered_agent=registered_agent,
                    include_inflight=True,
                    include_child_actions=True,
                )
                if retained is not None and abandoned_execution_takeover(session)
                else ()
            )
            # An open wake holds its own round. Validate the continuation, but
            # leave the sleeping calls untouched for wake delivery.
            if pending_wake is not None:
                retained = pending_wake.continuation
                if (
                    active_invocation_profile is None
                    or retained.session_instance_id != session.instance_id
                    or retained.source_run_epoch > session.run_epoch
                    or not pause_belongs_to_invocation(retained, active_invocation_profile)
                ):
                    raise
            if not (
                abandoned_execution_takeover(session)
                and (attached_takeover or await self.execution_owner(session) == "lost")
                and active_invocation_profile is not None
                and (
                    retained is None
                    or (
                        retained.agent_name == session.agent_name
                        and retained.environment_name == session.environment_name
                        and (
                            retained.execution_profile_fingerprint
                            == active_invocation_profile.profile.fingerprint
                            or (
                                isinstance(retained, PendingUserInput)
                                and pause_belongs_to_invocation(retained, active_invocation_profile)
                            )
                        )
                    )
                )
                and (
                    attached_takeover
                    or (
                        retained is not None
                        and (
                            pending_approval is not None
                            or pending_user_input is not None
                            or pending_wake is not None
                            or pending_children
                        )
                        # A nested auxiliary attempt settles without resuming its tool
                        # or consuming the retained gate.
                        and (
                            active_model_completion is None
                            or active_model_completion.stage.purpose == "auxiliary-inference"
                        )
                    )
                )
                and pending_provider_disposition is None
                and pending_completion_finalization is None
                and not stop_owes_copy_back
                # A stop that followed its turn's close may still owe a workspace copy-back,
                # which needs the environment and comes before the stop.
                and not _stop_followed_its_close(session, checkpoint)
                and post_action is None
                and execution_to_wait is None
                and not pending_allocations
            ):
                raise
            if active_model_completion is not None:
                stage = active_model_completion.stage
                if stage.state == "in_flight" and (
                    stage.intent.get("provider_operation_start") is not None
                    or await load_recoverable_provider_operation(self._session_store, stage)
                    is not None
                    or await load_recoverable_provider_operation_start(self._session_store, stage)
                    is not None
                ):
                    raise SessionStatusConflict(
                        "Unavailable-environment settlement leaves a background provider "
                        "operation to its dedicated recovery owner."
                    ) from None
            orphaned_work_without_environment = True
            registered_environment = None
        try:
            registered_provider = self._resolve_registered_provider(session.provider_name)
        except ProviderNotRegistered:
            if (
                session.status is not SessionStatus.FAILED
                or abandoned_session_from_checkpoint(checkpoint) is None
            ):
                raise
            # An abandoned or closed session never continues, so finishing it needs no
            # model: an app that changed or retired the provider can still close it.
            registered_provider = runtime_records.RegisteredProvider(
                name=session.provider_name,
                provider=_UnregisteredProvider(session.provider_name),
            )
        if (
            session.status is SessionStatus.RUNNING
            and _work_attempt is None
            and await tool_completion_requires_execution(
                self._session_store, session, checkpoint, registered_agent
            )
        ):
            await self._require_participant_execution(session, participant_context)
        if workspace_observations:
            # A static registration already provides the complete stable
            # environment authority. Reject a foreign lifecycle before profile
            # continuation or the recovery claim can mutate durable ownership.
            # Factory templates remain deliberately unmaterialized here.
            self._workspace_observation_recovery.validate_workspace_observation_recovery_authority(
                session=session,
                observations=workspace_observations,
                pending_round=pending_tool_round,
                execution_profile_snapshot=active_invocation_profile,
                registered_environment=registered_environment,
            )
        pre_admission_profiled_session = False
        if (
            session.status is SessionStatus.PENDING
            and session.run_epoch == 0
            and active_invocation_profile is None
            and pending_approval is None
            and pending_user_input is None
            and pending_tool_round is None
            and deferred_input is None
            and active_model_completion is None
            and not workspace_observations
            and pending_provider_disposition is None
            and not unsettled_environment_lifecycle
            and EXECUTION_PROFILE_METADATA_KEY in session.metadata
        ):
            interaction_records = await self._session_store.query_events(
                EventQuery(
                    session_id=session.id,
                    event_types=INTERACTION_LIFECYCLE_EVENT_TYPES,
                    order_by=EventOrder.SEQUENCE_DESC,
                    limit=1,
                )
            )
            if not interaction_records:
                # Presence of the reserved metadata key is not authority. A
                # pristine session is exempt only when its complete baseline
                # survives defensive reconstruction.
                execution_profile_from_session_metadata(session.metadata)
                pre_admission_profiled_session = True
        requires_execution_profile = (
            bool(pending_allocations)
            or pending_approval is not None
            or pending_user_input is not None
            or pending_tool_round is not None
            or deferred_input is not None
            or active_model_completion is not None
            or bool(workspace_observations)
            or pending_provider_disposition is not None
            or (
                pending_provider_interrupt is not None
                and session.status not in _RECOVERY_RESUMABLE_SESSION_STATUSES
            )
            or active_invocation_profile is not None
            or pending_completion_finalization is not None
            or (
                not pre_admission_profiled_session
                and session.status not in _RECOVERY_RESUMABLE_SESSION_STATUSES
                and EXECUTION_PROFILE_METADATA_KEY in session.metadata
            )
        )
        execution_profile_snapshot = None
        budget_policy_snapshot: BudgetPolicy | None = None
        closed_approval: _ClosedApprovalAwaitingModel | None = None
        owes_approval_failure = False
        # A failure that an approval already committed is published before this work:
        # its own repair would publish another outcome and leave the task running.
        environment_work_left = (
            pending_completion_finalization is not None
            or bool(pending_allocations)
            or unsettled_environment_lifecycle
        )
        approval_failure: IncompleteSessionRecoveryResult | None = None
        record_approval_refusal: Callable[[Session], Awaitable[None]] | None = None
        if requires_execution_profile:
            published_model = model_completion_publication.model_step_publication_from_checkpoint(
                checkpoint
            )
            if published_model is not None and active_model_completion is None:
                # This accounts for already-published work under its original
                # reservation identity. It neither promotes a model stage nor
                # permits continuation under the current configuration.
                # Planning skips this accounting write but must still validate
                # continuation compatibility below. Its mutation gate remains
                # unadmitted, so subsequent writes still stop preflight.
                # Real recovery settles first.
                with contextlib.suppress(_RecoveryPreflightMutationRequired):
                    await self._model_completion_recovery.reconcile_published_model_budget(
                        session=session,
                        pointer=published_model,
                        before_mutation=admit_before_mutation,
                    )
            budget_policy_snapshot = copy_budget_policy(self._resolve_budget_policy())
            owes_its_end = (
                active_invocation_profile is not None
                and not active_invocation_execution_profile_is_released(
                    active_invocation_profile, session_id=session.id, run_epoch=session.run_epoch
                )
            )
            if (
                budgeted_recovery is not None
                and active_model_completion is None
                # The process that ended the turn is gone, and still holds its run. Going on
                # releases that, and ends at the budget again; the next poll is refused.
                and not owes_its_end
            ):
                # What the turn itself still held is settled above. Its budgets come before the
                # claim, so a poll that they refuse writes nothing.
                assert execution_to_wait is not None
                await execution_to_wait.require_budget(
                    budgeted_recovery,
                    session=session,
                    controller=self._run_limit_controller,
                    policy=budget_policy_snapshot,
                    registered_agent=registered_agent,
                    registered_provider=registered_provider,
                    routed=(
                        active_invocation_profile is not None
                        and active_invocation_profile.profile.model_failover is not None
                    ),
                )
            pending_disposition = (
                None if pending_provider_disposition is None else pending_provider_disposition[0]
            )
            if (
                # A crash between the failed status and its event leaves it FAILED.
                session.status in {SessionStatus.RUNNING, SessionStatus.FAILED}
                and abandoned_session_from_checkpoint(checkpoint) is None
                and active_invocation_profile is not None
                and _work_attempt is None
                and execution_to_wait is None
                and pending_approval is None
                and pending_user_input is None
                and pending_tool_round is None
                # A model call that was prepared but never started is settled afterwards.
                and (active_model_completion is None or approval_failure_unpublished)
                and post_action is None
                and pending_provider_disposition is None
                and not workspace_observations
                and not orphaned_work_without_environment
                and (session.status is SessionStatus.FAILED or not environment_work_left)
            ):
                closed_approval = await self._closed_approval_awaiting_model(
                    session, interaction_id=active_invocation_profile.interaction_id
                )
                owes_approval_failure = closed_approval is not None and approval_failure_unpublished
                if not owes_approval_failure and (
                    environment_work_left or session.status is SessionStatus.FAILED
                ):
                    closed_approval = None
            if approval_failure_unpublished and closed_approval is None:
                raise SessionStatusConflict(
                    "The session owes the failure of its closed tool approval, which this recovery "
                    "cannot finish; left untouched. Call recover_incomplete_session in an "
                    "application that registers what the session ran with."
                )
            if (
                pending_completion_finalization is not None and not owes_approval_failure
            ) or orphaned_work_without_environment:
                # This recovery dispatches neither provider nor tools. Reuse
                # the frozen invocation identity across process-local object
                # replacement, then validate the current binding and target
                # against their dedicated durable recovery record.
                if active_invocation_profile is None:
                    raise RuntimeError(
                        "Pending completion finalization lost its frozen invocation profile."
                    )
                execution_profile_snapshot = active_invocation_profile
            else:
                # The turn a stop followed has no open interaction left to require, only
                # its close. The stop's status transition checks that close again.
                closed_event_id = (
                    None
                    if active_model_completion is not None or any(retained_work)
                    else _closed_interaction_of_stop(session, checkpoint, active_invocation_profile)
                )
                follows_closed_turn = closed_event_id is not None
                stop_was_followed = follows_closed_turn and [
                    record.event.id
                    for record in await self._session_store.query_events(
                        EventQuery(
                            session_id=session.id,
                            event_types=INTERACTION_LIFECYCLE_EVENT_TYPES,
                            order_by=EventOrder.SEQUENCE_DESC,
                            limit=1,
                        )
                    )
                ] != [closed_event_id]
                if (
                    closed_event_id is not None
                    and session.environment_name is not None
                    and completion_finalization.pending_completion_finalization_from_checkpoint(
                        checkpoint
                    )
                    is None
                ):
                    # Read before the claim: a store without receipts is refused here, while
                    # the run epoch that lets a repeated stop finish this is still in place.
                    try:
                        await self._session_finalization.finalization_a_closed_turn_left(
                            session, closed_event_id
                        )
                    except NotImplementedError as unsupported:
                        raise RuntimeError(
                            "This SessionStore cannot tell whether the stopped turn still owes "
                            "a workspace copy-back."
                        ) from unsupported

                async def validate_continuation(
                    *,
                    record_rejection: bool,
                    deferred_component_classes: frozenset[
                        ExecutionProfileComponentClass
                    ] = frozenset(),
                    claimed: tuple[Session, dict[str, Any] | None] | None = None,
                ):
                    validated_session, validated_checkpoint = claimed or (session, checkpoint)
                    return await self._execution_profile_continuation.validate(
                        session=validated_session,
                        checkpoint=validated_checkpoint,
                        registered_agent=registered_agent,
                        registered_provider=registered_provider,
                        budget_policy=budget_policy_snapshot,
                        request_loop_policies=(
                            None
                            if execution_to_wait is None
                            else execution_to_wait.request_loop_policies
                        ),
                        require_open_interaction=not (
                            execution_to_wait is not None
                            or follows_closed_turn
                            or (
                                active_model_completion is not None
                                and active_model_completion.stage.purpose == "auxiliary-inference"
                                and session.status in _RECOVERY_RESUMABLE_SESSION_STATUSES
                            )
                            or (
                                (
                                    terminal_repair_required
                                    or approval_failure_unpublished
                                    or bool(pending_allocations)
                                )
                                and session.status in _RECOVERY_RESUMABLE_SESSION_STATUSES
                            )
                            or pending_provider_disposition_effect_is_durable
                            or (
                                pending_disposition is not None
                                and pending_disposition.action
                                is ProviderOperationResolutionAction.FAIL
                                and session.status is SessionStatus.FAILED
                            )
                        ),
                        additional_profile_fingerprints=(
                            ()
                            if pending_disposition is None
                            else (pending_disposition.execution_profile_fingerprint,)
                        ),
                        record_rejection=record_rejection,
                        deferred_component_classes=deferred_component_classes,
                    )

                from cayu.runtime._runtime_upgrade import (
                    invocation_runtime_changed,
                    is_takeover_of,
                )

                upgrade_takeover = (
                    active_invocation_profile is not None
                    and is_takeover_of(session)
                    and await invocation_runtime_changed(
                        self._session_store, session, active=active_invocation_profile
                    )
                )
                # Publishing a decided stop runs no model or tool of this session. Work
                # that recovery settles first does need the exact profile: a retained
                # round or gate, a model call that was sent or has an unpromoted answer,
                # a provider disposition, or an external wait that may continue the turn.
                publishes_recorded_stop = (
                    execution_to_wait is None
                    and not interrupt_for_manual_tool_recovery
                    and not any(retained_work)
                    and pending_provider_disposition is None
                    and _records_stop_of_invocation(session, checkpoint, active_invocation_profile)
                    and not await self._model_call_was_sent(session, active_model_completion)
                )
                # An abandoned or closed session never continues: its recovery
                # only publishes terminal evidence and releases the environment
                # binding, dispatching neither provider nor tools, so a session
                # stranded by a changed profile can still be finalized.
                finalizes_abandonment = (
                    session.status is SessionStatus.FAILED
                    and abandoned_session_from_checkpoint(checkpoint) is not None
                )
                reconciles_orphan = bool(orphan_reconciliation_mark(session))
                try:
                    execution_profile_snapshot = await validate_continuation(
                        record_rejection=(
                            record_profile_rejection
                            and not publishes_recorded_stop
                            and not upgrade_takeover
                            and not finalizes_abandonment
                            and not reconciles_orphan
                            and closed_approval is None
                        )
                    )
                    if stop_was_followed:
                        raise RuntimeError(
                            "The recorded stop does not follow the session's latest "
                            "interaction event."
                        )
                    if not owes_approval_failure:
                        # The model may continue: ordinary recovery owns the session.
                        closed_approval = None
                except ExecutionProfileMismatchError as mismatch:
                    settles_closed_approval = (
                        closed_approval is not None
                        and CLOSED_APPROVAL_REPLAY_DEFERRED_CLASSES.issuperset(
                            mismatch.changed_component_classes
                        )
                    )
                    if closed_approval is not None and not settles_closed_approval:
                        # A change the failure path itself reads: refuse as before.
                        closed_approval = None
                        # An unpublished failure keeps no record of the refusal: this
                        # application holds no claim, and the error names the change.
                        if (
                            record_profile_rejection
                            and not upgrade_takeover
                            and not reconciles_orphan
                            and not owes_approval_failure
                        ):
                            await validate_continuation(record_rejection=True)
                    # Publishing the stop still finalizes the saved environment binding,
                    # so a changed environment refuses as before.
                    finalizes_recorded_stop = (
                        publishes_recorded_stop
                        and _RECORDED_STOP_ENVIRONMENT_CLASSES.isdisjoint(
                            mismatch.changed_component_classes
                        )
                    )
                    if (
                        not settles_closed_approval
                        and not finalizes_abandonment
                        and not finalizes_recorded_stop
                        and (
                            stop_was_followed
                            or not upgrade_takeover
                            or tuple(mismatch.changed_component_classes)
                            != (ExecutionProfileComponentClass.RUNTIME,)
                        )
                    ):
                        # Orphan reconciliation abandons a mismatch whose stored profile
                        # is opaque; recording a rejection here would refresh
                        # last_activity_at and defeat the atomic inactivity guard on the
                        # abandonment claim that follows.
                        opaque_orphan = reconciles_orphan and has_stored_opaque_difference(mismatch)
                        if (
                            (upgrade_takeover or publishes_recorded_stop or reconciles_orphan)
                            and not opaque_orphan
                            and record_profile_rejection
                            and not owes_approval_failure
                        ):
                            await validate_continuation(record_rejection=True)
                        raise
                    if settles_closed_approval:
                        assert closed_approval is not None
                        # The approved calls ran and their round closed; only the model
                        # continuation is refused. Record that refusal once, as its owner
                        # would have, and fail the session under the claim below with the
                        # profile the round closed under.
                        if record_profile_rejection and not await self._rejection_recorded_after(
                            session.id, closed_approval.close_sequence
                        ):

                            async def record_refusal(claimed: Session) -> None:
                                with contextlib.suppress(ExecutionProfileMismatchError):
                                    await validate_continuation(
                                        record_rejection=True,
                                        claimed=(
                                            claimed,
                                            await self._session_store.load_checkpoint(claimed.id),
                                        ),
                                    )

                            record_approval_refusal = record_refusal
                        execution_profile_snapshot = await validate_continuation(
                            record_rejection=False,
                            deferred_component_classes=CLOSED_APPROVAL_REPLAY_DEFERRED_CLASSES,
                        )
                    else:
                        # Only Cayu's runtime changed, and a takeover's recovery closes the
                        # lost invocation without dispatching a provider or a tool (replay is
                        # never elected across builds); or the session is abandoned or holds
                        # its decided stop. Keep the invocation's frozen identity, as pending
                        # completion finalization does, so its evidence stays bound to the
                        # profile that started it; the next turn adopts the new runtime.
                        if active_invocation_profile is None:
                            raise
                        execution_profile_snapshot = active_invocation_profile
                        # The claim still validates the closed action. Only a validated
                        # continuation can start the next model step.
                        post_action_round = None
                        if finalizes_recorded_stop and on_unvalidated_recorded_stop is not None:
                            on_unvalidated_recorded_stop()
                except RuntimeError:
                    current = await self._session_store.load(session.id)
                    if current is None or (
                        current.instance_id,
                        current.run_epoch,
                        current.status,
                    ) == (session.instance_id, session.run_epoch, session.status):
                        raise
                    # Profile inspection precedes the atomic recovery claim. A
                    # competing owner may close the interaction between those
                    # reads; the stale observer has no mutation authority.
                    return IncompleteSessionRecoveryResult(
                        session_id=session.id,
                        previous_status=previous_status,
                        status=current.status,
                        actions=(IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,),
                        events=(),
                        message="Session recovery authority changed during profile inspection.",
                    )
            if pending_completion_finalization is not None:
                if (
                    session.status is not SessionStatus.RUNNING
                    and session.status
                    not in completion_finalization.completion_finalization_statuses(
                        pending_completion_finalization
                    )
                ):
                    raise RuntimeError(
                        "Pending finalization conflicts with the original terminal outcome."
                    )
                if registered_environment is None or (
                    registered_environment.spec.name
                    != pending_completion_finalization["environment_name"]
                ):
                    raise RuntimeError(
                        "Pending completion finalization resolved a different environment."
                    )
                if (
                    execution_profile_snapshot.profile.fingerprint
                    != pending_completion_finalization["execution_profile_fingerprint"]
                ):
                    raise RuntimeError("Pending completion finalization execution profile changed.")
        if closed_approval is not None:
            blocking_lease = await self._closed_approval_blocking_lease(
                session, closed_approval.task_id
            )
            if blocking_lease is not None:
                deadline, message = blocking_lease
                return IncompleteSessionRecoveryResult(
                    session_id=session.id,
                    previous_status=previous_status,
                    status=session.status,
                    actions=(IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,),
                    execution_lease_expires_at=deadline,
                    message=message,
                )
        if (
            active_model_completion is not None
            and session.status is not SessionStatus.INTERRUPTING
            and (
                pending_provider_disposition is None
                or pending_provider_disposition[0].action
                is not ProviderOperationResolutionAction.FAIL
            )
        ):
            # Refuse before the claim fences the session or the provider is contacted: a
            # process that has the check can still recover the answer. An interruption
            # doesn't wait for one: it stops the session whatever the answer is.
            await self._require_structured_output_check(active_model_completion.stage)
        claim: _IncompleteRecoveryClaim | None = None
        invocation_context: InvocationContext | None = None
        authoritative_failure: BaseException | None = None
        provider_execution_transfer: CheckpointTransform | None = None
        command_recovery_context: InvocationContext | None = None
        if provider_disposition_task_id is not None:
            if pending_provider_disposition is None:
                raise ProviderOperationEvidenceError(
                    "Typed provider recovery lost its pending disposition."
                )
            expected_pending = pending_provider_disposition[0]
            if not expected_pending.execution_claimed or (
                expected_pending.execution_task_worker_id,
                expected_pending.execution_task_handoff_id,
            ) == (
                provider_disposition_task_worker_id,
                provider_disposition_task_handoff_id,
            ):
                raise ProviderOperationEvidenceError(
                    "Typed provider recovery has no predecessor execution owner to fence."
                )

            def transfer_provider_execution(
                _session: Session,
                current_checkpoint: dict[str, Any] | None,
            ) -> dict[str, Any]:
                return checkpoint_with_provider_operation_disposition_execution_owner(
                    current_checkpoint,
                    expected=expected_pending,
                    task_worker_id=provider_disposition_task_worker_id,
                    task_handoff_id=provider_disposition_task_handoff_id,
                )

            provider_execution_transfer = transfer_provider_execution

        unsettled: ModelCompletionBudgetSettlementPending | None = None

        def transfer_recovery_checkpoint(
            current_session: Session, current: dict[str, Any] | None
        ) -> dict[str, Any] | None:
            if external_recovery_record is not None:
                from cayu.runtime._continuation_recovery import (
                    require_recovery_frontier,
                    require_resolved_native_pause,
                )

                require_recovery_frontier(external_recovery_record, current_session, current)
                # Recheck under the native claim transaction: the original turn
                # may have paused after the read-only recovery inspection.
                # A retained terminal control can still request ordinary cleanup.
                if not external_recovery_cleanup:
                    require_resolved_native_pause(current)
            if post_action_transfer is not None:
                current = post_action_transfer(current_session, current)
            if provider_execution_transfer is not None:
                current = provider_execution_transfer(current_session, current)
            if unsettled is not None:
                # The store would grant the claim. Its transaction ends here instead.
                raise unsettled
            return current

        try:
            await admit_before_mutation()
            if (
                execution_to_wait is None
                and not interrupt_for_manual_tool_recovery
                and preserve_interaction_id is None
            ):
                unsettled = await self._unsettleable_decided_stop(session, checkpoint)
            claim = await self._recovery_ownership.claim(
                session=session,
                inactive_for_seconds=inactive_for_seconds,
                execution_profile_snapshot=execution_profile_snapshot,
                target_status=SessionStatus.RUNNING if execution_to_wait is not None else None,
                # A turn that came and went meanwhile makes the failure an old one.
                required_run_epoch=(None if owed_approval_hooks is None else session.run_epoch),
                checkpoint_transform=(
                    transfer_recovery_checkpoint
                    if post_action_transfer is not None
                    or provider_execution_transfer is not None
                    or external_recovery_record is not None
                    or unsettled is not None
                    else None
                ),
            )
            if claim is None:
                current = await self._recovery_ownership.require_session(session.id)
                return IncompleteSessionRecoveryResult(
                    session_id=session.id,
                    previous_status=previous_status,
                    status=current.status,
                    actions=(IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,),
                    events=(),
                    message="Session activity or recovery ownership changed; recovery skipped.",
                )
            if execution_profile_snapshot is not None:
                invocation_context = reconstruct_invocation_context(
                    runtime_hooks=self._runtime_hooks,
                    loop_policies=self._loop_policies,
                    session=claim.session,
                    execution_profile_snapshot=execution_profile_snapshot,
                    registered_agent=registered_agent,
                    registered_provider=registered_provider,
                    registered_environment=registered_environment,
                    budget_policy=budget_policy_snapshot,
                    recovery_claim_id=claim.claim_id,
                    work_attempt=_work_attempt,
                    request_loop_policies=(
                        () if execution_to_wait is None else execution_to_wait.request_loop_policies
                    ),
                )
            if disposition_admission is not None:
                disposition_admission.pending = (
                    None
                    if pending_provider_disposition is None
                    else pending_provider_disposition[0]
                )
            if provider_disposition_after_admission is not None:
                await provider_disposition_after_admission()

            def retain_cleanup_context(context: InvocationContext) -> None:
                nonlocal invocation_context
                invocation_context = context

            async def recover_claimed_session() -> IncompleteSessionRecoveryResult:
                nonlocal registered_environment, invocation_context, command_recovery_context
                nonlocal approval_failure
                assert claim is not None
                recovery_session = claim.session
                if owed_approval_hooks is not None:
                    approval_hook_events.extend(await owed_approval_hooks(claim.session))
                if closed_approval is not None:
                    if invocation_context is None:
                        raise RuntimeError("Closed approval recovery lost invocation authority.")
                    if record_approval_refusal is not None:
                        await record_approval_refusal(claim.session)
                    approval_failure = await self._settle_closed_approval_failure(
                        session=claim.session,
                        closed_approval=closed_approval,
                        previous_status=previous_status,
                        registered_agent=registered_agent,
                        registered_environment=registered_environment,
                        invocation_context=invocation_context,
                    )
                    if not environment_work_left and active_model_completion is None:
                        return approval_failure
                if orphaned_work_without_environment:
                    if invocation_context is None:
                        raise RuntimeError("Lost-work settlement has no invocation authority.")
                    active_now = await self._session_store.load_active_model_completion_stage(
                        session.id
                    )
                    if active_now != active_model_completion:
                        raise SessionStatusConflict("Lost run's selected model boundary changed.")
                    model_events: tuple[Event, ...] = ()
                    expected_work = retained_work
                    if active_now is not None:
                        if recover_abandoned_model is not None:
                            model_events = await recover_abandoned_model(
                                claim.session, invocation_context
                            )
                        settled = await self._recovery_ownership.require_session(session.id)
                        if settled.status is SessionStatus.INTERRUPTED:
                            repaired = await self.terminal_finalization.repair(
                                session=settled,
                                terminal_run_epoch=claim.session.run_epoch,
                                terminal_timestamp=settled.updated_at,
                                previous_status=previous_status,
                                claim_id=claim.claim_id,
                                interruption_reason=reason,
                            )
                            return repaired.model_copy(
                                update={
                                    "actions": (
                                        IncompleteSessionRecoveryAction.INTERRUPTED_ABANDONED,
                                        *repaired.actions,
                                    ),
                                    "events": (*model_events, *repaired.events),
                                }
                            )
                        # The same model owner publishes retained responses,
                        # abandons undispatched work and records auxiliary
                        # uncertainty. Background operations were excluded
                        # before admission; this boundary never dispatches work.
                        boundary = await self._model_completion_recovery.reconcile_model_completion_boundary(
                            settled, invocation_context=invocation_context
                        )
                        recovery_session = boundary.session
                        model_events = (*model_events, *boundary.recovery_events)
                        checkpoint_now = await self._session_store.load_checkpoint(session.id)
                        expected_work = self._retained_work_from_checkpoint(
                            checkpoint_now, session=recovery_session
                        )
                    interrupted = await self._interrupt_orphaned_work_without_environment(
                        session=recovery_session,
                        previous_status=previous_status,
                        invocation_context=invocation_context,
                        expected_work=expected_work,
                        reason=reason,
                        metadata=metadata,
                    )
                    return interrupted.model_copy(
                        update={"events": (*model_events, *interrupted.events)}
                    )
                if terminal_binding_finalization is not None:
                    if invocation_context is None:
                        raise RuntimeError("Terminal binding cleanup lost invocation authority.")
                    await self._environment_lifecycle.checkpoint_terminal_binding_finalization(
                        session=claim.session,
                        invocation_context=invocation_context,
                        expected=terminal_binding_finalization,
                    )
                if lost_marker is not None:
                    owed = lost_marker
                    await self._replace_owed_marker(
                        session=claim.session,
                        claim_id=claim.claim_id,
                        marker=None,
                        replace=lambda current: (
                            completion_finalization.checkpoint_with_owed_copy_back(current, owed)
                        ),
                    )
                if left_behind_marker is not None:
                    given_up = await _sandbox_discard.decide_left_behind(
                        self._environment_lifecycle, claim.session, left_behind_marker
                    )
                    await self._replace_owed_marker(
                        session=claim.session,
                        claim_id=claim.claim_id,
                        marker=None,
                        replace=lambda current: (
                            completion_finalization.checkpoint_with_owed_copy_back(
                                current, given_up
                            )
                        ),
                    )
                external_cleanup = False
                if execution_to_wait is not None:
                    if invocation_context is None:
                        raise RuntimeError("External wait recovery lost invocation authority.")
                    external_cleanup = await execution_to_wait.recovery_cleanup_requested(
                        invocation_context
                    )
                    if external_cleanup:
                        await execution_to_wait.attach_cleanup_writer(invocation_context)
                # Terminal external controls use ordinary interruption recovery,
                # including its effect/environment cleanup guards, not another
                # execution of the unfinished turn or its stop policies.
                if execution_to_wait is not None and not external_cleanup:
                    assert invocation_context is not None
                    boundary = (
                        await self._model_completion_recovery.reconcile_model_completion_boundary(
                            claim.session,
                            invocation_context=invocation_context,
                            registered_agent=registered_agent,
                            registered_provider=registered_provider,
                            registered_environment=registered_environment,
                        )
                    )
                    semantics, _ = await execution_to_wait.recovered_result(
                        invocation_context, boundary
                    )
                    if (
                        semantics.task_id is not None
                        and boundary.closed_tool_receipt is not None
                        and not await self._closed_round_completes_turn(
                            claim.session,
                            boundary,
                            semantics,
                            invocation_context,
                            registered_agent,
                        )
                    ):
                        # Continuing it would dispatch another model step without the
                        # task's claim: its wait is stopped instead.
                        from cayu.runtime._external_execution_to_wait import (
                            TaskTurnNotFinished,
                        )

                        raise TaskTurnNotFinished()
                    transcript = DurableTranscript.from_snapshot(
                        await self._session_store.load_transcript_snapshot(session.id)
                    )
                    execution_to_wait.require_time_left(claim.session)
                    resumed = await self._event_writer.emit(
                        Event(
                            type=EventType.SESSION_RESUMED,
                            session_id=session.id,
                            agent_name=session.agent_name,
                            environment_name=_environment_name(registered_environment),
                            payload={
                                "recovered_external_wait": True,
                                "run_epoch": claim.session.run_epoch,
                                **release_event_fields(self._event_writer.release_identity),
                            },
                        )
                    )
                    stream = self._engine.continue_run(
                        RecoverySessionRunRequest(
                            session=claim.session,
                            invocation_context=invocation_context,
                            transcript=transcript,
                            messages_to_append=[],
                            max_steps=semantics.max_steps,
                            limits=semantics.limits,
                            budget_limits=semantics.budget_limits,
                            retry_policy=semantics.retry_policy,
                            structured_output=semantics.structured_output,
                            tool_completion=semantics.tool_completion,
                            thinking=semantics.thinking,
                            request_metadata=semantics.request_metadata,
                            task_id=None,
                            task_worker_id=None,
                            task_handoff_id=None,
                            start_event_type=None,
                            start_event_payload={},
                            start_task_on_enter=False,
                            release_run_fence_on_exit=False,
                            run_limit_accounting=semantics.run_limit_accounting,
                            execution_to_wait=execution_to_wait,
                        )
                    )
                    events = [*boundary.recovery_events, resumed]
                    async with _close_delegated_event_stream(stream) as owned:
                        async for event in owned:
                            events.append(event)
                    return await self._continued_run_recovery_result(
                        session=session,
                        previous_status=previous_status,
                        actions=(),
                        events=events,
                        completed_action=IncompleteSessionRecoveryAction.INTERRUPTED_ABANDONED,
                        completed_message="Recovered the external wait's committed whole-turn result.",
                        interrupted_action=IncompleteSessionRecoveryAction.INTERRUPTED_ABANDONED,
                        interrupted_message="Recovered the external wait's committed whole-turn result.",
                    )
                if (
                    not external_cleanup
                    and post_action_round is not None
                    and post_action is not None
                ):
                    if invocation_context is None:
                        raise RuntimeError("Post-action continuation lost invocation authority.")
                    if post_action_round.limits is None or post_action_round.budget_limits is None:
                        raise RuntimeError("Post-action continuation lost its original limits.")
                    continuation = (
                        await self._recovery_admission.prepare_recovered_tool_round_continuation(
                            session=claim.session,
                            pending_round=post_action_round,
                            invocation_semantics=_RecoveryInvocationSemantics(
                                max_steps=_require_recovery_max_steps(post_action_round),
                                limits=post_action_round.limits,
                                budget_limits=post_action_round.budget_limits,
                                retry_policy=self._effective_retry_policy(
                                    post_action_round.retry_policy
                                ),
                                structured_output=post_action_round.structured_output,
                                thinking=post_action_round.thinking,
                            ),
                            invocation_context=invocation_context,
                            request_metadata=post_action.request_metadata,
                            task_worker_id=None,
                            task_handoff_id=None,
                            completed_model_step=post_action.completed_model_step,
                        )
                    )
                    stream = self._engine.continue_run(continuation)
                    async with _close_delegated_event_stream(stream) as owned_stream:
                        events = [event async for event in owned_stream]

                    def retire_close_marker(
                        _session: Session, current: dict[str, Any] | None
                    ) -> dict[str, Any] | None:
                        if (
                            current is None
                            or current.get(FOREGROUND_CHILD_POST_ACTION_CONTINUATION_KEY)
                            != marker_value
                        ):
                            return current
                        updated = copy_json_value(current, "post_action.completed_checkpoint")
                        updated.pop(FOREGROUND_CHILD_POST_ACTION_CONTINUATION_KEY)
                        return updated

                    await self._session_store.transform_checkpoint(session.id, retire_close_marker)
                    return await self._continued_run_recovery_result(
                        session=session,
                        previous_status=previous_status,
                        actions=(),
                        events=events,
                        completed_action=IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND,
                        completed_message="Continued the foreground child after its committed action close.",
                        interrupted_action=IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND,
                        interrupted_message="Continued the foreground child after its committed action close.",
                    )
                if pending_allocations:
                    if (
                        registered_environment is None
                        or pending_allocations != (registered_environment.spec.name,)
                        or execution_profile_snapshot is None
                        or invocation_context is None
                    ):
                        raise RuntimeError("Pending allocation lost exact recovery authority.")
                    try:
                        await self._environment_lifecycle.reap_pending_allocation(
                            session=claim.session,
                            registered_agent=registered_agent,
                            registered_environment=registered_environment,
                            execution_profile=execution_profile_snapshot.profile,
                            invocation_context=invocation_context,
                        )
                    except Exception as exc:
                        diagnostic = exception_diagnostic(exc, redactor=self._secret_redactor)
                        return IncompleteSessionRecoveryResult(
                            session_id=session.id,
                            previous_status=previous_status,
                            status=claim.session.status,
                            actions=(IncompleteSessionRecoveryAction.PENDING_ALLOCATION_CLEANUP,),
                            message=bound_diagnostic_text(
                                "Allocation cleanup remains durably owned; retry "
                                "recover_incomplete_session. " + diagnostic.message
                            ),
                        )
                lifecycle_events = list(
                    await self._environment_lifecycle.reconcile_orphaned_progress(
                        session_id=claim.session.id,
                        interaction_id=(
                            None
                            if active_invocation_profile is None
                            else active_invocation_profile.interaction_id
                        ),
                        observed_at=self._clock(),
                    )
                )
                # Factory registrations have no live runner/workspace. Reuse the
                # round owner's exact recorded/staged evidence before inspecting
                # missing command results. Completed sibling tools need not
                # implement command recovery; unknown effects remain fenced.
                pending = None
                if (
                    not interrupt_for_manual_tool_recovery
                    and registered_environment is not None
                    and registered_environment.factory_backed
                    and invocation_context is not None
                ):
                    from cayu.sessions import _page_reads as page_reads

                    pending = pending_round_reader.pending_tool_round_from_checkpoint(
                        await page_reads.load_checkpoint_fields_or_full(
                            self._session_store,
                            claim.session.id,
                            (pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY,),
                        )
                    )
                settled_call_ids: set[str] = set()
                if (
                    not interrupt_for_manual_tool_recovery
                    and registered_environment is not None
                    and registered_environment.factory_backed
                    and invocation_context is not None
                    and pending is not None
                    and pending.source_run_epoch is not None
                    and pending.tool_calls
                ):
                    lifecycle_events_for_round = (
                        await self._pending_tool_round_recovery.load_tool_round_lifecycle_events(
                            session_id=claim.session.id, pending_round=pending
                        )
                    )
                    recorded_outcomes, _ = tool_round_recovery.recorded_tool_outcomes(
                        events=lifecycle_events_for_round, pending_round=pending
                    )
                    terminal_events = [
                        *lifecycle_events_for_round,
                        *(
                            item.event
                            for item in staged_terminal_reader.staged_terminal_records(pending)
                        ),
                    ]
                    settled_call_ids = {
                        call_id
                        for call_id in recorded_outcomes
                        if self._pending_tool_round_recovery.tool_terminals_are_settled(
                            [
                                event
                                for event in terminal_events
                                if event.payload.get("tool_call_id") == call_id
                            ],
                            [call_id],
                        )
                    }
                if (
                    not interrupt_for_manual_tool_recovery
                    and registered_environment is not None
                    and registered_environment.factory_backed
                    and invocation_context is not None
                    and pending is not None
                    and pending.source_run_epoch is not None
                    and pending.tool_calls
                    # Fully settled rounds need only native evidence repair,
                    # not a runner reconnect or Docker binding authority.
                    and any(
                        call.tool_call_id not in settled_call_ids for call in pending.tool_calls
                    )
                    and all(
                        [
                            call.tool_call_id in settled_call_ids
                            or await self._pending_tool_round_recovery.has_recoverable_durable_tool_result(
                                session=recovery_session,
                                tool_round_id=pending.tool_round_id,
                                tool_call_id=call.tool_call_id,
                            )
                            for call in pending.tool_calls
                        ]
                    )
                    # A sandbox that is provably gone cannot be reconnected; the
                    # round is then closed from the journaled results alone.
                    and not await self._pending_tool_round_recovery.recoverable_allocation_is_disposed(
                        session=recovery_session,
                        registered_agent=registered_agent,
                        registered_environment=registered_environment,
                    )
                ):
                    try:
                        command_binding_authority = (
                            await self._environment_lifecycle.authorize_command_binding_recovery(
                                session=claim.session,
                                invocation_context=invocation_context,
                                source_run_epoch=pending.source_run_epoch,
                            )
                        )
                        factory_started = await self._environment_lifecycle.emit_factory_started(
                            session=claim.session,
                            registered_agent=registered_agent,
                            registered_environment=registered_environment,
                            execution_profile=invocation_context.profile,
                            invocation_context=invocation_context,
                        )
                        if factory_started is not None:
                            lifecycle_events.append(factory_started)
                        resolution = await self._environment_lifecycle.resolve_factory(
                            session=claim.session,
                            registered_agent=registered_agent,
                            registered_environment=registered_environment,
                            started_event=factory_started,
                            operation=EnvironmentFactoryOperation.RECONNECT,
                            execution_profile=invocation_context.profile,
                            invocation_context=invocation_context,
                            command_recovery=command_binding_authority,
                        )
                        lifecycle_events.extend(resolution.events)
                        registered_environment = resolution.registered_environment
                        if registered_environment is not None:
                            invocation_context = invocation_context.with_registered_environment(
                                registered_environment, validated_profile=invocation_context.profile
                            )
                        if resolution.error is not None:
                            raise resolution.error
                        binding_started = await self._environment_lifecycle.emit_binding_started(
                            session=claim.session,
                            registered_agent=registered_agent,
                            registered_environment=registered_environment,
                            execution_profile=invocation_context.profile,
                            invocation_context=invocation_context,
                        )
                        if binding_started is not None:
                            lifecycle_events.append(binding_started)
                        bound = await self._environment_lifecycle.bind(
                            session=claim.session,
                            registered_agent=registered_agent,
                            registered_environment=registered_environment,
                            started_event=binding_started,
                            execution_profile=invocation_context.profile,
                            invocation_context=invocation_context,
                            command_recovery=command_binding_authority,
                        )
                        lifecycle_events.extend(bound.events)
                        registered_environment = bound.registered_environment
                        if registered_environment is not None:
                            invocation_context = invocation_context.with_registered_environment(
                                registered_environment, validated_profile=invocation_context.profile
                            )
                        if bound.error is not None:
                            raise bound.error
                        command_recovery_context = invocation_context
                    except BaseException as error:
                        await self._environment_lifecycle.abort_environment_setup(
                            session_id=claim.session.id,
                            original_error=error,
                            execution_profile=invocation_context.profile,
                            invocation_context=invocation_context,
                        )
                        raise
                recovered = await self._recover_incomplete_session(
                    recover_abandoned_model=recover_abandoned_model,
                    abandon_unknown_tool_effects=abandon_unknown_tool_effects,
                    open_below=open_below,
                    external_cleanup=external_cleanup,
                    retain_cleanup_context=retain_cleanup_context,
                    preserve_interaction_id=preserve_interaction_id,
                    participant_context=participant_context,
                    session=claim.session,
                    session_before_fence=claim.session_before_fence,
                    previous_status=previous_status,
                    inactive_for_seconds=inactive_for_seconds,
                    reason=reason,
                    metadata=metadata,
                    registered_agent=registered_agent,
                    registered_provider=registered_provider,
                    registered_environment=registered_environment,
                    invocation_context=invocation_context,
                    claim_id=claim.claim_id,
                    execution_profile_snapshot=execution_profile_snapshot,
                    budget_policy=budget_policy_snapshot,
                    provider_disposition_task_id=provider_disposition_task_id,
                    provider_disposition_task_worker_id=(provider_disposition_task_worker_id),
                    provider_disposition_task_handoff_id=(provider_disposition_task_handoff_id),
                    interrupt_for_manual_tool_recovery=(interrupt_for_manual_tool_recovery),
                )
                recovered = _sandbox_discard.with_answer(recovered)
                if (
                    registered_environment is not None
                    and not pending_allocations
                    and await self._environment_lifecycle.release_deferred_materialization(
                        session=claim.session,
                        registered_agent=registered_agent,
                        registered_environment=registered_environment,
                    )
                ):
                    # A deferred container left by a crash holds nothing the
                    # runtime must publish; the session materializes anew.
                    recovered = recovered.model_copy(
                        update={
                            "actions": (
                                IncompleteSessionRecoveryAction.REAPED_ALLOCATION,
                                *recovered.actions,
                            ),
                        }
                    )
                if pending_allocations:
                    recovered = recovered.model_copy(
                        update={
                            "actions": (
                                IncompleteSessionRecoveryAction.REAPED_ALLOCATION,
                                *(
                                    action
                                    for action in recovered.actions
                                    if action
                                    is not IncompleteSessionRecoveryAction.SKIPPED_TERMINAL
                                ),
                            ),
                        }
                    )
                if not lifecycle_events:
                    return recovered
                retained_actions = tuple(
                    action
                    for action in recovered.actions
                    if action is not IncompleteSessionRecoveryAction.SKIPPED_TERMINAL
                )
                return recovered.model_copy(
                    update={
                        "actions": (
                            IncompleteSessionRecoveryAction.RECONCILED_ENVIRONMENT_LIFECYCLE,
                            *retained_actions,
                        ),
                        "events": (*lifecycle_events, *recovered.events),
                        "message": (
                            "Reconciled orphaned environment lifecycle progress. "
                            + recovered.message
                        ),
                    },
                    deep=True,
                )

            recovery_result = await self._recovery_ownership.run_with_heartbeat(
                claim=claim,
                recovery=recover_claimed_session,
            )
            if approval_failure is None or recovery_result is approval_failure:
                return recovery_result
            return recovery_result.model_copy(
                update={
                    "actions": tuple(
                        dict.fromkeys(
                            (
                                *approval_failure.actions,
                                *(
                                    action
                                    for action in recovery_result.actions
                                    if action
                                    is not IncompleteSessionRecoveryAction.SKIPPED_TERMINAL
                                ),
                            )
                        )
                    ),
                    "events": (*approval_failure.events, *recovery_result.events),
                    "message": f"{approval_failure.message} {recovery_result.message}",
                }
            )
        except BaseException as exc:
            authoritative_failure = exc
            if command_recovery_context is not None:
                try:
                    await self._environment_lifecycle.abort_environment_setup(
                        session_id=session.id,
                        original_error=exc,
                        execution_profile=command_recovery_context.profile,
                        invocation_context=command_recovery_context,
                    )
                except BaseException as cleanup_error:
                    authoritative_failure = cleanup_error
                    raise
            raise
        finally:
            if claim is not None:
                await self._recovery_ownership.cleanup_claim(
                    authority=claim.require_authority(),
                    authoritative_failure=authoritative_failure,
                    release_environment_cleanup=(
                        pending_provider_disposition is not None
                        and pending_provider_disposition[0].action
                        is ProviderOperationResolutionAction.FALLBACK_RETRY
                    ),
                    execution_profile=(
                        None
                        if execution_profile_snapshot is None
                        else execution_profile_snapshot.profile
                    ),
                    invocation_context=invocation_context,
                    retain_open_interaction_invocation=(retain_open_interaction_invocation),
                    retain_invocation_context=retain_invocation_context,
                )

    async def _require_structured_output_check(self, stage: ModelCompletionStage) -> None:
        """Refuse a background operation whose answer needs a check this process lacks.

        A stage with a recorded completion has its verdict, and one that isn't a
        background operation has no answer left to judge.
        """

        if stage.state != "in_flight":
            return
        context = model_completion_recovery_context_from_stage(stage)
        if (
            context is None
            or context.structured_output is None
            or context.structured_output.check is None
        ):
            return
        if (
            stage.intent.get("provider_operation_start") is not None
            or await load_recoverable_provider_operation(self._session_store, stage) is not None
            or await load_recoverable_provider_operation_start(self._session_store, stage)
            is not None
        ):
            self._structured_output_checks.require(context.structured_output)

    async def _closed_approval_awaiting_model(
        self, session: Session, *, interaction_id: str
    ) -> _ClosedApprovalAwaitingModel | None:
        """The approval whose close is the interaction's latest step, before any model step."""

        latest = await self._session_store.query_events(
            EventQuery(
                session_id=session.id,
                event_types=(
                    EventType.SESSION_CHECKPOINTED,
                    EventType.MODEL_STARTED,
                    *INTERACTION_LIFECYCLE_EVENT_TYPES,
                ),
                order_by=EventOrder.SEQUENCE_DESC,
                limit=2,
            )
        )
        if (
            session.status is SessionStatus.FAILED
            and len(latest) == 2
            and latest[0].event.type is EventType.INTERACTION_FAILED
            and latest[0].event.interaction_id == interaction_id
        ):
            # Another application's recovery can end the interaction of a stored failure
            # whose hooks it does not have.
            latest = latest[1:]
        if not latest:
            return None
        close_event = latest[0].event
        approval_id = close_event.payload.get("approval_id")
        if (
            close_event.type is not EventType.SESSION_CHECKPOINTED
            or close_event.interaction_id != interaction_id
            or close_event.payload.get("checkpoint")
            != pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY
            or close_event.payload.get("cleared") is not True
            or type(approval_id) is not str
        ):
            return None
        receipt = await self._session_store.load_runtime_publication_receipt(
            session.id, f"approval-close:{approval_id}"
        )
        if (
            receipt is None
            or receipt.kind != "approval-close"
            or tuple(receipt.appended_event_ids) != (close_event.id,)
            # Beside a foreground child, a running session continues through its own
            # marker. A failed one discarded that continuation.
            or (
                session.status is not SessionStatus.FAILED
                and (
                    "foreground_parent_continuation" in receipt.intent
                    or "post_action_continuation_digest" in receipt.intent
                )
            )
        ):
            return None
        try:
            identity = closed_approval_failure_identity(receipt.intent)
        except (KeyError, TypeError, ValueError):
            return None
        return _ClosedApprovalAwaitingModel(
            close_event=close_event,
            close_sequence=latest[0].sequence,
            receipt=receipt,
            identity=identity,
        )

    async def _owed_approval_failure_hooks(
        self,
        session: Session,
        checkpoint: dict[str, Any] | None,
        closed_approval: _ClosedApprovalAwaitingModel,
    ) -> _OwedApprovalHooks | None:
        """Return what runs the hooks that the stored failure's owner did not start.

        This only reads. The caller runs the hooks under its recovery claim, also when the
        run is released already.
        An application that differs from the one that ran the session leaves the hooks
        and is not refused.
        """

        terminal_events = self._terminal_events
        if terminal_events is None:
            raise RuntimeError("Closed approval recovery has no failure owner.")
        failed = await load_durable_approval_failure_event(
            self._session_store, session=session, identity=closed_approval.identity
        )
        if failed is None:
            return None
        try:
            registered_agent = self._resolve_registered_agent(session.agent_name)
            if not await terminal_events.hooks_left_to_run(
                phase=RuntimeHookPhase.AFTER_SESSION_FAILED,
                session=session,
                terminal_event=failed,
                registered_agent=registered_agent,
            ):
                return None
            registered_environment = self._resolve_registered_environment(session.environment_name)
            validated = await self._execution_profile_continuation.validate(
                session=session,
                checkpoint=checkpoint,
                registered_agent=registered_agent,
                registered_provider=self._resolve_registered_provider(session.provider_name),
                budget_policy=copy_budget_policy(self._resolve_budget_policy()),
                require_open_interaction=False,
                record_rejection=False,
                deferred_component_classes=CLOSED_APPROVAL_REPLAY_DEFERRED_CLASSES,
            )
        except (KeyError, ExecutionProfileMismatchError):
            return None

        async def run(current: Session) -> list[Event]:
            return [
                event
                async for event in terminal_events.replay_recovered_hooks(
                    RecoveryTerminalEventRequest(
                        event=failed,
                        phase=RuntimeHookPhase.AFTER_SESSION_FAILED,
                        session=current,
                        registered_agent=registered_agent,
                        registered_environment=registered_environment,
                        execution_profile=validated.profile,
                        terminal_event_already_durable=True,
                    )
                )
            ]

        return run

    async def _rejection_recorded_after(self, session_id: str, sequence: int) -> bool:
        return bool(
            await self._session_store.query_events(
                EventQuery(
                    session_id=session_id,
                    event_type=EventType.SESSION_EXECUTION_PROFILE_REJECTED,
                    after_sequence=sequence,
                    limit=1,
                )
            )
        )

    async def _closed_approval_task(self, session: Session, task_id: str | None) -> Task | None:
        """Load the approval's task only while attached to this session incarnation."""

        if task_id is None:
            return None
        if self._task_store is None:
            raise RuntimeError("Attached approval failure requires a task store.")
        task = await self._task_store.load_task(task_id)
        if (
            task is None
            or task.session_id != session.id
            or task.session_instance_id != session.instance_id
        ):
            raise RuntimeError("Cannot verify the closed approval's attached task.")
        return task

    async def _closed_approval_blocking_lease(
        self, session: Session, task_id: str | None
    ) -> tuple[datetime, str] | None:
        """Return the deadline and reason for leaving a closed approval unfenced."""
        if task_id is None:
            return None
        store = self._task_store
        # Sample first: a heartbeat during the clock read can extend the same claim.
        now = None
        if store is not None and store.supports_lease_clock:
            now = await store.lease_clock()
        elif store is not None and not store.supports_exact_interrupted_task_handoffs:
            # Only fall back to application time if no worker can verify expiry either.
            worker_can_scan = (
                store.supports_interrupted_task_handoffs
                and task_store_interrupted_handoff_capability_is_complete(store)
            )
            if not worker_can_scan:
                now = self._clock()
        task = await self._closed_approval_task(session, task_id)
        if task is None or task.status is not TaskStatus.RUNNING or task.lease_expires_at is None:
            return None
        deadline = task.lease_expires_at
        if now is not None:
            if deadline <= now:
                return None
            return deadline, (
                f"The closed approval's task worker holds its lease until {deadline.isoformat()}."
            )

        # The worker's scan also covers pending cancellations, unlike the optional
        # exact lookup available to recovery outside the worker.
        from cayu.runtime._abandoned_session_recovery import expired_attached_task_matches

        if expired_attached_task_matches(session, task):
            return None
        assert store is not None
        if (
            store.supports_exact_interrupted_task_handoffs
            and await store.load_expired_interrupted_task_handoff_candidate(task.id) == task
        ):
            return None
        return deadline, (
            "Cannot verify expiry of the closed approval's task lease "
            f"(recorded deadline: {deadline.isoformat()}). "
            "Recovery may require the task worker's expired-owner scan."
        )

    async def _settle_closed_approval_failure(
        self,
        *,
        session: Session,
        closed_approval: _ClosedApprovalAwaitingModel,
        previous_status: SessionStatus,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment | None,
        invocation_context: InvocationContext,
    ) -> IncompleteSessionRecoveryResult:
        """Fail a closed approval's task and session, as its owner would have, under the claim."""

        finish = self._finish_closed_approval_failure
        if finish is None:
            raise RuntimeError("Closed approval recovery has no failure owner.")
        # The claim fenced every other writer; the close must still be the latest step.
        current = await self._closed_approval_awaiting_model(
            session, interaction_id=invocation_context.binding.interaction_id
        )
        if current is None or current.close_event.id != closed_approval.close_event.id:
            raise RuntimeError("Closed approval changed before recovery claimed it.")
        await self._deferred_input.materialize_for_receipt(closed_approval.receipt)
        identity = closed_approval.identity
        failure = approval_task_failure_payload(session_id=session.id, identity=identity)
        task = await self._closed_approval_task(session, closed_approval.task_id)
        if task is not None and (
            _task_cancellation_requested(task)
            or (task.status is not TaskStatus.RUNNING and task.error != failure)
        ):
            # Leave pending cancellation to the worker once the session has failed.
            task = None

        async def fail_task() -> Task:
            assert task is not None and self._task_store is not None
            if task.status is not TaskStatus.RUNNING:
                return task
            if task.worker_id is None:
                return await self._task_store.fail_task(task.id, failure, worker_id=None)
            if not self._task_store.supports_attached_task_recovery_terminalization:
                raise RuntimeError("Task store cannot settle an expired attached task owner.")
            return await self._task_store.recover_attached_task_failure(
                # The expired claim read here: a later claim refuses the write.
                approval_task_recovery_terminalization_request(
                    task_id=task.id,
                    task_worker_id=task.worker_id,
                    claim_generation=task.claim_generation,
                    session_id=session.id,
                    identity=identity,
                ),
                session_id=session.id,
                session_instance_id=session.instance_id,
            )

        events = [
            event
            async for event in finish(
                identity=identity,
                fail_task=None if task is None else fail_task,
                session=session,
                closure_event=closed_approval.close_event,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
                execution_profile=invocation_context.profile,
                invocation_context=invocation_context,
            )
        ]
        settled = await self._recovery_ownership.require_session(session.id)
        stopped = settled.status is SessionStatus.INTERRUPTED
        return IncompleteSessionRecoveryResult(
            session_id=session.id,
            previous_status=previous_status,
            status=settled.status,
            actions=(
                IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT
                if stopped
                else IncompleteSessionRecoveryAction.FAILED,
            ),
            events=tuple(events),
            message=(
                "Finalized the interruption that reached the session before its failure."
                if stopped
                else "Finished the failure that the session had committed after the closed tool "
                "approval."
                if previous_status is SessionStatus.FAILED
                else "The current profile refuses the model continuation after the closed tool "
                "approval; the session failed."
            ),
        )

    async def _settle_terminal_invocation_closure_owned(
        self,
        *,
        session: Session,
        inactive_for_seconds: int | None,
        previous_status: SessionStatus,
        execution_profile_snapshot: ActiveInvocationExecutionProfile,
        owed_hooks: _OwedApprovalHooks | None = None,
        hook_events: list[Event] | None = None,
    ) -> IncompleteSessionRecoveryResult:
        """Fence a dead terminal owner whose hooks never released its run epoch.

        Hooks that it still owes run under the claim, as they would have run before its
        release: no later turn can start before them, and if this process is lost too,
        the run is still held and the next recovery finishes them.
        """

        claim: _IncompleteRecoveryClaim | None = None
        authoritative_failure: BaseException | None = None
        try:
            claim = await self._recovery_ownership.claim(
                session=session,
                inactive_for_seconds=inactive_for_seconds,
                execution_profile_snapshot=execution_profile_snapshot,
                required_run_epoch=session.run_epoch,
            )
            if claim is None:
                current = await self._recovery_ownership.require_session(session.id)
                return IncompleteSessionRecoveryResult(
                    session_id=session.id,
                    previous_status=previous_status,
                    status=current.status,
                    actions=(IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,),
                    events=(),
                    message="Terminal invocation ownership is still active.",
                )
            if owed_hooks is not None:
                claimed = claim.session

                async def run_owed_hooks() -> list[Event]:
                    return await owed_hooks(claimed)

                ran = await self._recovery_ownership.run_with_heartbeat(
                    claim=claim, recovery=run_owed_hooks
                )
                if hook_events is not None:
                    hook_events.extend(ran)
            return IncompleteSessionRecoveryResult(
                session_id=session.id,
                previous_status=previous_status,
                status=claim.session.status,
                actions=(IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_OWNERSHIP,),
                events=(),
                message="Recovered terminal invocation ownership after worker loss.",
            )
        except BaseException as exc:
            authoritative_failure = exc
            raise
        finally:
            if claim is not None:
                await self._recovery_ownership.cleanup_claim(
                    authority=claim.require_authority(),
                    authoritative_failure=authoritative_failure,
                )

    async def _require_governed_completion_task(
        self,
        *,
        session: Session,
        marker: dict[str, Any],
        invocation_context: InvocationContext,
    ) -> Task:
        """Validate the exact task before governed workspace recovery effects."""
        if (
            type(invocation_context) is not InvocationContext
            or invocation_context.work_attempt is None
        ):
            raise TypeError("Governed completion recovery requires its invocation authority.")
        admission = invocation_context.work_attempt.admission
        if (
            admission.execution_entry is None
            or marker.get("task_id") != admission.task_id
            or session.id != admission.session_id
            or session.instance_id != admission.session_invocation.session_instance_id
            or invocation_context.binding.session_id != session.id
            or invocation_context.binding.session_instance_id != session.instance_id
            or invocation_context.profile.fingerprint
            != admission.source_execution_profile_fingerprint
        ):
            raise RuntimeError("Governed completion recovery has conflicting task authority.")
        if self._task_store is None:
            raise RuntimeError("Governed completion recovery requires its task store.")
        raw_task = await self._task_store.load_task(admission.task_id)
        if type(raw_task) is not Task:
            raise RuntimeError("Governed completion recovery lost its exact running task.")
        task = copy_task(raw_task)
        if (
            task.id != admission.task_id
            or task.work_contract != admission.contract
            or task.session_id != admission.session_id
            or task.session_instance_id != admission.session_invocation.session_instance_id
            or task.status is not TaskStatus.RUNNING
        ):
            raise RuntimeError("Governed completion recovery lost its exact running task.")
        return task

    async def _record_governed_completion_stop(self, context: InvocationContext) -> None:
        """Retain the stop before the workspace marker or its reply can disappear."""
        if context.work_attempt is None or self._task_store is None:
            raise RuntimeError("Governed completion stop has no attempt owner.")
        await record_work_attempt_execution_stop(
            self._task_store,
            admission=context.work_attempt.admission,
            reason="workspace_finalization_recovery",
            redactor=self._secret_redactor,
        )

    async def _settle_recovered_completion_task(
        self,
        *,
        session: Session,
        marker: dict[str, Any],
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment,
        invocation_context: InvocationContext | None = None,
    ) -> Event | None:
        """Settle ordinary tasks; governed tasks retain their verified owner."""

        if invocation_context is not None and invocation_context.work_attempt is not None:
            await self._require_governed_completion_task(
                session=session, marker=marker, invocation_context=invocation_context
            )
            return None

        marker_has_task_identity = "task_id" in marker
        marker_task_id = marker.get("task_id")
        if self._task_store is None:
            if marker_has_task_identity and marker_task_id is not None:
                raise RuntimeError(
                    "Completion finalization recovery requires its durable task store."
                )
            return None
        if not marker_has_task_identity:
            tasks = await self._task_store.list_tasks(
                TaskQuery(
                    status=TaskStatus.RUNNING,
                    session_id=session.id,
                    limit=2,
                )
            )
            if len(tasks) > 1:
                raise RuntimeError(
                    "Legacy completion finalization marker has multiple running attached tasks."
                )
            if not tasks:
                return None
            task = tasks[0]
        else:
            if marker_task_id is None:
                return None
            if type(marker_task_id) is not str:
                raise RuntimeError("Completion finalization marker has an invalid task identity.")
            task = await self._task_store.load_task(marker_task_id)
            if task is None:
                raise RuntimeError("Completion finalization task is missing from durable storage.")
        if task.session_instance_id != session.instance_id:
            raise RuntimeError(
                "Completion finalization task belongs to a different session incarnation."
            )
        if task.status is TaskStatus.CANCELLED:
            return None
        if task.status is TaskStatus.COMPLETED:
            raise RuntimeError(
                "Completion finalization task was published before workspace output committed."
            )

        output_committed = marker.get(completion_finalization.COPY_BACK_ENDED_KEY) != "lost"
        failure_payload = task_failure_payload_from_diagnostic(
            ExceptionDiagnostic(
                message=(
                    "Workspace output committed during recovery after the original "
                    "completion owner became unavailable."
                    if output_committed
                    else "The environment ended before its workspace output was committed."
                ),
                error_type=(
                    "WorkspaceCompletionFinalizationRecovered"
                    if output_committed
                    else "WorkspaceCompletionFinalizationLost"
                ),
            ),
            session_id=session.id,
            additional_fields={
                "phase": "workspace_finalize_recovery",
                "workspace_output_committed": output_committed,
            },
        )
        failure_phase = "workspace_finalize_recovery"
        if task.status is TaskStatus.FAILED:
            error = task.error
            if error != failure_payload:
                if error is None or not await self._lost_completion_failure_event(
                    session, task.id, error
                ):
                    return None
                failure_phase = "workspace_finalize"
                output_committed = error.get("workspace_output_committed") is True
        elif task.status is not TaskStatus.RUNNING:
            raise RuntimeError(
                "Completion finalization task is not running or terminal during recovery."
            )
        elif task.worker_id is None:
            replayed = await load_direct_task_failure_replay(
                self._task_store,
                task_id=task.id,
                session_id=session.id,
                session_instance_id=session.instance_id,
                expected_error=failure_payload,
                claimed_terminalization_idempotency_key=(
                    runtime_task_terminalization_idempotency_key(
                        task_id=task.id,
                        session_id=session.id,
                        kind=TaskTerminalKind.FAILED,
                    )
                ),
            )
            task = (
                replayed
                if replayed is not None
                else await self._task_store.fail_task(
                    task.id,
                    failure_payload,
                    worker_id=None,
                )
            )
        else:
            if task.lease_expires_at is None:
                raise RuntimeError(
                    "Claimed completion finalization task lost its lease generation."
                )
            if not self._task_store.supports_attached_task_recovery_terminalization:
                raise RuntimeError(
                    "Task store cannot atomically settle an expired attached task owner."
                )
            task = await self._task_store.recover_attached_task_failure(
                TaskTerminalizationRequest(
                    task_id=task.id,
                    worker_id=task.worker_id,
                    # The expired claim this recovery read: a later claim advances
                    # the generation and refuses the write.
                    claim_generation=task.claim_generation,
                    handoff_id=task.interrupted_handoff_id,
                    kind=TaskTerminalKind.FAILED,
                    error=failure_payload,
                    idempotency_key=runtime_task_terminalization_idempotency_key(
                        task_id=task.id,
                        session_id=session.id,
                        kind=TaskTerminalKind.FAILED,
                    ),
                ),
                session_id=session.id,
                session_instance_id=session.instance_id,
            )

        event_id = str(
            uuid5(
                _COMPLETION_FINALIZATION_TASK_EVENT_NAMESPACE,
                f"{session.id}\0{session.instance_id}\0{task.id}\0failed",
            )
        )
        event_template = _recovery_task_event(
            RecoveryTaskEventRequest(
                event_type=EventType.TASK_FAILED,
                task=task,
                session=session,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
            )
        )
        intended = event_with_runtime_generated_id(
            event_template.model_copy(
                update={
                    "id": event_id,
                    "timestamp": task.completed_at,
                    "payload": {
                        **event_template.payload,
                        "failure_phase": failure_phase,
                        "workspace_output_committed": output_committed,
                    },
                },
                deep=True,
            )
        )
        persisted = await self._event_writer.persist_exact_replay(intended)
        return (await self._event_writer.fan_out_persisted([persisted]))[0]

    async def _lost_completion_failure_event(
        self, session: Session, task_id: str, error: dict[str, Any]
    ) -> bool:
        """Whether this session's run failed the task over its copy-back and died untold."""

        if error.get("session_id") != session.id or error.get("phase") != "workspace_finalize":
            return False
        failures = await self._session_store.query_events(
            EventQuery(
                session_id=session.id,
                event_type=EventType.TASK_FAILED,
                order_by=EventOrder.SEQUENCE_DESC,
            )
        )
        return all(record.event.payload.get("task_id") != task_id for record in failures)

    async def _retire_settled_finalization(
        self, *, session: Session, claim_id: str, marker: dict[str, Any]
    ) -> None:
        """Clear a marker whose copy-back is durably done, under this recovery's live claim."""

        def settled(checkpoint: dict[str, Any]) -> dict[str, Any]:
            return completion_finalization.checkpoint_with_settled_copy_back(checkpoint, marker)

        await self._replace_owed_marker(
            session=session, claim_id=claim_id, marker=marker, replace=settled
        )

    async def _replace_owed_marker(
        self,
        *,
        session: Session,
        claim_id: str,
        marker: dict[str, Any] | None,
        replace: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> None:
        def replaced(
            current: Session, checkpoint: dict[str, Any] | None, store_now: datetime
        ) -> dict[str, Any]:
            claim = _incomplete_recovery_claim_from_checkpoint(checkpoint)
            if (
                current.instance_id != session.instance_id
                or current.run_epoch != session.run_epoch
                or claim is None
                or claim[0] != claim_id
                or claim[1] <= store_now
                or completion_finalization.pending_completion_finalization_from_checkpoint(
                    checkpoint
                )
                != marker
            ):
                raise SessionRunFenced("Recovery lost the copy-back it was settling.")
            return replace(copy_durable_record(checkpoint, "checkpoint"))

        await self._session_store.transform_checkpoint_with_store_time(session.id, replaced)

    async def _recover_pending_completion_finalization(
        self,
        *,
        session: Session,
        session_before_fence: Session,
        previous_status: SessionStatus,
        claim_id: str,
        marker: dict[str, Any],
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment,
        execution_profile: ExecutionProfileIdentity,
        invocation_context: InvocationContext,
        retain_cleanup_context: Callable[[InvocationContext], None],
        pending_approval_id: str | None = None,
        pending_user_input_id: str | None = None,
        marker_was_stored: bool = True,
    ) -> IncompleteSessionRecoveryResult:
        """Reconnect and retry finalization without changing its terminal outcome.

        ``marker_was_stored`` is false for a marker that only a closed turn's receipt has.
        """

        stopping = session.status is SessionStatus.INTERRUPTING
        stopped = stopping or session.status is SessionStatus.INTERRUPTED
        completing = completion_finalization.fails_its_task(marker, session.status)
        terminal_status = (
            SessionStatus.INTERRUPTED
            if stopped
            or (marker["outcome"] == "interrupted" and session.status is not SessionStatus.FAILED)
            else SessionStatus.FAILED
        )
        terminal_event_type = {
            "completed": EventType.SESSION_COMPLETED,
            "failed": EventType.SESSION_FAILED,
            "interrupted": EventType.SESSION_INTERRUPTED,
        }[marker["outcome"]]
        if completing and invocation_context.work_attempt is not None:
            await self._require_governed_completion_task(
                session=session, marker=marker, invocation_context=invocation_context
            )
            await self._record_governed_completion_stop(invocation_context)

        if session.status is SessionStatus.RUNNING or stopping:
            recovery_claim_id = invocation_context.recovery_claim_id
            if recovery_claim_id is None:
                raise RuntimeError(
                    "Running completion finalization recovery lost its durable claim."
                )

            def own_pending_completion(
                current_session: Session,
                checkpoint: dict[str, Any] | None,
                store_now: datetime,
            ) -> dict[str, Any]:
                if (
                    current_session.instance_id != session.instance_id
                    or current_session.run_epoch != session.run_epoch
                ):
                    raise SessionRunFenced(
                        "Completion finalization recovery lost its session authority."
                    )
                claim = _incomplete_recovery_claim_from_checkpoint(checkpoint)
                pending = completion_finalization.pending_completion_finalization_from_checkpoint(
                    checkpoint
                )
                if (
                    claim is None
                    or claim[0] != recovery_claim_id
                    or claim[1] <= store_now
                    or (pending != marker and not (stopping and pending is None))
                ):
                    raise SessionRunFenced(
                        "Completion finalization recovery lost its exact durable marker."
                    )
                copied = copy_durable_record(checkpoint, "checkpoint")
                if marker_was_stored and completion_finalization.copy_back_finished(
                    checkpoint, marker
                ):
                    # The worker thought lost finished it since the marker was read.
                    return copied
                return completion_finalization.checkpoint_with_owed_copy_back(copied, marker)

            if stopping:
                await self._session_store.transform_checkpoint_with_store_time(
                    session.id, own_pending_completion
                )
            else:
                session = await self._session_store.transition_status_and_checkpoint(
                    session.id,
                    from_statuses={SessionStatus.RUNNING},
                    to_status=terminal_status,
                    store_time_checkpoint_transform=own_pending_completion,
                )
        elif session.status is not terminal_status:
            raise RuntimeError("Pending finalization conflicts with the session terminal outcome.")

        events: list[Event] = []
        discard = _sandbox_discard.requested_discard(session)
        if discard is not None and _owed_copy_back.still_has_files_to_copy(marker):
            given_up = await _sandbox_discard.marker_given_up(
                self._environment_lifecycle, session, marker, discard
            )

            def give_up(checkpoint: dict[str, Any]) -> dict[str, Any]:
                return completion_finalization.checkpoint_with_owed_copy_back(checkpoint, given_up)

            await self._replace_owed_marker(
                session=session, claim_id=claim_id, marker=marker, replace=give_up
            )
            marker = given_up
        discarded = marker.get(completion_finalization.DISCARD_KEY)
        resolved_environment = registered_environment
        resolved_context = invocation_context
        authoritative_error: BaseException | None = None
        finalized: EnvironmentBindingFinalizeResult | None = None
        finished_by_lost_worker = disposal_recovered = False
        try:
            try:
                completion_recovery = (
                    await self._environment_lifecycle.authorize_completion_recovery(
                        session=session, invocation_context=invocation_context, marker=marker
                    )
                )
                if completion_finalization.DISCARD_KEY in marker:
                    marker = await _sandbox_discard.remove_sandbox(
                        self._environment_lifecycle, session, resolved_context, marker
                    )
                    events.append(
                        await _sandbox_discard.record_discard(
                            self._event_writer,
                            session,
                            marker,
                            outcome=copied_back_outcome(marker),
                            execution_profile=execution_profile,
                        )
                    )
                # A marker that is kept only for its task has no environment left to dispose of.
                disposal_recovered = (
                    completion_finalization.COPY_BACK_ENDED_KEY not in marker
                    and await self._environment_lifecycle.recover_completion_disposal(
                        session=session,
                        registered_agent=registered_agent,
                        registered_environment=resolved_environment,
                        execution_profile=execution_profile,
                        marker=marker,
                        completion_recovery=completion_recovery,
                        invocation_context=resolved_context,
                    )
                )
                if not disposal_recovered and not await copy_back_is_done(
                    self._session_store, session.id, marker
                ):
                    factory_started = await self._environment_lifecycle.emit_factory_started(
                        session=session,
                        registered_agent=registered_agent,
                        registered_environment=resolved_environment,
                        execution_profile=execution_profile,
                        invocation_context=resolved_context,
                    )
                    if factory_started is not None:
                        events.append(factory_started)
                    factory_resolution = await self._environment_lifecycle.resolve_factory(
                        session=session,
                        registered_agent=registered_agent,
                        registered_environment=resolved_environment,
                        started_event=factory_started,
                        operation=EnvironmentFactoryOperation.RECONNECT,
                        execution_profile=execution_profile,
                        invocation_context=resolved_context,
                        completion_recovery=completion_recovery,
                    )
                    events.extend(factory_resolution.events)
                    if factory_resolution.registered_environment is None:
                        raise RuntimeError(
                            "Completion finalization recovery resolved no environment."
                        )
                    resolved_environment = factory_resolution.registered_environment
                    resolved_context = resolved_context.with_registered_environment(
                        resolved_environment,
                        validated_profile=execution_profile,
                    )
                    retain_cleanup_context(resolved_context)
                    if factory_resolution.error is not None:
                        raise factory_resolution.error
                    binding_started = await self._environment_lifecycle.emit_binding_started(
                        session=session,
                        registered_agent=registered_agent,
                        registered_environment=resolved_environment,
                        execution_profile=execution_profile,
                        invocation_context=resolved_context,
                    )
                    if binding_started is not None:
                        events.append(binding_started)
                    binding_result = await self._environment_lifecycle.bind(
                        session=session,
                        registered_agent=registered_agent,
                        registered_environment=resolved_environment,
                        started_event=binding_started,
                        execution_profile=execution_profile,
                        invocation_context=resolved_context,
                        completion_recovery=completion_recovery,
                    )
                    events.extend(binding_result.events)
                    if binding_result.registered_environment is None:
                        raise RuntimeError(
                            "Completion finalization recovery lost its bound environment."
                        )
                    resolved_environment = binding_result.registered_environment
                    resolved_context = resolved_context.with_registered_environment(
                        resolved_environment,
                        validated_profile=execution_profile,
                    )
                    retain_cleanup_context(resolved_context)
                    if binding_result.error is not None:
                        raise binding_result.error
                    copy_back = self._environment_lifecycle.note_completion_marker(
                        session.id, marker
                    )
                    finalized = await self._environment_lifecycle.finalize_terminal_event(
                        event=Event(
                            type=terminal_event_type,
                            session_id=session.id,
                            agent_name=registered_agent.spec.name,
                            environment_name=resolved_environment.spec.name,
                            payload={
                                "completion_finalization_recovery": True,
                                **await recorded_terminal_tool_completion_payload(
                                    self._session_store, session
                                ),
                            },
                        ),
                        session=session,
                        registered_environment=resolved_environment,
                        execution_profile=execution_profile,
                        invocation_context=resolved_context,
                    )
                    events.extend(finalized.events)
                    finalize_error = finalized.event.payload.get("binding_finalize_error")
                    if type(finalize_error) is dict:
                        if stopping:
                            logger.warning(
                                "Session %s stays interrupting: copying back its closed turn's "
                                "workspace failed (%s).",
                                session.id,
                                finalize_error.get("error_type"),
                            )
                        return IncompleteSessionRecoveryResult(
                            session_id=session.id,
                            previous_status=previous_status,
                            status=session.status,
                            actions=(IncompleteSessionRecoveryAction.FAILED,),
                            events=tuple(events),
                            message=(
                                "Workspace finalization remains pending; the session stays "
                                "interrupting until it succeeds."
                                if stopping
                                else "Workspace finalization remains pending; the terminal "
                                "session was not re-executed."
                            ),
                        )
                    # The lost worker can also finish while recovery waits to copy.
                    finished_by_lost_worker = copy_back is not None and copy_back.settled
            except CopyBackAlreadyFinished:
                # Nothing is left to copy. What follows is the same as when only the
                # disposal was left.
                finished_by_lost_worker = True
                self._environment_lifecycle.retire_failed_recovery_bind(session.id)
            if finished_by_lost_worker or disposal_recovered:
                # Whoever finished it may have kept the marker for the task that is failed below.
                marker = (
                    completion_finalization.pending_completion_finalization_from_checkpoint(
                        await self._session_store.load_checkpoint(session.id)
                    )
                    or marker
                )
            if completing:
                task_failed_event = await self._settle_recovered_completion_task(
                    session=session,
                    marker=marker,
                    registered_agent=registered_agent,
                    registered_environment=resolved_environment,
                    invocation_context=resolved_context,
                )
                if task_failed_event is not None:
                    events.append(task_failed_event)
            if not stopping:
                terminal_repair = await self.terminal_finalization.repair(
                    session=session,
                    terminal_run_epoch=session_before_fence.run_epoch,
                    terminal_timestamp=session_before_fence.updated_at,
                    previous_status=previous_status,
                    claim_id=claim_id,
                    # A completed producer turn is delivered only if this says that its
                    # workspace was saved.
                    interruption_reason=(
                        INTERRUPTION_REASON_PRODUCER_COMPLETED
                        if recovery_saved_completed_turn(marker, finalized)
                        else None
                    ),
                )
                events.extend(terminal_repair.events)
            elif marker.get(completion_finalization.COPY_BACK_ENDED_KEY) != "lost" and not any(
                event.type is EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED for event in events
            ):
                # Only the disposal was left, or the event of this copy-back was not stored.
                await record_stopped_turn_copy_back(
                    self._session_store,
                    self._event_writer,
                    session_id=session.id,
                    binding_generation_id=marker["binding_generation_id"],
                    execution_profile=execution_profile,
                    outcome=copied_back_outcome(marker),
                )
            await self._environment_lifecycle.clear_completion_finalization(
                session_id=session.id,
                expected_marker=marker,
            )
            await self._environment_lifecycle.abort_environment_setup(
                session_id=session.id,
                original_error=None,
                allow_deferred_settlement=True,
                execution_profile=execution_profile,
                invocation_context=resolved_context,
            )
        except BaseException as exc:
            authoritative_error = exc
            if isinstance(exc, Exception) and (
                way_on := await _owed_copy_back.way_on_after_failed_recovery(
                    self._session_store, session.id
                )
            ):
                exc.add_note(way_on)
            raise
        finally:
            if authoritative_error is not None:
                self._environment_lifecycle.retire_failed_recovery_bind(session.id)
                try:
                    await self._environment_lifecycle.abort_environment_setup(
                        session_id=session.id,
                        original_error=authoritative_error,
                        execution_profile=execution_profile,
                        invocation_context=resolved_context,
                    )
                except BaseException as cleanup_error:
                    if cleanup_error is not authoritative_error:
                        raise BaseExceptionGroup(
                            "Completion finalization recovery and cleanup failed.",
                            [authoritative_error, cleanup_error],
                        ) from cleanup_error
        actions = [
            IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION
            if discarded is None
            else IncompleteSessionRecoveryAction.DISCARDED_SANDBOX
        ]
        if pending_approval_id is not None:
            actions.append(IncompleteSessionRecoveryAction.PENDING_APPROVAL)
        if pending_user_input_id is not None:
            actions.append(IncompleteSessionRecoveryAction.PENDING_USER_INPUT)
        return IncompleteSessionRecoveryResult(
            session_id=session.id,
            previous_status=previous_status,
            status=session.status,
            actions=tuple(actions),
            events=tuple(events),
            pending_approval_id=pending_approval_id,
            pending_user_input_id=pending_user_input_id,
            message=(
                "The session goes on or ends without the files that were given up."
                if discarded is not None
                else "Finished the failure of a session whose workspace output was lost."
                if marker.get(completion_finalization.COPY_BACK_ENDED_KEY) == "lost"
                else "The earlier worker finished saving the workspace; recovery settled the session."
                if finished_by_lost_worker
                else "Recovered committed workspace output without re-running model or tool effects."
            ),
        )

    async def _closed_round_completion(
        self,
        session: Session,
        boundary,
        semantics,
        invocation_context: InvocationContext,
        registered_agent: runtime_records.RegisteredAgentState,
    ) -> tuple[bool, ToolCompletionResult | None]:
        """Whether a recovered closed tool round completed its turn, and any final-tool result."""

        stage = boundary.completed_stage
        assert stage is not None
        structured = await self._model_completion_recovery.load_closed_structured_output_events(
            session,
            stage,
            invocation_context,
            boundary.closed_tool_receipt,
            expected_spec=semantics.structured_output,
        )
        if any(event.type is EventType.STRUCTURED_OUTPUT_VALIDATED for event in structured):
            return True, None
        policy = semantics.tool_completion
        if policy is not None:
            policy = await load_recorded_tool_completion_policy(
                self._session_store,
                session,
                execution_profile=invocation_context.profile,
                max_steps=semantics.max_steps,
                limits=semantics.limits,
                retry_policy=semantics.retry_policy,
                context=semantics,
            )
        completion = await recorded_tool_completion_result(
            self._session_store,
            session,
            policy=policy,
            execution_profile=invocation_context.profile,
            registered_agent=registered_agent,
        )
        return completion is not None, completion

    async def _closed_round_completes_turn(
        self,
        session: Session,
        boundary,
        semantics,
        invocation_context: InvocationContext,
        registered_agent: runtime_records.RegisteredAgentState,
    ) -> bool:
        """Whether a recovered closed tool round completed its turn, as the engine decides.

        A final tool (``ToolCompletionPolicy``) or a validated structured-output
        submission parks at the same boundary as a text answer; any other closed
        round is followed by another model step.
        """

        completes, _ = await self._closed_round_completion(
            session, boundary, semantics, invocation_context, registered_agent
        )
        return completes

    async def _recover_incomplete_session(
        self,
        *,
        external_cleanup: bool = False,
        retain_cleanup_context: Callable[[InvocationContext], None],
        session: Session,
        session_before_fence: Session,
        previous_status: SessionStatus,
        inactive_for_seconds: int | None,
        reason: str,
        metadata: dict[str, Any],
        registered_agent: runtime_records.RegisteredAgentState,
        registered_provider: runtime_records.RegisteredProvider,
        registered_environment: runtime_records.RegisteredEnvironment | None,
        invocation_context: InvocationContext | None,
        claim_id: str,
        execution_profile_snapshot: ActiveInvocationExecutionProfile | None,
        budget_policy: BudgetPolicy | None,
        provider_disposition_task_id: str | None = None,
        provider_disposition_task_worker_id: str | None = None,
        provider_disposition_task_handoff_id: str | None = None,
        participant_context: CollaborationAccessContext | None = None,
        interrupt_for_manual_tool_recovery: bool = False,
        preserve_interaction_id: str | None = None,
        recover_abandoned_model: AbandonedModelRecoveryHook | None = None,
        abandon_unknown_tool_effects: bool = False,
        open_below: Sequence[dict[str, Any]] | None = None,
    ) -> IncompleteSessionRecoveryResult:
        if (execution_profile_snapshot is None) != (invocation_context is None):
            raise RuntimeError(
                "Incomplete recovery requires profile authority and its context together."
            )
        if invocation_context is not None:
            if execution_profile_snapshot is None:
                raise RuntimeError("Incomplete recovery lost its execution-profile authority.")
            if (
                invocation_context.binding.session_id != session.id
                or invocation_context.binding.session_instance_id != session.instance_id
                or invocation_context.binding.run_epoch != session.run_epoch
                or invocation_context.profile is not execution_profile_snapshot.profile
            ):
                raise RuntimeError("Incomplete recovery lost its reconstructed invocation context.")
        actions: list[IncompleteSessionRecoveryAction] = []
        events: list[Event] = []
        checkpoint = await self._session_store.load_checkpoint(session.id)
        pending_completion_finalization = (
            completion_finalization.pending_completion_finalization_from_checkpoint(checkpoint)
        )
        provider_interrupt_payload = _provider_cancellation_interrupt_payload(checkpoint)
        pending_approval, pending_user_input, pending_tool_round = self._read_checkpoint_gates(
            checkpoint,
            session=session,
            approval_consume_on_rejection=True,
            user_input_consume_on_rejection=True,
            round_consume_on_rejection=True,
            round_runtime_session=session,
        )
        environment_name = _environment_name(registered_environment)
        closed_event_id = _closed_interaction_of_stop(
            session, checkpoint, active_invocation_execution_profile_from_checkpoint(checkpoint)
        )

        if (
            pending_completion_finalization is not None
            and session.status is not SessionStatus.INTERRUPTING
        ):
            if (
                registered_environment is None
                or execution_profile_snapshot is None
                or invocation_context is None
            ):
                raise RuntimeError("Pending completion finalization lost recovery authority.")
            # An interruption can retain a human gate and its tool round.
            # Retrying copy-back leaves that continuation untouched.
            if provider_interrupt_payload is not None or (
                pending_completion_finalization["outcome"] != "interrupted"
                # A turn that has ended may leave its round open. That one waits for a person.
                and session.status is SessionStatus.RUNNING
                # Files that were given up conflict with nothing.
                and completion_finalization.DISCARD_KEY not in pending_completion_finalization
                and (
                    pending_approval is not None
                    or pending_user_input is not None
                    or pending_tool_round is not None
                )
            ):
                raise RuntimeError(
                    "Pending completion finalization conflicts with other recovery work."
                )
            return await self._recover_pending_completion_finalization(
                retain_cleanup_context=retain_cleanup_context,
                session=session,
                session_before_fence=session_before_fence,
                previous_status=previous_status,
                claim_id=claim_id,
                marker=pending_completion_finalization,
                pending_approval_id=None
                if pending_approval is None
                else pending_approval.approval_id,
                pending_user_input_id=None
                if pending_user_input is None
                else pending_user_input.input_id,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
                execution_profile=execution_profile_snapshot.profile,
                invocation_context=invocation_context,
            )

        copied_back: tuple[IncompleteSessionRecoveryAction, ...] = ()
        if (
            session.status is SessionStatus.INTERRUPTING
            and session.environment_name is not None
            and (closed_event_id is not None or pending_completion_finalization is not None)
        ):
            # As the lost worker would have: copy the work back, then publish the stop.
            # Until the copy-back succeeds, the session stays interrupting, so no turn
            # binds the workspace again and deletes the work.
            if registered_environment is None or invocation_context is None:
                raise RuntimeError("Stop recovery lost its workspace authority.")
            owed_finalization = pending_completion_finalization
            if owed_finalization is None:
                assert closed_event_id is not None
                owed_finalization = (
                    await self._session_finalization.finalization_a_closed_turn_left(
                        session, closed_event_id
                    )
                )
            elif (
                # Both of these are finished below, which does not copy again either.
                owed_finalization.get("disposal_state") is None
                # Files that were given up are still to be recorded, and the sandbox removed.
                and completion_finalization.DISCARD_KEY not in owed_finalization
                and not self._environment_lifecycle.owns_environment_setup(session.id)
                and await copy_back_is_done(self._session_store, session.id, owed_finalization)
            ):
                # Its owner died between recording the success and clearing this. Copying
                # again could replace what a person changed in the source since.
                await self._retire_settled_finalization(
                    session=session, claim_id=claim_id, marker=owed_finalization
                )
                owed_finalization = None
            if owed_finalization is not None:
                copied = await self._recover_pending_completion_finalization(
                    session=session,
                    session_before_fence=session_before_fence,
                    previous_status=previous_status,
                    claim_id=claim_id,
                    marker=owed_finalization,
                    marker_was_stored=pending_completion_finalization is not None,
                    registered_agent=registered_agent,
                    registered_environment=registered_environment,
                    execution_profile=invocation_context.profile,
                    invocation_context=invocation_context,
                    retain_cleanup_context=retain_cleanup_context,
                )
                if IncompleteSessionRecoveryAction.FAILED in copied.actions:
                    return copied
                events.extend(copied.events)
                copied_back = copied.actions[:1]
            checkpoint = await self._session_store.load_checkpoint(session.id)

        if interrupt_for_manual_tool_recovery:
            if (
                pending_tool_round is None
                or pending_approval is not None
                or pending_user_input is not None
                or provider_interrupt_payload is not None
            ):
                raise RuntimeError(
                    "Manual tool-recovery handoff requires one pending ordinary tool round."
                )
            if session.status in {SessionStatus.PENDING, SessionStatus.RUNNING}:
                interrupt_payload = {
                    **pending_rounds.pending_tool_round_identity(pending_tool_round).payload(),
                    "reason": reason,
                    "metadata": metadata,
                    "interruption_type": _INTERRUPTION_TYPE_RUNTIME_INTERRUPTED,
                    "recovered": True,
                    "manual_recovery_required": True,
                    "interruption_request_id": str(uuid4()),
                }
                session = await self._session_store.transition_status_and_checkpoint(
                    session.id,
                    from_statuses={session.status},
                    to_status=SessionStatus.INTERRUPTING,
                    checkpoint_transform=_checkpoint_with_pending_session_interrupt(
                        interrupt_payload, cascade_created_at=self._clock()
                    ),
                )
            if session.status is SessionStatus.INTERRUPTING:
                session = await self._finalize_interrupting_for_recovery(
                    recovery_claim_id=claim_id,
                    preserve_interaction_id=preserve_interaction_id,
                    session=session,
                    registered_agent=registered_agent,
                    registered_environment=registered_environment,
                    environment_name=environment_name,
                    events=events,
                    execution_profile=(
                        None
                        if execution_profile_snapshot is None
                        else execution_profile_snapshot.profile
                    ),
                    invocation_context=invocation_context,
                )
            if session.status is not SessionStatus.INTERRUPTED:
                raise RuntimeError(
                    "Manual tool-recovery handoff did not reach an interrupted session."
                )
            return IncompleteSessionRecoveryResult(
                session_id=session.id,
                previous_status=previous_status,
                status=session.status,
                actions=(IncompleteSessionRecoveryAction.INTERRUPTED_ABANDONED,),
                events=tuple(events),
                message="Fenced the stale run and retained its pending manual tool recovery.",
            )

        if provider_interrupt_payload is not None:
            if session.status is SessionStatus.INTERRUPTED:
                return await self.terminal_finalization.repair(
                    session=session,
                    terminal_run_epoch=session_before_fence.run_epoch,
                    terminal_timestamp=session_before_fence.updated_at,
                    previous_status=previous_status,
                    claim_id=claim_id,
                )
            if session.status in {SessionStatus.PENDING, SessionStatus.RUNNING}:
                session = await self._session_store.transition_status_and_checkpoint(
                    session.id,
                    from_statuses={session.status},
                    to_status=SessionStatus.INTERRUPTING,
                    checkpoint_transform=_checkpoint_with_pending_session_interrupt(
                        provider_interrupt_payload, cascade_created_at=self._clock()
                    ),
                )
            elif session.status is not SessionStatus.INTERRUPTING:
                raise RuntimeError(
                    "Provider cancellation interruption marker conflicts with session status."
                )
            if preserve_interaction_id is None and not external_cleanup:
                open_call = await self.decided_stop_model_call(session, checkpoint)
                if open_call is not None:
                    events.extend(await self._charge_decided_stop_call(session, open_call))
            session = await self._finalize_interrupting_for_recovery(
                recovery_claim_id=claim_id,
                preserve_interaction_id=preserve_interaction_id,
                session=session,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
                environment_name=environment_name,
                events=events,
                execution_profile=(
                    None
                    if execution_profile_snapshot is None
                    else execution_profile_snapshot.profile
                ),
                invocation_context=invocation_context,
            )
            return IncompleteSessionRecoveryResult(
                session_id=session.id,
                previous_status=previous_status,
                status=session.status,
                actions=(IncompleteSessionRecoveryAction.INTERRUPTED_ABANDONED, *copied_back),
                events=tuple(events),
                message="Finalized a durable provider cancellation interruption.",
            )

        pending_provider_resolution = await load_pending_provider_operation_disposition(
            self._session_store,
            session.id,
            checkpoint=checkpoint,
        )
        if pending_provider_resolution is not None:
            pending_disposition, resolution_result = pending_provider_resolution
            if provider_disposition_task_id is not None:
                source_stage = await self._session_store.load_model_completion_stage(
                    session.id,
                    pending_disposition.stage_id,
                )
                recovery_context = (
                    None
                    if source_stage is None
                    else model_completion_recovery_context_from_stage(source_stage)
                )
                if (
                    recovery_context is None
                    or recovery_context.task_id != provider_disposition_task_id
                    or not pending_disposition.execution_claimed
                    or pending_disposition.execution_task_worker_id
                    != provider_disposition_task_worker_id
                    or pending_disposition.execution_task_handoff_id
                    != provider_disposition_task_handoff_id
                ):
                    raise ProviderOperationEvidenceError(
                        "Typed provider recovery conflicts with its transferred authority."
                    )
            if await self._provider_disposition.retire_completed_provider_operation_disposition(
                pending=pending_disposition,
                result=resolution_result,
            ):
                actions.append(
                    IncompleteSessionRecoveryAction.REPAIRED_PROVIDER_OPERATION_RESOLUTION
                )
                checkpoint = await self._session_store.load_checkpoint(session.id)
            elif pending_disposition.action is ProviderOperationResolutionAction.FAIL:
                if provider_disposition_task_id is None:
                    (
                        task_id,
                        requires_typed_continuation,
                    ) = await self._automatic_provider_disposition_task_context(pending_disposition)
                    task_worker_id = None
                else:
                    task_id = provider_disposition_task_id
                    task_worker_id = provider_disposition_task_worker_id
                    requires_typed_continuation = False
                if requires_typed_continuation:
                    return IncompleteSessionRecoveryResult(
                        session_id=session.id,
                        previous_status=previous_status,
                        status=session.status,
                        actions=(IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,),
                        events=tuple(events),
                        message=(
                            "Accepted provider-operation failure awaits its elected "
                            "attached-task continuation."
                        ),
                    )
                if execution_profile_snapshot is None:
                    raise RuntimeError(
                        "Provider-operation failure recovery has no execution profile."
                    )
                async for event in self._session_finalization.fail_recovered_provider_operation(
                    ProviderOperationFailureRequest(
                        resolution_event=resolution_result.event,
                        session=session,
                        registered_agent=registered_agent,
                        registered_environment=registered_environment,
                        execution_profile=execution_profile_snapshot.profile,
                        task_id=task_id,
                        task_worker_id=task_worker_id,
                        task_handoff_id=provider_disposition_task_handoff_id,
                        legacy_resolution_without_profile=(
                            resolution_result.record.execution_profile_fingerprint is None
                        ),
                        invocation_context=invocation_context,
                    )
                ):
                    events.append(event)
                failed_session = await self._recovery_ownership.require_session(
                    pending_disposition.session_id
                )
                terminal_event_id = provider_operation_resolution_outcome_event_id(
                    resolution_result.record.resolution_id,
                    "session_failed",
                )
                terminal_records = await self._session_store.query_events(
                    EventQuery(
                        session_id=pending_disposition.session_id,
                        event_id=terminal_event_id,
                        limit=2,
                    )
                )
                if len(terminal_records) != 1:
                    raise ProviderOperationEvidenceError(
                        "Provider-operation failure has incomplete terminal evidence."
                    )
                terminal_hook_authority = RecoveryTerminalEventRequest(
                    event=copy_event(terminal_records[0].event),
                    phase=RuntimeHookPhase.AFTER_SESSION_FAILED,
                    session=failed_session,
                    registered_agent=registered_agent,
                    registered_environment=registered_environment,
                    execution_profile=execution_profile_snapshot.profile,
                    invocation_context=invocation_context,
                    terminal_event_already_durable=True,
                    yield_durable_terminal_event=False,
                )
                if not await self._provider_disposition.retire_completed_provider_operation_disposition(
                    pending=pending_disposition,
                    result=resolution_result,
                    terminal_hook_authority=terminal_hook_authority,
                ):
                    raise RuntimeError(
                        "Recovered provider-operation failure has no terminal outcome."
                    )
                current = await self._recovery_ownership.require_session(session.id)
                return IncompleteSessionRecoveryResult(
                    session_id=session.id,
                    previous_status=previous_status,
                    status=current.status,
                    actions=(
                        IncompleteSessionRecoveryAction.REPAIRED_PROVIDER_OPERATION_RESOLUTION,
                    ),
                    events=tuple(events),
                    message="Finished the accepted provider-operation failure.",
                )
            elif session.status is SessionStatus.INTERRUPTED:
                return IncompleteSessionRecoveryResult(
                    session_id=session.id,
                    previous_status=previous_status,
                    status=session.status,
                    actions=(IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,),
                    events=tuple(events),
                    message=(
                        "Accepted provider-operation fallback is ready for fenced continuation."
                    ),
                )
            elif session.status is SessionStatus.RUNNING:
                if provider_disposition_task_id is None:
                    (
                        _task_id,
                        requires_typed_continuation,
                    ) = await self._automatic_provider_disposition_task_context(pending_disposition)
                    task_worker_id = None
                else:
                    _task_id = provider_disposition_task_id
                    task_worker_id = provider_disposition_task_worker_id
                    requires_typed_continuation = False
                if requires_typed_continuation:
                    return IncompleteSessionRecoveryResult(
                        session_id=session.id,
                        previous_status=previous_status,
                        status=session.status,
                        actions=(IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,),
                        events=tuple(events),
                        message=(
                            "Accepted provider-operation fallback awaits its elected "
                            "attached-task continuation."
                        ),
                    )
                if execution_profile_snapshot is None:
                    raise RuntimeError(
                        "Provider-operation fallback recovery has no execution profile."
                    )
                source_stage = await self._session_store.load_model_completion_stage(
                    session.id,
                    pending_disposition.stage_id,
                )
                if source_stage is None:
                    raise RuntimeError("Resolved provider-operation stage is missing.")
                recovery_context = model_completion_recovery_context_from_stage(source_stage)
                if recovery_context is None:
                    raise RuntimeError(
                        "Provider-operation fallback requires durable model-completion context."
                    )
                interaction_id = await self._recovery_admission.activate_latest_open_interaction(
                    session.id
                )
                if interaction_id is None:
                    raise RuntimeError(
                        "Provider-operation fallback recovery has no open interaction."
                    )
                async for (
                    event
                ) in self._provider_disposition.run_pending_provider_operation_fallback(
                    pending=pending_disposition,
                    participant_context=participant_context,
                    result=resolution_result,
                    session=session,
                    registered_agent=registered_agent,
                    registered_provider=registered_provider,
                    registered_environment=registered_environment,
                    execution_profile_snapshot=execution_profile_snapshot,
                    recovery_context=recovery_context,
                    budget_policy=budget_policy,
                    release_run_fence_on_cleanup=False,
                    task_worker_id=task_worker_id,
                    task_handoff_id=provider_disposition_task_handoff_id,
                    invocation_context=invocation_context,
                ):
                    events.append(event)
                current = await self._recovery_ownership.require_session(session.id)
                return IncompleteSessionRecoveryResult(
                    session_id=session.id,
                    previous_status=previous_status,
                    status=current.status,
                    actions=(
                        IncompleteSessionRecoveryAction.REPAIRED_PROVIDER_OPERATION_RESOLUTION,
                    ),
                    events=tuple(events),
                    message="Finished the accepted provider-operation fallback.",
                )

        model_interrupted = False
        # A decided stop is published as it was decided. The abandoned-call settlement
        # below elects a stop of its own, which the recorded decision would refuse.
        decided_stop_call = (
            None
            if external_cleanup
            or interrupt_for_manual_tool_recovery
            or preserve_interaction_id is not None
            else await self.decided_stop_model_call(session, checkpoint)
        )
        if (
            recover_abandoned_model is not None
            and decided_stop_call is None
            and invocation_context is not None
            and session.status in {SessionStatus.RUNNING, SessionStatus.INTERRUPTING}
        ):
            # The native recovery claim has checked inactivity and fenced the old
            # owner. Settle only eligible ordinary dispatches under that same claim,
            # before generic recovery encounters their missing terminal response.
            abandoned_events = await recover_abandoned_model(session, invocation_context)
            events.extend(abandoned_events)
            previous_session = session
            session = await self._recovery_ownership.require_session(session.id)
            if (
                abandoned_events
                or session.status is not previous_session.status
                or session.run_epoch != previous_session.run_epoch
                or previous_session.status is not SessionStatus.RUNNING
            ):
                checkpoint = await self._session_store.load_checkpoint(session.id)
            model_interrupted = session.status is SessionStatus.INTERRUPTED
            if model_interrupted:
                actions.append(IncompleteSessionRecoveryAction.INTERRUPTED_ABANDONED)
                if registered_environment is not None:
                    terminal_binding = (
                        await self._environment_lifecycle.prepare_terminal_binding_finalization(
                            session=session,
                            execution_profile=invocation_context.profile,
                            registered_environment=registered_environment,
                        )
                    )
                    if terminal_binding is not None:
                        await self._environment_lifecycle.checkpoint_terminal_binding_finalization(
                            session=session,
                            invocation_context=invocation_context,
                            expected=terminal_binding,
                        )
                        finalized = await self._recover_pending_completion_finalization(
                            session=session,
                            session_before_fence=session_before_fence,
                            previous_status=previous_status,
                            claim_id=claim_id,
                            marker=terminal_binding.marker(),
                            registered_agent=registered_agent,
                            registered_environment=registered_environment,
                            execution_profile=invocation_context.profile,
                            invocation_context=invocation_context,
                            retain_cleanup_context=retain_cleanup_context,
                        )
                        return finalized.model_copy(
                            update={
                                "actions": (*actions, *finalized.actions),
                                "events": (*events, *finalized.events),
                            }
                        )

        if session.status in _RECOVERY_RESUMABLE_SESSION_STATUSES and (
            await self.terminal_finalization.repair_required(
                session=session,
                checkpoint=checkpoint,
            )
        ):
            from cayu.runtime._abandoned_session_recovery import abandoned_execution_takeover

            repaired = await self.terminal_finalization.repair(
                session=session,
                terminal_run_epoch=(
                    session.run_epoch if model_interrupted else session_before_fence.run_epoch
                ),
                terminal_timestamp=(
                    session.updated_at if model_interrupted else session_before_fence.updated_at
                ),
                previous_status=previous_status,
                claim_id=claim_id,
                # A takeover that already settled the lost model call reports
                # its own reason, as one that interrupts here does.
                interruption_reason=reason if abandoned_execution_takeover(session) else None,
            )
            actions.extend(repaired.actions)
            events.extend(repaired.events)
            session = await self._recovery_ownership.require_session(session.id)
            checkpoint = await self._session_store.load_checkpoint(session.id)

            if settled_invocation_terminal_decision_from_checkpoint(checkpoint) is not None:
                # Terminal repair already authenticated and published the exact
                # winner. Its retired human gate is not missing executable work:
                # do not re-enter model reconciliation after repairing closure.
                return IncompleteSessionRecoveryResult(
                    session_id=session.id,
                    previous_status=previous_status,
                    status=session.status,
                    actions=tuple(actions),
                    events=tuple(events),
                    message="Recovered the committed terminal decision without redispatch.",
                )

        if decided_stop_call is not None:
            # Before the next event, which a sweep would add on every failed attempt.
            events.extend(await self._charge_decided_stop_call(session, decided_stop_call))
        if inactive_for_seconds is not None:
            events.append(
                await self._event_writer.emit(
                    Event(
                        type=EventType.SESSION_RUN_FENCED,
                        session_id=session.id,
                        agent_name=session.agent_name,
                        environment_name=environment_name,
                        payload={
                            "previous_run_epoch": session_before_fence.run_epoch,
                            "run_epoch": session.run_epoch,
                            "inactive_for_seconds": inactive_for_seconds,
                            "reason": reason,
                            "metadata": metadata,
                        },
                    )
                )
            )

        provider_operation_addressed = False
        if session.status is SessionStatus.INTERRUPTING:
            provider_operation_addressed = (
                await self._model_completion_recovery.cancel_provider_operation_for_interruption(
                    session,
                    registered_agent=registered_agent,
                    registered_provider=registered_provider,
                    registered_environment=registered_environment,
                    invocation_context=invocation_context,
                )
                is not None
            )
            session = await self._recovery_ownership.require_session(session.id)
        active_model_stage = (
            await self._session_store.load_active_model_completion_stage(session.id)
            if provider_operation_addressed
            else None
        )
        if decided_stop_call is not None:
            model_boundary = ModelCompletionBoundaryReconciliation(state="none", session=session)
        elif provider_operation_addressed and active_model_stage is not None:
            # Cancellation already resolved the exact in-flight operation. A
            # cancelled, pending, unavailable, or unconfirmed provider outcome
            # must not be reinterpreted as recoverable model completion before
            # the local interruption is finalized. If completion won, the
            # cancellation path promoted it and cleared the active stage above.
            model_boundary = ModelCompletionBoundaryReconciliation(
                state="none",
                session=session,
            )
        else:
            model_boundary = (
                await self._model_completion_recovery.reconcile_model_completion_boundary(
                    session,
                    invocation_context=invocation_context,
                    registered_agent=registered_agent,
                    registered_provider=registered_provider,
                    registered_environment=registered_environment,
                    initial_checkpoint=checkpoint,
                    initial_checkpoint_loaded=not provider_operation_addressed,
                )
            )
        session = model_boundary.session
        events.extend(copy_event(event) for event in model_boundary.recovery_events)
        if model_boundary.state == "provider_operation_pending":
            return IncompleteSessionRecoveryResult(
                session_id=session.id,
                previous_status=previous_status,
                status=session.status,
                actions=(IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,),
                events=tuple(events),
                message=(
                    "Provider operation is still pending; its exact durable dispatch remains "
                    "eligible for later recovery."
                ),
            )
        if model_boundary.state == "provider_operation_unavailable":
            if active_model_stage is None:
                active_model_stage = await self._session_store.load_active_model_completion_stage(
                    session.id
                )
            if active_model_stage is None:
                raise RuntimeError(
                    "Unavailable provider operation has no active model-completion stage."
                )
            unavailable_event = next(
                (
                    event
                    for event in reversed(model_boundary.recovery_events)
                    if event.type == EventType.PROVIDER_OPERATION_RECOVERY_REQUIRED
                ),
                None,
            )
            if unavailable_event is None:
                raise RuntimeError(
                    "Unavailable provider operation has no durable recovery evidence."
                )
            try:
                recovery_reason = ProviderOperationUnavailableReason(
                    unavailable_event.payload.get("recovery_reason")
                )
            except (TypeError, ValueError):
                raise RuntimeError(
                    "Unavailable provider operation has malformed recovery evidence."
                ) from None
            if session.status in {SessionStatus.PENDING, SessionStatus.RUNNING}:
                session = await self._session_store.transition_status(
                    session.id,
                    from_statuses={session.status},
                    to_status=SessionStatus.INTERRUPTED,
                )
            elif session.status is not SessionStatus.INTERRUPTED:
                raise RuntimeError(
                    "Unavailable provider operation cannot pause the current session status."
                )
            interrupted_event = event_with_runtime_generated_id(
                Event(
                    id=str(
                        uuid5(
                            _PROVIDER_OPERATION_UNAVAILABLE_INTERRUPT_NAMESPACE,
                            f"{session.id}\0{active_model_stage.stage.stage_id}\0"
                            f"{unavailable_event.id}",
                        )
                    ),
                    type=EventType.SESSION_INTERRUPTED,
                    session_id=session.id,
                    agent_name=session.agent_name,
                    environment_name=environment_name,
                    timestamp=unavailable_event.timestamp,
                    payload={
                        "interruption_type": "provider_operation_unavailable",
                        "stage_id": active_model_stage.stage.stage_id,
                        "recovery_reason": recovery_reason.value,
                        "duplicate_request_risk": provider_operation_duplicate_request_risk(
                            recovery_reason
                        ),
                    },
                )
            )
            run_operation = _session_run_operation_from_checkpoint(checkpoint)
            if run_operation is not None:
                interrupted_event = _bind_terminal_event_to_run_operation(
                    interrupted_event, run_operation, expected_run_epoch=session.run_epoch
                )
            persisted_interrupted = await self._event_writer.persist_exact_replay(interrupted_event)
            if run_operation is not None:
                await self.terminal_finalization.clear_run_operation(
                    session_id=session.id,
                    operation=run_operation,
                    required_claim_id=claim_id,
                    terminal_evidence_durable=True,
                )
            [interrupted_event] = await self._event_writer.fan_out_persisted(
                [persisted_interrupted]
            )
            events.append(interrupted_event)
            return IncompleteSessionRecoveryResult(
                session_id=session.id,
                previous_status=previous_status,
                status=session.status,
                actions=(IncompleteSessionRecoveryAction.INTERRUPTED_ABANDONED,),
                events=tuple(events),
                message=(
                    "Exact provider continuation is unavailable; explicit fallback retry or "
                    "failure is required."
                ),
            )
        if (
            model_boundary.state
            in {
                "promoted",
                "provider_operation_reconciled",
            }
            and model_boundary.completion_event is not None
        ):
            events.append(copy_event(model_boundary.completion_event))
        checkpoint = (
            model_boundary.checkpoint
            if model_boundary.checkpoint_loaded
            else await self._session_store.load_checkpoint(session.id)
        )
        pending_approval, pending_user_input, pending_tool_round = self._read_checkpoint_gates(
            checkpoint,
            session=session,
            approval_consume_on_rejection=False,
            user_input_consume_on_rejection=True,
            round_consume_on_rejection=False,
            round_runtime_session=None,
        )
        pending_wake = pending_session_wake_from_checkpoint(checkpoint)
        if pending_user_input is not None:
            pause_state = await self._user_input_evidence.classify_pause(
                session=session,
                checkpoint=checkpoint,
                input_id=pending_user_input.input_id,
            )
            if pause_state not in {
                UserInputPauseState.ACTIVE,
                UserInputPauseState.ANSWERING,
            }:
                raise SessionRuntimePublicationConflict(
                    "Pending user-input recovery authority is ambiguous."
                )
        if pending_tool_round is None and await self._deferred_input.materialize_if_present(
            session.id
        ):
            actions.append(IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND)

        if (
            session.status is SessionStatus.RUNNING
            and invocation_context is not None
            and invocation_context.work_attempt is None
            and pending_tool_round is None
            and pending_approval is None
            and pending_user_input is None
            and pending_wake is None
        ):
            from cayu.runtime._producer_completion_replay import prepare_producer_completion_replay

            producer_replay = await prepare_producer_completion_replay(
                self._session_store, session, checkpoint, invocation_context, model_boundary
            )
            if producer_replay is not None:
                stage = model_boundary.completed_stage
                assert stage is not None
                semantics = model_completion_recovery_context_from_stage(stage)
                if (
                    semantics is None
                    or semantics.execution_profile_fingerprint
                    != invocation_context.profile.fingerprint
                    or semantics.interaction_id != invocation_context.binding.interaction_id
                    or semantics.task_id is not None
                ):
                    raise ModelCompletionManualRecoveryRequired(
                        "Producer completion lacks its original native run semantics."
                    )
                stream = self._engine.continue_run(
                    RecoverySessionRunRequest(
                        session=session,
                        invocation_context=invocation_context,
                        participant_context=participant_context,
                        transcript=DurableTranscript.from_snapshot(
                            await self._session_store.load_transcript_snapshot(session.id)
                        ),
                        messages_to_append=[],
                        max_steps=semantics.max_steps,
                        limits=semantics.limits,
                        budget_limits=semantics.budget_limits,
                        retry_policy=semantics.retry_policy,
                        structured_output=semantics.structured_output,
                        tool_completion=semantics.tool_completion,
                        thinking=semantics.thinking,
                        request_metadata=semantics.request_metadata,
                        task_id=None,
                        task_worker_id=None,
                        task_handoff_id=None,
                        start_event_type=None,
                        start_event_payload={},
                        start_task_on_enter=False,
                        release_run_fence_on_exit=False,
                        run_limit_accounting=semantics.run_limit_accounting,
                        producer_replay=producer_replay,
                    )
                )
                async with _close_delegated_event_stream(stream) as owned:
                    async for event in owned:
                        events.append(event)
                return await self._continued_run_recovery_result(
                    session=session,
                    previous_status=previous_status,
                    actions=actions,
                    events=events,
                    completed_action=IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_EVIDENCE,
                    completed_message=(
                        "Replayed the retained producer model result without provider redispatch."
                    ),
                )

        if (
            session.status is SessionStatus.RUNNING
            and invocation_context is not None
            and invocation_context.work_attempt is not None
            and preserve_interaction_id == invocation_context.binding.interaction_id
            and pending_tool_round is not None
            and pending_approval is None
            and pending_user_input is None
            and has_recoverable_structured_output_round(pending_tool_round)
        ):
            # Replacement preserves this governed interaction. Reconcile its
            # reserved validation before interrupting the predecessor epoch so
            # that interruption cannot consume the original repair allowance.
            # This publishes validation evidence; only the replacement model
            # loop may dispatch a later repair under its execution claim.
            snapshot = await self._session_store.load_transcript_snapshot(session.id)
            transcript = [detach_message(record.message) for record in snapshot.records]
            async for event in self._pending_tool_round_recovery.recover_pending_tool_round(
                session=session,
                invocation_context=invocation_context,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
                messages=transcript,
                execution_profile=invocation_context.profile,
                incomplete_recovery_claimed=True,
                expected_transcript_cursor=snapshot.cursor,
            ):
                events.append(event)
            checkpoint, pending_tool_round = await pending_round_reader.load_pending_tool_round(
                self._session_store,
                session.id,
            )
            actions.append(IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND)

        if (
            session.status is SessionStatus.INTERRUPTING
            and pending_tool_round is not None
            and pending_approval is None
            and pending_user_input is None
        ):
            # The owner of a stop was lost before it closed the round that waited.
            closing = self._pending_tool_round_recovery.close_round_a_stop_ended(
                session=session,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
                execution_profile=(
                    None if invocation_context is None else invocation_context.profile
                ),
                invocation_context=invocation_context,
            )
            events.extend([event async for event in closing])
            checkpoint, pending_tool_round = await pending_round_reader.load_pending_tool_round(
                self._session_store, session.id
            )
            if pending_tool_round is None:
                actions.append(IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND)

        if (
            pending_tool_round is not None
            and pending_approval is None
            and pending_user_input is None
        ):
            pending_durable_children = await self._pending_durable_subagent_children(
                session=session,
                checkpoint=checkpoint,
                pending_round=pending_tool_round,
                registered_agent=registered_agent,
            )
            if pending_durable_children:
                statuses = sorted({child.status.value for child in pending_durable_children})
                return IncompleteSessionRecoveryResult(
                    session_id=session.id,
                    previous_status=previous_status,
                    status=session.status,
                    actions=(IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,),
                    events=tuple(events),
                    message=(
                        "Durable subagent work is still active; the parent tool round "
                        "remains pending until child completion is durable "
                        f"(children={len(pending_durable_children)}, "
                        f"statuses={','.join(statuses)})."
                    ),
                )

        if reconciles_orphan(session):
            orphan_completed = await complete_orphaned_final_answer(
                session_store=self._session_store,
                task_store=self._task_store,
                environment_lifecycle=self._environment_lifecycle,
                session_finalization=self._session_finalization,
                pending_tool_round_recovery=self._pending_tool_round_recovery,
                recovery_ownership=self._recovery_ownership,
                terminal_event_publication=self._terminal_events,
                run_limit_controller=self._run_limit_controller,
                event_writer=self._event_writer,
                secret_redactor=self._secret_redactor,
                clock=self._clock,
                app_loop_policies=self._loop_policies,
                closed_round_completion=self._closed_round_completion,
                external_cleanup=external_cleanup,
                session=session,
                previous_status=previous_status,
                checkpoint=checkpoint,
                registered_agent=registered_agent,
                registered_provider=registered_provider,
                registered_environment=registered_environment,
                budget_policy=budget_policy,
                environment_name=environment_name,
                invocation_context=invocation_context,
                claim_id=claim_id,
                model_boundary=model_boundary,
                pending_approval=pending_approval,
                pending_user_input=pending_user_input,
                pending_tool_round=pending_tool_round,
                pending_wake=pending_wake,
                actions=actions,
                events=events,
            )
            if orphan_completed is not None:
                return orphan_completed
            session = await self._recovery_ownership.require_session(session.id)
            checkpoint = await self._session_store.load_checkpoint(session.id)
            pending_approval = pending_approval_reader.pending_approval_from_checkpoint(checkpoint)
            pending_user_input, _ = user_input_lifecycle_authority_from_checkpoint(
                checkpoint,
                redactor=self._secret_redactor,
                consume_on_rejection=True,
                current_run_epoch=session.run_epoch,
                runtime_session=session,
            )
            pending_tool_round = pending_round_reader.pending_tool_round_from_checkpoint(checkpoint)
            pending_wake = pending_session_wake_from_checkpoint(checkpoint)

        if (
            # Stopping an external wait recovers its session by interruption only: it
            # never finishes the turn, which for a task's session needs the task's claim.
            not external_cleanup
            and session.status is SessionStatus.RUNNING
            and invocation_context is not None
            and invocation_context.work_attempt is None
            and pending_approval is None
            and pending_user_input is None
            and model_boundary.completed_stage is not None
        ):
            semantics = model_completion_recovery_context_from_stage(model_boundary.completed_stage)
            if semantics is not None and semantics.tool_completion is not None:
                policy = await load_recorded_tool_completion_policy(
                    self._session_store,
                    session,
                    checkpoint,
                    execution_profile=invocation_context.profile,
                    max_steps=semantics.max_steps,
                    limits=semantics.limits,
                    retry_policy=semantics.retry_policy,
                    context=semantics,
                )
                if (
                    policy is not None
                    and pending_tool_round is not None
                    and await pending_round_has_completion_success(
                        self._session_store,
                        session,
                        pending_tool_round,
                        policy=policy,
                        interaction_id=invocation_context.binding.interaction_id,
                    )
                ):
                    snapshot = await self._session_store.load_transcript_snapshot(session.id)
                    async for event in self._pending_tool_round_recovery.recover_pending_tool_round(
                        session=session,
                        invocation_context=invocation_context,
                        registered_agent=registered_agent,
                        registered_environment=registered_environment,
                        messages=[detach_message(record.message) for record in snapshot.records],
                        execution_profile=invocation_context.profile,
                        incomplete_recovery_claimed=True,
                        expected_transcript_cursor=snapshot.cursor,
                    ):
                        events.append(event)
                    actions.append(IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND)
                result = await recorded_tool_completion_result(
                    self._session_store,
                    session,
                    policy=policy,
                    execution_profile=invocation_context.profile,
                    registered_agent=registered_agent,
                )
                if result is not None:
                    stream = self._engine.continue_run(
                        RecoverySessionRunRequest(
                            session=session,
                            invocation_context=invocation_context,
                            participant_context=participant_context,
                            transcript=DurableTranscript.from_snapshot(
                                await self._session_store.load_transcript_snapshot(session.id)
                            ),
                            messages_to_append=[],
                            max_steps=semantics.max_steps,
                            limits=semantics.limits,
                            budget_limits=semantics.budget_limits,
                            retry_policy=semantics.retry_policy,
                            structured_output=semantics.structured_output,
                            tool_completion=policy,
                            tool_completion_replay=result,
                            thinking=semantics.thinking,
                            request_metadata=semantics.request_metadata,
                            task_id=semantics.task_id,
                            task_worker_id=None,
                            task_handoff_id=None,
                            start_event_type=None,
                            start_event_payload={},
                            start_task_on_enter=False,
                            release_run_fence_on_exit=False,
                            run_limit_accounting=semantics.run_limit_accounting,
                        )
                    )
                    async with _close_delegated_event_stream(stream) as owned:
                        async for event in owned:
                            events.append(event)
                    return await self._continued_run_recovery_result(
                        session=session,
                        previous_status=previous_status,
                        actions=actions,
                        events=events,
                        completed_action=IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_EVIDENCE,
                        completed_message=(
                            "Completed from the recorded final tool without another tool or "
                            "provider dispatch."
                        ),
                        interrupted_message=(
                            "Interrupted while completing from the recorded final tool."
                        ),
                    )

        failed_with_recoverable_tool_round = (
            session.status is SessionStatus.FAILED
            and pending_tool_round is not None
            and pending_approval is None
            and pending_user_input is None
        )
        if session.status in {SessionStatus.PENDING, SessionStatus.RUNNING} or (
            failed_with_recoverable_tool_round
        ):
            if pending_approval is not None:
                interrupt_payload = {
                    "model_step_id": pending_approval.model_step_id,
                    "model_attempt_id": pending_approval.model_attempt_id,
                    "tool_round_id": pending_approval.tool_round_id,
                    "interruption_type": _INTERRUPTION_TYPE_TOOL_APPROVAL_REQUIRED,
                    **approval_support.bounded_pending_approval_event_payload(
                        pending_approval,
                        redactor=self._secret_redactor,
                    ),
                    "recovered": True,
                    "reason": reason,
                    "metadata": metadata,
                }
            elif pending_user_input is not None:
                interrupt_payload = {
                    "model_step_id": pending_user_input.model_step_id,
                    "model_attempt_id": pending_user_input.model_attempt_id,
                    "tool_round_id": pending_user_input.tool_round_id,
                    "interruption_type": _INTERRUPTION_TYPE_USER_INPUT_REQUIRED,
                    **pending_user_input_interruption_payload(pending_user_input),
                    "recovered": True,
                    "reason": reason,
                    "metadata": metadata,
                }
            elif pending_wake is not None:
                interrupt_payload = {
                    **_recovered_wake_payload(pending_wake),
                    "recovered": True,
                    "reason": reason,
                    "metadata": metadata,
                }
            elif pending_tool_round is not None:
                interrupt_payload = {
                    **pending_rounds.pending_tool_round_identity(pending_tool_round).payload(),
                    "reason": reason,
                    "metadata": metadata,
                    "interruption_type": _INTERRUPTION_TYPE_RUNTIME_INTERRUPTED,
                    "recovered": True,
                    **orphan_reconciliation_mark(session),
                }
            else:
                interrupt_payload = {
                    "reason": reason,
                    "metadata": metadata,
                    "interruption_type": _INTERRUPTION_TYPE_RUNTIME_INTERRUPTED,
                    "recovered": True,
                    **orphan_reconciliation_mark(session),
                }
            interrupt_payload["interruption_request_id"] = str(uuid4())
            try:
                session = await self._session_store.transition_status_and_checkpoint(
                    session.id,
                    from_statuses={session.status},
                    to_status=SessionStatus.INTERRUPTING,
                    checkpoint_transform=_checkpoint_with_pending_session_interrupt(
                        interrupt_payload, cascade_created_at=self._clock()
                    ),
                )
            except ValueError:
                session = await self._recovery_ownership.require_session(session.id)
                if session.status in _RECOVERY_RESUMABLE_SESSION_STATUSES:
                    return IncompleteSessionRecoveryResult(
                        session_id=session.id,
                        previous_status=previous_status,
                        status=session.status,
                        actions=(IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,),
                        events=(),
                        message="Session changed during recovery; recovery skipped.",
                    )
                raise
            checkpoint = await self._session_store.load_checkpoint(session.id)
            if checkpoint is None:
                pending_approval = None
                pending_tool_round = None
            else:
                copied_checkpoint = copy_durable_json_value(checkpoint, "checkpoint")
                try:
                    pending_approval = (
                        pending_approval_reader._pending_approval_from_owned_checkpoint(
                            checkpoint,
                            copied_checkpoint,
                            redactor=self._secret_redactor,
                            consume_on_rejection=True,
                        )
                    )
                    pending_tool_round = (
                        pending_round_reader._pending_tool_round_from_owned_checkpoint(
                            checkpoint,
                            copied_checkpoint,
                            redactor=self._secret_redactor,
                            consume_on_rejection=True,
                            runtime_session=session,
                        )
                    )
                finally:
                    copied_checkpoint = None

        workspace_recovery_events = (
            await self._workspace_observation_recovery.recover_workspace_observations(
                session=session,
                registered_environment=registered_environment,
                execution_profile_snapshot=execution_profile_snapshot,
                invocation_context=invocation_context,
            )
        )
        if workspace_recovery_events:
            events.extend(workspace_recovery_events)
            actions.append(IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_OBSERVATION)
            checkpoint = await await_workspace_observation_store_read(
                lambda: self._session_store.load_checkpoint(session.id),
                operation="Post-recovery workspace observation checkpoint read",
            )
            pending_tool_round = pending_round_reader.pending_tool_round_from_checkpoint(
                checkpoint,
                redactor=self._secret_redactor,
                consume_on_rejection=True,
                runtime_session=session,
            )

        if pending_tool_round is not None and pending_approval is None:
            transcript_snapshot = await self._session_store.load_transcript_snapshot(session.id)
            try:
                transcript = [
                    detach_message(record.message) for record in transcript_snapshot.records
                ]
                expected_transcript_cursor = transcript_snapshot.cursor
            finally:
                del transcript_snapshot
            try:
                async for event in self._pending_tool_round_recovery.recover_pending_tool_round(
                    session=session,
                    invocation_context=invocation_context,
                    registered_agent=registered_agent,
                    registered_environment=registered_environment,
                    messages=transcript,
                    execution_profile=(
                        None
                        if execution_profile_snapshot is None
                        else execution_profile_snapshot.profile
                    ),
                    incomplete_recovery_claimed=True,
                    # This caller finishes the takeover when replay is elected.
                    elect_replay=True,
                    expected_transcript_cursor=expected_transcript_cursor,
                ):
                    events.append(event)
            except tool_call_replay.ToolCallReplayRequired as replay:
                # The continuation that took over replays the interrupted calls,
                # so finish this owner's interruption with the round still open.
                session = await self._recovery_ownership.require_session(session.id)
                session = await self._finalize_interrupting_for_recovery(
                    recovery_claim_id=claim_id,
                    preserve_interaction_id=preserve_interaction_id,
                    session=session,
                    registered_agent=registered_agent,
                    registered_environment=registered_environment,
                    environment_name=environment_name,
                    events=events,
                    execution_profile=(
                        None
                        if execution_profile_snapshot is None
                        else execution_profile_snapshot.profile
                    ),
                    invocation_context=invocation_context,
                )
                return IncompleteSessionRecoveryResult(
                    session_id=session.id,
                    previous_status=previous_status,
                    status=session.status,
                    actions=(*actions, IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT),
                    events=tuple(events),
                    message=str(replay),
                )
            except ToolEffectReconciliationRequired as unresolved:
                # Unknown external effects are a retained recovery pause. Finish
                # this owner's interruption before exposing the next explicit
                # receipt action; do not make that action drain our old marker.
                session = await self._recovery_ownership.require_session(session.id)
                session = await self._finalize_interrupting_for_recovery(
                    recovery_claim_id=claim_id,
                    preserve_interaction_id=preserve_interaction_id,
                    session=session,
                    registered_agent=registered_agent,
                    registered_environment=registered_environment,
                    environment_name=environment_name,
                    events=events,
                    execution_profile=(
                        None
                        if execution_profile_snapshot is None
                        else execution_profile_snapshot.profile
                    ),
                    invocation_context=invocation_context,
                )
                if (
                    abandon_unknown_tool_effects
                    and not isinstance(unresolved, ForegroundSubagentRecoveryRequired)
                    and session.status is SessionStatus.INTERRUPTED
                ):
                    abandoned = await self._abandon_unknown_tool_round(
                        session=session,
                        pending_round=pending_tool_round,
                        emitted=events,
                        claim_id=claim_id,
                        reason=reason,
                        metadata=metadata,
                        open_below=open_below,
                    )
                    if abandoned is not None:
                        return self._abandoned_round_result(
                            abandoned,
                            previous_status=previous_status,
                            actions=actions,
                            events=events,
                        )
                return IncompleteSessionRecoveryResult(
                    session_id=session.id,
                    previous_status=previous_status,
                    status=session.status,
                    actions=(
                        *actions,
                        (
                            IncompleteSessionRecoveryAction.PENDING_SUBAGENT
                            if isinstance(unresolved, ForegroundSubagentRecoveryRequired)
                            else IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT
                        ),
                    ),
                    events=tuple(events),
                    pending_subagent_session_ids=(
                        (unresolved.child_session_id,)
                        if isinstance(unresolved, ForegroundSubagentRecoveryRequired)
                        else ()
                    ),
                    message=(
                        str(unresolved)
                        if isinstance(unresolved, ForegroundSubagentRecoveryRequired)
                        else "External effect requires explicit receipt reconciliation or continuation."
                    ),
                )
            except ToolApprovalRequired:
                # Fail-closed planning of an ambiguous crash boundary may
                # atomically restore the human gate. Incomplete-session
                # recovery owns the outer interrupt transition, so retain the
                # paired approval and finish that transition below instead of
                # treating the pause as failure.
                pass
            except tool_round_recovery.UnsafeToolRoundContinuationError:
                if session.status not in _UNREPLAYABLE_TOOL_ROUND_ARCHIVE_SESSION_STATUSES:
                    raise
                await self._archive_unreplayable_tool_round(
                    session=session,
                    pending_round=pending_tool_round,
                )
                session = await self._finalize_interrupting_for_recovery(
                    recovery_claim_id=claim_id,
                    preserve_interaction_id=preserve_interaction_id,
                    session=session,
                    registered_agent=registered_agent,
                    registered_environment=registered_environment,
                    environment_name=environment_name,
                    events=events,
                    execution_profile=(
                        None
                        if execution_profile_snapshot is None
                        else execution_profile_snapshot.profile
                    ),
                    invocation_context=invocation_context,
                )
                actions.append(IncompleteSessionRecoveryAction.INTERRUPTED_ABANDONED)
                return IncompleteSessionRecoveryResult(
                    session_id=session.id,
                    previous_status=previous_status,
                    status=session.status,
                    actions=tuple(actions),
                    events=tuple(events),
                    message=(
                        "Archived an abandoned tool round whose opaque provider state "
                        "could not be replayed safely."
                    ),
                )
            actions.append(IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND)
            session = await self._recovery_ownership.require_session(session.id)
            checkpoint = await self._session_store.load_checkpoint(session.id)

        pending_approval = pending_approval_reader.pending_approval_from_checkpoint(
            checkpoint,
            redactor=self._secret_redactor,
            consume_on_rejection=True,
        )
        if pending_approval is not None:
            # Approval recovery deliberately skips ordinary/native round
            # recovery, but a consumed external call still needs the same
            # durable uncertainty transition after worker loss. Keep the
            # human gate and selected terminals intact; never dispatch here.
            unresolved_effect = await self._settle_retained_tool_effects(
                session=session,
                pending=pending_approval,
                profile=None
                if execution_profile_snapshot is None
                else execution_profile_snapshot.profile,
                events=events,
            )
            pending_child_ids: tuple[str, ...] = ()
            if unresolved_effect:
                events.extend(
                    await self._pending_tool_round_recovery.deliver_pending_tool_effect_uncertainty(
                        session
                    )
                )
                actions.append(IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT)
                pending_child_ids = await self._pending_foreground_children_at_human_gate(
                    session=session,
                    checkpoint=checkpoint,
                    pending=pending_approval,
                    registered_agent=registered_agent,
                )
                if pending_child_ids:
                    actions.append(IncompleteSessionRecoveryAction.PENDING_SUBAGENT)
            elif pending_tool_round is not None:
                await self._pending_tool_round_recovery.elect_approved_tool_call_replay(
                    session=session,
                    registered_agent=registered_agent,
                    registered_environment=registered_environment,
                    pending_round=pending_tool_round,
                    pending_approval=pending_approval,
                    checkpoint=checkpoint,
                    execution_profile=(
                        None
                        if execution_profile_snapshot is None
                        else execution_profile_snapshot.profile
                    ),
                )
            if session.status == SessionStatus.FAILED:
                interrupt_payload = {
                    "model_step_id": pending_approval.model_step_id,
                    "model_attempt_id": pending_approval.model_attempt_id,
                    "tool_round_id": pending_approval.tool_round_id,
                    "interruption_type": _INTERRUPTION_TYPE_TOOL_APPROVAL_REQUIRED,
                    **approval_support.bounded_pending_approval_event_payload(
                        pending_approval,
                        redactor=self._secret_redactor,
                    ),
                    "recovered": True,
                    "reason": reason,
                    "metadata": metadata,
                    "interruption_request_id": str(uuid4()),
                }
                session = await self._session_store.transition_status_and_checkpoint(
                    session.id,
                    from_statuses={SessionStatus.FAILED},
                    to_status=SessionStatus.INTERRUPTING,
                    checkpoint_transform=_checkpoint_with_pending_session_interrupt(
                        interrupt_payload, cascade_created_at=self._clock()
                    ),
                )
            session = await self._finalize_interrupting_for_recovery(
                recovery_claim_id=claim_id,
                preserve_interaction_id=preserve_interaction_id,
                session=session,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
                environment_name=environment_name,
                events=events,
                execution_profile=(
                    None
                    if execution_profile_snapshot is None
                    else execution_profile_snapshot.profile
                ),
                invocation_context=invocation_context,
            )
            if (
                abandon_unknown_tool_effects
                and unresolved_effect
                and not pending_child_ids
                and pending_tool_round is not None
                and session.status is SessionStatus.INTERRUPTED
                and not await self._pending_foreground_children_at_human_gate(
                    session=session,
                    checkpoint=checkpoint,
                    pending=pending_approval,
                    registered_agent=registered_agent,
                    include_child_actions=True,
                )
            ):
                abandoned = await self._abandon_unknown_tool_round(
                    session=session,
                    pending_round=pending_tool_round,
                    pending_approval=pending_approval,
                    emitted=events,
                    claim_id=claim_id,
                    reason=reason,
                    metadata=metadata,
                    open_below=open_below,
                )
                if abandoned is not None:
                    return self._abandoned_round_result(
                        abandoned, previous_status=previous_status, actions=actions, events=events
                    )
            actions.append(IncompleteSessionRecoveryAction.PENDING_APPROVAL)
            return IncompleteSessionRecoveryResult(
                session_id=session.id,
                previous_status=previous_status,
                status=session.status,
                actions=tuple(actions),
                events=tuple(events),
                pending_approval_id=pending_approval.approval_id,
                pending_subagent_session_ids=pending_child_ids,
                message=(
                    "Foreground children require recovery; the pending approval remains intact."
                    if pending_child_ids
                    else "External effect remains unresolved; explicit receipt reconciliation is required."
                    if unresolved_effect
                    else "Session has a pending tool approval; resolve it with ToolApprovalRequest."
                ),
            )

        pending_user_input, _resolution_intent = user_input_lifecycle_authority_from_checkpoint(
            checkpoint,
            redactor=self._secret_redactor,
            consume_on_rejection=True,
            current_run_epoch=session.run_epoch,
            runtime_session=session,
        )
        if pending_user_input is not None:
            pause_state = await self._user_input_evidence.classify_pause(
                session=session,
                checkpoint=checkpoint,
                input_id=pending_user_input.input_id,
            )
            if pause_state not in {
                UserInputPauseState.ACTIVE,
                UserInputPauseState.ANSWERING,
            }:
                raise SessionRuntimePublicationConflict(
                    "Pending user-input recovery authority changed before finalization."
                )
            # Like approval-owned rounds, a user-input pause bypasses ordinary
            # round recovery. Classify dispatched sibling effects without
            # consuming the answer or authorizing another tool invocation.
            unresolved_effect = await self._settle_retained_tool_effects(
                session=session,
                pending=pending_user_input,
                profile=None
                if execution_profile_snapshot is None
                else execution_profile_snapshot.profile,
                events=events,
            )
            pending_child_ids = ()
            if unresolved_effect:
                events.extend(
                    await self._pending_tool_round_recovery.deliver_pending_tool_effect_uncertainty(
                        session
                    )
                )
                actions.append(IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT)
                pending_child_ids = await self._pending_foreground_children_at_human_gate(
                    session=session,
                    checkpoint=checkpoint,
                    pending=pending_user_input,
                    registered_agent=registered_agent,
                )
                if pending_child_ids:
                    actions.append(IncompleteSessionRecoveryAction.PENDING_SUBAGENT)
            session = await self._finalize_interrupting_for_recovery(
                recovery_claim_id=claim_id,
                preserve_interaction_id=preserve_interaction_id,
                session=session,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
                environment_name=environment_name,
                events=events,
                execution_profile=(
                    None
                    if execution_profile_snapshot is None
                    else execution_profile_snapshot.profile
                ),
                invocation_context=invocation_context,
            )
            if (
                abandon_unknown_tool_effects
                and unresolved_effect
                and not pending_child_ids
                and session.status is SessionStatus.INTERRUPTED
                and not await self._pending_foreground_children_at_human_gate(
                    session=session,
                    checkpoint=checkpoint,
                    pending=pending_user_input,
                    registered_agent=registered_agent,
                    include_child_actions=True,
                )
            ):
                abandoned = await self._abandon_unknown_tool_round(
                    session=session,
                    pending_round=None,
                    pending_user_input=pending_user_input,
                    reason=reason,
                    metadata=metadata,
                    open_below=open_below,
                )
                if abandoned is not None:
                    return self._abandoned_round_result(
                        abandoned, previous_status=previous_status, actions=actions, events=events
                    )
            actions.append(IncompleteSessionRecoveryAction.PENDING_USER_INPUT)
            return IncompleteSessionRecoveryResult(
                session_id=session.id,
                previous_status=previous_status,
                status=session.status,
                actions=tuple(actions),
                events=tuple(events),
                pending_user_input_id=pending_user_input.input_id,
                pending_subagent_session_ids=pending_child_ids,
                message=(
                    "Foreground children require recovery; the pending user input remains intact."
                    if pending_child_ids
                    else "External effect remains unresolved; explicit receipt reconciliation is required."
                    if unresolved_effect
                    else "Session is waiting for its wake; its wake task continues it."
                    if pending_user_input.wake is not None
                    else "Session is awaiting user input; answer it with UserInputResponse."
                ),
            )

        if session.status == SessionStatus.INTERRUPTING:
            session = await self._finalize_interrupting_for_recovery(
                recovery_claim_id=claim_id,
                preserve_interaction_id=preserve_interaction_id,
                session=session,
                registered_agent=registered_agent,
                registered_environment=registered_environment,
                environment_name=environment_name,
                events=events,
                execution_profile=(
                    None
                    if execution_profile_snapshot is None
                    else execution_profile_snapshot.profile
                ),
                invocation_context=invocation_context,
            )
            actions.append(
                IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT
                if previous_status == SessionStatus.INTERRUPTING
                else IncompleteSessionRecoveryAction.INTERRUPTED_ABANDONED
            )
            actions.extend(copied_back)
        elif not actions:
            actions.append(IncompleteSessionRecoveryAction.SKIPPED_TERMINAL)

        message = "Recovered incomplete session."
        if actions == [IncompleteSessionRecoveryAction.SKIPPED_TERMINAL]:
            message = "Session is terminal; recovery skipped."
        return IncompleteSessionRecoveryResult(
            session_id=session.id,
            previous_status=previous_status,
            status=session.status,
            actions=tuple(actions),
            events=tuple(events),
            message=message,
        )

    async def _archive_unreplayable_tool_round(
        self,
        *,
        session: Session,
        pending_round: pending_rounds.PendingToolRound,
    ) -> None:
        """Retain quarantined evidence while removing it from resumable work."""

        if session.status not in _UNREPLAYABLE_TOOL_ROUND_ARCHIVE_SESSION_STATUSES:
            raise RuntimeError(
                "An unreplayable tool round can only be abandoned from a recoverable "
                "terminal or interrupting session."
            )

        def archive(
            current_session: Session,
            checkpoint: dict[str, Any] | None,
        ) -> dict[str, Any]:
            if (
                current_session.status is not session.status
                or current_session.run_epoch != session.run_epoch
            ):
                raise RuntimeError(
                    "Session changed before its unreplayable tool round was abandoned."
                )
            copied, durable_round = self._checkpoint_without_pending_tool_round(
                current_session, checkpoint, pending_round
            )
            return retain_abandoned_unreplayable_tool_round(copied, durable_round)

        taken = TakenRounds(self._session_store, session.id)
        await taken.look()
        await self._session_store.transform_checkpoint(session.id, taken.of(archive))
        await taken.withdraw(self._held_calls)

    @staticmethod
    def _abandoned_round_result(
        abandoned: Session,
        *,
        previous_status: SessionStatus,
        actions: list[IncompleteSessionRecoveryAction],
        events: list[Event],
    ) -> IncompleteSessionRecoveryResult:
        return IncompleteSessionRecoveryResult(
            session_id=abandoned.id,
            previous_status=previous_status,
            status=abandoned.status,
            actions=(
                *(
                    action
                    for action in actions
                    if action is not IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT
                ),
                IncompleteSessionRecoveryAction.ABANDONED_TOOL_EFFECT,
                *(a for a in _repair_actions(events) if a not in actions),
            ),
            events=tuple(events),
            message="Abandoned the session; its unknown tool outcomes were not dispatched again.",
        )

    def _checkpoint_without_pending_tool_round(
        self,
        session: Session,
        checkpoint: dict[str, Any] | None,
        pending_round: pending_rounds.PendingToolRound,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Remove one exact round, and its deferred assistant step, from resumable work."""

        return checkpoint_without_pending_tool_round(
            session, checkpoint, pending_round, redactor=self._secret_redactor
        )

    def _checkpoint_without_pending_approval_round(
        self,
        session: Session,
        checkpoint: dict[str, Any] | None,
        pending_round: pending_rounds.PendingToolRound,
        pending_approval: PendingToolApproval,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Remove an approval-gated round together with its approval and claim."""

        current = pending_approval_reader.pending_approval_from_checkpoint(
            checkpoint,
            redactor=self._secret_redactor,
            consume_on_rejection=True,
        )
        if current != pending_approval:
            raise RuntimeError("Pending tool approval changed before it was abandoned.")
        copied, durable_round = self._checkpoint_without_pending_tool_round(
            session, checkpoint, pending_round
        )
        copied.pop(pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY)
        copied.pop(pending_approval_reader.APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY, None)
        copied.pop(pending_approval_reader.APPROVAL_RESOLUTION_REQUEST_CHECKPOINT_KEY, None)
        copied.pop(pending_approval_reader.APPROVAL_AUTOMATIC_ATTEMPT_CHECKPOINT_KEY, None)
        return copied, durable_round

    def _checkpoint_without_pending_user_input_round(
        self,
        session: Session,
        checkpoint: dict[str, Any] | None,
        pending_user_input: PendingUserInput,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Remove a user-input pause, which owns its round, and its answer claim."""

        current, _intent = user_input_lifecycle_authority_from_checkpoint(
            checkpoint,
            redactor=self._secret_redactor,
            consume_on_rejection=True,
            current_run_epoch=session.run_epoch,
            runtime_session=session,
        )
        if current != pending_user_input:
            raise RuntimeError("Pending user input changed before it was abandoned.")
        copied = copy_durable_record(checkpoint, "checkpoint")
        durable_round = copied.pop(PENDING_USER_INPUT_CHECKPOINT_KEY)
        copied.pop(USER_INPUT_RESOLUTION_INTENT_CHECKPOINT_KEY, None)
        pop_abandoned_round_model_step_pointer(
            copied,
            model_step_id=pending_user_input.model_step_id,
            tool_round_id=pending_user_input.tool_round_id,
        )
        return copied, durable_round

    async def _retire_staged_round(
        self,
        session: Session,
        pending_round: pending_rounds.PendingToolRound,
        commit: Callable[[Session, str, AbandonedToolResults], Awaitable[Session]],
        *,
        claim_id: str | None = None,
        inactive_for_seconds: int = 0,
    ) -> Session:
        """Keep ownership from the first stage write through retirement of the round."""

        async def publish(fenced: Session, owner: str) -> Session:
            results = await self._publish_abandoned_round(fenced, owner, pending_round)
            return await commit(fenced, owner, results)

        if claim_id is not None:
            return await publish(session, claim_id)
        # Direct close and environment-free abandonment have no recovery owner.
        # Claim the exact pause at store time, including its inactivity guard.
        claim = await self._recovery_ownership.claim(
            session=session,
            required_run_epoch=session.run_epoch,
            inactive_for_seconds=inactive_for_seconds,
        )
        if claim is None:
            raise SessionStatusConflict("Session changed before its staged results were closed.")
        failure: BaseException | None = None
        try:
            return await self._recovery_ownership.run_with_heartbeat(
                claim=claim, recovery=lambda: publish(claim.session, claim.claim_id)
            )
        except BaseException as exc:
            failure = exc
            raise
        finally:
            await self._recovery_ownership.cleanup_claim(
                authority=claim.require_authority(),
                authoritative_failure=failure,
                claim_has_not_dispatched_work=True,
            )

    async def _publish_abandoned_round(
        self, session: Session, owner: str, pending_round: pending_rounds.PendingToolRound
    ) -> AbandonedToolResults:
        try:
            environment = self._resolve_registered_environment(session.environment_name)
        except KeyError:
            environment = None
        return await publish_abandoned_tool_results(
            session=session,
            claim_id=owner,
            pending_round=pending_round,
            session_store=self._session_store,
            event_writer=self._event_writer,
            redactor=self._secret_redactor,
            workspace_observation_recovery=self._workspace_observation_recovery,
            registered_environment=environment,
        )

    async def _abandon_unknown_tool_round(
        self,
        *,
        emitted: list[Event] | None = None,
        session: Session,
        pending_round: pending_rounds.PendingToolRound | None,
        reason: str,
        metadata: dict[str, Any],
        pending_approval: PendingToolApproval | None = None,
        pending_user_input: PendingUserInput | None = None,
        claim_id: str | None = None,
        inactive_for_seconds: int = 0,
        admit: Callable[[Session, dict[str, Any] | None, datetime], None] | None = None,
        open_below: Sequence[dict[str, Any]] | None = None,
    ) -> Session | None:
        """Fail an interrupted session whose round holds unknown tool outcomes.

        Each unknown effect keeps its ``outcome_unknown`` record and is never
        dispatched again. The round leaves resumable work in the same store
        transition that fails the session; recovery then publishes the
        terminal evidence and releases the environment binding. A round held
        by an approval or a user-input pause leaves together with that gate
        and its resolution claim, so nothing can resolve it afterwards.
        ``open_below`` comes from a close, which this write then is: it names what the close
        still owes, and nothing is written about that later.
        """

        held = pending_round if pending_user_input is None else pending_user_input
        if held is None:
            return None
        tool_round_id = held.tool_round_id
        tool_calls = [(call.tool_call_id, call.tool_name) for call in held.tool_calls]
        task_id = held.task_id
        unknown_tool_calls = await self._unknown_tool_calls(session, tool_round_id, tool_calls)
        if not unknown_tool_calls:
            return None
        closed: dict[str, Any] | None = None
        if open_below is not None:
            closed = {"tool_round_id": tool_round_id}
            if pending_user_input is not None:
                closed["input_id"] = pending_user_input.input_id
            elif pending_approval is not None:
                closed["approval_id"] = pending_approval.approval_id

        published: list[dict[str, str]] = []
        publication_owner: str | None = None

        def abandon(
            current_session: Session,
            checkpoint: dict[str, Any] | None,
        ) -> dict[str, Any]:
            if current_session.run_epoch != session.run_epoch:
                raise RuntimeError("Session changed before it was abandoned.")
            if pending_user_input is not None:
                copied, durable_round = self._checkpoint_without_pending_user_input_round(
                    current_session, checkpoint, pending_user_input
                )
            elif pending_approval is not None:
                assert pending_round is not None
                copied, durable_round = self._checkpoint_without_pending_approval_round(
                    current_session, checkpoint, pending_round, pending_approval
                )
            else:
                assert pending_round is not None
                copied, durable_round = self._checkpoint_without_pending_tool_round(
                    current_session, checkpoint, pending_round
                )
            if ABANDONED_SESSION_CHECKPOINT_KEY in copied:
                raise RuntimeError("Session already retains abandonment evidence.")
            if publication_owner is not None:
                claim = _incomplete_recovery_claim_from_checkpoint(copied)
                if claim is None or claim[0] != publication_owner:
                    raise SessionStatusConflict("Recovery changed before the round was closed.")
            copied[ABANDONED_SESSION_CHECKPOINT_KEY] = abandoned_session_record(
                reason=reason,
                metadata=metadata,
                tool_round=durable_round,
                published_tool_calls=published,
                unknown_tool_calls=unknown_tool_calls,
                closed=closed,
                open_below=open_below,
            )
            return copied

        if pending_round is not None and pending_round.staged_terminals:

            async def retire(
                fenced: Session, owner: str, fenced_round: AbandonedToolResults
            ) -> Session:
                nonlocal session, pending_round, publication_owner
                session = fenced
                pending_round = fenced_round.pending_round
                publication_owner = owner
                if emitted is not None:
                    emitted.extend(fenced_round.events)
                published.extend(fenced_round.published_tool_calls)
                return await self._commit_abandonment(
                    session,
                    task_id=task_id,
                    from_statuses={SessionStatus.INTERRUPTED},
                    checkpoint_transform=abandon,
                )

            return await self._retire_staged_round(
                session,
                pending_round,
                retire,
                claim_id=claim_id,
                inactive_for_seconds=inactive_for_seconds,
            )

        if admit is None:
            return await self._commit_abandonment(
                session,
                task_id=task_id,
                from_statuses={SessionStatus.INTERRUPTED},
                checkpoint_transform=abandon,
            )

        def admitted_abandon(
            current_session: Session,
            checkpoint: dict[str, Any] | None,
            store_now: datetime,
        ) -> dict[str, Any]:
            # Checked in the same store transaction as the transition, at store time.
            admit(current_session, checkpoint, store_now)
            return abandon(current_session, checkpoint)

        return await self._commit_abandonment(
            session,
            task_id=task_id,
            from_statuses={SessionStatus.INTERRUPTED},
            store_time_checkpoint_transform=admitted_abandon,
        )

    async def _unknown_tool_calls(
        self, session: Session, tool_round_id: str, tool_calls: list[tuple[str, str]]
    ) -> list[dict[str, str]]:
        """The round's calls whose outcome is uncertain: started, or settled as unknown."""

        effects = ToolEffectStateOwner(self._session_store)
        unknown = []
        for tool_call_id, tool_name in tool_calls:
            record = await effects.resolve_call(
                session, tool_round_id=tool_round_id, tool_call_id=tool_call_id
            )
            if record is not None and record.state in {"executing", "outcome_unknown"}:
                unknown.append(
                    {
                        "tool_round_id": tool_round_id,
                        "tool_call_id": tool_call_id,
                        "tool_name": tool_name,
                    }
                )
        return unknown

    async def _commit_abandonment(
        self,
        session: Session,
        *,
        task_id: str | None,
        from_statuses: set[SessionStatus],
        checkpoint_transform: Callable[[Session, dict[str, Any] | None], dict[str, Any]]
        | None = None,
        store_time_checkpoint_transform: Callable[
            [Session, dict[str, Any] | None, datetime], dict[str, Any]
        ]
        | None = None,
    ) -> Session:
        """Freeze the session's task set, then fail it with its abandonment evidence."""

        from cayu.runtime._session_abandonment_fence import (
            claim_abandonment_task_fence,
        )
        from cayu.sessions._abandonment_checkpoint import abandonment_checkpoint_publication
        from cayu.tasks._session_retention_fence import new_abandonment_plan

        plan_id = new_abandonment_plan(session.id)
        tasks = self._session_tasks.task_store

        async def release_uncommitted_abandonment() -> None:
            if tasks is None or not tasks.supports_session_closure_claims:
                return
            from cayu.runtime._checkpoint_store import load_runtime_session_checkpoint_snapshot
            from cayu.tasks._session_retention_fence import RetentionEpochConflict

            # Release this plan's claim at the unchanged epoch, so a retry can claim
            # again. A store that can't release one plan fences the epoch instead.
            plan_release = tasks.supports_session_retention_plan_release
            if not plan_release and not acquired:
                return
            while True:
                predecessor = await tasks.load_session_retention_epoch(session.id)
                current, checkpoint = await load_runtime_session_checkpoint_snapshot(
                    self._session_store, session.id
                )
                if (
                    current.instance_id != session.instance_id
                    or ABANDONED_SESSION_CHECKPOINT_KEY in (checkpoint or {})
                ):
                    return
                expected = None if predecessor is None else predecessor[0]
                try:
                    if plan_release:
                        await tasks.advance_session_retention_epoch(
                            session.id,
                            session_instance_id=session.instance_id,
                            run_epoch=session.run_epoch,
                            release_plan_id=plan_id,
                            expected_session_instance_id=expected,
                        )
                    else:
                        await tasks.advance_session_retention_epoch(
                            session.id,
                            session_instance_id=session.instance_id,
                            run_epoch=session.run_epoch + 1,
                            expected_session_instance_id=expected,
                        )
                except RetentionEpochConflict:
                    continue
                return

        taken = TakenRounds(self._session_store, session.id)
        await taken.look()
        if checkpoint_transform is not None:
            checkpoint_transform = taken.of(checkpoint_transform)
        if store_time_checkpoint_transform is not None:
            store_time_checkpoint_transform = taken.of(store_time_checkpoint_transform)
        acquired = False
        try:
            await claim_abandonment_task_fence(tasks, session, task_id=task_id, plan_id=plan_id)
            acquired = True
            with abandonment_checkpoint_publication():
                failed = await self._session_store.transition_status_and_checkpoint(
                    session.id,
                    from_statuses=from_statuses,
                    to_status=SessionStatus.FAILED,
                    checkpoint_transform=checkpoint_transform,
                    store_time_checkpoint_transform=store_time_checkpoint_transform,
                )
        except BaseException as failure:
            await self._recovery_ownership.run_cleanup_steps(
                authoritative_failure=failure,
                steps=(("release_uncommitted_abandonment", release_uncommitted_abandonment),),
            )
            raise
        await taken.withdraw(self._held_calls)
        return failed

    @staticmethod
    def _require_no_owed_copy_back(checkpoint: dict[str, Any] | None) -> None:
        """Refuse a close as failed, after which no recovery accepts the copy-back."""

        if completion_finalization.PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY in (
            checkpoint or {}
        ):
            if not _owed_copy_back.still_has_files_to_copy(
                completion_finalization.pending_completion_finalization_from_checkpoint(checkpoint)
            ):
                raise SessionStatusConflict(
                    "Session still has to finish the cleanup of its last turn; recover it first "
                    "(recover_incomplete_session), then close it."
                )
            raise SessionStatusConflict(
                "Session still has to copy its workspace back; recover it first "
                "(recover_incomplete_session), then close it. "
                + _owed_copy_back.GO_ON_WITHOUT_FILES
            )

    async def settle_closed_subagent_calls(
        self,
        session: Session,
        record: dict[str, Any],
        *,
        superseded: Callable[[Session], Awaitable[bool]],
    ) -> None:
        """See ``_closed_subagent_calls.settle_closed_subagent_calls``."""

        await _closed_subagent_calls.settle_closed_subagent_calls(
            store=self._session_store,
            writer=self._event_writer,
            session=session,
            record=record,
            superseded=superseded,
        )

    async def finish_interruption(self, session: Session) -> bool:
        """Publish what an interrupted session's stopped process left of its interruption.

        Closing would write a failure over it, and the evidence would contradict itself. This
        publishes what is already decided, so it needs neither the environment nor the
        execution profile. Returns whether there was anything to finish; the session's run
        epoch has moved then. Raises ``InterruptionUnfinished`` while somebody else finishes it.
        """

        if session.status is not SessionStatus.INTERRUPTED or not owes_interruption(
            await self._session_store.load_checkpoint(session.id)
        ):
            return False
        if self._session_control.has_active_tasks(session.id, exclude_current_control_task=True):
            raise InterruptionUnfinished
        try:
            repaired = await self.terminal_finalization.repair_owned(
                session=session,
                inactive_for_seconds=None,
                previous_status=session.status,
                required_run_epoch=session.run_epoch,
                raises_while_ending=True,
            )
        except SessionRunEnding as ending:
            raise InterruptionUnfinished from ending
        if IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_EVIDENCE not in repaired.actions:
            raise InterruptionUnfinished
        return True

    async def require_finishable_interruption(
        self, session: Session, checkpoint: dict[str, Any] | None
    ) -> None:
        """Refuse what ``finish_interruption`` would refuse now, changing nothing."""

        if session.status is not SessionStatus.INTERRUPTED or not owes_interruption(checkpoint):
            return
        if self._session_control.has_active_tasks(session.id, exclude_current_control_task=True):
            raise InterruptionUnfinished
        free = False

        def look(
            _current_session: Session, current: dict[str, Any] | None, store_now: datetime
        ) -> None:
            nonlocal free
            free = _active_unexpired_incomplete_recovery_claim_id(current, now=store_now) is None
            return None  # Writes nothing.

        try:
            # The conditions a recovery claims it under, read at store time.
            await self._session_store.reserve_stalled_run_recovery(
                session.id,
                statuses={session.status},
                inactive_for_seconds=None,
                checkpoint_transform=look,
            )
        except SessionRunEnding as ending:
            raise InterruptionUnfinished from ending
        if not free:
            raise InterruptionUnfinished

    async def close_waiting_session(
        self,
        session_id: str,
        *,
        emitted: list[Event] | None = None,
        reason: str,
        metadata: dict[str, Any],
        waiting_on: str | None = None,
        check_only: bool = False,
        publishes_owed_outcome: bool = False,
        unanswered_at_run_epoch: int | None = None,
        open_below: Sequence[dict[str, Any]] | None = None,
        as_found: Session | None = None,
    ) -> Session:
        """Fail a pending or interrupted session that nothing will continue.

        This is how a person ends a session that waits on them, such as one paused on
        a question or an approval it can no longer resume from. Whatever round its
        pause holds leaves resumable work in the same store transition that fails the
        session, together with the approval or question and any claim to resolve it,
        so nothing can answer or continue it afterwards. A call of that round with an
        uncertain outcome keeps its ``outcome_unknown`` record and is listed as
        unknown. Transcript, events and evidence are kept. Recovery then publishes the
        terminal ``session.failed`` and releases the environment binding.

        The transition is fenced like abandonment: it commits only from ``pending`` or
        ``interrupted`` at the same run epoch, after the session's terminal task set
        is frozen, so a resumption that started first wins and one that starts later
        is refused. With ``waiting_on``, the session must still wait on that approval
        or input, so a pause that replaced it is not closed instead. A sleeping
        session is refused; its interruption cancels the wake. Raises
        ``SessionStatusConflict`` otherwise. ``check_only`` runs these checks and
        returns the session without changing it; ``publishes_owed_outcome`` says that the
        caller publishes the outcome of a turn whose process died before it closes the session.

        ``unanswered_at_run_epoch`` closes only what nobody answered and nothing can
        continue: the session is still interrupted at that run epoch, no decision has been
        claimed, and it holds nothing except the approval ``waiting_on`` names.

        ``open_below`` names the sessions that were open below it, which the caller
        closes next; the record keeps them for a close that stops before that, and is empty
        if that is somebody else's to do. ``as_found``
        is the session as a close above it read it: one that went on since isn't closed.
        """

        from cayu.sessions import _foreground_child_checkpoint as foreground_child_checkpoint

        session = await self._session_store.load(session_id)
        if session is None:
            raise KeyError(f"Session not found: {session_id}")
        closable = {SessionStatus.PENDING, SessionStatus.INTERRUPTED}
        if session.status not in closable:
            raise SessionStatusConflict(
                f"Only a pending or interrupted session can be closed; this one is "
                f"{session.status.value}."
            )
        if as_found is not None and (session.instance_id, session.run_epoch) != (
            as_found.instance_id,
            as_found.run_epoch,
        ):
            raise SessionStatusConflict("Session went on before it was closed.")
        checkpoint = await self._session_store.load_checkpoint(session.id)

        def require_unanswered(session: Session, checkpoint: dict[str, Any] | None) -> None:
            if unanswered_at_run_epoch is None:
                return
            held = held_work(checkpoint)
            if waiting_on is not None:
                held -= {
                    pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
                    pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY,
                }
            if (
                held
                or session.status is not SessionStatus.INTERRUPTED
                or session.run_epoch != unanswered_at_run_epoch
            ):
                raise SessionStatusConflict("Session was answered or continued.")

        require_unanswered(session, checkpoint)
        if ABANDONED_SESSION_CHECKPOINT_KEY in (checkpoint or {}):
            raise SessionStatusConflict("Session was already abandoned.")
        if PENDING_WAKE_CHECKPOINT_KEY in (checkpoint or {}):
            raise SessionStatusConflict("A sleeping session is interrupted, not closed.")
        if _PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY in (checkpoint or {}):
            raise SessionStatusConflict(
                "Session has an incomplete background interruption cascade. "
                "Retry the interruption before closing it."
            )
        self._require_no_owed_copy_back(checkpoint)
        if (
            not publishes_owed_outcome
            and owed_decision_of_status(checkpoint, session.status) is not None
        ):
            # The store refuses the close until then. A parent asks before it closes itself.
            raise SessionStatusConflict(
                "The session has just stopped, and its outcome isn't published yet; "
                "close it again in a moment."
            )
        pending_user_input, _intent = user_input_lifecycle_authority_from_checkpoint(
            checkpoint,
            redactor=self._secret_redactor,
            consume_on_rejection=True,
            current_run_epoch=session.run_epoch,
            runtime_session=session,
        )
        pending_approval = pending_approval_reader.pending_approval_from_checkpoint(
            checkpoint,
            redactor=self._secret_redactor,
            consume_on_rejection=True,
        )
        pending_round = pending_round_reader.pending_tool_round_from_checkpoint(
            checkpoint,
            redactor=self._secret_redactor,
            consume_on_rejection=True,
            runtime_session=session,
        )
        if pending_approval is not None and pending_round is None:
            raise SessionStatusConflict("Pending tool approval has no durable tool round.")
        held = pending_user_input if pending_user_input is not None else pending_round
        closed: dict[str, Any] = {}
        unknown_tool_calls: list[dict[str, str]] = []
        if held is not None:
            closed["tool_round_id"] = held.tool_round_id
            if pending_user_input is not None:
                closed["input_id"] = pending_user_input.input_id
            elif pending_approval is not None:
                closed["approval_id"] = pending_approval.approval_id
            unknown_tool_calls = await self._unknown_tool_calls(
                session,
                held.tool_round_id,
                [(call.tool_call_id, call.tool_name) for call in held.tool_calls],
            )
        if waiting_on is not None and waiting_on not in {
            closed.get("input_id"),
            closed.get("approval_id"),
        }:
            raise SessionStatusConflict("Session no longer waits on that approval or question.")
        if check_only:
            return session
        if held is not None:
            # A call without an effect record can wait for manual recovery too, and ends here.
            named = {call["tool_call_id"] for call in unknown_tool_calls}
            waiting = await self._session_store.query_pending_actions(
                PendingActionQuery(session_id=session.id)
            )
            unknown_tool_calls.extend(
                {
                    "tool_round_id": held.tool_round_id,
                    "tool_call_id": action.tool_call_id,
                    "tool_name": action.tool_name,
                }
                for action in waiting.actions
                if action.kind is PendingActionKind.MANUAL_RECOVERY
                and action.round_id == held.tool_round_id
                and action.tool_call_id is not None
                and action.tool_name is not None
                and action.tool_call_id not in named
            )

        published: list[dict[str, str]] = []
        publication_owner: str | None = None

        def close(current_session: Session, current: dict[str, Any] | None) -> dict[str, Any]:
            assert session is not None
            if (current_session.instance_id, current_session.run_epoch) != (
                session.instance_id,
                session.run_epoch,
            ):
                raise SessionStatusConflict("Session changed before it was closed.")
            require_unanswered(current_session, current)
            if pending_user_input is not None:
                copied, durable_round = self._checkpoint_without_pending_user_input_round(
                    current_session, current, pending_user_input
                )
            elif pending_approval is not None:
                assert pending_round is not None
                copied, durable_round = self._checkpoint_without_pending_approval_round(
                    current_session, current, pending_round, pending_approval
                )
            elif pending_round is not None:
                copied, durable_round = self._checkpoint_without_pending_tool_round(
                    current_session, current, pending_round
                )
            else:
                if any(
                    key in (current or {})
                    for key in (
                        PENDING_USER_INPUT_CHECKPOINT_KEY,
                        pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
                        pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY,
                        PENDING_WAKE_CHECKPOINT_KEY,
                    )
                ):
                    raise SessionStatusConflict("Session paused again before it was closed.")
                copied, durable_round = copy_durable_record(current or {}, "checkpoint"), {}
            if ABANDONED_SESSION_CHECKPOINT_KEY in copied:
                raise SessionStatusConflict("Session was already abandoned.")
            if _PENDING_INTERRUPTION_CASCADE_CHECKPOINT_KEY in copied:
                raise SessionStatusConflict(
                    "Session has an incomplete background interruption cascade. "
                    "Retry the interruption before closing it."
                )
            if owes_interruption(copied):
                raise InterruptionUnfinished
            self._require_no_owed_copy_back(copied)
            # Its children are closed next; nothing will deliver to this wait.
            copied.pop(foreground_child_checkpoint.FOREGROUND_CHILD_WAIT_KEY, None)
            if publication_owner is not None:
                claim = _incomplete_recovery_claim_from_checkpoint(copied)
                if claim is None or claim[0] != publication_owner:
                    raise SessionStatusConflict("Recovery changed before the round was closed.")
            copied[ABANDONED_SESSION_CHECKPOINT_KEY] = abandoned_session_record(
                reason=reason,
                metadata=metadata,
                tool_round=durable_round,
                published_tool_calls=published,
                unknown_tool_calls=unknown_tool_calls,
                closed=closed,
                # Decided by a person whose process was lost before an event said so.
                approval_decision=(
                    None
                    if pending_approval is None
                    else approval_support.claimed_decision_record(
                        pending_approval, current, self._clock()
                    )
                ),
                open_below=open_below,
            )
            return copied

        if pending_round is not None and pending_round.staged_terminals:

            async def retire(
                fenced: Session, owner: str, fenced_round: AbandonedToolResults
            ) -> Session:
                nonlocal session, pending_round, publication_owner
                nonlocal unanswered_at_run_epoch
                if unanswered_at_run_epoch is not None:
                    unanswered_at_run_epoch = fenced.run_epoch
                session = fenced
                pending_round = fenced_round.pending_round
                publication_owner = owner
                if emitted is not None:
                    emitted.extend(fenced_round.events)
                published.extend(fenced_round.published_tool_calls)
                return await self._commit_abandonment(
                    session,
                    task_id=fenced_round.pending_round.task_id,
                    from_statuses=closable,
                    checkpoint_transform=close,
                )

            try:
                return await self._retire_staged_round(session, pending_round, retire)
            except SessionStatusConflict as exc:
                if publication_owner is not None:
                    raise StagedRetirementConflict(str(exc)) from exc
                raise

        try:
            return await self._commit_abandonment(
                session,
                task_id=None if held is None else held.task_id,
                from_statuses=closable,
                checkpoint_transform=close,
            )
        except RuntimeError as exc:
            # A pause that changed under the close is a conflict for the caller.
            raise SessionStatusConflict(str(exc)) from exc

    async def abandon_without_environment(
        self,
        expected: Session,
        *,
        emitted: list[Event] | None = None,
        reason: str,
        metadata: dict[str, Any],
        inactive_for_seconds: int,
    ) -> Session:
        """Abandon an interrupted session whose environment isn't registered here.

        For ``SessionAbandonment.abandon`` once ordinary recovery refused the
        session because this application has no registration of its environment,
        such as a per-run environment only the process that ran the session
        registered, or one an earlier release had. Abandoning continues nothing,
        so it needs neither the environment nor the session's execution profile:
        the session fails in the same fenced transition as an abandonment by
        recovery, from ``interrupted`` at the same run epoch, and each unknown
        call keeps its ``outcome_unknown`` record. Recovery then publishes the
        terminal evidence; the environment binding stays recorded, to be released
        where the environment is registered.

        ``expected`` is the session as it was read before ordinary recovery
        refused it; a session that changed since (another recovery claimed it, for
        example) is not abandoned. A live owner, a live recovery claim, or activity
        within ``inactive_for_seconds`` of store time refuses it, checked atomically
        before the abandonment claims the task set, and the transition checks the
        claim again. Only a plain round of unknown tool outcomes is
        abandoned this way. A session that is not interrupted, sleeps, waits on an
        approval or a question, or holds no unknown outcome raises
        ``SessionStatusConflict``, as do the refusals above.
        """

        session = await self._session_store.load(expected.id)
        if session is None:
            raise KeyError(f"Session not found: {expected.id}")
        if (session.instance_id, session.run_epoch) != (expected.instance_id, expected.run_epoch):
            raise SessionStatusConflict("Session changed before it was abandoned.")
        unavailable = (
            f"The session's environment {session.environment_name!r} isn't registered in "
            "this application"
        )
        if session.status is not SessionStatus.INTERRUPTED:
            raise SessionStatusConflict(
                f"{unavailable}, and only an interrupted session can be abandoned without "
                f"it; this one is {session.status.value}."
            )
        checkpoint = await self._session_store.load_checkpoint(session.id)
        if ABANDONED_SESSION_CHECKPOINT_KEY in (checkpoint or {}):
            raise SessionStatusConflict("Session was already abandoned.")
        pending_round = pending_round_reader.pending_tool_round_from_checkpoint(
            checkpoint,
            redactor=self._secret_redactor,
            consume_on_rejection=True,
            runtime_session=session,
        )
        if (
            pending_round is None
            or PENDING_WAKE_CHECKPOINT_KEY in (checkpoint or {})
            or PENDING_USER_INPUT_CHECKPOINT_KEY in (checkpoint or {})
            or pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY in (checkpoint or {})
        ):
            raise SessionStatusConflict(
                f"{unavailable}, and without it only a session stopped on unknown tool "
                "outcomes can be abandoned; this one waits on something else."
            )

        checked_activity: datetime | None = None

        def check(
            current_session: Session, current: dict[str, Any] | None, store_now: datetime
        ) -> None:
            nonlocal checked_activity
            unclaimed(current_session, current, store_now)
            checked_activity = current_session.last_activity_at
            return None  # Writes nothing.

        def unclaimed(
            current_session: Session, current: dict[str, Any] | None, store_now: datetime
        ) -> None:
            if (current_session.instance_id, current_session.run_epoch) != (
                session.instance_id,
                session.run_epoch,
            ):
                raise RuntimeError("Session changed before it was abandoned.")
            if _active_unexpired_incomplete_recovery_claim_id(current, now=store_now):
                raise RuntimeError("Another recovery owns the session; it was left alone.")

        def admit(
            current_session: Session, current: dict[str, Any] | None, store_now: datetime
        ) -> None:
            unclaimed(current_session, current, store_now)
            if inactive_for_seconds and current_session.last_activity_at != checked_activity:
                # Activity since the store-time check.
                raise RuntimeError(
                    f"Session had activity within the last {inactive_for_seconds} seconds."
                )

        # Refuse a live owner, a live recovery claim or recent activity at store time
        # before the abandonment claims the session's task set.
        try:
            await self._session_store.reserve_stalled_run_recovery(
                session.id,
                statuses={SessionStatus.INTERRUPTED},
                inactive_for_seconds=inactive_for_seconds,
                checkpoint_transform=check,
            )
        except RuntimeError as exc:
            raise SessionStatusConflict(str(exc)) from exc
        if checked_activity is None:
            raise SessionStatusConflict(
                f"Session had activity within the last {inactive_for_seconds} seconds, or "
                "changed before it was abandoned."
            )
        try:
            abandoned = await self._abandon_unknown_tool_round(
                session=session,
                pending_round=pending_round,
                reason=reason,
                metadata=metadata,
                admit=admit,
                emitted=emitted,
                inactive_for_seconds=inactive_for_seconds,
            )
        except RuntimeError as exc:
            # The session resumed, its pause changed, or another recovery claimed it.
            raise SessionStatusConflict(str(exc)) from exc
        if abandoned is None:
            raise SessionStatusConflict(
                f"{unavailable}, and its paused round holds no unknown tool outcome to abandon."
            )
        return abandoned

    async def abandon_failed_round(
        self,
        expected: Session,
        *,
        reason: str,
        metadata: dict[str, Any],
        inactive_for_seconds: int,
    ) -> Session:
        """Abandon the round of unknown tool outcomes a failed session still retains.

        A session can fail after one of its tool calls started and before that call
        recorded how it ended, as when its run is refused or its process dies part
        way. Its terminal ``session.failed`` is already durable, but its checkpoint
        keeps the round, so the call stays a recovery item and the round could still
        be recovered and continued. Abandoning it continues nothing and needs neither
        the environment nor the call's arguments: in one fenced transition that keeps
        the session ``failed`` at the same run epoch, the round leaves resumable work
        and the abandonment record retains it, with each call whose outcome is unknown
        (``after_failure`` names when). Each such call keeps its ``outcome_unknown``
        record and is never dispatched again. No second ``session.failed`` is
        published: the session's own failure stays its terminal evidence.

        ``expected`` is the session as it was read before. A session that changed
        since, isn't ``failed``, was already abandoned, waits on an approval, a
        question or a wake, holds no round with an unknown outcome, has a live owner
        or another recovery's live claim, or had activity within
        ``inactive_for_seconds`` of store time raises ``SessionStatusConflict``.
        """

        session = await self._session_store.load(expected.id)
        if session is None:
            raise KeyError(f"Session not found: {expected.id}")
        if (session.instance_id, session.run_epoch) != (expected.instance_id, expected.run_epoch):
            raise SessionStatusConflict("Session changed before it was abandoned.")
        if session.status is not SessionStatus.FAILED:
            raise SessionStatusConflict(
                f"Only a failed session's retained round can be abandoned this way; this one "
                f"is {session.status.value}."
            )
        checkpoint = await self._session_store.load_checkpoint(session.id)
        if ABANDONED_SESSION_CHECKPOINT_KEY in (checkpoint or {}):
            raise SessionStatusConflict("Session was already abandoned.")
        pending_round = pending_round_reader.pending_tool_round_from_checkpoint(
            checkpoint,
            redactor=self._secret_redactor,
            consume_on_rejection=True,
            runtime_session=session,
        )
        if (
            pending_round is None
            or PENDING_WAKE_CHECKPOINT_KEY in (checkpoint or {})
            or PENDING_USER_INPUT_CHECKPOINT_KEY in (checkpoint or {})
            or pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY in (checkpoint or {})
        ):
            raise SessionStatusConflict(
                "Only a failed session that retains a round of unknown tool outcomes can be "
                "abandoned this way; this one waits on something else."
            )
        if await self.execution_owner(session) == "live":
            raise SessionStatusConflict("The session's owner is live; it was left alone.")
        unknown_tool_calls = await self._failed_round_unknown_calls(session, pending_round)
        if not unknown_tool_calls:
            raise SessionStatusConflict(
                "The failed session's retained round holds no unknown tool outcome to abandon."
            )

        checked_activity: datetime | None = None

        def unclaimed(
            current_session: Session, current: dict[str, Any] | None, store_now: datetime
        ) -> None:
            if (current_session.instance_id, current_session.run_epoch) != (
                session.instance_id,
                session.run_epoch,
            ):
                raise RuntimeError("Session changed before it was abandoned.")
            if _active_unexpired_incomplete_recovery_claim_id(current, now=store_now):
                raise RuntimeError("Another recovery owns the session; it was left alone.")

        def check(
            current_session: Session, current: dict[str, Any] | None, store_now: datetime
        ) -> None:
            nonlocal checked_activity
            unclaimed(current_session, current, store_now)
            checked_activity = current_session.last_activity_at
            return None  # Writes nothing.

        # Refuse another recovery's live claim or recent activity at store time before
        # the abandonment claims the session's task set.
        try:
            await self._session_store.reserve_stalled_run_recovery(
                session.id,
                statuses={SessionStatus.FAILED},
                inactive_for_seconds=inactive_for_seconds,
                checkpoint_transform=check,
            )
        except RuntimeError as exc:
            raise SessionStatusConflict(str(exc)) from exc
        if checked_activity is None:
            raise SessionStatusConflict(
                f"Session had activity within the last {inactive_for_seconds} seconds, or "
                "changed before it was abandoned."
            )

        def abandon(
            current_session: Session, current: dict[str, Any] | None, store_now: datetime
        ) -> dict[str, Any]:
            # Checked again in the same store transaction as the transition.
            unclaimed(current_session, current, store_now)
            if inactive_for_seconds and current_session.last_activity_at != checked_activity:
                raise RuntimeError(
                    f"Session had activity within the last {inactive_for_seconds} seconds."
                )
            copied, durable_round = self._checkpoint_without_pending_tool_round(
                current_session, current, pending_round
            )
            if ABANDONED_SESSION_CHECKPOINT_KEY in copied:
                raise RuntimeError("Session already retains abandonment evidence.")
            copied[ABANDONED_SESSION_CHECKPOINT_KEY] = abandoned_session_record(
                reason=reason,
                metadata=metadata,
                tool_round=durable_round,
                unknown_tool_calls=unknown_tool_calls,
                after_failure={"abandoned_at": store_now.isoformat()},
            )
            return copied

        try:
            return await self._commit_abandonment(
                session,
                task_id=pending_round.task_id,
                from_statuses={SessionStatus.FAILED},
                store_time_checkpoint_transform=abandon,
            )
        except RuntimeError as exc:
            # The session was recovered, changed, or another recovery claimed it.
            raise SessionStatusConflict(str(exc)) from exc

    async def _failed_round_unknown_calls(
        self, session: Session, pending_round: pending_rounds.PendingToolRound
    ) -> list[dict[str, str]]:
        """The retained round's calls whose outcome is unknown.

        Those whose effect record is unknown, and every call of the round the
        pending-action read would hold for manual recovery: one that started and
        published no valid terminal result, or whose evidence is malformed or
        contradictory. A call without an effect record (one that declares no external
        effect) is unknown too once it started and nothing recorded how it ended.
        """

        calls = [(call.tool_call_id, call.tool_name) for call in pending_round.tool_calls]
        unknown = await self._unknown_tool_calls(session, pending_round.tool_round_id, calls)
        named = {call["tool_call_id"] for call in unknown}
        records: list[EventRecord] = []
        after: int | None = None
        while True:
            page = await self._session_store.query_events(
                EventQuery(
                    session_id=session.id,
                    event_types=_FAILED_ROUND_LEDGER_EVENT_TYPES,
                    after_sequence=after,
                    order_by=EventOrder.SEQUENCE_ASC,
                    limit=_FAILED_ROUND_LEDGER_PAGE,
                )
            )
            # Only the round's events, compacted, outlive their page.
            records.extend(
                kept
                for record in page
                if (kept := round_evidence_record(record, pending_round)) is not None
            )
            if len(page) < _FAILED_ROUND_LEDGER_PAGE:
                break
            after = page[-1].sequence
        unresolved = unresolved_round_call_ids(records, pending_round)
        unknown.extend(
            {
                "tool_round_id": pending_round.tool_round_id,
                "tool_call_id": tool_call_id,
                "tool_name": tool_name,
            }
            for tool_call_id, tool_name in calls
            if tool_call_id in unresolved and tool_call_id not in named
        )
        return unknown

    async def execution_owner(self, session: Session) -> Literal["live", "lost", "unattested"]:
        """What the store attests about the owner of the session's current run.

        ``live`` when this process runs the session or the store records a live owner
        for the run; ``lost`` when it records an owner for this run whose lease lapsed
        or whose process died, or only the expired claim of the recovery that fenced it;
        ``unattested`` when it records none (a custom store,
        or a run an older release started), which proves nothing either way.
        """

        if self._session_control.has_active_tasks(session.id):
            return "live"
        if not self._session_store.supports_session_execution:
            return "unattested"
        # Owner liveness only: the public projection reports a retained approval or
        # question as waiting, which would hide a dead owner of the approved run.
        execution = await self._session_store._inspect_session_execution_owner(session.id)
        if execution.state == "executing":
            return "live"
        if execution.state == "owner_lost" and execution.run_epoch == session.run_epoch:
            return "lost"
        return "unattested"

    async def abandon_orphaned_without_environment(
        self,
        expected: Session,
        *,
        reason: str,
        metadata: dict[str, Any],
        inactive_for_seconds: int,
        closed: dict[str, str] | None = None,
        open_below: Sequence[dict[str, Any]] | None = None,
    ) -> tuple[Session, AbandonedToolResults | None]:
        """Fail a running session whose owner is gone and whose environment isn't here.

        For a session a lost worker left ``running`` or ``interrupting`` (for example
        one a deploy cut off) where ordinary recovery can't take it over because this
        application has no registration of its environment or of its provider, or
        because the session's execution profile changed. The
        caller has proved the owner gone (``execution_owner`` is ``lost``, or every task
        of the session finished).
        The session's run is fenced under a recovery claim, which a live owner or
        activity within ``inactive_for_seconds`` of store time refuses; each tool call
        it was running keeps an ``outcome_unknown`` record and is listed as unknown;
        a model call it was making (an assistant turn, a context compaction or an
        auxiliary call) is abandoned too (``_orphaned_model_call``): one that reached
        its provider has an unknown outcome and its budget reservations are charged at
        their reserved amount; a background provider operation is first cancelled
        through its provider's operation adapter; an answer the provider gave that
        wasn't published yet is published, its budget settled from its usage; and a
        provider-operation disposition the run accepted and didn't finish has its
        source call charged and is retired. A tool result the run staged and didn't
        publish is published (``publish_abandoned_tool_results``), with its result
        withheld when its after-tool hooks hadn't run. The abandonment record lists each, and
        the session fails as abandoned in the same fenced transition, which
        ``closed`` marks as a person's close, with ``open_below``, what that still owes. Its terminal ``session.failed`` is
        published under the same claim, and settling the run's interaction then
        settles the abandoned model call's stage. Abandoning continues nothing, so it
        needs neither the environment nor a model: the environment binding and any
        allocation the run started stay recorded, to be released where the
        environment is registered.

        ``expected`` is the session as read before ordinary recovery refused it. A
        session that changed since, is paused on an approval, a question or a wake,
        or stopped inside a background provider operation whose provider isn't
        registered here, raises ``SessionStatusConflict``, which names it and the
        way forward. Returns the failed session and what publishing the staged tool
        results did, if the run had a tool round.
        """

        session = await self._session_store.load(expected.id)
        if session is None:
            raise KeyError(f"Session not found: {expected.id}")
        if (session.instance_id, session.run_epoch) != (expected.instance_id, expected.run_epoch):
            raise SessionStatusConflict("Session changed before it was abandoned.")
        unavailable = self.unavailable_here(session)
        running = {SessionStatus.RUNNING, SessionStatus.INTERRUPTING}
        if session.status not in running:
            raise SessionStatusConflict(
                f"Only a running session's run can be abandoned this way; this one is "
                f"{session.status.value}."
            )
        checkpoint = await self._session_store.load_checkpoint(session.id)
        owes_copy_back = await self._session_finalization.published_stop_owes_copy_back(
            session, checkpoint
        )
        settled = settled_invocation_terminal_decision_from_checkpoint(checkpoint)
        require_undecided = functools.partial(
            _require_undecided_orphan,
            owes_nothing=(
                settled.terminal_event_id
                if settled is not None and owes_copy_back is False
                else None
            ),
        )
        require_undecided(session, checkpoint)
        if ABANDONED_SESSION_CHECKPOINT_KEY in (checkpoint or {}):
            raise SessionStatusConflict("Session was already abandoned.")
        if any(
            key in (checkpoint or {})
            for key in (
                PENDING_WAKE_CHECKPOINT_KEY,
                PENDING_USER_INPUT_CHECKPOINT_KEY,
                pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
            )
        ):
            raise SessionStatusConflict(
                f"{unavailable}, and the session waits on an approval, a question or a wake."
            )
        model_call = await self._orphaned_model_call(session, unavailable=unavailable)
        disposition = await self._orphaned_disposition(session)
        pending_round = pending_round_reader.pending_tool_round_from_checkpoint(
            checkpoint,
            redactor=self._secret_redactor,
            consume_on_rejection=True,
            runtime_session=session,
        )
        claim = await self._recovery_ownership.claim(
            session=session,
            inactive_for_seconds=inactive_for_seconds,
            execution_profile_snapshot=active_invocation_execution_profile_from_checkpoint(
                checkpoint
            ),
            # Recheck before advancing the epoch or settling any model or tool work.
            checkpoint_transform=require_undecided,
            required_run_epoch=session.run_epoch,
        )
        if claim is None:
            raise SessionStatusConflict(
                "The session's owner is live, another recovery owns the session, or it had "
                f"activity within the last {inactive_for_seconds} seconds; it was left alone."
            )
        failure: BaseException | None = None
        try:
            return await self._recovery_ownership.run_with_heartbeat(
                claim=claim,
                recovery=lambda: self._abandon_claimed_orphan(
                    claim,
                    model_call=model_call,
                    disposition=disposition,
                    pending_round=pending_round,
                    reason=reason,
                    metadata=metadata,
                    closed=closed,
                    open_below=open_below,
                    require_undecided=require_undecided,
                ),
            )
        except BaseException as exc:
            failure = exc
            raise
        finally:
            await self._recovery_ownership.cleanup_claim(
                authority=claim.require_authority(),
                authoritative_failure=failure,
                claim_has_not_dispatched_work=True,
            )

    async def release_abandoned_model_call_invocation(self, session_id: str) -> None:
        """Release the invocation an abandonment inside a model call stopped holding.

        An orphan abandoned inside a model call fails first and releases its
        invocation when its recovery claim ends; the call's stage then settles with
        the run's interaction under the released invocation. A process that died in
        between left the invocation held under a claim that has since lapsed, and
        ordinary recovery leaves a model call that reached its provider to manual
        recovery. This takes a new claim on the failed session and releases it,
        dispatching nothing, so the recorded call can settle. Does nothing unless the
        session failed with the stage its abandonment record names still active and
        its invocation still held. Raises ``SessionStatusConflict`` while another
        recovery holds a live claim on it.
        """

        session = await self._session_store.load(session_id)
        if session is None or session.status is not SessionStatus.FAILED:
            return
        checkpoint = await self._session_store.load_checkpoint(session_id)
        record = abandoned_session_from_checkpoint(checkpoint)
        model_call = None if record is None else record.get("model_call")
        profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
        if (
            model_call is None
            or profile is None
            or active_invocation_execution_profile_is_released(
                profile, session_id=session.id, run_epoch=session.run_epoch
            )
        ):
            return
        active = await self._session_store.load_active_model_completion_stage(session_id)
        if active is None or active.stage.stage_id != model_call["stage_id"]:
            return
        claim = await self._recovery_ownership.claim(
            session=session,
            inactive_for_seconds=0,
            execution_profile_snapshot=profile,
            required_run_epoch=session.run_epoch,
        )
        if claim is None:
            raise SessionStatusConflict(
                "Another recovery owns the abandoned session; it finishes the abandonment."
            )
        await self._recovery_ownership.cleanup_claim(
            authority=claim.require_authority(),
            authoritative_failure=None,
            claim_has_not_dispatched_work=True,
        )

    async def finish_abandoned_workspace_observations(self, session_id: str) -> tuple[Event, ...]:
        """Close the workspace observations an abandonment left open with its round.

        Abandoning retires the session's pending tool round into its abandonment
        record, but the workspace observation of a call in that round, such as one a
        lost worker was running, stays open. Ordinary recovery refuses an observation
        without its pending round, so this closes each one as recovery closes a lost
        worker's, with the round the record retains as its authority. Where the
        environment isn't registered here, its artifacts stay unverified and it ends
        incomplete or ambiguous. No tool or model work is dispatched. It takes no
        recovery claim: the session failed as abandoned, so nothing runs or resumes it,
        and each observation's transition commits only from the state it read. A
        concurrent finisher that closed them first wins; this one then returns no
        events. Does nothing unless the session failed as abandoned with open
        observations and no pending round.
        """

        session = await self._session_store.load(session_id)
        if session is None or session.status is not SessionStatus.FAILED:
            return ()
        checkpoint = await self._session_store.load_checkpoint(session_id)
        record = abandoned_session_from_checkpoint(checkpoint)
        if (
            record is None
            or not workspace_observations_from_checkpoint(checkpoint)
            or pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY in (checkpoint or {})
        ):
            return ()
        retired_round = pending_round_reader.pending_tool_round_from_checkpoint(
            {pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY: record["tool_round"]},
            redactor=self._secret_redactor,
            consume_on_rejection=True,
            runtime_session=session,
        )
        if retired_round is None:
            # Nothing retains the round the observations belong to.
            return ()
        profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
        try:
            registered_environment = self._resolve_registered_environment(session.environment_name)
        except KeyError:
            registered_environment = None
        windows = set(workspace_observations_from_checkpoint(checkpoint))
        try:
            return await self._workspace_observation_recovery.recover_workspace_observations(
                session=session,
                registered_environment=registered_environment,
                execution_profile_snapshot=profile,
                retired_round=retired_round,
            )
        except Exception:
            # A concurrent finisher's terminal event differs from this one's only in
            # its time, so this publication conflicts once that one committed.
            if not await self._workspace_observations_finalized(session_id, windows):
                raise
            return ()

    async def _workspace_observations_finalized(self, session_id: str, windows: set[str]) -> bool:
        """Whether each of ``windows`` is closed and has its terminal event."""

        checkpoint = await self._session_store.load_checkpoint(session_id)
        if windows & set(workspace_observations_from_checkpoint(checkpoint)):
            return False
        finalized = {
            record.event.payload.get("window_id")
            for record in await self._session_store.query_events(
                EventQuery(
                    session_id=session_id,
                    event_type=EventType.WORKSPACE_OBSERVATION_FINALIZED,
                    # A concurrent finisher's terminal events are the newest.
                    order_by=EventOrder.SEQUENCE_DESC,
                    limit=len(windows) + 100,
                )
            )
        }
        return windows <= finalized

    def unavailable_here(self, session: Session) -> str:
        """Name what this application lacks that ordinary recovery of ``session`` needs."""

        if session.environment_name is not None:
            try:
                self._resolve_registered_environment(session.environment_name)
            except KeyError:
                return (
                    f"The session's environment {session.environment_name!r} isn't "
                    "registered in this application"
                )
        try:
            self._resolve_registered_provider(session.provider_name)
        except ProviderNotRegistered:
            return f"The session's provider {session.provider_name!r} isn't registered in this application"
        return "The session's execution profile changed"

    async def _orphaned_model_call(
        self, session: Session, *, unavailable: str
    ) -> _OrphanedModelCall | None:
        """The model call a lost run left unfinished, if any.

        Abandoning the run settles it without the environment, which is needed only
        to continue the run: an assistant turn, a context compaction or an
        auxiliary call. One that never reached its provider had no effect. One that
        did has an unknown outcome, like a tool call the run was making, and is
        never made again. An answer the provider gave that isn't published yet is
        published. A background provider operation is cancelled through its
        provider's operation adapter first, which the application must register.

        Refuses, naming it, a background provider operation whose provider isn't
        registered here in background mode, with the way forward.
        """

        store = self._session_store
        active = await store.load_active_model_completion_stage(session.id)
        if active is None:
            return None
        stage = active.stage
        if stage.state == "completed":
            return _OrphanedModelCall(stage=stage, dispatched=True)
        dispatched = (
            await store.load_model_completion_stage_dispatch(session.id, stage.stage_id) is not None
        )
        operation: RecoverableProviderOperation | None = None
        start: RecoverableProviderOperationStart | None = None
        try:
            operation = await load_recoverable_provider_operation(store, stage)
            if operation is None:
                start = await load_recoverable_provider_operation_start(store, stage)
        except ProviderOperationEvidenceError:
            # Its evidence doesn't identify an operation that could be cancelled.
            background = True
        else:
            background = (
                operation is not None
                or start is not None
                or stage.intent.get("provider_operation_start") is not None
            )
        if operation is None:
            return _OrphanedModelCall(stage=stage, dispatched=dispatched, background=background)
        provider = self._registered_background_provider(operation.provider)
        if provider is None:
            raise SessionStatusConflict(
                f"{unavailable}, and the session's run stopped inside background provider "
                f"operation {operation.state.operation_id!r} at {operation.provider!r} (model "
                f"stage {stage.stage_id!r}), which has to be cancelled through the provider: "
                f"register provider {operation.provider!r} with its background operations in "
                f"this application and run `cayu session close {session.id} --reason REASON` "
                "again."
            )
        return _OrphanedModelCall(
            stage=stage,
            dispatched=dispatched,
            background=True,
            operation=operation,
            provider=provider,
        )

    def _registered_background_provider(
        self, provider_name: str
    ) -> runtime_records.RegisteredProvider | None:
        """The registered provider that can cancel its background operations, if any."""

        try:
            registered = self._resolve_registered_provider(provider_name)
        except KeyError:
            return None
        provider = registered.provider
        if provider.provider_operation_mode is not ProviderOperationMode.BACKGROUND or not (
            isinstance(provider.provider_operations, ProviderOperationAdapter)
        ):
            return None
        return registered

    async def _orphaned_disposition(self, session: Session) -> _OrphanedDisposition | None:
        """A provider-operation disposition the lost run accepted and didn't finish."""

        pending = await load_pending_provider_operation_disposition(self._session_store, session.id)
        return None if pending is None else _OrphanedDisposition(*pending)

    async def _settle_orphaned_model_call(
        self, claim: _IncompleteRecoveryClaim, call: _OrphanedModelCall
    ) -> str | None:
        """Settle ``call`` under the abandoned run's fence; returns any cancellation outcome.

        An answer is published with its budget. A background operation is cancelled
        first. A dispatched call whose budget the cancellation didn't settle is
        charged at its reserved amount, and its stage then settles with the run's
        interaction. An auxiliary call is instead recorded with an unknown outcome
        (as recovery records one), or abandoned with its reservations released if it
        never reached its provider, since its stage doesn't settle with the
        interaction. Each step replays its durable outcome when repeated.
        """

        session = claim.session
        recovery = self._model_completion_recovery
        if call.answered:
            await recovery.publish_abandoned_answer(session, call.stage)
            return None
        if call.stage.purpose == "auxiliary-inference":
            if call.dispatched:
                await recovery.record_abandoned_auxiliary_attempt(
                    session, call.stage, recovery_claim_id=claim.claim_id
                )
                completed = await self._session_store.load_model_completion_stage(
                    session.id, call.stage.stage_id
                )
                assert completed is not None
                await recovery.publish_abandoned_answer(session, completed)
            else:
                await recovery.abandon_undispatched_stage(session, call.stage)
            return None
        cancellation, budget_settled = None, False
        if call.operation is not None:
            assert call.provider is not None
            cancellation, budget_settled = await recovery.cancel_abandoned_provider_operation(
                session, call.stage, call.operation, call.provider
            )
        if call.dispatched and not budget_settled:
            # The call reached its provider, which may have charged for it.
            await recovery.settle_abandoned_dispatch_budget(session, call.stage)
        return cancellation

    async def _abandon_claimed_orphan(
        self,
        claim: _IncompleteRecoveryClaim,
        *,
        model_call: _OrphanedModelCall | None,
        disposition: _OrphanedDisposition | None,
        pending_round: pending_rounds.PendingToolRound | None,
        reason: str,
        metadata: dict[str, Any],
        closed: dict[str, str] | None,
        open_below: Sequence[dict[str, Any]] | None,
        require_undecided: CheckpointTransform,
    ) -> tuple[Session, AbandonedToolResults | None]:
        """Under ``claim``, fail the fenced run as abandoned and publish its evidence."""

        fenced = claim.session
        unavailable = self.unavailable_here(fenced)
        # The lost run may have started, dispatched or finished model work after the
        # first check and before the fence; now that its epoch is fenced it can do
        # nothing more. A run that moved on may still be live, so it is left alone.
        if _OrphanedModelCall.identity(
            await self._orphaned_model_call(fenced, unavailable=unavailable)
        ) != _OrphanedModelCall.identity(model_call) or _OrphanedDisposition.identity(
            await self._orphaned_disposition(fenced)
        ) != _OrphanedDisposition.identity(disposition):
            raise SessionStatusConflict(
                f"{unavailable}, and the session's run moved on to other model work after "
                "it was checked, so its owner may be live; it was left alone."
            )
        try:
            if disposition is not None:
                # The disposition's source call reached its provider; it is charged as
                # the disposition would have charged it, and never retried.
                await self._provider_disposition.settle_provider_operation_disposition_reservations(
                    pending=disposition.pending, result=disposition.result, abandoning=True
                )
            if model_call is None:
                # Promotion clears the active stage before settling its budget. Replay
                # the published evidence before retiring the round and its pointer.
                cancellation = None
                checkpoint = await self._session_store.load_checkpoint(fenced.id)
                pointer = model_completion_publication.model_step_publication_from_checkpoint(
                    checkpoint
                )
                if pointer is not None:
                    await self._model_completion_recovery.reconcile_published_model_budget(
                        session=fenced, pointer=pointer
                    )
            else:
                cancellation = await self._settle_orphaned_model_call(claim, model_call)
        except ModelCompletionManualRecoveryRequired as exc:
            raise SessionStatusConflict(f"{unavailable}, and {exc}") from exc
        if model_call is not None and model_call.answered:
            # The published answer may have asked for tools; that round never starts.
            pending_round = pending_round_reader.pending_tool_round_from_checkpoint(
                await self._session_store.load_checkpoint(fenced.id),
                redactor=self._secret_redactor,
                consume_on_rejection=True,
                runtime_session=fenced,
            )
        unknown_tool_calls: list[dict[str, str]] = []
        tool_results: AbandonedToolResults | None = None
        if pending_round is not None:
            tool_results = await self._publish_abandoned_round(
                fenced, claim.claim_id, pending_round
            )
            pending_round = tool_results.pending_round
            calls = tuple(call.tool_call_id for call in pending_round.tool_calls)
            # The calls the lost run had started become unknown, as recovery does.
            await ToolEffectStateOwner(self._session_store).preserve_unresolved(
                fenced, tool_round_id=pending_round.tool_round_id, tool_call_ids=calls
            )
            unknown_tool_calls = await self._unknown_tool_calls(
                fenced,
                pending_round.tool_round_id,
                [(call.tool_call_id, call.tool_name) for call in pending_round.tool_calls],
            )
        closed_record = None
        if closed is not None:
            closed_record = dict(closed)
            if pending_round is not None:
                closed_record["tool_round_id"] = pending_round.tool_round_id

        def abandon(current_session: Session, checkpoint: dict[str, Any] | None) -> dict[str, Any]:
            persisted_claim = _incomplete_recovery_claim_from_checkpoint(checkpoint)
            if (
                (current_session.instance_id, current_session.run_epoch)
                != (fenced.instance_id, fenced.run_epoch)
                or persisted_claim is None
                or persisted_claim[0] != claim.claim_id
            ):
                raise RuntimeError("Session changed before it was abandoned.")
            if pending_round is not None:
                copied, durable_round = self._checkpoint_without_pending_tool_round(
                    current_session, checkpoint, pending_round
                )
            else:
                if pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY in (checkpoint or {}):
                    raise RuntimeError("Session started a tool round before it was abandoned.")
                copied, durable_round = copy_durable_record(checkpoint or {}, "checkpoint"), {}
            if ABANDONED_SESSION_CHECKPOINT_KEY in copied:
                raise RuntimeError("Session already retains abandonment evidence.")
            if disposition is not None:
                # Its source call is settled and nothing will finish it.
                copied = (
                    checkpoint_without_pending_provider_operation_disposition(
                        copied, disposition.pending
                    )
                    or {}
                )
            # Only an interruption without an elected outcome can be abandoned.
            require_undecided(current_session, checkpoint)
            interruption = copied.pop(_PENDING_SESSION_INTERRUPT_CHECKPOINT_KEY, None)
            copied[ABANDONED_SESSION_CHECKPOINT_KEY] = abandoned_session_record(
                reason=reason,
                metadata=metadata,
                tool_round=durable_round,
                unknown_tool_calls=unknown_tool_calls,
                published_tool_calls=(
                    None if tool_results is None else list(tool_results.published_tool_calls)
                ),
                closed=closed_record,
                open_below=open_below,
                model_call=(
                    None if model_call is None else model_call.record(cancellation=cancellation)
                ),
                provider_operation_disposition=(
                    None if disposition is None else disposition.record()
                ),
                # An ``interrupting`` run without its marker can't rule a stop out.
                stop_requested=(
                    claim.session_before_fence.status is SessionStatus.INTERRUPTING
                    if interruption is None
                    else interruption.get("interruption_type")
                    == _INTERRUPTION_TYPE_OPERATOR_REQUESTED
                ),
            )
            return copied

        try:
            abandoned = await self._commit_abandonment(
                fenced,
                task_id=None if pending_round is None else pending_round.task_id,
                from_statuses={SessionStatus.RUNNING, SessionStatus.INTERRUPTING},
                checkpoint_transform=abandon,
            )
        except RuntimeError as exc:
            raise SessionStatusConflict(str(exc)) from exc
        await self.terminal_finalization.repair(
            session=abandoned,
            terminal_run_epoch=claim.session_before_fence.run_epoch,
            terminal_timestamp=abandoned.updated_at,
            previous_status=claim.session_before_fence.status,
            claim_id=claim.claim_id,
        )
        return abandoned, tool_results

    async def deny_stranded_approval(
        self,
        request: ToolApprovalRequest,
        *,
        refusal: BaseException,
        require_review: ToolApprovalReviewCheck,
    ) -> tuple[Event, ...]:
        """Settle a denial that the changed execution profile would not let continue.

        A denial continues the paused round, and that continuation keeps the profile
        the round started with. When the application changed more than Cayu and no
        ``ExecutionProfilePolicy`` adopts the change, the round can't continue, so
        the approval would stay pending until its deadline, which settles it the
        same way. The same holds when the session's execution deadline passed while
        the approval waited (``refusal`` is then ``ExecutionDeadlineExceeded``): the
        continuation is refused at admission. A denial runs nothing, so instead this
        ends the session without continuing it: the round leaves resumable work, the
        session fails as abandoned with the denial recorded, and
        ``tool.call.approval_denied`` then ``session.failed`` are published. No
        model, tool or environment is touched. Deadline-based abandonment requires
        an expired durable bound, never merely a rejected replacement or caller scope.

        Anything else raises ``refusal``: a claimed or partly settled approval, a
        session with an environment binding or unfinished tasks, or a round with an
        uncertain tool effect, which ``abandon_session`` owns. The denial's human
        review is checked against the paused approval, as the approval claim would.
        Repeating the same denial publishes whichever events are missing, and
        returns them all.
        """

        if request.decision is not ToolApprovalDecision.DENY:
            raise refusal
        session = await self._session_store.load(request.session_id)
        if session is None:
            raise refusal
        checkpoint = await self._session_store.load_checkpoint(session.id)
        if session.status is SessionStatus.FAILED:
            denial = stranded_approval_denial(checkpoint, request.approval_id)
            if denial is None or denial["resolution_request_digest"] != (
                approval_support.approval_resolution_request_digest(request)
            ):
                raise refusal
            require_review(request, session, checkpoint, accepted_request=True)
            if taken_calls(checkpoint):
                await self._held_calls.withdraw_taken(session.id)
            return await self._publish_stranded_approval_denial(session, denial)
        if session.status is not SessionStatus.INTERRUPTED or session.environment_name is not None:
            raise refusal
        from cayu.runtime._continuation_deadline import human_wait_pause

        pause = await human_wait_pause(self._session_store, session)

        def require_expired_session_deadline(current_session: Session) -> None:
            if not isinstance(refusal, ExecutionDeadlineExceeded):
                return
            # A rejected proposed deadline is not authority to abandon existing work.
            if request.execution_deadline is not None:
                request.execution_deadline.require_admission("resume")
            if task_event_deadline_from_metadata(current_session.metadata).expired:
                return
            if request.execution_deadline is not None:
                # The admitted replacement supersedes the stored deadline.
                raise refusal
            stored = current_session.execution_deadline
            if not stored.expired:
                raise refusal
            if (
                not waiting_for_a_person_counts(
                    stored, top_level=current_session.parent_session_id is None
                )
                and pause is not None
                and stored.expires_at is not None
                and stored.expires_at > pause.timestamp
            ):
                # A run-default deadline with time left at the pause is renewable.
                raise refusal

        require_expired_session_deadline(session)
        pending_approval = pending_approval_reader.pending_approval_from_checkpoint(
            checkpoint,
            redactor=self._secret_redactor,
            consume_on_rejection=True,
        )
        pending_round = pending_round_reader.pending_tool_round_from_checkpoint(
            checkpoint,
            redactor=self._secret_redactor,
            consume_on_rejection=True,
            runtime_session=session,
        )
        if (
            pending_approval is None
            or pending_round is None
            or (
                pending_approval.approval_id,
                pending_approval.tool_round_id,
                pending_approval.tool_call_id,
            )
            != (request.approval_id, request.tool_round_id, request.tool_call_id)
            or pending_round.task_id is not None
            or pending_approval_reader.approval_resolution_intent_from_checkpoint(
                checkpoint, redactor=self._secret_redactor
            )
            is not None
        ):
            raise refusal
        events = await self._session_store.load_events(session.id)
        if approval_support.approval_resolution_history(
            events=events, approval=pending_approval
        ).has_resolution_activity or approval_support.recorded_tool_outcomes(
            events=events, approval=pending_approval
        ):
            raise refusal
        effects = ToolEffectStateOwner(self._session_store)
        for call in pending_approval.tool_calls:
            record = await effects.resolve_call(
                session,
                tool_round_id=pending_approval.tool_round_id,
                tool_call_id=call.tool_call_id,
            )
            if record is not None:
                raise refusal
        tasks = self._session_tasks.task_store
        if tasks is not None and await tasks.list_tasks(TaskQuery(session_id=session.id, limit=1)):
            raise refusal

        gating_call = next(
            call
            for call in pending_approval.tool_calls
            if call.tool_call_id == pending_approval.tool_call_id
        )
        public_audit = approval_support.public_resolution_audit_fields(
            secret_resolution_scope=pending_approval.secret_resolution_scope,
            reason=request.reason,
            metadata=request.metadata,
            redactor=self._secret_redactor,
        )
        public_request = request.model_copy(update=public_audit)
        result = approval_support.approval_denied_tool_result(
            public_request,
            approval=pending_approval,
            tool_call=approval_support.tool_call_request_from_pending(gating_call),
            approval_required=True,
        )
        denial = {
            "approval_id": pending_approval.approval_id,
            "tool_round_id": pending_approval.tool_round_id,
            "tool_call_id": pending_approval.tool_call_id,
            "tool_name": pending_approval.tool_name,
            "model_step_id": pending_approval.model_step_id,
            "model_attempt_id": pending_approval.model_attempt_id,
            **public_audit,
            "resolved_by": resolution_actor_payload(request.resolved_by),
            "resolution_request_digest": approval_support.approval_resolution_request_digest(
                request
            ),
            "result": self._secret_redactor.redact_json_values(result.model_dump(mode="json")),
            "denied_at": self._clock().isoformat(),
        }

        prepare_review = getattr(require_review, "prepare", None)
        check_review = (
            await prepare_review(session, checkpoint)
            if prepare_review is not None and request.review_reference is not None
            else require_review
        )

        def end_with_denial(
            current_session: Session, current: dict[str, Any] | None
        ) -> dict[str, Any]:
            if current_session.run_epoch != session.run_epoch:
                raise RuntimeError("Session changed before its denied approval ended it.")
            if (
                pending_approval_reader.approval_resolution_intent_from_checkpoint(
                    current, redactor=self._secret_redactor
                )
                is not None
            ):
                raise RuntimeError("Tool approval was claimed before its denial ended the session.")
            require_expired_session_deadline(current_session)
            check_review(request, current_session, current)
            copied, durable_round = self._checkpoint_without_pending_approval_round(
                current_session, current, pending_round, pending_approval
            )
            if ABANDONED_SESSION_CHECKPOINT_KEY in copied:
                raise RuntimeError("Session already retains abandonment evidence.")
            copied[ABANDONED_SESSION_CHECKPOINT_KEY] = abandoned_session_record(
                reason=EXPIRED_APPROVAL_DENIAL_REASON
                if isinstance(refusal, ExecutionDeadlineExceeded)
                else STRANDED_APPROVAL_DENIAL_REASON,
                metadata={},
                tool_round=durable_round,
                unknown_tool_calls=[],
                denied_approval=denial,
            )
            return copied

        from cayu.sessions._abandonment_checkpoint import abandonment_checkpoint_publication

        taken = TakenRounds(self._session_store, session.id)
        await taken.look()
        try:
            with abandonment_checkpoint_publication():
                session = await self._session_store.transition_status_and_checkpoint(
                    session.id,
                    from_statuses={SessionStatus.INTERRUPTED},
                    to_status=SessionStatus.FAILED,
                    checkpoint_transform=taken.of(end_with_denial),
                )
        except (RuntimeError, SessionStatusConflict) as conflict:
            raise refusal from conflict
        await taken.withdraw(self._held_calls)
        return await self._publish_stranded_approval_denial(session, denial)

    async def _publish_stranded_approval_denial(
        self, session: Session, denial: dict[str, Any]
    ) -> tuple[Event, ...]:
        """Publish the denial and terminal events of a stranded denial, idempotently."""

        denied_at = datetime.fromisoformat(denial["denied_at"])
        linkage = ("model_step_id", "model_attempt_id", "tool_round_id", "approval_id")
        denied = event_with_runtime_payload_authority(
            event_with_runtime_generated_id(
                Event(
                    id=str(
                        uuid5(
                            _STRANDED_APPROVAL_DENIAL_NAMESPACE,
                            f"{session.id}\0denied\0{denial['approval_id']}",
                        )
                    ),
                    type=EventType.TOOL_CALL_APPROVAL_DENIED,
                    session_id=session.id,
                    timestamp=denied_at,
                    agent_name=session.agent_name,
                    tool_name=denial["tool_name"],
                    payload={
                        "model_step_id": denial["model_step_id"],
                        "model_attempt_id": denial["model_attempt_id"],
                        "tool_round_id": denial["tool_round_id"],
                        "approval_id": denial["approval_id"],
                        "tool_call_id": denial["tool_call_id"],
                        "approval_required": True,
                        "reason": denial["reason"],
                        **{
                            # A record that an earlier Cayu wrote doesn't have them.
                            key: copy_durable_json_value(denial[key], key)
                            for key in ("metadata", "metadata_truncated")
                            if key in denial
                        },
                        "resolved_by": denial["resolved_by"],
                        "expired": False,
                        "result": copy_durable_json_value(denial["result"], "result"),
                    },
                )
            ),
            *linkage,
        )
        record = abandoned_session_from_checkpoint(
            await self._session_store.load_checkpoint(session.id)
        )
        if record is None:
            raise RuntimeError("Denied approval lost its abandonment evidence.")
        failed = stranded_approval_failure_event(session, record)
        published = []
        for event in (denied, failed):
            prepared = self._event_writer.prepare(event)
            existing = await self._session_store.query_events(
                EventQuery(session_id=session.id, event_id=prepared.id, limit=1)
            )
            published.append(
                existing[0].event if existing else await self._event_writer.persist(prepared)
            )
        await self._event_writer.fan_out_persisted(published)
        return tuple(published)

    async def _settle_retained_tool_effects(
        self,
        *,
        session: Session,
        pending: PendingToolApproval | PendingUserInput | pending_rounds.PendingToolRound,
        profile: ExecutionProfileIdentity | None,
        events: list[Event],
    ) -> bool:
        """Settle durable prepared/uncertain effects without consuming a human gate."""

        events.extend(
            await settle_prepared_tool_effects(
                store=self._session_store,
                writer=self._event_writer,
                session=session,
                pending=pending,
                profile=profile,
            )
        )
        return await ToolEffectStateOwner(self._session_store).preserve_unresolved(
            session,
            tool_round_id=pending.tool_round_id,
            tool_call_ids=tuple(call.tool_call_id for call in pending.tool_calls),
        )

    def _read_checkpoint_gates(
        self,
        checkpoint: dict[str, Any] | None,
        *,
        session: Session,
        approval_consume_on_rejection: bool,
        user_input_consume_on_rejection: bool,
        round_consume_on_rejection: bool,
        round_runtime_session: Session | None,
    ) -> tuple[
        PendingToolApproval | None,
        PendingUserInput | None,
        pending_rounds.PendingToolRound | None,
    ]:
        if checkpoint is None:
            return None, None, None
        copied = copy_durable_json_value(checkpoint, "checkpoint")
        try:
            approval = pending_approval_reader._pending_approval_from_owned_checkpoint(
                checkpoint,
                copied,
                redactor=self._secret_redactor if approval_consume_on_rejection else None,
                consume_on_rejection=approval_consume_on_rejection,
            )
            user_input, _ = _user_input_lifecycle_authority_from_owned_checkpoint(
                checkpoint,
                copied,
                redactor=self._secret_redactor,
                consume_on_rejection=user_input_consume_on_rejection,
                current_run_epoch=session.run_epoch,
                runtime_session=session,
            )
            pending_round = pending_round_reader._pending_tool_round_from_owned_checkpoint(
                checkpoint,
                copied,
                redactor=self._secret_redactor if round_consume_on_rejection else None,
                consume_on_rejection=round_consume_on_rejection,
                runtime_session=round_runtime_session,
            )
            return approval, user_input, pending_round
        finally:
            checkpoint = None
            copied = None

    def _retained_work_from_checkpoint(
        self,
        checkpoint: dict[str, Any] | None,
        *,
        session: Session,
    ) -> _RetainedWork:
        approval, user_input, round_now = self._read_checkpoint_gates(
            checkpoint,
            session=session,
            approval_consume_on_rejection=True,
            user_input_consume_on_rejection=True,
            round_consume_on_rejection=True,
            round_runtime_session=session,
        )
        wake = pending_session_wake_from_checkpoint(checkpoint)
        if wake is not None and (
            approval is not None or user_input is not None or round_now is not None
        ):
            raise SessionStatusConflict("A pending wake conflicts with other retained work.")
        return approval, user_input, round_now, wake

    async def _interrupt_orphaned_work_without_environment(
        self,
        *,
        session: Session,
        previous_status: SessionStatus,
        invocation_context: InvocationContext,
        expected_work: _RetainedWork,
        reason: str,
        metadata: dict[str, Any],
    ) -> IncompleteSessionRecoveryResult:
        """Use ordinary gate and interruption owners, retaining unavailable resources."""

        checkpoint = await self._session_store.load_checkpoint(session.id)
        current_work = self._retained_work_from_checkpoint(checkpoint, session=session)
        # Native admission revalidates the selected incarnation and epoch. Its
        # claimed gate must also be the one selected before any effects settle.
        if current_work != expected_work:
            raise SessionStatusConflict("Lost session's retained work changed.")
        approval, user_input, round_now, wake = current_work
        pending = approval or user_input or round_now
        active = active_invocation_execution_profile_from_checkpoint(checkpoint)
        if (
            pending is not None
            and pending.execution_profile_fingerprint != invocation_context.profile.fingerprint
            # A question or wake keeps the profile it opened under when its
            # interrupted continuation adopted another.
            and not (
                active is not None
                and active.profile == invocation_context.profile
                and pending is user_input
                and user_input is not None
                and pause_belongs_to_invocation(user_input, active)
            )
        ):
            raise SessionStatusConflict("Lost retained work lacks its exact invocation profile.")
        children = (
            await self._pending_foreground_children_at_human_gate(
                session=session,
                checkpoint=checkpoint,
                pending=pending,
                registered_agent=invocation_context.registered_agent,
                include_inflight=True,
                include_child_actions=True,
            )
            if pending is not None
            else ()
        )
        from cayu.runtime._abandoned_session_recovery import abandoned_attached_task_takeover

        if (
            approval is None
            and user_input is None
            and wake is None
            and not children
            and not abandoned_attached_task_takeover(session)
        ):
            raise SessionStatusConflict(
                "Lost run no longer has its selected retained-work authority."
            )
        events: list[Event] = []
        unresolved = (
            await self._settle_retained_tool_effects(
                session=session, pending=pending, profile=invocation_context.profile, events=events
            )
            if pending is not None
            else False
        )
        if unresolved:
            events.extend(
                await self._pending_tool_round_recovery.deliver_pending_tool_effect_uncertainty(
                    session
                )
            )
        payload: dict[str, Any] = {
            "reason": reason,
            "metadata": metadata,
            "interruption_type": _INTERRUPTION_TYPE_RUNTIME_INTERRUPTED,
            "interruption_request_id": str(uuid4()),
            "recovered": True,
        }
        if pending is not None:
            payload.update(
                model_step_id=pending.model_step_id,
                model_attempt_id=pending.model_attempt_id,
                tool_round_id=pending.tool_round_id,
            )
        if approval is not None:
            payload.update(
                interruption_type=_INTERRUPTION_TYPE_TOOL_APPROVAL_REQUIRED,
                **approval_support.bounded_pending_approval_event_payload(
                    approval, redactor=self._secret_redactor
                ),
            )
        elif user_input is not None:
            payload.update(
                interruption_type=_INTERRUPTION_TYPE_USER_INPUT_REQUIRED,
                **pending_user_input_interruption_payload(user_input),
            )
        elif wake is not None:
            payload.update(_recovered_wake_payload(wake))
        if unresolved and (approval is not None or user_input is not None):
            assert pending is not None
            unknown_calls = await self._unknown_tool_calls(
                session,
                pending.tool_round_id,
                [(call.tool_call_id, call.tool_name) for call in pending.tool_calls],
            )
            if not unknown_calls:
                raise RuntimeError("Lost-gate uncertainty has no exact dispatched call.")
            payload["manual_recovery_required"] = True
            payload["tool_call_id"] = unknown_calls[0]["tool_call_id"]
            payload["tool_name"] = unknown_calls[0]["tool_name"]
            if approval is not None:
                payload["approval_id"] = approval.approval_id
            else:
                assert user_input is not None
                payload["user_input"] = {
                    "input_id": user_input.input_id,
                    "tool_call_id": unknown_calls[0]["tool_call_id"],
                    "tool_name": unknown_calls[0]["tool_name"],
                }
        if children:
            payload["pending_subagent_session_ids"] = list(children)
        # Persist the exact retained-gate projection with the status change:
        # interrupt_recovery consumes this marker, and a replacement sweep can
        # finish the same interruption if this process dies before publication.
        if session.status is SessionStatus.RUNNING:
            session = await self._session_store.transition_status_and_checkpoint(
                session.id,
                from_statuses={SessionStatus.RUNNING},
                to_status=SessionStatus.INTERRUPTING,
                checkpoint_transform=_checkpoint_with_pending_session_interrupt(
                    payload, cascade_created_at=self._clock()
                ),
            )
        # This owner never reconnects an unavailable environment or invokes
        # extension hooks. The original binding, accepted receipt and pending
        # round remain durable while normal finalization settles this invocation.
        async for event in self._session_finalization.interrupt_recovery(
            RecoveryInterruptionRequest(
                session=session,
                registered_agent=invocation_context.registered_agent,
                registered_environment=None,
                environment_name=session.environment_name,
                execution_profile=invocation_context.profile,
                invocation_context=invocation_context,
                recovery_claim_id=invocation_context.recovery_claim_id,
                run_terminal_hooks=False,
            )
        ):
            events.append(event)
        current = await self._recovery_ownership.require_session(session.id)
        actions = [IncompleteSessionRecoveryAction.INTERRUPTED_ABANDONED]
        if unresolved:
            actions.append(IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT)
        if approval is not None:
            actions.append(IncompleteSessionRecoveryAction.PENDING_APPROVAL)
        elif user_input is not None:
            actions.append(IncompleteSessionRecoveryAction.PENDING_USER_INPUT)
        elif children:
            actions.append(IncompleteSessionRecoveryAction.PENDING_SUBAGENT)
        elif pending is not None:
            actions.append(IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND)
        return IncompleteSessionRecoveryResult(
            session_id=session.id,
            previous_status=previous_status,
            status=current.status,
            actions=tuple(actions),
            events=tuple(events),
            pending_approval_id=None if approval is None else approval.approval_id,
            pending_user_input_id=None if user_input is None else user_input.input_id,
            pending_subagent_session_ids=children,
            message="Interrupted the lost run; its retained work, uncertain effects and unavailable environment remain for recovery.",
        )

    async def _charge_decided_stop_call(
        self, session: Session, stage: ModelCompletionStage
    ) -> list[Event]:
        """Charge the call a decided stop left open, which publishing that stop requires.

        The lost worker usually charged it before it died. Repeating that changes
        nothing, and only a charge published now is returned. A ledger that cannot settle
        the call leaves the session as it is, and one typed error says so. All of the call's
        reservations are checked before the first is charged.
        """
        await self._require_settleable(session, stage)
        charged = await self._session_store.query_events(
            EventQuery(
                session_id=session.id,
                event_type=EventType.BUDGET_RECONCILED,
                order_by=EventOrder.SEQUENCE_DESC,
                limit=5000,
            )
        )
        known = {record.event.id for record in charged}
        with recovered_call_settlement(session.id):
            settled = await self._model_completion_recovery.settle_abandoned_dispatch_budget(
                session, stage, accept_published_charges=True
            )
        return list({event.id: event for event in settled if event.id not in known}.values())

    async def _record_stopped_turn(self, session: Session) -> list[Event]:
        """Record the turn a decided stop ended, if its worker died before doing so."""
        from cayu.sessions import _page_reads as page_reads
        from cayu.sessions.checkpoints import INVOCATION_TERMINAL_DECISION_CHECKPOINT_KEY

        decision = invocation_terminal_decision_from_checkpoint(
            await page_reads.load_checkpoint_fields_or_full(
                self._session_store,
                session.id,
                (INVOCATION_TERMINAL_DECISION_CHECKPOINT_KEY,),
            )
        )
        if decision is None or decision.outcome is not InvocationTerminalOutcome.INTERRUPTED:
            return []
        # An operator can also stop a session that is only paused. Its turn ended with the
        # pause, so that stop, whoever publishes it, ends no other turn.
        starts = (EventType.INTERACTION_STARTED, EventType.INTERACTION_RESUMED)
        ends = (
            EventType.SESSION_COMPLETED,
            EventType.SESSION_FAILED,
            EventType.SESSION_INTERRUPTED,
        )
        records = await self._session_store.query_events(
            EventQuery(
                session_id=session.id,
                event_types=(*starts, EventType.TURN_COMPLETED, *ends),
                order_by=EventOrder.SEQUENCE_DESC,
                limit=5000,
            )
        )
        if not records or records[0].event.type not in starts:
            return []
        # A turn also opens an interaction for each queued message it takes. An earlier run
        # ended with its turn or, if that was lost, with its session event.
        opened = takewhile(lambda event: event.type in starts, (record.event for record in records))
        ids = [*[event.interaction_id for event in opened][::-1], decision.interaction_id]
        turn = Event(  # Its duration and usage counters were lost with the worker.
            type=EventType.TURN_COMPLETED,
            session_id=session.id,
            agent_name=session.agent_name,
            environment_name=session.environment_name,
            payload={"status": "interrupted", "interaction_ids": list(dict.fromkeys(ids))},
        )
        turn = event_with_runtime_nested_payload_authority(turn, ("interaction_ids", "*"))
        return [await self._event_writer.emit(turn)]

    async def _close_round_its_interaction_left(
        self,
        *,
        session: Session,
        inactive_for_seconds: int | None,
        before_mutation: RecoveryMutationHook,
        checkpoint: dict[str, Any] | None = None,
        checkpoint_loaded: bool = False,
    ) -> IncompleteSessionRecoveryResult | None:
        """Close the round of an interrupted session whose interaction has already ended.

        Nothing can continue that round, and while it is open the session takes no message.
        Its interaction gets no second end. Closing it runs no model and no tool, so the
        profile the round ran under is all it needs.
        """

        if session.status is not SessionStatus.INTERRUPTED:
            return None
        if not checkpoint_loaded:
            from cayu.sessions import _page_reads as page_reads
            from cayu.sessions.checkpoints import ACTIVE_INVOCATION_EXECUTION_PROFILE_CHECKPOINT_KEY

            checkpoint = await page_reads.load_checkpoint_fields_or_full(
                self._session_store,
                session.id,
                (
                    ACTIVE_INVOCATION_EXECUTION_PROFILE_CHECKPOINT_KEY,
                    pending_approval_reader.PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
                    PENDING_USER_INPUT_CHECKPOINT_KEY,
                    USER_INPUT_RESOLUTION_INTENT_CHECKPOINT_KEY,
                    pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY,
                ),
            )
        profile = await round_outlived_interaction(self._session_store, session, checkpoint)
        if profile is None:
            return None
        try:
            registered_agent = self._resolve_registered_agent(session.agent_name)
            registered_environment = self._resolve_registered_environment(session.environment_name)
        except KeyError:
            return None
        await before_mutation()

        async def close(claimed: Session) -> list[Event]:
            _activate_session_interaction(claimed.id, profile.interaction_id)
            try:
                return [
                    event
                    async for event in self._pending_tool_round_recovery.close_round_a_stop_ended(
                        session=claimed,
                        registered_agent=registered_agent,
                        registered_environment=registered_environment,
                        execution_profile=profile.profile,
                    )
                ]
            finally:
                _deactivate_session_interaction(claimed.id)

        events: list[Event] = []
        result = await self._settle_terminal_invocation_closure_owned(
            session=session,
            inactive_for_seconds=inactive_for_seconds,
            previous_status=session.status,
            execution_profile_snapshot=profile,
            owed_hooks=close,
            hook_events=events,
        )
        if result.actions == (IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,):
            return result
        _, still_open = await pending_round_reader.load_pending_tool_round(
            self._session_store, session.id
        )
        return result.model_copy(
            update={
                "actions": (
                    IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND
                    if still_open is None
                    else IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT,
                ),
                "events": tuple(events),
                "message": (
                    "Closed the tool round that the session's ended interaction left open."
                    if still_open is None
                    else "External effect requires explicit receipt reconciliation."
                ),
            }
        )

    async def _finalize_interrupting_for_recovery(
        self,
        *,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        registered_environment: runtime_records.RegisteredEnvironment | None,
        environment_name: str | None,
        events: list[Event],
        execution_profile: ExecutionProfileIdentity | None = None,
        invocation_context: InvocationContext | None = None,
        preserve_interaction_id: str | None = None,
        recovery_claim_id: str | None = None,
    ) -> Session:
        if session.status == SessionStatus.INTERRUPTING:
            events.extend(await self._record_stopped_turn(session))
            async for event in self._session_finalization.interrupt_recovery(
                RecoveryInterruptionRequest(
                    recovery_claim_id=recovery_claim_id,
                    preserve_interaction_id=preserve_interaction_id,
                    session=session,
                    registered_agent=registered_agent,
                    registered_environment=registered_environment,
                    environment_name=environment_name,
                    execution_profile=execution_profile,
                    invocation_context=invocation_context,
                )
            ):
                events.append(event)
            session = await self._recovery_ownership.require_session(session.id)
        return session

    async def _pending_durable_subagent_children(
        self,
        *,
        session: Session,
        checkpoint: dict[str, Any] | None,
        pending_round: pending_rounds.PendingToolRound,
        registered_agent: runtime_records.RegisteredAgentState,
    ) -> tuple[Session, ...]:
        """Reconcile durable submissions without closing live child work as unknown."""

        lifecycle_events = await self._pending_tool_round_recovery.load_tool_round_lifecycle_events(
            session_id=session.id,
            pending_round=pending_round,
        )
        recorded_outcomes, _started_ids = tool_round_recovery.recorded_tool_outcomes(
            events=lifecycle_events,
            pending_round=pending_round,
        )
        children = await self._pending_tool_round_recovery.subagent_children_by_idempotency_key(
            session.id
        )
        pending: list[Session] = []
        for call in pending_round.tool_calls:
            if recorded_outcomes.get(call.tool_call_id) is not None:
                continue
            idempotency_key = tool_execution.tool_idempotency_key(
                session_id=session.id,
                tool_round_id=pending_round.tool_round_id,
                tool_call_id=call.tool_call_id,
            )
            recovery_arguments = (
                await self._pending_tool_round_recovery.subagent_recovery_arguments(
                    checkpoint=checkpoint,
                    parent_session=session,
                    tool_name=call.tool_name,
                    tool_round_id=pending_round.tool_round_id,
                    tool_call_id=call.tool_call_id,
                    idempotency_key=idempotency_key,
                    fallback=call.arguments,
                )
            )
            reconciled_result = await self._pending_tool_round_recovery.reconcile_subagent_child(
                children,
                idempotency_key=idempotency_key,
                tool_call_id=call.tool_call_id,
                tool_name=call.tool_name,
                tool_round_id=pending_round.tool_round_id,
                arguments=recovery_arguments,
                parent_session=session,
                registered_agent=registered_agent,
            )
            if reconciled_result is not None:
                # The child recovery owner has confirmed the exact handoff.
                # Its queued child need not finish before the parent can settle;
                # normal round recovery below revalidates and publishes the result.
                continue
            child = children.get(idempotency_key)
            if child is None:
                continue
            subagent = child.metadata.get("subagent")
            if (
                isinstance(subagent, dict)
                and subagent.get("mode") == "durable"
                and child.status not in _RECOVERY_RESUMABLE_SESSION_STATUSES
            ):
                pending.append(child.model_copy(deep=True))
        return tuple(pending)

    async def _pending_foreground_children_at_human_gate(
        self,
        *,
        session: Session,
        checkpoint: dict[str, Any] | None,
        pending: PendingToolApproval | PendingUserInput | pending_rounds.PendingToolRound,
        registered_agent: runtime_records.RegisteredAgentState,
        include_child_actions: bool = False,
        include_inflight: bool = False,
    ) -> tuple[str, ...]:
        """Read exact child obligations without repairing submissions or consuming a gate.

        With ``include_child_actions``, an interrupted foreground child that still
        owns an approval, a user-input pause, a scheduled wake or a delegated
        wait also counts: the parent's unknown outcome is then that child's wait,
        not a lost result.
        """
        children = await self._pending_tool_round_recovery.subagent_children_by_idempotency_key(
            session.id
        )
        selected: list[str] = []
        owner = ToolEffectStateOwner(self._session_store)
        for call in pending.tool_calls:
            effect = await owner.resolve_call(
                session, tool_round_id=pending.tool_round_id, tool_call_id=call.tool_call_id
            )
            if effect is None or effect.state not in (
                {"executing", "outcome_unknown"} if include_inflight else {"outcome_unknown"}
            ):
                continue
            key = tool_execution.tool_idempotency_key(
                session_id=session.id,
                tool_round_id=pending.tool_round_id,
                tool_call_id=call.tool_call_id,
                approval_id=effect.intent.approval_id,
                pause_id=effect.intent.pause_id,
            )
            if effect.intent.idempotency_key != key or effect.intent.tool_name != call.tool_name:
                raise RuntimeError(
                    "Foreground child effect conflicts with its gated call identity."
                )
            child = children.get(key)
            if child is None:
                continue
            arguments = await self._pending_tool_round_recovery.subagent_recovery_arguments(
                checkpoint=checkpoint,
                parent_session=session,
                tool_name=call.tool_name,
                tool_round_id=pending.tool_round_id,
                tool_call_id=call.tool_call_id,
                idempotency_key=key,
                fallback=call.arguments,
            )
            if not _matches_recoverable_subagent_child(
                child,
                idempotency_key=key,
                tool_call_id=call.tool_call_id,
                tool_name=call.tool_name,
                arguments=arguments,
                parent_session=session,
                registered_agent=registered_agent,
            ):
                continue
            metadata = child.metadata.get("subagent")
            if type(metadata) is not dict or metadata.get("mode") != "foreground":
                continue
            if child.status in {
                SessionStatus.PENDING,
                SessionStatus.RUNNING,
                SessionStatus.INTERRUPTING,
            } or (
                include_child_actions
                and child.status is SessionStatus.INTERRUPTED
                and await self._foreground_child_owns_pending_action(child)
            ):
                selected.append(child.id)
        return tuple(selected)

    async def _foreground_child_owns_pending_action(self, child: Session) -> bool:
        """Whether an interrupted child still owns a pending action.

        A resolved gate stays in the checkpoint while its calls run. Once one of
        those calls holds an unknown outcome, the child waits for no decision.
        A child that left this interrupted snapshot meanwhile, for example
        because its gate was resolved, counts as pending: its calls are live.
        """

        from cayu.runtime._checkpoint_store import load_runtime_session_checkpoint_snapshot

        def changed(current: Session | None) -> bool:
            return (
                current is None
                or current.instance_id != child.instance_id
                or current.status is not SessionStatus.INTERRUPTED
                or current.run_epoch != child.run_epoch
            )

        current, checkpoint = await load_runtime_session_checkpoint_snapshot(
            self._session_store, child.id
        )
        if changed(current):
            return True
        pending = await self._foreground_child_checkpoint_owns_pending_action(current, checkpoint)
        return changed(await self._session_store.load(child.id)) or pending

    async def _foreground_child_checkpoint_owns_pending_action(
        self, child: Session, checkpoint: dict[str, Any] | None
    ) -> bool:
        from cayu.runtime._foreground_child_wait import owned_delegated_wait

        if (
            await owned_delegated_wait(self._session_store, child=child, checkpoint=checkpoint)
            is not None
        ):
            return True
        if pending_session_wake_from_checkpoint(checkpoint) is not None:
            return True
        gate: PendingToolApproval | PendingUserInput | None = (
            pending_approval_reader.pending_approval_from_checkpoint(checkpoint)
        )
        if gate is not None:
            resolved = (
                pending_approval_reader.approval_resolution_intent_from_checkpoint(checkpoint)
                is not None
            )
        else:
            gate, intent = user_input_lifecycle_authority_from_checkpoint(
                checkpoint, current_run_epoch=child.run_epoch
            )
            if gate is None:
                return False
            resolved = intent is not None
        if not resolved:
            return True
        effects = ToolEffectStateOwner(self._session_store)
        for call in gate.tool_calls:
            record = await effects.resolve_call(
                child, tool_round_id=gate.tool_round_id, tool_call_id=call.tool_call_id
            )
            if record is not None and record.state == "outcome_unknown":
                return False
        return True

    async def _continued_run_recovery_result(
        self,
        *,
        session: Session,
        previous_status: SessionStatus,
        actions: Sequence[IncompleteSessionRecoveryAction],
        events: Sequence[Event],
        completed_action: IncompleteSessionRecoveryAction,
        completed_message: str,
        interrupted_action: IncompleteSessionRecoveryAction = (
            IncompleteSessionRecoveryAction.INTERRUPTED_ABANDONED
        ),
        interrupted_message: str | None = None,
    ) -> IncompleteSessionRecoveryResult:
        current = await self._recovery_ownership.require_session(session.id)
        if current.status is SessionStatus.FAILED:
            error_type, error = _failed_continuation_diagnostic(events)
            way_on = await _owed_copy_back.way_on_after_failed_recovery(
                self._session_store, session.id
            )
            failure_text = (
                bound_diagnostic_text(f"Recovery failed: {error_type}: {error}")
                if error_type is not None and error is not None
                else "Recovery failed."
            )
            return IncompleteSessionRecoveryResult(
                session_id=session.id,
                previous_status=previous_status,
                status=current.status,
                actions=(*actions, IncompleteSessionRecoveryAction.FAILED),
                events=tuple(events),
                message=failure_text + (f" {way_on}" if way_on else ""),
            )
        if current.status is SessionStatus.INTERRUPTED:
            error_type, error = _failed_continuation_diagnostic(events)
            way_on = await _owed_copy_back.way_on_after_failed_recovery(
                self._session_store, session.id
            )
            base_message = interrupted_message or completed_message
            if error_type is not None and error is not None:
                diagnostic_text = bound_diagnostic_text(
                    f"Workspace copy-back failed: {error_type}: {error}"
                )
                message = f"{base_message} {diagnostic_text}" + (f" {way_on}" if way_on else "")
            else:
                message = base_message + (f" {way_on}" if way_on else "")
            return IncompleteSessionRecoveryResult(
                session_id=session.id,
                previous_status=previous_status,
                status=current.status,
                actions=(*actions, interrupted_action),
                events=tuple(events),
                message=message,
            )
        return IncompleteSessionRecoveryResult(
            session_id=session.id,
            previous_status=previous_status,
            status=current.status,
            actions=(*actions, completed_action),
            events=tuple(events),
            message=completed_message,
        )


def _failed_continuation_diagnostic(events: Sequence[Event]) -> tuple[str | None, str | None]:
    for event in reversed(events):
        if event.type not in {
            EventType.SESSION_FAILED,
            EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED,
        }:
            continue
        error_type = event.payload.get("error_type")
        error = event.payload.get("error")
        if (
            isinstance(error_type, str)
            and error_type.strip()
            and isinstance(error, str)
            and error.strip()
        ):
            return error_type, error
        finalize_error = event.payload.get("binding_finalize_error")
        if isinstance(finalize_error, dict):
            nested_type = finalize_error.get("error_type")
            nested_error = finalize_error.get("error")
            if (
                isinstance(nested_type, str)
                and nested_type.strip()
                and isinstance(nested_error, str)
                and nested_error.strip()
            ):
                return nested_type, nested_error
    return None, None
