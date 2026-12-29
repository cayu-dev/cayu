"""Application composition, registration, and session execution."""

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import replace
from datetime import datetime
from functools import partial
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Self, TypeVar, cast
from uuid import uuid4

from cayu import _application_accounting as accounting
from cayu import _application_attention as attention
from cayu import _application_context_views as context_views
from cayu import _application_event_batches as event_batches
from cayu import _application_task_creation as task_creation
from cayu import external_wait_tasks as _external_wait_tasks
from cayu._application_agent_registry import ApplicationAgentRegistry
from cayu._application_budget_amounts import BudgetAmountEntrances, validate_budget_application
from cayu._application_collaboration_peer_content import PeerContentEntrances
from cayu._application_connection_slots import ConnectionSlotEntrances
from cayu._application_egress_parking import (
    discard_session_parked_egress,
    drain_application_environments,
)
from cayu._application_environment_maintenance import (
    SessionEnvironments,
    ensure_session_environment,
    fork_environment_rebuild_record,
    release_idle_environment_resources,
    unregister_application_environment,
)
from cayu._application_environment_registry import ApplicationEnvironmentRegistry
from cayu._application_execution_snapshots import ExecutionSnapshotEntrances
from cayu._application_fork_workspaces import ForkWorkspaceEntrances
from cayu._application_human_review import HumanReviewEntrances
from cayu._application_managed_settings import ManagedSettingsEntrances
from cayu._application_model_slots import ModelSlotEntrances
from cayu._application_notices import NoticeEntrances
from cayu._application_provider_registry import ApplicationProviderRegistry
from cayu._application_registration import _registration_site, _validate_runtime_hooks
from cayu._application_registration_entrances import RegistrationEntrances
from cayu._application_session_abandonment import SessionAbandonmentEntrances
from cayu._application_session_deletion import (
    delete_app_session,
    delete_finished_app_session_set,
    export_app_session_closure,
)
from cayu._application_session_forks import SessionForkEntrances
from cayu._application_session_rollover import SessionRolloverEntrances
from cayu._application_task_types import ApplicationTaskTypes
from cayu._application_workflow_entrances import WorkflowEntrances
from cayu._event_schema import private_event_linkage_value
from cayu._policy_prices import PolicyPrices
from cayu._store_notices import resolve_notice_store
from cayu._store_task_progress import resolve_task_progress_store
from cayu._store_task_steps import resolve_task_step_store
from cayu._task_wait import collect_failures, combine_drain_results, wait_until_idle
from cayu._validation import (
    canonical_bounded_durable_json_bytes,
    canonical_durable_json_bytes,
    copy_label_map,
    require_clean_nonblank,
    require_durable_clean_nonblank,
    require_unicode_scalar_text,
)
from cayu.approvals.authorization_grant_hosting import (
    host_tool_authorization_grants as _host_tool_authorization_grants,
)
from cayu.approvals.authorization_grant_hosting import (
    tool_authorization_grant_hosting as _tool_authorization_grant_hosting,
)
from cayu.approvals.review import (
    HumanReviewPolicy,
    _human_review_key_from_environment,
)
from cayu.approvals.tool_call_preauthorization_hosting import (
    host_tool_call_preauthorizations as _host_tool_call_preauthorizations,
)
from cayu.approvals.tool_call_preauthorization_hosting import (
    tool_call_preauthorization_hosting as _tool_call_preauthorization_hosting,
)
from cayu.approvals.tools import (
    PendingToolApproval,
    ToolApprovalDecision,
    ToolApprovalRecoveryRequest,
    ToolApprovalRequest,
    copy_public_tool_approval_request,
    copy_tool_approval_recovery_request,
    copy_tool_approval_request,
)
from cayu.approvals.user_input import (
    UserInputRecoveryRequest,
    UserInputResponse,
    copy_user_input_recovery_request,
    copy_user_input_response,
)
from cayu.artifacts._images import ImageDecodePolicy
from cayu.artifacts._settlement import late_artifact_writes
from cayu.artifacts.attachments import (
    FileAttachment,
    FileAttachmentKind,
    file_attachment,
    validate_file_attachment_bytes,
    validate_file_attachment_content_type,
)
from cayu.artifacts.base import ArtifactScope, ArtifactStore
from cayu.artifacts.resources import (
    LocalArtifactResourceOwner,
    ResourceOwnerUnavailable,
    ResourceTransferReceipt,
)
from cayu.budgets._binding_options import require_budget_binding_options
from cayu.budgets._store_ledgers import resolve_budget_ledger
from cayu.budgets.base import (
    BudgetLedger,
    BudgetPolicy,
    BudgetStore,
    SessionBudgetStore,
    copy_budget_policy,
)
from cayu.budgets.binding import BudgetBinding, BudgetBindingReceiver, copy_budget_binding
from cayu.budgets.pricing import (
    CausalBudgetCostSummary,
    PriceBook,
    SessionCostSummary,
)
from cayu.budgets.usage import (
    CausalBudgetUsageSummary,
    SessionUsageSummary,
)
from cayu.collaboration._clarification_commands import (
    ClarificationCloseCommand,
    ClarificationCloseReceipt,
    ClarificationOpenCommand,
    ClarificationOpenReceipt,
)
from cayu.collaboration._clarification_coordinator import ClarificationCoordinator
from cayu.collaboration._clarification_deliveries import (
    ClarificationDeliveryIntent,
    ClarificationDeliveryReceipt,
)
from cayu.collaboration._clarification_service_api import (
    ClarificationServiceReceipt,
    ClarificationServiceRequest,
)
from cayu.collaboration._clarification_state import ClarificationQuestionState
from cayu.collaboration._contracts import (
    CollaborationConflict,
    ExactLookup,
    ExactMatch,
    ExactUnavailable,
    ExpectedOperation,
    InitiatorBinding,
    ObjectRef,
)
from cayu.collaboration._coordinator import ParticipantCoordinator
from cayu.collaboration._permit_store import prepare_permit
from cayu.collaboration._permits import (
    PermitCommand,
    PermitIntent,
    PermitReceipt,
    PermitRegistration,
    PermitSettlementReader,
    ReceivingSettlementReceipt,
)
from cayu.collaboration._request_coordinator import RequestCoordinator
from cayu.collaboration._session_export_coordinator import SessionExportCoordinator
from cayu.collaboration._wait_coordinator import WaitCoordinator
from cayu.collaboration.access import (
    CollaborationAccessContext,
    CollaborationRegistration,
)
from cayu.collaboration.base import CollaborationStore
from cayu.collaboration.clarifications import ClarificationDueCursor, ClarificationSource
from cayu.collaboration.exports import (
    SessionExportAccessContext,
    SessionExportDenied,
    SessionExportNamespace,
    SessionExportReceipt,
    SessionExportReconciliation,
    SessionExportRegistration,
    SessionExportRequest,
    SessionExportSettlementReceipt,
    SessionExportSettlementRequest,
)
from cayu.collaboration.lifecycle import (
    LifecycleCommand,
    LifecycleReceipt,
    NamespaceInspection,
    NamespacePrune,
    NamespaceRef,
    NamespaceRetire,
    NamespaceRetirementEvidence,
    NamespaceRotate,
    NamespaceSeal,
    ParticipantLifecycleChange,
)
from cayu.collaboration.mandates import MandateAccessContext
from cayu.collaboration.obligations import ParticipantObligationCursor, ParticipantObligationPage
from cayu.collaboration.participants import (
    CollaborationInitialization,
    CollaborationUnavailable,
    ParticipantAlias,
    ParticipantAliasChange,
    ParticipantConfigure,
    ParticipantCreate,
    ParticipantCursor,
    ParticipantEventCursor,
    ParticipantEventPage,
    ParticipantInspection,
    ParticipantIntent,
    ParticipantPage,
    ParticipantReceipt,
    ParticipantRef,
)
from cayu.collaboration.peer_content import (
    PeerAppendKey,
    PeerContentExposureItem,
    PeerContentExposureRequest,
    PeerContentUnavailable,
    PeerModelAttemptOrigin,
    released_peer_texts,
)
from cayu.collaboration.planning import RequestPlanningControl, RequestPlanningRequest
from cayu.collaboration.prepared_admission import (
    PreparedRecipientAdmission,
    RecipientContinuationRequest,
)
from cayu.collaboration.recipient_preparation import (
    ForkRecipientCreationPreparation,
    ForkRecipientPreparation,
    FreshRecipientPreparation,
    ResourceRecipientCreationPreparation,
)
from cayu.collaboration.request_access import RequestAdmissionReader, RequestRegistration
from cayu.collaboration.requests import (
    CollaborationRequest,
    RequestAdmissionCommand,
    RequestAdmissionReceipt,
    RequestCommand,
    RequestControl,
    RequestControlCommand,
    RequestControlReceipt,
    RequestDueCursor,
    RequestDuePage,
    RequestObservation,
    RequestObservationPage,
    RequestObservationReceipt,
    RequestOutcomeCommand,
    RequestOutcomeReceipt,
    RequestProgressCommand,
    RequestProgressReceipt,
    RequestReceipt,
    RequestSnapshot,
)
from cayu.collaboration.waits import (
    CollaborationWait,
    ParticipantSessionWaitExclusionReceipt,
    WaitRegistration,
    WaitSnapshot,
)
from cayu.configuration import (
    CAYU_CONFIG_FIELD_OWNERS,
    CayuConfig,
    CayuConfigSource,
    copy_cayu_config,
)
from cayu.connections.models import ModelSlots
from cayu.context.counting import (
    ContextCountingConfig,
    copy_context_counting_config,
)
from cayu.context.footprints import (
    RequestFootprintConfig,
    copy_request_footprint_config,
)
from cayu.context.structured_output_checks import (
    StructuredOutputCheck,
    StructuredOutputChecks,
    StructuredOutputContextCheck,
)
from cayu.deadlines import (
    ExecutionDeadline,
    ExecutionDeadlineExceeded,
    admit_handler_run,
    current_execution_deadline,
    deadline_stream,
    effective_deadline,
    new_run_execution_deadline,
    resumed_execution_deadline,
)
from cayu.egress.transitions import EgressAuthorityAdoptionHandler
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.environments.factory import EnvironmentFactory
from cayu.environments.rebuild import EnvironmentRebuilder
from cayu.events import (
    Event,
    EventType,
    event_durable_sequence,
    event_with_durable_sequence,
)
from cayu.execution_profiles import (
    ExecutionProfileIdentity,
)
from cayu.external_agents._session_control import require_native_session
from cayu.external_wait_hosting import external_wait_hosting as _external_wait_hosting
from cayu.external_wait_hosting import host_external_waits as _host_external_waits
from cayu.fork_controllers import (
    ForkControllerDenied,
    VerifiedForkController,
    require_verified_fork_controller,
)
from cayu.knowledge._approved_call_check import approval_knowledge_coverage, check_approved_call
from cayu.knowledge._publication import KnowledgePublicationScope
from cayu.knowledge._recheck_caps import KnowledgeRecheckCaps
from cayu.knowledge.access import child_request_from_parent, pinned_label_keys
from cayu.knowledge.base import KnowledgeStore
from cayu.knowledge.checks import KnowledgeCheckBinding, KnowledgeChecks
from cayu.knowledge.outcome_signals import KnowledgeOutcomeSignals, denied_approvals_watcher
from cayu.knowledge.scopes import (
    KnowledgeAccessScope,
    copy_knowledge_access_scope,
)
from cayu.knowledge.similarity import KnowledgeSimilarity, LexicalKnowledgeSimilarity
from cayu.managed_settings import ManagedSetting, ManagedSettings
from cayu.mcp.tools import (
    McpToolset,
    McpToolsetRefreshResult,
)
from cayu.messages import (
    FilePart,
    Message,
    PeerContentPart,
)
from cayu.notices import NoticeStore
from cayu.observability._store_watchers import resolve_event_watcher_store
from cayu.observability.events import EventSink
from cayu.observability.hooks import (
    RuntimeHook,
)
from cayu.observability.timing import (
    ModelStepPreparationTiming,
    RuntimeTimingConfig,
    RuntimeTimingSink,
    RuntimeTimingStatus,
    ToolRoundTiming,
)
from cayu.observability.watchers import EventWatcherStore, _clock_or_utc_now
from cayu.providers.base import ModelProvider, ModelRequest
from cayu.providers.retry_policy import RetryPolicy, copy_retry_policy
from cayu.releases import ReleaseIdentity, resolve_release_identity
from cayu.resource_access import (
    ResourceAccessPolicy,
    ResourceSessionStream,
    runtime_stream_entrance,
)
from cayu.runtime import _hook_actions, _sandbox_discard
from cayu.runtime import _inline_dispatch as inline_dispatch
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime import _session_request_boundary as session_request_boundary
from cayu.runtime import _stored_approval as stored_approvals
from cayu.runtime import _stranded_approval_denial as stranded
from cayu.runtime._application_run_defaults import (
    with_resolved_retry_policy,
    with_run_ceiling,
)
from cayu.runtime._assistant_model_publication import AssistantModelPublication
from cayu.runtime._auxiliary_inference import AuxiliaryInferenceOwner
from cayu.runtime._browser_control_runtime import BrowserControlRuntime
from cayu.runtime._checkpoint_store import (
    load_runtime_session_checkpoint_snapshot,
    runtime_checkpoint_session_store,
)
from cayu.runtime._closed_refusals import says_closed
from cayu.runtime._compaction.automatic import AutomaticCompaction
from cayu.runtime._compaction.explicit import SessionCompaction
from cayu.runtime._continuation_deadline import (
    _ResumeDeadlineState,
    after_settle_admission,
    plan_continuation_deadline,
)
from cayu.runtime._continuation_task_failure import ApprovalTaskFailureIdentity
from cayu.runtime._delegated_event_stream import (
    _close_delegated_event_stream as _close_delegated_event_stream,
)
from cayu.runtime._delegated_event_stream import (
    _RunFenceOwnedEventStream,
)
from cayu.runtime._diagnostics import ExceptionDiagnostic, exception_diagnostic
from cayu.runtime._durable_subagent_coordinator import (
    DurableSubagentCoordinator,
    DurableSubagentPreparedRun,
)
from cayu.runtime._durable_subagents import (
    DurableSubagentSubmissionIntent,
)
from cayu.runtime._durable_tool_round import DeferredInteractionInput
from cayu.runtime._early_decision import says_early
from cayu.runtime._environment_lifecycle import (
    EnvironmentLifecycle,
    render_initial_system_prompt,
)
from cayu.runtime._event_projection import (
    PUBLIC_EVENT_ID_PREFIX,
    project_persisted_runtime_event,
    project_runtime_event,
    public_event_envelope_alias,
    public_event_linkage_id,
    public_event_linkage_sequence,
)
from cayu.runtime._event_watcher_delivery import EventWatcherSupervisor
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._execution_profile_classification import ExecutionProfileClassifier
from cayu.runtime._execution_profile_comparison import (
    ComparedSessionNotFound,
    SessionExecutionProfileComparison,
    compare_session_execution_profile,
)
from cayu.runtime._execution_profile_continuation import ExecutionProfileContinuation
from cayu.runtime._execution_profile_identity_validation import (
    copy_secret_free_execution_profile_behavior_identity,
)
from cayu.runtime._execution_to_wait import _ExecutionToWait
from cayu.runtime._external_execution_to_wait import _ExternalExecutionToWait
from cayu.runtime._failure_ownership import recovering_now
from cayu.runtime._foreground_child_delivery import ForegroundChildDeliveryOwner
from cayu.runtime._foreground_gate_continuation import ForegroundGatePolicyOwner
from cayu.runtime._fork_source_capture import (
    _detached_fork_source_snapshot_failure,
    _fork_source_snapshot_from_material,
)
from cayu.runtime._fork_workspaces import scoped_event_stream
from cayu.runtime._held_tool_calls import HeldToolCalls
from cayu.runtime._incomplete_session_recovery import IncompleteSessionRecovery
from cayu.runtime._interruption_coordinator import (
    BackgroundInterruptionCoordinator,
)
from cayu.runtime._isolated_tool_process import retained_isolated_tool_cleanups_unresolved
from cayu.runtime._local_execution_attempt_owner import retained_local_execution_tasks
from cayu.runtime._manual_model_completion_recovery import ManualModelCompletionRecovery
from cayu.runtime._model_completion_recovery import ModelCompletionRecovery
from cayu.runtime._model_step_executor import (
    ModelStepExecutor,
)
from cayu.runtime._pending_tool_round_recovery import PendingToolRoundRecovery
from cayu.runtime._producer_execution import _ProducerExecution
from cayu.runtime._provider_disposition_recovery import ProviderDispositionRecovery
from cayu.runtime._public_task_scheduling import (
    inspect_task_schedule_events,
    publish_task_schedule,
)
from cayu.runtime._queued_dispatch_coordinator import QueuedDispatchCoordinator
from cayu.runtime._recovery_admission import RecoveryAdmission
from cayu.runtime._recovery_coordinator import RecoveryCoordinator
from cayu.runtime._recovery_ownership import RecoveryOwnership
from cayu.runtime._recovery_plan_coordinator import RecoveryPlanCoordinator
from cayu.runtime._run_limit_stream import (
    DeadlineOutcomeAdmission,
    continuation_deadline_outcome,
    deadline_outcome_stream,
)
from cayu.runtime._run_limits import (
    RunLimitController,
    SessionUsageTracker,
)
from cayu.runtime._session_abandonment import SessionAbandonment
from cayu.runtime._session_checkpoint_admission import _reject_unresumable_session_checkpoint
from cayu.runtime._session_closure_projection import (
    project_closure_manifest,
    project_closure_report,
)
from cayu.runtime._session_control import (
    SessionControl,
)
from cayu.runtime._session_drives import decision_under_way
from cayu.runtime._session_engine import (
    SessionEngine,
    _environment_name,
)
from cayu.runtime._session_execution_presence import process_owner_id
from cayu.runtime._session_finalization import SessionFinalization
from cayu.runtime._session_fork import SessionFork
from cayu.runtime._session_interruption import SessionInterruption
from cayu.runtime._session_interruption_cleanup import SessionInterruptionCleanup
from cayu.runtime._session_message_coordinator import SessionMessageCoordinator
from cayu.runtime._session_outcome_publication import SessionOutcomePublication
from cayu.runtime._session_preparation import SessionPreparation
from cayu.runtime._session_recovery import SessionRecovery
from cayu.runtime._session_request_boundary import _validate_resume_request, _validate_run_request
from cayu.runtime._session_run.checkpoint_replacement import (
    _replace_checkpoint_preserving_runtime_state,
)
from cayu.runtime._session_task_lifecycle import SessionTaskLifecycle
from cayu.runtime._stored_approval import StoredApproval
from cayu.runtime._task_execution_admission import verifier_aware_task_execution_outcome
from cayu.runtime._task_store_operation_boundary import (
    raise_task_store_operation_failure,
    task_store_completion_evaluation_capability_is_complete,
    task_store_completion_verifier_dispatch_capability_is_complete,
)
from cayu.runtime._terminal_event_publication import TerminalEventPublication
from cayu.runtime._terminal_evidence_finalization import TerminalEvidenceFinalization
from cayu.runtime._terminal_evidence_reader import TerminalEvidenceReader
from cayu.runtime._tool_invocation.admission import ToolInvocationAdmission
from cayu.runtime._tool_invocation.hooks import ToolInvocationHooks
from cayu.runtime._tool_invocation.invocation import ToolInvocation
from cayu.runtime._tool_invocation.resources import ToolInvocationResources
from cayu.runtime._tool_invocation.terminal import ToolTerminalPublisher
from cayu.runtime._tool_round_executor import (
    ToolRoundExecutor,
)
from cayu.runtime._user_input_recovery_evidence import UserInputRecoveryEvidence
from cayu.runtime._work_attempt_coordinator import WorkAttemptCoordinator, WorkAttemptOperations
from cayu.runtime._work_attempt_execution import WorkAttemptExecution
from cayu.runtime._work_attempt_invocation import WorkAttemptRecoveryOwnership
from cayu.runtime._workspace_observation_recovery import WorkspaceObservationRecovery
from cayu.runtime.application_lifecycle import (
    DEFAULT_APPLICATION_SHUTDOWN_TIMEOUT_SECONDS,
    ApplicationAdmission,
    ApplicationAdmissionsSealed,
    ApplicationLifecycleState,
    ApplicationShutdown,
    ApplicationShutdownOutcome,
    ApplicationShutdownStepReason,
    ShutdownStage,
    ShutdownStepSpec,
    SupportsAsyncAclose,
    SupportsAsyncClose,
    _admitted_entrance,
    _tracked_entrance,
)
from cayu.runtime.build_provenance import current_runtime_build_provenance
from cayu.runtime.config_inspection import CandidateExecutionProfile, EffectiveRunConfiguration
from cayu.runtime.execution_profiles import (
    ExecutionProfilePolicy,
)
from cayu.runtime.human_attention import (
    HumanAttentionObservation,
    HumanAttentionReference,
    observe_human_attention,
)
from cayu.runtime.loop_policies import (
    LoopPolicy,
    validate_loop_policies,
)
from cayu.runtime.manifest import AppManifest, describe_app
from cayu.runtime.mcp_manifest_policy import (
    McpManifestPolicy,
    copy_mcp_manifest_policy,
)
from cayu.runtime.provider_operation_cancellation import (
    ProviderOperationCancellationLifecycle,
    ProviderOperationCancellationLifecycleSnapshot,
)
from cayu.runtime.provider_operations import (
    ProviderOperationResolutionAction,
    ProviderOperationResolutionRequest,
    copy_provider_operation_resolution_request,
    load_provider_operation_resolution,
    prepare_provider_operation_resolution_request,
    provider_operation_resolution_request_digest,
)
from cayu.runtime.public_authority import (
    PublicAuthorityAliasCodec,
    PublicAuthorityAliasKeyring,
    PublicSessionAliasNotFound,
    parse_public_authority_alias,
    public_authority_alias_is_reserved,
)
from cayu.runtime.session_closure import (
    BudgetSessionClosureStore,
    SessionClosureChildPolicy,
    SessionClosureExport,
    SessionClosurePolicy,
    SessionClosureReport,
    SessionClosureStore,
    TaskSessionClosureStore,
)
from cayu.runtime.tool_effects import (
    ToolEffectConflict,
    ToolEffectReceipt,
    ToolEffectReconciliationRequest,
    ToolEffectReconciliationTarget,
)
from cayu.sessions import _pending_approval_reader as pending_approval_reader
from cayu.sessions._access_rules import _RECIPIENT_PROVENANCE_CAPABILITY
from cayu.sessions._execution_profile_checkpoint import (
    SessionExecutionProfiles,
    execution_profile_from_session_metadata,
    session_execution_profiles,
)
from cayu.sessions._fork_simulation import fork_simulated_tools
from cayu.sessions._model_failover import ModelTarget
from cayu.sessions._model_stage import (
    ModelCompletionManualRecoveryRequest,
    ModelCompletionManualRecoveryResult,
    copy_model_completion_manual_recovery_request,
)
from cayu.sessions._session_continuation import ContinuationTicket
from cayu.sessions._terminal_evidence import (
    QueuedDispatchTerminalReceipt,
    QueuedDispatchTerminalReceiptQuery,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.cleanup import (
    RecoveryCleanupOwner,
    RecoveryCleanupSessionSnapshot,
    RecoveryCleanupSupervisor,
    RecoveryCleanupSupervisorSnapshot,
    copy_recovery_cleanup_policy,
)
from cayu.sessions.context_views import (
    ContextViewExtensionRegistration,
    ContextViewManifest,
    ContextViewOwnershipRequest,
    ContextViewProjectionSource,
    ContextViewPublicationRequest,
    ContextViewReadback,
    ContextViewSelectionRequest,
    ContextViewTooLarge,
    ParticipantSessionBinding,
    ParticipantSessionCreationReceipt,
    ParticipantSessionCreationRequest,
    ParticipantSessionExecutionRequest,
    RecipientSessionCreationReceipt,
    RecipientSessionCreationRequest,
    json_commitment,
    new_creation_receipt,
    new_recipient_receipt,
    new_session_binding,
    project_context_view_extensions,
    require_independent_context_view_material,
    source_view_commitment,
)
from cayu.sessions.event_delivery import (
    PersistedEventSideEffectClaim,
    PersistedEventSideEffectHealth,
    PersistedEventSideEffectPage,
    PersistedEventSideEffectQuery,
)
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.execution import (
    SessionExecutionConfig,
    SessionExecutionState,
    execution_owned_by,
)
from cayu.sessions.fork_overlays import (
    carries_fork_overlay,
    resolve_fork_lineage,
    session_metadata_in_fork_lineage,
)
from cayu.sessions.forks import ForkSourceSnapshot, _fork_active_model_stage
from cayu.sessions.invocation import (
    SessionInvocationBinding,
    copy_session_invocation_binding,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.messaging import (
    EnqueueSessionMessageRequest,
    EnqueueSessionMessageResult,
    SessionMessageAccessContext,
    SessionMessageAccessPolicy,
    SessionMessageActionRequest,
    SessionMessageActionResult,
    SessionMessageInspection,
    SessionMessageQuery,
    SessionMessageSource,
)
from cayu.sessions.pending_action_contracts import PendingActionQuery, PendingActionResultTooLarge
from cayu.sessions.queries import SessionQuery
from cayu.sessions.records import (
    EventRecord,
    Session,
    SessionStatusConflict,
    copy_session,
)
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryRequest,
    IncompleteSessionRecoveryResult,
    IncompleteSessionsRecoveryPage,
    IncompleteSessionsRecoveryRequest,
    RecoveryExecutionRequest,
    RecoveryPlan,
    RecoveryPlanRequest,
    RecoveryReceipt,
    StartupRecoveryResult,
    copy_incomplete_session_recovery_request,
    copy_incomplete_sessions_recovery_request,
)
from cayu.sessions.requests import (
    CompactSessionRequest,
    ForkSessionRequest,
    InterruptSessionRequest,
    ResumeRequest,
    RunRequest,
    copy_fork_session_request,
    copy_resume_request,
    run_request_with_runtime_generated_authority,
    runtime_model_slot,
    runtime_prepared_session_authority,
    with_event_base_deadline,
)
from cayu.sessions.store import SessionStore
from cayu.sessions.transcript_input import system_prompt_messages_sha256
from cayu.sessions.transcript_queries import TranscriptSnapshot
from cayu.tasks import session_wakes as _session_wakes
from cayu.tasks.admission import (
    WorkAttemptAdmission,
    WorkAttemptClaimRenewalRequest,
    WorkAttemptExecutionRequest,
    WorkAttemptProposalRequest,
    WorkAttemptRecoveryRequest,
    WorkAttemptRunRequest,
)
from cayu.tasks.completion_evaluations import CompletionEvaluationRun
from cayu.tasks.completion_verifier_dispatches import CompletionVerifierDispatch
from cayu.tasks.completion_verifier_profiles import CompletionVerifierProfilePolicy
from cayu.tasks.contracts import (
    CompletionDecision,
    CompletionDecisionApplicationRequest,
    CompletionEvaluatorRef,
    CompletionProposal,
    CompletionResultResolverRef,
    CompletionVerifierRef,
    TaskCompletionDecisionRequired,
    WorkContract,
    WorkContractDraft,
    WorkContractRef,
)
from cayu.tasks.creation import TaskCreate
from cayu.tasks.dispatch import (
    Dispatcher,
    DispatchHandle,
    DispatchRequest,
    DispatchStatus,
    InlineDispatcher,
    _QueuedDispatchEnvelope,
    _QueuedDispatchSettlement,
    copy_dispatch_request,
    redact_dispatch_request,
)
from cayu.tasks.graphs import (
    TaskGraphCreate,
    TaskGraphCreationReceipt,
    TaskGraphEvent,
    TaskGraphSnapshot,
)
from cayu.tasks.handler_cancellation import refuse_run_after_task_cancellation
from cayu.tasks.progress import TaskProgressStore
from cayu.tasks.records import Task
from cayu.tasks.scheduling import (
    TaskRescheduleRequest,
    TaskScheduleCancelRequest,
    TaskScheduleEvent,
    TaskScheduleReceipt,
)
from cayu.tasks.steps import TaskStepStore
from cayu.tasks.store import TaskStore
from cayu.tasks.types import TaskTypeSpec
from cayu.tasks.worker import abandoned_task_lease_operations
from cayu.tools.base import (
    ToolContext,
    ToolResult,
)
from cayu.tools.browser_control_config import BrowserControlConfig
from cayu.tools.discovery import (
    TOOL_DISCOVERY_INSPECTION_MAX_GRANTS,
    TOOL_DISCOVERY_VIEW_OPERATION_KEY,
    ToolDiscoveryViewInconsistentError,
    ToolDiscoveryViewInspection,
    ToolDiscoveryViewNotEnabledError,
    current_tool_discovery_view,
    tool_discovery_generation_id,
    tool_discovery_view_inspection,
)
from cayu.tools.exposure import (
    tool_capability_ceiling_from_session_metadata,
)
from cayu.tools.grants import (
    TARGETED_TOOL_GRANT_INSPECTION_MAX_RECORDS,
    TargetedToolGrantInspection,
    targeted_tool_grant_inspection,
)
from cayu.tools.result_projection import (
    ToolResultProjectionPolicy,
    copy_tool_result_projection_policy,
)
from cayu.tools.rounds import (
    ToolRoundRecoveryRequest,
    copy_tool_round_recovery_request,
)
from cayu.tools.terminal_publication import (
    ToolTerminalPublicationGovernor,
    ToolTerminalPublicationMetricsSnapshot,
)
from cayu.vaults.redaction import SecretRedactionStream, SecretRedactor
from cayu.verification._verified_completion import VerifiedCompletionCoordinator
from cayu.verification.completion_evaluators import CompletionEvaluator
from cayu.verification.completion_result_resolvers import (
    CompletionResultResolutionRequest,
    CompletionResultResolver,
)
from cayu.verification.completion_verifiers import (
    CompletionVerifierExecutionRequest,
    DeterministicCompletionVerifier,
)
from cayu.verification.provider_completion_verifiers import ProviderCompletionVerifier
from cayu.workspaces.observation_recovery import abandoned_workspace_observation_reads
from cayu.workspaces.sources import WorkspaceSource

logger = logging.getLogger(__name__)

RegisteredAgent = runtime_records.RegisteredAgent
RegisteredEnvironment = runtime_records.RegisteredEnvironment

_WorkerStepResult = TypeVar("_WorkerStepResult")

if TYPE_CHECKING:
    from fastapi import APIRouter

    from cayu.approvals.authorization_grant_hosting import ToolAuthorizationGrantHosting
    from cayu.approvals.tool_call_preauthorization_hosting import (
        ToolCallPreauthorizationHosting,
    )
    from cayu.collaboration._clarification_recovery_types import (
        ClarificationDeliveryRecovery,
        ClarificationDueQuestionPage,
        ClarificationExpiryReceipt,
        ClarificationExpiryRequest,
        ClarificationPendingDeliveryPage,
        ClarificationPendingServicePage,
        ClarificationServiceInspectionPage,
        ClarificationServiceRecovery,
    )
    from cayu.collaboration._clarification_reply_api import (
        ClarificationReplyAcceptance,
        ClarificationReplyRequest,
    )
    from cayu.collaboration._contracts import OperationRef
    from cayu.collaboration._planning_records import (
        RequestPlanningCursor,
        RequestPlanningPage,
        RequestPlanningRecord,
    )
    from cayu.collaboration._producer_cleanup_finalization import ProducerCleanupFinalized
    from cayu.collaboration._producer_contracts import (
        ProducerCompletionRecord,
        ProducerDeliveryRecord,
        ProducerExportRecord,
        ProducerOutputProposal,
        ProducerOutputRecord,
        ProducerOutputRegistration,
    )
    from cayu.collaboration._producer_delivery_recovery import (
        ProducerDeliveryRecovery,
        ProducerDeliveryStatus,
    )
    from cayu.collaboration._producer_disposition import ProducerDispositionStatus
    from cayu.collaboration._producer_export_cleanup import ProducerExportCleanupStatus
    from cayu.collaboration._producer_inspection import ProducerOutputInspection
    from cayu.collaboration._producer_progress_contracts import ProducerProgressOccurrence
    from cayu.collaboration._producer_recovery import ProducerOutputRecovery, ProducerPendingPage
    from cayu.collaboration._wait_discovery import (
        WaitDiscoveryCursor,
        WaitDiscoveryPage,
        WaitRecovery,
    )
    from cayu.evals.runtime_replay import RuntimeReplayReport, RuntimeReplayRequest
    from cayu.external_wait_hosting import ExternalWaitHosting
    from cayu.runtime import CostAccountingSnapshot
    from cayu.runtime._host_continuation_discovery import (
        ContinuationDiscoveryPage,
        ContinuationRecovery,
    )
    from cayu.runtime._producer_retirement import ProducerCleanupReclamation
    from cayu.runtime._session_continuation_resume import _ResumeAdmissionHandoff
    from cayu.runtime.session_steering import (
        SessionSteeringReceipt,
        StopAfterCurrentToolRoundRequest,
    )
    from cayu.server.cloud_webhooks import (
        CloudWebhookDelivery,
        CloudWebhookReceiver,
        DeliveryStep,
    )
    from cayu.sessions._external_content import ExternalContentRef
    from cayu.sessions._participant_discovery import (
        ParticipantSessionCursor,
        ParticipantSessionReference,
    )
    from cayu.sessions._session_continuation import ContinuationRecord
    from cayu.sessions.supervision_events import SupervisionEventPage, SupervisionEventQuery
    from cayu.sessions.trace_events import TraceEvent
    from cayu.storage.application import ApplicationStores
    from cayu.storage.retention import (
        RetentionProgressCallback,
        StorageRetentionPolicy,
        StorageRetentionReport,
    )
    from cayu.tasks.groups import (
        TaskGroupCreate,
        TaskGroupCreationReceipt,
        TaskGroupEvent,
        TaskGroupQuiescenceResolution,
        TaskGroupSnapshot,
    )
    from cayu.tasks.operations import TaskCreationOperation
    from cayu.tasks.queries import TaskQuery
    from cayu.verification.verified_task_worker import VerifiedTaskHandler, VerifiedTaskWorker


def _resolve_cayu_app_config(
    config: CayuConfig | None,
) -> tuple[CayuConfig, dict[str, CayuConfigSource]]:
    resolved = copy_cayu_config(config)
    sources: dict[str, CayuConfigSource] = {path: "framework" for path in CAYU_CONFIG_FIELD_OWNERS}
    if config is not None:
        for section_name in config.model_fields_set:
            section = getattr(config, section_name)
            for field_name in section.model_fields_set:
                path = f"{section_name}.{field_name}"
                if path in sources:
                    sources[path] = "application"
    return resolved, sources


class _ParticipantExecutionSettlementReader(PermitSettlementReader):
    def __init__(self, app: CayuApp, expected: PermitCommand, commitment: str) -> None:
        self.app, self.expected, self.commitment = app, expected, commitment

    @property
    def owner(self):
        return self.expected.intent.request.target.owner

    async def lookup(self, expected: PermitCommand):
        if expected != self.expected:
            raise RuntimeError("Participant execution settlement identity conflicts.")
        target = self.expected.intent.request.target
        session = await self.app.session_store.load(target.object_id)
        if session is None or session.instance_id != target.incarnation:
            return ExactUnavailable()
        from cayu.sessions._checkpoint_preservation import (
            _invocation_lifecycle_authority_read_scope,
        )

        with _invocation_lifecycle_authority_read_scope():
            checkpoint = await self.app.session_store.load_checkpoint(session.id)
        from cayu.runtime._producer_release import producer_participant_settlement

        producer = await producer_participant_settlement(
            self.app.session_store, checkpoint, expected, self.commitment
        )
        if producer is not None:
            return producer
        ledger = None if checkpoint is None else checkpoint.get("invocation_lifecycle_receipt")
        consumed = any(
            isinstance(item, dict)
            and item.get("participant_permit_operation") == expected.operation.caller_key
            and item.get("participant_permit_commitment") == self.commitment
            for item in (() if not isinstance(ledger, dict) else ledger.get("receipts", ()))
        )
        if consumed and session.status.value in {"completed", "failed", "interrupted"}:
            outcome = "quiescent"
        elif not consumed and session.status.value == "pending":
            outcome = "excluded"
        else:
            return ExactUnavailable()
        return ExactMatch[ReceivingSettlementReceipt](
            receipt=ReceivingSettlementReceipt(
                expected=expected,
                receiving_owner=self.owner,
                receipt_id=f"session:{session.id}:{session.instance_id}",
                outcome=outcome,
            )
        )


# The share of the remaining shutdown deadline that late provider starts may use.
_PROVIDER_RECONCILIATION_BUDGET_SHARE = 0.5


class CayuApp(
    WorkflowEntrances,
    ExecutionSnapshotEntrances,
    PeerContentEntrances,
    ManagedSettingsEntrances,
    BudgetAmountEntrances,
    ModelSlotEntrances,
    ConnectionSlotEntrances,
    RegistrationEntrances,
    HumanReviewEntrances,
    SessionAbandonmentEntrances,
    SessionForkEntrances,
    SessionRolloverEntrances,
    NoticeEntrances,
    ForkWorkspaceEntrances,
):
    """Application runtime for registered specialists, providers, and session state."""

    def __init__(
        self,
        *,
        config: CayuConfig | None = None,
        session_store: SessionStore | None = None,
        resource_access_policy: ResourceAccessPolicy | None = None,
        task_store: TaskStore | None = None,
        task_progress_store: TaskProgressStore | None = None,
        task_step_store: TaskStepStore | None = None,
        notice_store: NoticeStore | None = None,
        show_knowledge_flags: bool = True,
        knowledge_checks: KnowledgeChecks | None = None,
        knowledge_outcome_signals: KnowledgeOutcomeSignals | None = None,
        knowledge_store: KnowledgeStore | None = None,
        knowledge_access_scope: KnowledgeAccessScope | None = None,
        knowledge_review_namespace: str | None = None,
        knowledge_review_labels: dict[str, str] | None = None,
        knowledge_similarity: KnowledgeSimilarity | None = None,
        dispatcher: Dispatcher | None = None,
        budget_policy: BudgetPolicy | None = None,
        budget_application: str | None = None,
        budget_store: BudgetStore | None = None,
        budget_ledger: BudgetLedger | None = None,
        budget_binding_receiver: BudgetBindingReceiver | None = None,
        enable_common_root_budget_binding: bool = False,
        allow_unaccounted_external_tools: bool = False,
        event_watcher_store: EventWatcherStore | None = None,
        runtime_hooks: Iterable[RuntimeHook] | None = None,
        loop_policies: Iterable[LoopPolicy] | None = None,
        mcp_manifest_policy: McpManifestPolicy | None = None,
        human_review_policy: HumanReviewPolicy | None = None,
        inbox_ask_tools: bool = False,
        session_message_access_policy: SessionMessageAccessPolicy | None = None,
        collaboration_store: CollaborationStore | None = None,
        collaboration: CollaborationRegistration | None = None,
        collaboration_requests: RequestRegistration | None = None,
        session_exports: SessionExportRegistration | None = None,
        context_view_extensions: Iterable[ContextViewExtensionRegistration] | None = None,
        tool_result_projection_policy: ToolResultProjectionPolicy | None = None,
        execution_profile_policy: ExecutionProfilePolicy | None = None,
        completion_verifier_profile_policy: CompletionVerifierProfilePolicy | None = None,
        browser_control: BrowserControlConfig | None = None,
        egress_authority_adoption_handler: EgressAuthorityAdoptionHandler | None = None,
        context_counting: ContextCountingConfig | None = None,
        request_footprint: RequestFootprintConfig | None = None,
        event_sinks: Iterable[EventSink] | None = None,
        human_attention_handoff: attention.HumanAttentionHandoff | None = None,
        enable_logging: bool = True,
        runtime_timing: RuntimeTimingConfig | None = None,
        timing_sinks: Iterable[RuntimeTimingSink] | None = None,
        secret_redactor: SecretRedactor | None = None,
        public_authority_alias_keyring: PublicAuthorityAliasKeyring | None = None,
        session_closure_stores: Iterable[SessionClosureStore] | None = None,
        clock: Callable[[], datetime] | None = None,
        session_execution: SessionExecutionConfig | None = None,
        release_identity: ReleaseIdentity | None = None,
        owned_resources: Iterable[SupportsAsyncClose | SupportsAsyncAclose] = (),
        managed_settings: ManagedSettings | None = None,
        model_slots: ModelSlots | None = None,
    ) -> None:
        self._admission = ApplicationAdmission()
        owned_resources = tuple(owned_resources)
        # Caller-supplied stores and providers are never closed by the app. A
        # caller may hand ownership over explicitly; those are closed, in reverse
        # order, only once a shutdown settles every subsystem.
        self._shutdown = ApplicationShutdown(
            admission=self._admission,
            stages=self._shutdown_stages,
            late_work=self._shutdown_late_work,
            owned_resources=owned_resources,
        )
        self._reported_provider_admission_rejections = 0
        # Resolve once at application startup. Strict deployments fail here,
        # before any session or provider authority can be admitted.
        if browser_control is not None:
            if type(browser_control) is not BrowserControlConfig:
                raise TypeError("browser_control must be BrowserControlConfig.")
            browser_control = BrowserControlConfig(
                policy=browser_control.policy,
                guest_endpoint=browser_control.guest_endpoint,
                purpose=browser_control.purpose,
            )
        if resource_access_policy is not None and not isinstance(
            resource_access_policy, ResourceAccessPolicy
        ):
            raise TypeError("resource_access_policy must be ResourceAccessPolicy.")
        self.resource_access_policy = resource_access_policy
        current_runtime_build_provenance()
        resolved_config, config_sources = _resolve_cayu_app_config(config)
        self._config = resolved_config
        self._config_sources = cast(
            "Mapping[str, CayuConfigSource]",
            MappingProxyType(dict(config_sources)),
        )
        self._config_owners = MappingProxyType(dict(CAYU_CONFIG_FIELD_OWNERS))
        if session_store is not None and not isinstance(session_store, SessionStore):
            raise TypeError("session_store must be a SessionStore.")
        if task_store is not None and not isinstance(task_store, TaskStore):
            raise TypeError("task_store must be a TaskStore.")
        if knowledge_store is not None and not isinstance(knowledge_store, KnowledgeStore):
            raise TypeError("knowledge_store must be a KnowledgeStore.")
        bound_knowledge_access_scope = (
            None if knowledge_store is None else knowledge_store.bound_access_scope()
        )
        if knowledge_store is not None and knowledge_access_scope is None:
            knowledge_access_scope = bound_knowledge_access_scope
        if (knowledge_store is None) != (knowledge_access_scope is None):
            raise ValueError(
                "knowledge_store and knowledge_access_scope must be configured together."
            )
        if (
            knowledge_access_scope is not None
            and bound_knowledge_access_scope is not None
            and copy_knowledge_access_scope(knowledge_access_scope) != bound_knowledge_access_scope
        ):
            raise ValueError(
                "knowledge_access_scope must match the scope bound to knowledge_store."
            )
        if dispatcher is not None and not isinstance(dispatcher, Dispatcher):
            raise TypeError("dispatcher must be a Dispatcher.")
        if budget_store is not None and not isinstance(budget_store, BudgetStore):
            raise TypeError("budget_store must be a BudgetStore.")
        if budget_ledger is not None and not isinstance(budget_ledger, BudgetLedger):
            raise TypeError("budget_ledger must be a BudgetLedger.")
        require_budget_binding_options(
            receiver=budget_binding_receiver,
            enabled=enable_common_root_budget_binding,
            allow_unaccounted_external_tools=allow_unaccounted_external_tools,
        )
        # Without its own, an app on a task store from ``open_application_stores`` keeps
        # progress and saved steps in the stores built beside it (``cayu._store_task_progress``,
        # ``cayu._store_task_steps``).
        task_progress_store = resolve_task_progress_store(task_progress_store, task_store)
        task_step_store = resolve_task_step_store(task_step_store, task_store)
        if notice_store is not None and not isinstance(notice_store, NoticeStore):
            raise TypeError("notice_store must be a NoticeStore.")
        # Without its own, an app on a session store from ``open_application_stores``
        # keeps its notices in the notice store built beside it (``cayu._store_notices``).
        notice_store = resolve_notice_store(notice_store, session_store)
        if type(show_knowledge_flags) is not bool:
            raise TypeError("show_knowledge_flags must be a bool.")
        # Knowledge tools and automatic recall mark revisions with open flags from the
        # notice store (``cayu.knowledge.at_use``) unless the application turns it off.
        knowledge_flag_store = notice_store if show_knowledge_flags else None
        if knowledge_checks is not None and not isinstance(knowledge_checks, KnowledgeChecks):
            raise TypeError("knowledge_checks must be KnowledgeChecks or None.")
        # The application's checks run on entries just before the model sees them
        # (``cayu.knowledge.checks``); with none registered nothing more is read.
        self._knowledge_checks = knowledge_checks or KnowledgeChecks()
        # Only a registry the app made is closed with it; a given one may outlive the app.
        self._owns_knowledge_checks = knowledge_checks is None
        # The hard cap of each agent recheck in flight (``cayu.knowledge.agent_checks``).
        self.knowledge_recheck_caps = KnowledgeRecheckCaps()
        knowledge_check_binding = KnowledgeCheckBinding(
            self._knowledge_checks,
            notices=notice_store,
            writer=self if notice_store is not None else None,
            show_flags=show_knowledge_flags,
        )
        # Its rechecks left running after a use are drained at shutdown.
        self._knowledge_check_binding = knowledge_check_binding
        if knowledge_outcome_signals is not None and not isinstance(
            knowledge_outcome_signals, KnowledgeOutcomeSignals
        ):
            raise TypeError("knowledge_outcome_signals must be KnowledgeOutcomeSignals or None.")
        # Cayu's own signals counted as rejected work (``cayu.knowledge.outcome_signals``),
        # each off until the application turns it on.
        self._knowledge_outcome_signals = knowledge_outcome_signals or KnowledgeOutcomeSignals()
        if event_watcher_store is not None and not isinstance(
            event_watcher_store,
            EventWatcherStore,
        ):
            raise TypeError("event_watcher_store must be an EventWatcherStore.")
        if secret_redactor is not None and not isinstance(secret_redactor, SecretRedactor):
            raise TypeError("secret_redactor must be a SecretRedactor.")
        if public_authority_alias_keyring is not None and not isinstance(
            public_authority_alias_keyring,
            PublicAuthorityAliasKeyring,
        ):
            raise TypeError("public_authority_alias_keyring must be a PublicAuthorityAliasKeyring.")
        if execution_profile_policy is not None and not isinstance(
            execution_profile_policy,
            ExecutionProfilePolicy,
        ):
            raise TypeError("execution_profile_policy must be an ExecutionProfilePolicy.")
        if completion_verifier_profile_policy is not None and not isinstance(
            completion_verifier_profile_policy,
            CompletionVerifierProfilePolicy,
        ):
            raise TypeError(
                "completion_verifier_profile_policy must be a CompletionVerifierProfilePolicy."
            )
        if egress_authority_adoption_handler is not None and not isinstance(
            egress_authority_adoption_handler,
            EgressAuthorityAdoptionHandler,
        ):
            raise TypeError(
                "egress_authority_adoption_handler must be an EgressAuthorityAdoptionHandler."
            )
        self._egress_authority_adoption_handler = egress_authority_adoption_handler
        if type(enable_logging) is not bool:
            raise TypeError("enable_logging must be a bool.")
        resolved_secret_redactor = (
            secret_redactor if secret_redactor is not None else SecretRedactor()
        )
        hooks = _validate_runtime_hooks(
            runtime_hooks,
            field_name="runtime_hooks",
            redactor=resolved_secret_redactor,
        )
        policies = validate_loop_policies(loop_policies, field_name="loop_policies")
        policy_execution_profile_identities = tuple(
            copy_secret_free_execution_profile_behavior_identity(
                policy.execution_profile_identity,
                redactor=resolved_secret_redactor,
                field_name=f"loop_policies[{index}].execution_profile_identity",
            )
            for index, policy in enumerate(policies)
        )
        # Opaque registrations are comparable only within this frozen app
        # registration. A new app may carry different behavior behind the same
        # component type and slot, even when it lives in the same OS process.
        self._execution_profile_process_identity = uuid4().hex
        # Wall-clock seam for time-based approval expiry (tests inject a fake).
        self._clock = _clock_or_utc_now(clock)
        manifest_policy = copy_mcp_manifest_policy(mcp_manifest_policy)
        result_projection_policy = copy_tool_result_projection_policy(tool_result_projection_policy)
        context_counting_config = copy_context_counting_config(context_counting)
        request_footprint_config = copy_request_footprint_config(request_footprint)
        execution_profile_policy_identity = None
        if execution_profile_policy is not None:
            execution_profile_policy_identity = require_durable_clean_nonblank(
                execution_profile_policy.identity,
                "execution_profile_policy.identity",
            )
            require_unicode_scalar_text(
                execution_profile_policy_identity,
                "execution_profile_policy.identity",
            )
            if len(execution_profile_policy_identity.encode("utf-8")) > 256:
                raise ValueError(
                    "execution_profile_policy.identity must be at most 256 UTF-8 bytes."
                )
            if (
                resolved_secret_redactor.redact_text(execution_profile_policy_identity)
                != execution_profile_policy_identity
            ):
                raise ValueError(
                    "execution_profile_policy.identity contains a workload secret and cannot "
                    "be used as durable policy authority."
                )
        configured_alias_codec = (
            None
            if public_authority_alias_keyring is None
            else PublicAuthorityAliasCodec(public_authority_alias_keyring)
        )
        if event_sinks is None:
            sinks = []
        else:
            if isinstance(event_sinks, str | bytes):
                raise TypeError("event_sinks must be an iterable of EventSink instances.")
            try:
                sinks = list(event_sinks)
            except TypeError as exc:
                raise TypeError("event_sinks must be an iterable of EventSink instances.") from exc
        for sink in sinks:
            if not isinstance(sink, EventSink):
                raise TypeError("event_sinks must contain EventSink instances.")
        # The handoff bound to this app, its own or one whose sink it was composed with.
        self._bound_attention_handoff: attention.HumanAttentionHandoff | None = None
        self.human_attention_handoff = attention.attach_handoff(
            self, human_attention_handoff, sinks
        )
        if enable_logging:
            from cayu.observability.logging import LoggingEventSink

            sinks.insert(0, LoggingEventSink(redactor=resolved_secret_redactor))
        tool_execution = resolved_config.tool_execution
        operations = resolved_config.operations
        self._max_file_attachment_bytes = tool_execution.max_file_attachment_bytes
        self._max_total_file_attachment_bytes = tool_execution.max_total_file_attachment_bytes
        self._max_file_attachments_per_request = tool_execution.max_file_attachments_per_request
        self._image_decode_policy = ImageDecodePolicy(
            max_frame_bytes=tool_execution.image_max_frame_bytes,
            max_total_bytes=tool_execution.image_max_total_bytes,
            max_frames=tool_execution.image_max_frames,
        )
        self._tool_timeout_seconds = tool_execution.tool_timeout_seconds
        self._max_parallel_tool_calls = tool_execution.max_parallel_tool_calls
        self._max_environment_lifecycle_owners = operations.max_environment_lifecycle_owners
        self._recovery_cleanup_policy = copy_recovery_cleanup_policy(
            operations.recovery_cleanup_policy
        )
        self._recovery_cleanup_supervisor = RecoveryCleanupSupervisor(self._recovery_cleanup_policy)
        self.session_store = (
            session_store
            if session_store is not None
            else InMemorySessionStore(
                public_authority_alias_codec=configured_alias_codec,
            )
        )
        store_alias_codec = self.session_store.public_authority_alias_codec
        if configured_alias_codec is not None and store_alias_codec != configured_alias_codec:
            raise ValueError(
                "session_store and CayuApp must use the same public authority alias keyring."
            )
        self._public_authority_alias_codec = store_alias_codec or configured_alias_codec
        if resolved_secret_redactor.has_values and (
            self._public_authority_alias_codec is None
            or not self.session_store.supports_public_authority_aliases
        ):
            raise ValueError(
                "A secret-redacting CayuApp requires a SessionStore configured with "
                "durable public authority aliases and an explicit alias keyring."
            )
        self._runtime_session_store = runtime_checkpoint_session_store(
            self.session_store,
            task_store=task_store,
            on_retention_admission_failure=lambda session, failure: (
                self._session_finalization.finalize_failed_retention_admission(session, failure)
            ),
        )
        self._resource_session_stream = ResourceSessionStream(
            get_store=lambda: self.session_store,
            get_policy=lambda: self.resource_access_policy,
        )
        closure_stores = () if session_closure_stores is None else tuple(session_closure_stores)
        for closure_store in closure_stores:
            if not isinstance(getattr(closure_store, "store_id", None), str):
                raise TypeError("session_closure_stores must expose a string store_id.")
        from cayu.storage.application import ApplicationStores

        # Handed-over stores whose session store the app runs on; parts built
        # from the app reach them through ``application_stores``.
        self._application_stores = next(
            (
                resource
                for resource in owned_resources
                if isinstance(resource, ApplicationStores)
                and resource.session_store is self.session_store
            ),
            None,
        )
        self._task_store = task_store
        self._task_progress_store = task_progress_store
        self._task_step_store = task_step_store
        self._notice_store = notice_store
        # Set when an agent registers a wake tool; task workers then reconcile wakes.
        self._uses_session_wakes = False
        self._running_task_queries: list[TaskQuery | None] = []
        self._own_tasks_proven: set[str] = set()
        # And when one may wake a call early (``may_wake_early``): its notices and sweep.
        self._early_wakes: Any = None
        self._external_wait_hosting: ExternalWaitHosting | None = None
        self._cloud_webhook_receiver: CloudWebhookReceiver | None = None
        self._cloud_webhooks_closed = False
        self._tool_authorization_grant_hosting: ToolAuthorizationGrantHosting | None = None
        self._tool_call_preauthorization_hosting: ToolCallPreauthorizationHosting | None = None
        self._recovery_task_store = task_store
        self._knowledge_store = knowledge_store
        owned_store_ids = list(closure_stores)
        if self.task_store is not None:
            owned_store_ids.append(TaskSessionClosureStore(self.task_store))
        owned_store_ids.append(BudgetSessionClosureStore())
        self._secret_redactor = resolved_secret_redactor
        self._release_identity = resolve_release_identity(release_identity, self._secret_redactor)
        self._environment_registry = ApplicationEnvironmentRegistry(
            session_store=self.session_store,
            secret_redactor=self._secret_redactor,
            clock=self._clock,
            session_closure_stores=tuple(owned_store_ids),
            knowledge_store=self.knowledge_store,
        )
        self._workspace_sources: dict[str, WorkspaceSource] = {}
        self.knowledge_access_scope = (
            None
            if knowledge_access_scope is None
            else copy_knowledge_access_scope(knowledge_access_scope)
        )
        self.knowledge_review_namespace = (
            require_clean_nonblank(knowledge_review_namespace, "knowledge_review_namespace")
            if knowledge_review_namespace is not None
            else None
        )
        self.knowledge_review_labels = copy_label_map(
            knowledge_review_labels or {},
            "knowledge_review_labels",
        )
        if knowledge_similarity is not None and not isinstance(
            knowledge_similarity, KnowledgeSimilarity
        ):
            raise TypeError("knowledge_similarity must be a KnowledgeSimilarity.")
        #: Scores how alike knowledge entries are, for proposal lookups and review grouping.
        self.knowledge_similarity: KnowledgeSimilarity = (
            LexicalKnowledgeSimilarity() if knowledge_similarity is None else knowledge_similarity
        )
        self.dispatcher = dispatcher if dispatcher is not None else InlineDispatcher()
        self._policy_prices = PolicyPrices(self)
        self._budget_application = validate_budget_application(budget_application)
        self.budget_policy = budget_policy
        self.budget_store = (
            budget_store if budget_store is not None else SessionBudgetStore(self.session_store)
        )
        self.budget_ledger = resolve_budget_ledger(budget_ledger, self.session_store)
        self.budget_binding_receiver = budget_binding_receiver
        self.enable_common_root_budget_binding = enable_common_root_budget_binding
        #: Whether EXTERNAL tools run under common-root binding, although what they spend
        #: downstream is not counted against the root budget.
        self.allow_unaccounted_external_tools = allow_unaccounted_external_tools
        self._event_watcher_supervisor = EventWatcherSupervisor()
        self.event_watcher_store = resolve_event_watcher_store(
            event_watcher_store, self.session_store
        )
        self._browser_control_runtime = (
            None
            if browser_control is None
            else BrowserControlRuntime(
                config=browser_control,
                store=self._runtime_session_store,
                redactor=self._secret_redactor,
                clock=self._clock,
            )
        )
        self._runtime_hooks = tuple(hooks)
        self._loop_policies = tuple(policies)
        if type(inbox_ask_tools) is not bool:
            raise TypeError("inbox_ask_tools must be bool.")
        # The code's default for the managed setting ``inbox.ask_tools``.
        self._inbox_ask_tools = inbox_ask_tools
        # Read once, here; a malformed value fails the build rather than being skipped.
        review_key = _human_review_key_from_environment()
        self._configure_human_review(
            human_review_policy, self._public_authority_alias_codec, review_key
        )
        codec = self._public_authority_alias_codec
        self._knowledge_checks._bind_application(
            None if codec is None else codec.keyring, clock, review_key=review_key
        )
        self._loop_policy_execution_profile_identities = policy_execution_profile_identities
        self._mcp_manifest_policy = manifest_policy
        self._tool_result_projection_policy = result_projection_policy
        self._context_counting = context_counting_config
        self._request_footprint = request_footprint_config
        self._event_sinks = tuple(sinks)
        self._foreground_child_delivery_owner = ForegroundChildDeliveryOwner(
            self._runtime_session_store
        )
        self._event_writer = RuntimeEventWriter(
            session_store=self._runtime_session_store,
            budget_store=self.budget_store,
            event_sinks=self._event_sinks,
            secret_redactor=self._secret_redactor,
            public_authority_alias_codec=self._public_authority_alias_codec,
            continue_foreground_parent=self._continue_foreground_parent,
            runtime_timing=runtime_timing,
            timing_sinks=() if timing_sinks is None else tuple(timing_sinks),
            release_identity=self._release_identity,
        )
        self._verified_completion = VerifiedCompletionCoordinator(
            task_store=self.task_store,
            session_store=self._runtime_session_store,
            event_writer=self._event_writer,
            secret_redactor=self._secret_redactor,
            profile_policy=completion_verifier_profile_policy,
            release=lambda admission: (
                self._work_attempt_execution.load_work_attempt_release_evidence(admission)
            ),
            admit=lambda request, *, execution: self.admit_work_attempt(
                request, execution=execution
            ),
            provider_registrations=lambda: self._provider_registry.registrations,
            execution_profile_process_identity=self._execution_profile_process_identity,
        )
        self._environment_lifecycle = EnvironmentLifecycle(
            session_store=self._runtime_session_store,
            event_writer=self._event_writer,
            checkpoint_transform=_replace_checkpoint_preserving_runtime_state,
            secret_redactor=self._secret_redactor,
            max_environment_lifecycle_owners=self._max_environment_lifecycle_owners,
            egress_authority_adoption_handler=egress_authority_adoption_handler,
            execution_presence_stopped=lambda session_id, run_epoch: (
                self._session_control.execution_presence.stop_and_wait(
                    session_id, run_epoch=run_epoch
                )
            ),
            shared_allocations=self._environment_registry.shared_allocations,
            session_runs=lambda: self._session_control,
        )
        self._run_limit_controller = RunLimitController(
            session_store=self._runtime_session_store,
            budget_store=self.budget_store,
            budget_ledger=self.budget_ledger,
            event_writer=self._event_writer,
            clock=self._clock,
            budget_binding_receiver=self.budget_binding_receiver,
            common_root_budget_binding_enabled=self.enable_common_root_budget_binding,
            fork_lineage_tools=lambda owner, session: (
                self._agent_registry.require_fork_lineage_tools(owner, session)
            ),
            fork_caps=lambda *key: self._agent_registry.fork_lineage_budget_limits(
                *key, clock=self._clock
            ),
            fork_cap_pricing=lambda owner: self._agent_registry.price_fork_controller_caps(owner),
            session_caps=self.knowledge_recheck_caps.limits,
            session_cap_pricing=self.knowledge_recheck_caps.price,
            fork_tool_call_limits=lambda: self._agent_registry.fork_tool_call_limits,
            policy_prices=self._policy_prices,
            managed_amount=self._managed_budget_amount,
            ceilings=lambda: self._managed_ceilings,
            provider=lambda name: (
                registered.provider
                if (registered := self._provider_registry.registrations.get(name)) is not None
                else None
            ),
        )
        self._agent_registry = ApplicationAgentRegistry(
            session_store=self.session_store,
            environment_registry=self._environment_registry,
            secret_redactor=self._secret_redactor,
            tool_timeout_seconds=self._tool_timeout_seconds,
            mcp_manifest_policy=self._mcp_manifest_policy,
            notification_refresh=self._refresh_mcp_toolset_after_notification,
            admission=self._admission,
        )
        self._task_types = ApplicationTaskTypes(self._secret_redactor)
        self._structured_output_checks = StructuredOutputChecks(self._secret_redactor)
        self._verified_task_handlers: dict[str, VerifiedTaskHandler] = {}
        self._knowledge_publication_scope = KnowledgePublicationScope()
        self._provider_registry = ApplicationProviderRegistry(secret_redactor=self._secret_redactor)
        # Idle-resource releases still running after a drain or close deadline.
        self._idle_resource_releases: dict[str, tuple[bool, asyncio.Task[None]]] = {}
        if session_execution is not None:
            if type(session_execution) is not SessionExecutionConfig:
                raise TypeError("session_execution must be SessionExecutionConfig.")
            if self.redact_json(session_execution.owner_label) != session_execution.owner_label:
                raise ValueError("Execution owner label must not contain a workload secret.")
        self._session_control = SessionControl[SessionUsageTracker](
            session_store=self._runtime_session_store, execution_config=session_execution
        )
        self._execution_profile_continuation = ExecutionProfileContinuation(
            session_store=self._runtime_session_store,
            event_writer=self._event_writer,
            secret_redactor=self._secret_redactor,
            clock=self._clock,
            execution_profile_process_identity=self._execution_profile_process_identity,
            get_registered_environment_for_session=self._get_registered_environment_for_session,
            get_registered_provider=self._get_registered_provider,
            runtime_hooks=self._runtime_hooks,
            loop_policies=self._loop_policies,
            loop_policy_execution_profile_identities=self._loop_policy_execution_profile_identities,
        )
        self._provider_operation_cancellation_lifecycle = ProviderOperationCancellationLifecycle()
        self._assistant_model_publication = AssistantModelPublication(
            session_store=self._runtime_session_store,
            event_writer=self._event_writer,
            secret_redactor=self._secret_redactor,
        )
        self._user_input_evidence = UserInputRecoveryEvidence(
            self._runtime_session_store, self._secret_redactor
        )

        tool_resources = ToolInvocationResources(
            session_store=self._runtime_session_store,
            image_decode_policy=self._image_decode_policy,
            knowledge_publication_scope=self._knowledge_publication_scope,
            browser_control_service=(
                self._browser_control_runtime.service
                if self._browser_control_runtime is not None
                else None
            ),
            clock=self._clock,
            application=self,
        )

        tool_admission = ToolInvocationAdmission(
            session_store=self._runtime_session_store,
            event_writer=self._event_writer,
            secret_redactor=self._secret_redactor,
            clock=self._clock,
            tool_timeout_seconds=self._tool_timeout_seconds,
        )

        tool_hooks = ToolInvocationHooks(
            event_writer=self._event_writer, hook_runtime=self, runtime_hooks=self._runtime_hooks
        )

        self._deferred_input = DeferredInteractionInput(
            self._runtime_session_store, self._secret_redactor
        )

        self._workspace_observation_recovery = WorkspaceObservationRecovery(
            session_store=self._runtime_session_store,
            event_writer=self._event_writer,
            secret_redactor=self._secret_redactor,
        )

        self._terminal_event_publication = TerminalEventPublication(
            session_store=self._runtime_session_store,
            environment_lifecycle=self._environment_lifecycle,
            event_writer=self._event_writer,
            secret_redactor=self._secret_redactor,
            runtime_hooks=self._runtime_hooks,
            hook_runtime=self,
        )

        self._foreground_gate_policy_owner = ForegroundGatePolicyOwner()

        self._background_interruption_coordinator = BackgroundInterruptionCoordinator(
            session_control=self._session_control,
            session_store=self._runtime_session_store,
            event_writer=self._event_writer,
            clock=self._clock,
            interrupt_session=self.interrupt_session,
            secret_redactor=self._secret_redactor,
        )

        self._terminal_evidence = TerminalEvidenceReader(
            session_store=self._runtime_session_store,
            session_control=self._session_control,
            user_input_evidence=self._user_input_evidence,
            secret_redactor=self._secret_redactor,
        )

        tool_terminals = ToolTerminalPublisher(
            event_writer=self._event_writer,
            hooks=tool_hooks,
            secret_redactor=self._secret_redactor,
            projection_policy=self._tool_result_projection_policy,
            clock=self._clock,
            governor=ToolTerminalPublicationGovernor(
                staged_capacity_bytes=tool_execution.tool_terminal_staged_capacity_bytes,
                round_admission_timeout_s=tool_execution.tool_round_admission_timeout_seconds,
            ),
        )

        self._recovery_ownership = RecoveryOwnership(
            session_store=self._runtime_session_store,
            environment_lifecycle=self._environment_lifecycle,
            session_control=self._session_control,
            recovery_cleanup_supervisor=self._recovery_cleanup_supervisor,
            terminal_evidence=self._terminal_evidence,
        )

        self._tool_invocation = ToolInvocation(
            session_store=self._runtime_session_store,
            event_writer=self._event_writer,
            auxiliary_inference=AuxiliaryInferenceOwner(
                session_store=self._runtime_session_store,
                event_writer=self._event_writer,
                run_limit_controller=self._run_limit_controller,
                clock=self._clock,
                execution_profile_process_identity=self._execution_profile_process_identity,
                profile_redactor=self._secret_redactor,
            ),
            session_control=self._session_control,
            admission=tool_admission,
            hooks=tool_hooks,
            terminals=tool_terminals,
            resources=tool_resources,
            secret_redactor=self._secret_redactor,
            tool_timeout_seconds=self._tool_timeout_seconds,
            held_calls=HeldToolCalls(self),
            strict_common_budget_admission=(
                self.enable_common_root_budget_binding and not self.allow_unaccounted_external_tools
            ),
            fork_lineage_tool_allowed=self._fork_lineage_tool_allowed,
            knowledge_flags=knowledge_flag_store,
            knowledge_checks=knowledge_check_binding,
            trusted_stand_ins=self._trusted_stand_ins,
            fork_tool_call_limit=self._run_limit_controller.fork_tool_call_limit,
            approved_call_check=partial(check_approved_call, self),
        )

        self._terminal_finalization = TerminalEvidenceFinalization(
            session_store=self._runtime_session_store,
            session_control=self._session_control,
            recovery=self._recovery_ownership,
            terminal_evidence=self._terminal_evidence,
            user_input_evidence=self._user_input_evidence,
            event_writer=self._event_writer,
            secret_redactor=self._secret_redactor,
            logger=logger,
            task_store=self._task_store,
        )

        self._pending_tool_round_recovery = PendingToolRoundRecovery(
            session_store=self._runtime_session_store,
            event_writer=self._event_writer,
            session_control=self._session_control,
            environment_lifecycle=self._environment_lifecycle,
            tool_invocation=self._tool_invocation,
            deferred_input=self._deferred_input,
            workspace_observation_recovery=self._workspace_observation_recovery,
            secret_redactor=self._secret_redactor,
            clock=self._clock,
            resolve_registered_agent=self._get_registered_agent,
            resolve_registered_environment=self._get_registered_environment_for_session,
        )

        self._session_finalization = SessionFinalization(
            held_calls=self._tool_invocation.held_calls,
            session_store=self._runtime_session_store,
            task_store=self.task_store,
            event_writer=self._event_writer,
            session_control=self._session_control,
            environment_lifecycle=self._environment_lifecycle,
            run_limit_controller=self._run_limit_controller,
            recovery_ownership=self._recovery_ownership,
            recovery_cleanup_supervisor=self._recovery_cleanup_supervisor,
            terminal_evidence=self._terminal_evidence,
            terminal_finalization=self._terminal_finalization,
            terminal_event_publication=self._terminal_event_publication,
            tool_terminal_publisher=self._tool_invocation.terminals,
            foreground_gate_policy_owner=self._foreground_gate_policy_owner,
            background_interruption_coordinator=self._background_interruption_coordinator,
            deferred_input=self._deferred_input,
            secret_redactor=self._secret_redactor,
            clock=self._clock,
            resolve_registered_agent=self._get_registered_agent,
            resolve_registered_environment=self._get_registered_environment_for_session,
        )

        self._automatic_compaction = AutomaticCompaction(
            session_store=self._runtime_session_store,
            event_writer=self._event_writer,
            run_limit_controller=self._run_limit_controller,
            request_footprint=self._request_footprint,
            secret_redactor=self._secret_redactor,
            checkpoint_transform=(
                self._environment_lifecycle.checkpoint_transform_preserving_runtime_state
            ),
        )

        self._model_step_executor = ModelStepExecutor(
            structured_output_checks=self._structured_output_checks,
            automatic_compaction=self._automatic_compaction,
            session_store=self._runtime_session_store,
            recovery_cleanup_supervisor=self._recovery_cleanup_supervisor,
            event_writer=self._event_writer,
            session_control=self._session_control,
            run_limit_controller=self._run_limit_controller,
            context_counting=self._context_counting,
            request_footprint=self._request_footprint,
            max_file_attachment_bytes=self._max_file_attachment_bytes,
            max_total_file_attachment_bytes=self._max_total_file_attachment_bytes,
            max_file_attachments_per_request=self._max_file_attachments_per_request,
            secret_redactor=self._secret_redactor,
            clock=self._clock,
            apply_budget_evaluation=self._session_finalization.apply_model_step_budget_evaluation,
            apply_limit_evaluation=self._session_finalization.apply_model_step_limit_evaluation,
            stop_for_budget_reservation_failure=(
                self._session_finalization.stop_for_model_step_budget_reservation_failure
            ),
            provider_operation_cancellation_lifecycle=(
                self._provider_operation_cancellation_lifecycle
            ),
            peer_exposure_guard=self._acquire_peer_exposure_for_model_attempt,
            knowledge_flags=knowledge_flag_store,
            knowledge_checks=knowledge_check_binding,
        )

        self._tool_round_executor = ToolRoundExecutor(
            invocation=self._tool_invocation,
            session_store=self._runtime_session_store,
            event_writer=self._event_writer,
            session_control=self._session_control,
            mcp_manifest_policy=self._mcp_manifest_policy,
            secret_redactor=self._secret_redactor,
            max_parallel_tool_calls=self._max_parallel_tool_calls,
            clock=self._clock,
            checkpoint_transform=_replace_checkpoint_preserving_runtime_state,
            apply_limit_evaluation=self._session_finalization.apply_tool_round_limit,
            close_round_at_finish_cutoff=(
                self._session_finalization.close_tool_round_at_finish_cutoff
            ),
            close_interrupted_round=self._pending_tool_round_recovery.close_interrupted_tool_round,
            fork_tool_call_limit=lambda session: self._run_limit_controller.fork_tool_call_limit(
                session
            ),
            publish_session_wake=(
                (lambda pending: _session_wakes._publish_session_wake(self, pending))
                if task_store is not None and task_store.supports_task_scheduling is True
                else None
            ),
            subagent_may_sleep=partial(_session_wakes._subagent_may_sleep, self),
        )

        self._manual_model_completion_recovery = ManualModelCompletionRecovery(
            session_store=self._runtime_session_store,
            event_writer=self._event_writer,
            run_limit_controller=self._run_limit_controller,
            get_registered_agent=self._get_registered_agent,
            get_registered_provider=self._get_registered_provider,
            get_registered_environment_for_session=self._get_registered_environment_for_session,
            get_budget_policy=lambda: self.budget_policy,
            execution_profile_continuation=self._execution_profile_continuation,
            runtime_hooks=self._runtime_hooks,
            loop_policies=self._loop_policies,
            environment_lifecycle=self._environment_lifecycle,
            recovery_ownership=self._recovery_ownership,
        )

        self._model_completion_recovery = ModelCompletionRecovery(
            session_store=self._runtime_session_store,
            event_writer=self._event_writer,
            run_limit_controller=self._run_limit_controller,
            secret_redactor=self._secret_redactor,
            resolve_registered_agent=self._get_registered_agent,
            resolve_registered_provider=self._get_registered_provider,
            resolve_registered_environment=self._get_registered_environment_for_session,
            resolve_budget_policy=lambda: self.budget_policy,
            execution_profile_continuation=self._execution_profile_continuation,
            model_step_executor=self._model_step_executor,
            assistant_model_publication=self._assistant_model_publication,
            user_input_evidence=self._user_input_evidence,
            runtime_hooks=self._runtime_hooks,
            loop_policies=self._loop_policies,
        )

        self._session_compaction = SessionCompaction(
            session_store=self._runtime_session_store,
            task_store=self.task_store,
            get_budget_policy=lambda: self.budget_policy,
            event_writer=self._event_writer,
            run_limit_controller=self._run_limit_controller,
            request_footprint=self._request_footprint,
            recovery_ownership=self._recovery_ownership,
            secret_redactor=self._secret_redactor,
            clock=self._clock,
            runtime_hooks=self._runtime_hooks,
            loop_policies=self._loop_policies,
            loop_policy_execution_profile_identities=self._loop_policy_execution_profile_identities,
            get_registered_agent=self._get_registered_agent,
            get_registered_provider=self._get_registered_provider,
            get_registered_environment_for_session=self._get_registered_environment_for_session,
            execution_profile_process_identity=self._execution_profile_process_identity,
        )

        self._execution_profile_classifier = ExecutionProfileClassifier(
            policy=execution_profile_policy,
            policy_identity=execution_profile_policy_identity,
            redactor=self._secret_redactor,
            clock=self._clock,
        )
        self._session_fork = SessionFork(
            session_store=self._runtime_session_store,
            task_store=self.task_store,
            profile_classifier=self._execution_profile_classifier,
            execution_profile_continuation=self._execution_profile_continuation,
            environment_lifecycle=self._environment_lifecycle,
            event_writer=self._event_writer,
            recovery_ownership=self._recovery_ownership,
            tool_admission=self._tool_round_executor.invocation.admission,
            secret_redactor=self._secret_redactor,
            clock=self._clock,
            runtime_hooks=self._runtime_hooks,
            loop_policies=self._loop_policies,
            loop_policy_execution_profile_identities=self._loop_policy_execution_profile_identities,
            get_budget_policy=lambda: self.budget_policy,
            get_registered_agent=self._get_registered_agent,
            get_registered_provider=self._get_registered_provider,
            get_registered_environment_for_session=self._get_registered_environment_for_session,
            ensure_session_environment=partial(ensure_session_environment, self),
            fork_environment_rebuild_record=partial(fork_environment_rebuild_record, self),
            session_settings=self._session_settings,
            effective_retry_policy=self._effective_retry_policy,
            application_run_defaults=resolved_config.run,
            execution_profile_process_identity=self._execution_profile_process_identity,
        )

        self._session_preparation = SessionPreparation(
            structured_output_checks=self._structured_output_checks,
            session_store=self._runtime_session_store,
            task_store=self.task_store,
            environment_lifecycle=self._environment_lifecycle,
            execution_profile_continuation=self._execution_profile_continuation,
            session_finalization=self._session_finalization,
            secret_redactor=self._secret_redactor,
            runtime_hooks=self._runtime_hooks,
            loop_policies=self._loop_policies,
            loop_policy_execution_profile_identities=self._loop_policy_execution_profile_identities,
            get_budget_policy=lambda: self.budget_policy,
            get_registered_agent=self._get_registered_agent,
            get_registered_provider=self._get_registered_provider,
            route_registered_provider_for_model=lambda model: (
                self._route_registered_provider_for_model(model=model)
            ),
            get_registered_environment=self._get_registered_environment,
            get_registered_environment_for_session=self._get_registered_environment_for_session,
            effective_retry_policy=self._effective_retry_policy,
            execution_profile_process_identity=self._execution_profile_process_identity,
            managed_model=self._managed_agent_model,
            managed_evidence=self._managed_session_evidence,
            model_slot=self._session_model_slot,
            model_slot_name=self._model_slot_name,
            session_settings=self._session_settings,
            knowledge_label_keys=lambda: pinned_label_keys(self.knowledge_access_scope),
        )

        self._session_tasks = SessionTaskLifecycle(
            session_store=self._runtime_session_store,
            task_store=self.task_store,
            session_finalization=self._session_finalization,
            event_writer=self._event_writer,
            terminal_event_publication=self._terminal_event_publication,
            execution_profile_continuation=self._execution_profile_continuation,
            secret_redactor=self._secret_redactor,
            get_budget_policy=lambda: self.budget_policy,
            get_registered_agent=self._get_registered_agent,
            get_registered_provider=self._get_registered_provider,
            get_registered_environment_for_session=self._get_registered_environment_for_session,
            runtime_hooks=self._runtime_hooks,
            loop_policies=self._loop_policies,
        )

        self._session_outcomes = SessionOutcomePublication(
            session_store=self._runtime_session_store,
            task_store=self.task_store,
            session_tasks=self._session_tasks,
            session_finalization=self._session_finalization,
            terminal_event_publication=self._terminal_event_publication,
            environment_lifecycle=self._environment_lifecycle,
            event_writer=self._event_writer,
            session_control=self._session_control,
            foreground_gate_policy_owner=self._foreground_gate_policy_owner,
            secret_redactor=self._secret_redactor,
            clock=self._clock,
        )

        self._interruption_cleanup = SessionInterruptionCleanup(
            session_store=self._runtime_session_store,
            session_control=self._session_control,
            session_finalization=self._session_finalization,
            recovery_ownership=self._recovery_ownership,
            pending_tool_round_recovery=self._pending_tool_round_recovery,
        )

        self._session_interruption = SessionInterruption(
            held_calls=self._tool_invocation.held_calls,
            session_store=self._runtime_session_store,
            event_writer=self._event_writer,
            environment_lifecycle=self._environment_lifecycle,
            session_control=self._session_control,
            recovery_ownership=self._recovery_ownership,
            terminal_evidence=self._terminal_evidence,
            terminal_finalization=self._terminal_finalization,
            session_finalization=self._session_finalization,
            terminal_event_publication=self._terminal_event_publication,
            background_interruption_coordinator=self._background_interruption_coordinator,
            secret_redactor=self._secret_redactor,
            clock=self._clock,
            get_registered_agent=self._get_registered_agent,
            get_registered_provider=self._get_registered_provider,
            get_registered_environment_for_session=self._get_registered_environment_for_session,
            model_completion_recovery=self._model_completion_recovery,
            user_input_evidence=self._user_input_evidence,
            interruption_cleanup=self._interruption_cleanup,
            stop_parked_waits=self._stop_parked_waits,
        )

        self._session_engine = SessionEngine(
            structured_output_checks=self._structured_output_checks,
            interruption_cleanup=self._interruption_cleanup,
            session_outcomes=self._session_outcomes,
            session_tasks=self._session_tasks,
            session_preparation=self._session_preparation,
            compaction=self._session_compaction,
            session_finalization=self._session_finalization,
            foreground_gate_policy_owner=self._foreground_gate_policy_owner,
            deferred_input=self._deferred_input,
            terminal_event_publication=self._terminal_event_publication,
            recovery_ownership=self._recovery_ownership,
            terminal_finalization=self._terminal_finalization,
            resource_access_policy=resource_access_policy,
            resource_session_stream=self._resource_session_stream,
            session_store=self._runtime_session_store,
            require_participant_execution=self._require_participant_execution,
            task_store=self.task_store,
            get_budget_policy=lambda: self.budget_policy,
            event_writer=self._event_writer,
            environment_lifecycle=self._environment_lifecycle,
            run_limit_controller=self._run_limit_controller,
            session_control=self._session_control,
            model_step_executor=self._model_step_executor,
            assistant_model_publication=self._assistant_model_publication,
            execution_profile_continuation=self._execution_profile_continuation,
            model_completion_recovery=self._model_completion_recovery,
            request_footprint=self._request_footprint,
            tool_round_executor=self._tool_round_executor,
            pending_tool_round_recovery=self._pending_tool_round_recovery,
            recovery_cleanup_supervisor=self._recovery_cleanup_supervisor,
            secret_redactor=self._secret_redactor,
            clock=self._clock,
            runtime_hooks=self._runtime_hooks,
            loop_policies=self._loop_policies,
            loop_policy_execution_profile_identities=(
                self._loop_policy_execution_profile_identities
            ),
            get_registered_agent=self._get_registered_agent,
            get_registered_provider=self._get_registered_provider,
            get_registered_environment=self._get_registered_environment,
            get_registered_environment_for_session=(self._get_registered_environment_for_session),
            effective_retry_policy=self._effective_retry_policy,
            application_run_defaults=resolved_config.run,
            profile_classifier=self._execution_profile_classifier,
            egress_authority_adoption_handler=egress_authority_adoption_handler,
            execution_profile_process_identity=self._execution_profile_process_identity,
        )

        self._recovery_admission = RecoveryAdmission(
            clock=self._clock,
            environment_lifecycle=self._environment_lifecycle,
            recovery_ownership=self._recovery_ownership,
            run_settlement=self._session_engine.run_settlement,
            session_control=self._session_control,
            session_finalization=self._session_finalization,
            session_store=self._runtime_session_store,
            terminal_finalization=self._terminal_finalization,
        )

        self._provider_disposition = ProviderDispositionRecovery(
            clock=self._clock,
            engine=self._session_engine,
            execution_profile_continuation=self._execution_profile_continuation,
            loop_policies=self._loop_policies,
            recovery_admission=self._recovery_admission,
            recovery_ownership=self._recovery_ownership,
            require_participant_execution=self._require_participant_execution,
            resolve_budget_policy=lambda: self.budget_policy,
            resolve_registered_agent=self._get_registered_agent,
            resolve_registered_environment=self._get_registered_environment_for_session,
            resolve_registered_provider=self._get_registered_provider,
            run_limit_controller=self._run_limit_controller,
            runtime_hooks=self._runtime_hooks,
            session_finalization=self._session_finalization,
            session_store=self._runtime_session_store,
            terminal_event_publication=self._terminal_event_publication,
        )

        self._incomplete_recovery = IncompleteSessionRecovery(
            held_calls=self._tool_invocation.held_calls,
            run_limit_controller=self._run_limit_controller,
            structured_output_checks=self._structured_output_checks,
            unregistered_fork_refusal=self._agent_registry.unregistered_fork_refusal,
            session_tasks=self._session_tasks,
            resource_access_policy=resource_access_policy,
            clock=self._clock,
            deferred_input=self._deferred_input,
            effective_retry_policy=self._effective_retry_policy,
            engine=self._session_engine,
            environment_lifecycle=self._environment_lifecycle,
            event_writer=self._event_writer,
            execution_profile_continuation=self._execution_profile_continuation,
            loop_policies=self._loop_policies,
            model_completion_recovery=self._model_completion_recovery,
            pending_tool_round_recovery=self._pending_tool_round_recovery,
            provider_disposition=self._provider_disposition,
            recovery_admission=self._recovery_admission,
            recovery_ownership=self._recovery_ownership,
            require_participant_execution=self._require_participant_execution,
            resolve_budget_policy=lambda: self.budget_policy,
            resolve_registered_agent=self._get_registered_agent,
            resolve_registered_environment=self._get_registered_environment_for_session,
            session_environments=SessionEnvironments(self),
            resolve_registered_provider=self._get_registered_provider,
            runtime_hooks=self._runtime_hooks,
            secret_redactor=self._secret_redactor,
            session_control=self._session_control,
            session_finalization=self._session_finalization,
            session_store=self._runtime_session_store,
            task_store=self.task_store,
            user_input_evidence=self._user_input_evidence,
            workspace_observation_recovery=self._workspace_observation_recovery,
            terminal_finalization=self._terminal_finalization,
        )

        self._recovery_coordinator = RecoveryCoordinator(
            structured_output_checks=self._structured_output_checks,
            ensure_session_environment=partial(ensure_session_environment, self),
            fork_workspace_scope=self._fork_workspace_scope,
            recovery_admission=self._recovery_admission,
            provider_disposition=self._provider_disposition,
            incomplete_recovery=self._incomplete_recovery,
            session_store=self._runtime_session_store,
            foreground_gate_policy_owner=self._foreground_gate_policy_owner,
            require_participant_execution=self._require_participant_execution,
            task_store=self.task_store,
            linked_continuation_task_id=self._session_tasks.linked_continuation_task_id,
            require_continuation_task_authority=self._session_tasks.require_continuation_task_authority,
            fail_deadline_task=self._session_tasks.fail_task_for_execution_deadline,
            event_writer=self._event_writer,
            session_control=self._session_control,
            environment_lifecycle=self._environment_lifecycle,
            run_limit_controller=self._run_limit_controller,
            tool_invocation=self._tool_invocation,
            pending_tool_round_recovery=self._pending_tool_round_recovery,
            deferred_input=self._deferred_input,
            secret_redactor=self._secret_redactor,
            clock=self._clock,
            effective_retry_policy=self._effective_retry_policy,
            run_ceiling=lambda: self._config.run.ceiling,
            engine=self._session_engine,
            terminal_event_publication=self._terminal_event_publication,
            resolve_registered_agent=self._get_registered_agent,
            resolve_registered_provider=self._get_registered_provider,
            resolve_registered_environment=self._get_registered_environment_for_session,
            resolve_budget_policy=lambda: self.budget_policy,
            execution_profile_continuation=self._execution_profile_continuation,
            user_input_evidence=self._user_input_evidence,
            terminal_evidence=self._terminal_evidence,
            recovery_ownership=self._recovery_ownership,
            terminal_finalization=self._terminal_finalization,
            session_finalization=self._session_finalization,
            human_review_policy=human_review_policy,
            runtime_hooks=self._runtime_hooks,
            loop_policies=self._loop_policies,
            profile_classifier=self._execution_profile_classifier,
        )
        # The doubts an approval covers, read with this application's stores.
        self._recovery_coordinator.approval_knowledge = partial(approval_knowledge_coverage, self)

        self._session_recovery = SessionRecovery(
            manual_model_completion_recovery=self._manual_model_completion_recovery,
            session_tasks=self._session_tasks,
            session_store=self._runtime_session_store,
            engine=self._session_engine,
            effective_retry_policy=self._effective_retry_policy,
            recovery_coordinator=self._recovery_coordinator,
            incomplete_recovery=self._incomplete_recovery,
            background_interruption_coordinator=self._background_interruption_coordinator,
            environment_lifecycle=self._environment_lifecycle,
            foreground_gate_policy_owner=self._foreground_gate_policy_owner,
            get_registered_agent=self._get_registered_agent,
            recovery_cleanup_supervisor=self._recovery_cleanup_supervisor,
            require_participant_execution=self._require_participant_execution,
            secret_redactor=self._secret_redactor,
            session_control=self._session_control,
            session_finalization=self._session_finalization,
            terminal_evidence=self._terminal_evidence,
        )
        self._session_abandonment = SessionAbandonment(
            held_calls=self._tool_invocation.held_calls,
            session_store=self._runtime_session_store,
            task_store=self.task_store,
            session_recovery=self._session_recovery,
            environment_lifecycle=self._environment_lifecycle,
            resolve_registered_environment=self._get_registered_environment_for_session,
            incomplete_recovery=self._incomplete_recovery,
            agent_registered=lambda name: name in self._agent_registry.registrations,
            resolve_action_linkage=self._resolve_public_action_linkage,
            expose_session_id=self.project_session_id_for_exposure,
            external_waits=_external_wait_tasks.ClosingWaits(self),
        )

        self._work_attempt_execution = WorkAttemptExecution(
            session_store=self._runtime_session_store,
            task_store=self.task_store,
            session_preparation=self._session_preparation,
            execution_profile_continuation=self._execution_profile_continuation,
            environment_lifecycle=self._environment_lifecycle,
            event_writer=self._event_writer,
            model_completion_recovery=self._model_completion_recovery,
            pending_tool_round_recovery=self._pending_tool_round_recovery,
            session_finalization=self._session_finalization,
            secret_redactor=self._secret_redactor,
            clock=self._clock,
            runtime_hooks=self._runtime_hooks,
            loop_policies=self._loop_policies,
            get_budget_policy=lambda: self.budget_policy,
            get_registered_agent=self._get_registered_agent,
            get_registered_provider=self._get_registered_provider,
            get_registered_environment_for_session=self._get_registered_environment_for_session,
            effective_retry_policy=self._effective_retry_policy,
            execute_session=self._session_engine._run_recovered_session,
        )

        self._work_attempt_coordinator = WorkAttemptCoordinator(
            get_task_store=lambda: self.task_store,
            session_store=self._runtime_session_store,
            execution=self._work_attempt_execution,
            recovery=self._session_recovery,
            redactor=self._secret_redactor,
            apply_run_defaults=self._with_application_run_defaults,
            resolve_session=self._resolve_public_session_authority,
            checkpoint_guard=_reject_unresumable_session_checkpoint,
        )
        self._recovery_plan_coordinator = RecoveryPlanCoordinator(
            session_store=self._runtime_session_store,
            task_store=self.task_store,
            event_writer=self._event_writer,
            recovery_coordinator=self._recovery_coordinator,
            incomplete_recovery=self._incomplete_recovery,
            pending_tool_round_recovery=self._pending_tool_round_recovery,
            model_completion_recovery=self._model_completion_recovery,
            resolve_registered_agent=self._get_registered_agent,
            resolve_registered_provider=self._get_registered_provider,
            resolve_registered_environment=self._get_registered_environment_for_session,
            recover_incomplete_session=self._recover_incomplete_session_private,
            recover_model_completion=self._recover_model_completion_stage_private,
            recover_tool_round=self._recover_tool_round_private,
            recover_interruption_cascade=(
                self._session_recovery.resume_pending_interruption_cascade
            ),
            project_session_id=self.project_session_id_for_exposure,
            resolve_session_id=self._resolve_public_session_id,
            clock=self._clock,
            secret_redactor=self._secret_redactor,
        )
        self._durable_subagent_coordinator = DurableSubagentCoordinator(
            session_store=self.session_store,
            runtime_session_store=self._runtime_session_store,
            task_store=self.task_store,
            dispatcher=self.dispatcher,
            prepare_initial_run=self._prepare_durable_subagent_run,
            resolve_registered_agent=self._get_registered_agent,
            resolve_registered_provider=self._get_registered_provider,
            route_registered_provider_for_model=(
                lambda model: self._route_registered_provider_for_model(model=model)
            ),
            resolve_registered_environment=self._get_registered_environment_for_session,
            interrupt_session=self._interrupt_session_private,
            load_session_invocation=self.session_invocation_for_dispatch,
            classify_dispatch_settlement=self._queued_dispatch_settlement_state,
            acknowledge_dispatch=self._acknowledge_queued_dispatch,
            session_settings=self._session_settings,
            knowledge_label_keys=lambda: pinned_label_keys(self.knowledge_access_scope),
        )

        self._queued_dispatch_coordinator = QueuedDispatchCoordinator(
            structured_output_checks=self._structured_output_checks,
            get_session_store=lambda: self.session_store,
            runtime_session_store=self._runtime_session_store,
            engine=self._session_engine,
            subagents=self._durable_subagent_coordinator,
            redactor=self._secret_redactor,
            resolve_session=self._resolve_public_session_authority,
            get_agent=self._get_registered_agent,
            get_provider=self._get_registered_provider,
            get_environment=self._get_registered_environment_for_session,
            redact_request=self.redact_dispatch_request,
            project_event=self._project_emitted_event_for_public_api,
            load_model_completion=self._model_completion_recovery.load_model_completion_boundary,
            run=self._run_private,
            dispatch=self._dispatch_inline_private,
        )

        self._session_message_coordinator = SessionMessageCoordinator(
            store=self.session_store,
            policy=session_message_access_policy,
            redactor=self._secret_redactor,
            resolve_session=self._resolve_public_session_authority,
            project_session=self.project_session_id_for_exposure,
            project_event=self._project_emitted_event_for_public_api,
            enqueue=self._enqueue_session_message_private,
            fan_out=self._event_writer.fan_out_persisted,
        )
        self._participant_coordinator = ParticipantCoordinator(
            store=collaboration_store,
            registration=collaboration,
            redactor=self._secret_redactor,
        )
        # Participant lifecycle admission and inert-session creation share one
        # application-level fence.  This keeps an active snapshot authoritative
        # through the session-store commit; direct coordinator calls remain an
        # internal escape hatch and are not public application operations.
        self._participant_session_authority_lock = asyncio.Lock()
        self._participant_session_execution_lock_guard = asyncio.Lock()
        self._participant_session_execution_locks: dict[str, tuple[asyncio.Lock, int]] = {}
        if context_view_extensions is None:
            self._context_view_extensions = ()
        else:
            raw_extensions = tuple(context_view_extensions)
            if any(type(item) is not ContextViewExtensionRegistration for item in raw_extensions):
                raise TypeError(
                    "context_view_extensions must contain ContextViewExtensionRegistration values."
                )
            names = tuple(item.extension for item in raw_extensions)
            if len(set(names)) != len(names):
                raise ValueError("context_view_extensions cannot register duplicate names.")
            if raw_extensions and self.session_store.context_view_version is None:
                raise RuntimeError(
                    "The configured SessionStore does not yet support context-view extensions."
                )
            self._context_view_extensions = raw_extensions
        self._request_coordinator = RequestCoordinator(
            participants=self._participant_coordinator,
            registration=collaboration_requests,
            redactor=self._secret_redactor,
            prepared_sessions=self.session_store,
            resolve_prepared_budget=(
                self._run_limit_controller.inspect_budget_binding
                if self.enable_common_root_budget_binding
                else None
            ),
            read_prepared_budget=(
                self._run_limit_controller._verify_retained_budget_binding
                if self.enable_common_root_budget_binding
                else None
            ),
            read_producer_budget=(
                self._run_limit_controller._read_producer_budget_settlement
                if self.enable_common_root_budget_binding
                else None
            ),
        )
        self._wait_coordinator = WaitCoordinator(
            participants=self._participant_coordinator,
            requests=self._request_coordinator,
            redactor=self._secret_redactor,
        )
        self._session_export_coordinator = SessionExportCoordinator(
            store=self.session_store,
            registration=session_exports,
            redactor=self._secret_redactor,
            participants=self._participant_coordinator,
        )
        self._clarification_coordinator = ClarificationCoordinator(
            requests=self._request_coordinator,
            exports=self._session_export_coordinator,
            resolve_budget=self._run_limit_controller.inspect_budget_binding,
            common_root_enabled=self.enable_common_root_budget_binding,
            append_peer=self.append_peer_content,
        )
        if self._knowledge_outcome_signals.denied_approvals:
            self.register_event_watcher(denied_approvals_watcher(self))
        # Reads Cloud's settings once now, for those that apply at restart.
        self._bind_managed_settings(managed_settings)
        self._bind_model_slots(model_slots)
        # Last: an application whose construction failed never holds the handoff.
        attention.bind_handoff(self, self.human_attention_handoff)
        self._participant_coordinator.register_store_timeout()

    @asynccontextmanager
    async def _acquire_peer_exposure_for_model_attempt(
        self,
        session: Session,
        model_request: ModelRequest,
        model_attempt_identity,
        provider_name: str,
        model: str,
        invocation_context,
    ):
        """Hold registered disclosure guards through one provider serialization."""
        stack = AsyncExitStack()
        exposure_requests: list[PeerContentExposureRequest] = []
        exposure_items: list[PeerContentExposureItem] = []
        try:
            parts = [
                part
                for message in model_request.messages
                for part in message.content
                if type(part) is PeerContentPart
            ]
            if parts:
                if invocation_context is None:
                    raise PeerContentUnavailable()
                subject = session.invocation.origin.subject
                if subject is None:
                    raise PeerContentUnavailable()
                interaction_id = invocation_context.binding.interaction_id
                for part in parts:
                    append_key = PeerAppendKey.model_validate_json(part.append_key_json)
                    receipt = await self.session_store.read_peer_content(append_key)
                    if (
                        receipt is None
                        or receipt.status != "appended"
                        or receipt.occurrence is None
                    ):
                        raise PeerContentUnavailable()
                    occurrence = receipt.occurrence
                    if (
                        part.operation_key != receipt.operation_key
                        or part.projection_id != append_key.projection_id
                        or part.occurrence_id != occurrence.occurrence_id
                        or part.sender_participant_id != occurrence.sender_participant_id
                        or part.sender_participant_incarnation
                        != occurrence.sender_participant_incarnation
                        or part.sender_session_id != occurrence.sender_session_id
                        or part.sender_session_instance_id != occurrence.sender_session_instance_id
                        or part.provenance_sha256 != occurrence.provenance_sha256
                    ):
                        raise PeerContentUnavailable()
                    if receipt.target_session_id != session.id or (
                        receipt.target_session_instance_id != session.instance_id
                    ):
                        raise PeerContentUnavailable()
                    target_binding = await self.session_store.load_participant_session_binding(
                        session.id
                    )
                    if target_binding is None or (
                        target_binding.participant.participant_id != append_key.consumer_id
                        or target_binding.participant.incarnation
                        != append_key.consumer_participant_incarnation
                    ):
                        raise PeerContentUnavailable()
                    audience = target_binding.participant.owner
                    origin = PeerModelAttemptOrigin(
                        target_session_id=session.id,
                        target_session_instance_id=session.instance_id,
                        run_epoch=session.run_epoch,
                        root_invocation_id=session.invocation.root_invocation_id,
                        requester_principal=subject,
                        interaction_id=interaction_id,
                        model_step_id=model_attempt_identity.model_step_id,
                        model_attempt_id=model_attempt_identity.model_attempt_id,
                        append_key=append_key,
                        provider_name=provider_name,
                        model=model,
                        capability_version=1,
                        exposure_generation=receipt.attempt_generation,
                    )
                    exposure_items.append(
                        PeerContentExposureItem(
                            origin=origin, occurrence=occurrence, audience=audience
                        )
                    )
                    exposure_request = PeerContentExposureRequest.for_model_attempt(
                        append_operation_key=part.operation_key,
                        append_key=append_key,
                        model_attempt_id=model_attempt_identity.model_attempt_id,
                        provider_name=provider_name,
                        capability_version=1,
                    )
                    reservation = await self.session_store.begin_peer_content_exposure(
                        exposure_request
                    )
                    if reservation.outcome != "pending":
                        # A terminal receipt is authoritative.  Never reopen a
                        # settled exposure by re-running provider serialization
                        # under the same model-attempt identity.
                        raise PeerContentUnavailable()
                    exposure_requests.append(exposure_request)
                try:
                    projections = await stack.enter_async_context(
                        self._session_export_coordinator.acquire_peer_exposures_runtime(
                            tuple(exposure_items)
                        )
                    )
                except (PeerContentUnavailable, SessionExportDenied):
                    for exposure_request in exposure_requests:
                        await self.session_store.record_peer_content_exposure(
                            exposure_request.model_copy(
                                update={
                                    "outcome": "not_exposed",
                                    "reason": "current_authority_denied",
                                }
                            )
                        )
                    raise
                texts = await released_peer_texts(
                    self.session_store, session.id, projections, exposure_items, parts
                )
                if texts is None:
                    for exposure_request in exposure_requests:
                        await self.session_store.record_peer_content_exposure(
                            exposure_request.model_copy(
                                update={
                                    "outcome": "not_exposed",
                                    "reason": "invalid_receiver_projection",
                                }
                            )
                        )
                    raise PeerContentUnavailable()
                for part, text in zip(parts, texts, strict=True):
                    projected_part = part.model_copy(update={"text": text})
                    model_request.messages[:] = [
                        message.model_copy(
                            update={
                                "content": tuple(
                                    projected_part if candidate is part else candidate
                                    for candidate in message.content
                                )
                            }
                        )
                        if part in message.content
                        else message
                        for message in model_request.messages
                    ]
            if parts:
                from cayu.runtime._message_redaction import redact_runtime_message_for_boundary

                model_request.messages[:] = [
                    redact_runtime_message_for_boundary(
                        message, redactor=self._secret_redactor, field_name="peer_model_message"
                    )
                    for message in model_request.messages
                ]
            expected_projection = model_request.model_dump_json()

            async def serialized(actual_request):
                if (
                    actual_request is not model_request
                    or actual_request.model_dump_json() != expected_projection
                ):
                    raise PeerContentUnavailable()
                for exposure_request in exposure_requests:
                    await self.session_store.record_peer_content_exposure(exposure_request)

            if exposure_requests:
                model_request._peer_serialization_observer = serialized
            yield
        finally:
            model_request._peer_serialization_observer = None
            await stack.aclose()

    @_tracked_entrance
    async def accept_collaboration_request(
        self,
        request: CollaborationRequest,
        *,
        context: MandateAccessContext,
    ) -> RequestReceipt:
        """Retain a question/contribution; never launch an agent or session."""
        return await self._request_coordinator.accept(request, context=context)

    @_tracked_entrance
    async def inspect_collaboration_request(
        self,
        expected: RequestCommand,
        *,
        context: MandateAccessContext,
    ) -> RequestSnapshot | None:
        return await self._request_coordinator.inspect(expected, context=context)

    @_tracked_entrance
    async def read_collaboration_request_text(
        self,
        expected: RequestCommand,
        *,
        context: MandateAccessContext,
        content: ExternalContentRef | None = None,
    ) -> str:
        """Read a request's complete text, or the long prompt its plan names in ``content``."""
        return await self._request_coordinator.read_text(expected, context=context, content=content)

    @_tracked_entrance
    async def lookup_collaboration_request(
        self,
        expected: RequestCommand | RequestControlCommand,
        *,
        context: MandateAccessContext,
    ) -> ExactLookup[RequestReceipt | RequestControlReceipt]:
        return await self._request_coordinator.lookup(expected, context=context)

    @_tracked_entrance
    async def control_collaboration_request(
        self,
        request: RequestControl,
        *,
        context: MandateAccessContext,
    ) -> RequestControlReceipt:
        return await self._request_coordinator.control(request, context=context)

    async def drain_collaboration_requests(self, *, timeout_s: float | None = None) -> None:
        """Stop this application's collaboration work and wait for what it started.

        The collaboration store stays open: other applications sharing it are
        unaffected, and its owner closes it. This waits for every operation still
        pending on the store, up to ``timeout_s`` (by default this application's
        observation bound); work still running raises ``CollaborationUnavailable``.
        """
        await self._request_coordinator.close(timeout_s=timeout_s)

    @_tracked_entrance
    async def admit_collaboration_request(
        self, command: RequestAdmissionCommand, *, context: MandateAccessContext
    ) -> RequestAdmissionReceipt:
        """Record a trusted receiving-owner admission decision; never launch work."""
        return await self._request_coordinator.admit(command, context=context)

    @_tracked_entrance
    async def plan_collaboration_request(
        self, request: RequestPlanningRequest, *, context: MandateAccessContext
    ) -> RequestPlanningRecord:
        """Explicitly retain and prepare a registered decision without launching work."""
        from cayu.collaboration._planning_coordinator import service_application_plan

        return await service_application_plan(self, request, context=context)

    @_tracked_entrance
    async def lookup_collaboration_plan(
        self, expected: RequestPlanningRequest, *, context: MandateAccessContext
    ) -> ExactLookup[RequestPlanningRecord]:
        """Compare complete retained planning intent under current read authority."""
        from cayu.collaboration._planning_coordinator import plan_request

        return await plan_request(
            self._request_coordinator, expected, context=context, read_only=True
        )

    @_tracked_entrance
    async def reconcile_collaboration_plan(
        self, expected: RequestPlanningRequest, *, context: MandateAccessContext
    ) -> RequestPlanningRecord:
        """Make one bounded recovery pass using only the retained operation keys."""
        from cayu.collaboration._planning_coordinator import service_application_plan

        return await service_application_plan(
            self, expected, context=context, require_retained=True
        )

    @_tracked_entrance
    async def control_collaboration_plan(
        self, command: RequestPlanningControl, *, context: MandateAccessContext
    ) -> RequestPlanningRecord:
        """Fence exact local preparation under current administrative authority."""
        from cayu.collaboration._planning_coordinator import plan_request
        from cayu.collaboration._preparation import prepare_contract

        checked = prepare_contract(RequestPlanningControl, command, redactor=self._secret_redactor)
        from cayu.sessions._planning_creation_owner import NativePlanningCreationOwner
        from cayu.sessions._planning_fork_owner import NativePlanningForkOwner
        from cayu.sessions._planning_resource_owner import NativePlanningResourceOwner

        return await plan_request(
            self._request_coordinator,
            checked.expected,
            context=context,
            control=checked,
            recipient_creation=NativePlanningCreationOwner(self),
            recipient_fork=NativePlanningForkOwner(self),
            recipient_resources=NativePlanningResourceOwner(self),
        )

    @_tracked_entrance
    async def list_pending_collaboration_plans(
        self,
        *,
        context: MandateAccessContext,
        after: RequestPlanningCursor | None = None,
        limit: int = 32,
    ) -> RequestPlanningPage:
        """Discover durable plans under scope-wide maintenance read authority."""
        from cayu.collaboration._planning_inspection import list_pending_plans

        return await list_pending_plans(
            self._request_coordinator, context=context, after=after, limit=limit
        )

    @_tracked_entrance
    async def record_collaboration_progress(
        self, command: RequestProgressCommand, *, context: MandateAccessContext
    ) -> RequestProgressReceipt:
        return await self._request_coordinator.progress(command, context=context)

    @_tracked_entrance
    async def prepare_recipient_admission(
        self,
        creation: RecipientSessionCreationRequest,
        *,
        context: CollaborationAccessContext,
    ) -> PreparedRecipientAdmission:
        """Read an inert FRESH child's proposal; admission separately authenticates it."""
        from cayu.sessions._recipient_admission import prepare_request_admission

        return await prepare_request_admission(self, creation, context=context)

    @_tracked_entrance
    async def prepare_recipient_creation(
        self,
        creation: RecipientSessionCreationRequest,
        *,
        context: CollaborationAccessContext,
    ) -> FreshRecipientPreparation:
        """Freeze an inert FRESH proposal without creating a session or permit."""
        from cayu.sessions._recipient_preparation import prepare_fresh_recipient

        return await prepare_fresh_recipient(self, creation, context=context)

    @_tracked_entrance
    async def prepare_recipient_continuation(
        self,
        request: RecipientContinuationRequest,
        *,
        context: CollaborationAccessContext,
    ) -> PreparedRecipientAdmission:
        """Propose one exact completed boundary; never append input or acquire a writer."""
        from cayu.sessions._recipient_admission import prepare_continuation_admission

        return await prepare_continuation_admission(self, request, context=context)

    @_tracked_entrance
    async def prepare_recipient_fork(
        self,
        creation: RecipientSessionCreationRequest,
        source: ContextViewSelectionRequest,
        *,
        source_participant: ParticipantRef,
        context: CollaborationAccessContext,
        deadline_at_ms: int,
    ) -> ForkRecipientPreparation:
        """Freeze base preflight and exact historical selection without effects."""
        from cayu.sessions._recipient_preparation import prepare_fork_recipient

        return await prepare_fork_recipient(
            self,
            creation,
            source,
            source_participant=source_participant,
            context=context,
            deadline_at_ms=deadline_at_ms,
        )

    def collaboration_admission_reader(self) -> RequestAdmissionReader:
        """Return this application's authenticated exact historical admission reader."""
        from cayu.collaboration._admission_reader import RegisteredRequestAdmissionReader

        return RegisteredRequestAdmissionReader(self._request_coordinator)

    @_tracked_entrance
    async def recover_collaboration_admission(
        self,
        expected: RequestSnapshot,
        *,
        context: MandateAccessContext,
    ) -> ExactLookup[RequestAdmissionReceipt]:
        """Recover exact admission from a discovered request, without granting execution."""
        from cayu.collaboration._admission_recovery import recover_admission

        return await recover_admission(self._request_coordinator, expected, context=context)

    @_tracked_entrance
    async def prepare_producer_output(
        self,
        proposal: ProducerOutputProposal,
        execution: ParticipantSessionExecutionRequest,
        *,
        context: MandateAccessContext,
    ) -> ProducerOutputRegistration:
        """Derive an inert producer command from exact admitted native preparation."""
        from cayu.collaboration._producer_preparation import prepare_producer_output

        return await prepare_producer_output(self, proposal, execution, context=context)

    @_tracked_entrance
    async def register_producer_output(
        self,
        command: ProducerOutputRegistration,
        execution: ParticipantSessionExecutionRequest,
        *,
        context: MandateAccessContext,
    ) -> ProducerOutputRecord:
        """Retain exact producer responsibility; registration never dispatches work."""
        from cayu.collaboration._producer_registration import register_producer_output

        return await register_producer_output(self, command, execution, context=context)

    @_tracked_entrance
    async def lookup_producer_registration(
        self,
        expected: ProducerOutputRegistration | ProducerOutputRecovery,
        *,
        context: CollaborationAccessContext,
    ) -> ExactLookup[ProducerOutputRegistration]:
        """Read authenticated historical registration, not new execution authority."""
        from cayu.collaboration._producer_readback import lookup_producer_registration

        return await lookup_producer_registration(self, expected, context=context)

    @_tracked_entrance
    async def pending_producer_outputs(
        self,
        participant: ParticipantRef,
        *,
        context: CollaborationAccessContext,
        after: int = 0,
        limit: int = 32,
    ) -> ProducerPendingPage:
        """Discover bounded unsettled responsibility, including closed requests."""
        from cayu.collaboration._producer_recovery import pending_producer_outputs

        return await pending_producer_outputs(
            self, participant, context=context, after=after, limit=limit
        )

    @_tracked_entrance
    async def inspect_producer_output(
        self,
        expected: ProducerOutputRegistration | ProducerOutputRecovery,
        *,
        context: CollaborationAccessContext,
    ) -> ExactLookup[ProducerOutputInspection]:
        """Inspect exact source evidence without implying execution or delivery."""
        from cayu.collaboration._producer_inspection import inspect_producer_output

        return await inspect_producer_output(self, expected, context=context)

    @_tracked_entrance
    async def lookup_producer_completion(
        self,
        expected: ProducerOutputRegistration | ProducerOutputRecovery,
        *,
        context: CollaborationAccessContext,
    ) -> ExactLookup[ProducerCompletionRecord]:
        """Read exact retained completion references; do not disclose output content."""
        from cayu.collaboration._producer_readback import lookup_producer_completion

        return await lookup_producer_completion(self, expected, context=context)

    @_tracked_entrance
    async def retain_producer_completion(
        self, command: ProducerOutputRegistration, *, context: CollaborationAccessContext
    ) -> ProducerCompletionRecord:
        """Retain authenticated native completion without restarting production."""
        from cayu.collaboration._producer_public_control import retain_public_producer_completion

        return await retain_public_producer_completion(self, command, context=context)

    @_tracked_entrance
    async def settle_producer_output(
        self, command: ProducerOutputRegistration, *, context: CollaborationAccessContext
    ) -> ProducerCleanupFinalized:
        """Release and settle only after exact output, effect and accounting evidence."""
        from cayu.collaboration._producer_public_control import settle_public_producer_output

        return await settle_public_producer_output(self, command, context=context)

    @_tracked_entrance
    async def reclaim_producer_cleanup(
        self, namespace: NamespaceRef, *, context: CollaborationAccessContext, limit: int = 32
    ) -> ProducerCleanupReclamation:
        """Drain bounded native cleanup receipts after positive source-history retirement."""
        from cayu.collaboration._producer_reclamation import reclaim_producer_cleanup

        return await reclaim_producer_cleanup(self, namespace, context=context, limit=limit)

    @_tracked_entrance
    async def reconcile_producer_delivery(
        self,
        recovery: ProducerDeliveryRecovery,
        *,
        context: CollaborationAccessContext,
        exclude: bool = False,
    ) -> ProducerDeliveryStatus:
        """Read an exact receiving outcome or request its authenticated exclusion."""
        from cayu.collaboration._producer_delivery_recovery import reconcile_producer_delivery

        return await reconcile_producer_delivery(self, recovery, context=context, exclude=exclude)

    @_tracked_entrance
    async def retire_producer_export(
        self,
        command: ProducerOutputRegistration,
        destination: OperationRef,
        *,
        context: CollaborationAccessContext,
    ) -> ProducerExportCleanupStatus:
        """Retire an export after request closure or authenticated delivery exclusion."""
        from cayu.collaboration._producer_export_cleanup import retire_unneeded_producer_export

        return await retire_unneeded_producer_export(self, command, destination, context=context)

    @_admitted_entrance
    async def service_producer_disposition(
        self, command: ProducerOutputRegistration, *, context: CollaborationAccessContext
    ) -> ProducerDispositionStatus:
        """Service retained closure using the producer's frozen stop scope."""
        from cayu.collaboration._producer_disposition import service_closed_producer

        return await service_closed_producer(self, command, context=context)

    @_admitted_entrance
    async def execute_producer_output(
        self,
        command: ProducerOutputRegistration,
        execution: ParticipantSessionExecutionRequest,
        *,
        context: CollaborationAccessContext,
        producer_context: MandateAccessContext,
    ) -> AsyncGenerator[Event, None]:
        """Execute a registered producer through current native admission exactly once."""
        handoff = _ProducerExecution(self, command, producer_context)
        prepared = handoff.command.admission.prepared
        assert prepared is not None
        async with _close_delegated_event_stream(
            self._execute_participant_session(
                execution,
                participant=prepared.recipient,
                context=context,
                producer_output=handoff,
            )
        ) as stream:
            async for event in stream:
                yield event

    @_tracked_entrance
    async def export_producer_output(
        self,
        command: ProducerOutputRegistration,
        destination: OperationRef,
        *,
        context: SessionExportAccessContext,
    ) -> ProducerExportRecord:
        """Service one retained output export with current disclosure authorization."""
        from cayu.collaboration._producer_export import export_producer_output

        return await export_producer_output(self, command, destination, context=context)

    @_tracked_entrance
    async def record_producer_progress(
        self,
        command: ProducerOutputRegistration,
        occurrence: ProducerProgressOccurrence,
        *,
        context: MandateAccessContext,
    ) -> RequestProgressReceipt:
        """Publish an exact content-free native milestone, not execution authority."""
        from cayu.collaboration._producer_progress import record_producer_progress

        return await record_producer_progress(self, command, occurrence, context=context)

    @_tracked_entrance
    async def publish_producer_outcome(
        self,
        command: ProducerOutputRegistration,
        *,
        destination: OperationRef | None = None,
        context: SessionExportAccessContext,
    ) -> RequestOutcomeReceipt:
        """Elect the retained answer/failure; do not imply delivery or quiescence."""
        from cayu.collaboration._producer_outcome import publish_producer_outcome

        return await publish_producer_outcome(
            self, command, destination_operation=destination, context=context
        )

    @_tracked_entrance
    async def deliver_producer_output(
        self,
        command: ProducerOutputRegistration,
        destination: OperationRef,
        *,
        context: SessionExportAccessContext,
        prepare_only: bool = False,
    ) -> ProducerDeliveryRecord:
        """Prepare or service one exact peer append; never imply provider exposure."""
        from cayu.collaboration._producer_delivery import deliver_producer_output

        return await deliver_producer_output(
            self, command, destination, context=context, prepare_only=prepare_only
        )

    @_tracked_entrance
    async def lookup_collaboration_admission(
        self, expected: RequestAdmissionCommand, *, context: MandateAccessContext
    ) -> ExactLookup[RequestAdmissionReceipt]:
        """Read exact historical admission evidence without renewing execution authority."""
        return await self._request_coordinator.lookup_admission(expected, context=context)

    @_tracked_entrance
    async def publish_collaboration_outcome(
        self, command: RequestOutcomeCommand, *, context: MandateAccessContext
    ) -> RequestOutcomeReceipt:
        return await self._request_coordinator.outcome(command, context=context)

    @_tracked_entrance
    async def register_collaboration_observation(
        self,
        expected: RequestCommand,
        observation: RequestObservation,
        *,
        context: MandateAccessContext,
    ) -> RequestObservationReceipt:
        return await self._request_coordinator.observe(expected, observation, context=context)

    @_tracked_entrance
    async def read_collaboration_observation(
        self,
        expected: RequestCommand,
        observation: RequestObservation,
        *,
        context: MandateAccessContext,
    ) -> RequestObservationPage:
        return await self._request_coordinator.read_observation(
            expected, observation, context=context
        )

    @_tracked_entrance
    async def register_collaboration_wait(
        self,
        wait: CollaborationWait,
        *,
        context: MandateAccessContext,
    ) -> WaitSnapshot:
        return await self._wait_coordinator.register(wait, context=context)

    @_tracked_entrance
    async def list_collaboration_waits(
        self,
        *,
        context: CollaborationAccessContext,
        cursor: WaitDiscoveryCursor | None = None,
        limit: int = 32,
    ) -> WaitDiscoveryPage:
        """Discover retained wait identities; a page is neither a claim nor quiescence."""
        from cayu.collaboration._wait_discovery import discover_waits

        return await discover_waits(
            self._wait_coordinator, context=context, cursor=cursor, limit=limit
        )

    @_tracked_entrance
    async def list_participant_sessions(
        self,
        participant: ParticipantRef,
        *,
        context: CollaborationAccessContext,
        cursor: ParticipantSessionCursor | None = None,
        limit: int = 32,
    ) -> tuple[tuple[ParticipantSessionReference, ...], ParticipantSessionCursor | None]:
        """Discover exact creation identities, not execution grants or global quiescence."""
        from cayu.sessions._participant_discovery import discover_participant_sessions

        return await discover_participant_sessions(
            self, participant, context=context, cursor=cursor, limit=limit
        )

    @_tracked_entrance
    async def list_session_continuations(
        self,
        session: ParticipantSessionReference,
        *,
        context: CollaborationAccessContext,
        after: str | None = None,
        limit: int = 32,
    ) -> ContinuationDiscoveryPage:
        """Discover native continuation identities within one authenticated incarnation."""
        from cayu.runtime._host_continuation_discovery import discover_session_continuations

        return await discover_session_continuations(
            self, session, context=context, after=after, limit=limit
        )

    @_admitted_entrance
    async def recover_session_continuation(
        self, expected: ContinuationRecovery, *, context: CollaborationAccessContext
    ) -> ContinuationRecord:
        """Reconstruct an exact retained continuation; this does not authorize servicing."""
        from cayu.runtime._host_continuation_discovery import recover_session_continuation

        return await recover_session_continuation(self, expected, context=context)

    @_admitted_entrance
    async def recover_collaboration_wait(
        self, expected: WaitRecovery, *, context: MandateAccessContext
    ) -> ExactLookup[CollaborationWait]:
        """Read the exact original wait under current source authorization; never dispatch."""
        from cayu.collaboration._wait_discovery import resolve_wait

        return await resolve_wait(self._wait_coordinator, expected, context=context)

    @_tracked_entrance
    async def observe_collaboration_wait(
        self,
        wait: CollaborationWait,
        *,
        context: MandateAccessContext,
    ) -> WaitSnapshot:
        return await self._wait_coordinator.observe(wait, context=context)

    @_tracked_entrance
    async def inspect_collaboration_wait(
        self,
        wait: CollaborationWait,
        *,
        context: MandateAccessContext,
    ) -> WaitSnapshot | None:
        return await self._wait_coordinator.inspect(wait, context=context)

    @_tracked_entrance
    async def lookup_collaboration_wait(
        self,
        wait: CollaborationWait,
        *,
        context: MandateAccessContext,
    ) -> ExactLookup[WaitRegistration]:
        return await self._wait_coordinator.lookup(wait, context=context)

    @_tracked_entrance
    async def cancel_collaboration_wait(
        self,
        wait: CollaborationWait,
        *,
        context: MandateAccessContext,
        expired: bool = False,
    ) -> WaitSnapshot:
        return await self._wait_coordinator.cancel(wait, context=context, expired=expired)

    @_tracked_entrance
    async def deliver_collaboration_wait(
        self, wait: CollaborationWait, *, context: MandateAccessContext, continuation_owner
    ) -> WaitSnapshot:
        return await self._wait_coordinator.deliver(
            wait, context=context, continuation_owner=continuation_owner
        )

    @_tracked_entrance
    async def exclude_collaboration_wait(
        self,
        wait: CollaborationWait,
        *,
        context: MandateAccessContext,
        continuation_owner,
        invocation,
    ) -> WaitSnapshot:
        return await self._wait_coordinator.exclude(
            wait,
            context=context,
            continuation_owner=continuation_owner,
            invocation=invocation,
        )

    def collaboration_wait_latch_receiver(self):
        """Return the durable receiver used by session-bound wait delivery."""
        return self._wait_coordinator.latch_receiver()

    @_tracked_entrance
    async def list_due_collaboration_requests(
        self,
        *,
        context: MandateAccessContext,
        cursor: RequestDueCursor | None = None,
        limit: int = 32,
    ) -> RequestDuePage:
        """Inspect retained responsibilities without claiming or dispatching work."""
        return await self._request_coordinator.due(context=context, cursor=cursor, limit=limit)

    @_tracked_entrance
    async def initialize_session_exports(
        self,
        session_id: str,
        *,
        context: SessionExportAccessContext,
    ) -> SessionExportNamespace:
        return await self._session_export_coordinator.initialize(session_id, context=context)

    @_tracked_entrance
    async def export_session(
        self,
        request: SessionExportRequest,
        *,
        context: SessionExportAccessContext,
        invocation: ToolContext | None = None,
    ) -> SessionExportReceipt:
        return await self._session_export_coordinator.export(
            request, context=context, invocation=invocation
        )

    @_tracked_entrance
    async def lookup_session_export(
        self,
        request: SessionExportRequest,
        *,
        context: SessionExportAccessContext,
    ) -> ExactLookup[SessionExportReceipt]:
        return await self._session_export_coordinator.lookup(request, context=context)

    @_tracked_entrance
    async def read_session_export(
        self,
        request: SessionExportRequest,
        *,
        context: SessionExportAccessContext,
    ) -> dict[str, Any]:
        return await self._session_export_coordinator.lookup(request, context=context, expose=True)

    @_tracked_entrance
    async def open_clarification(
        self,
        command: ClarificationOpenCommand,
        *,
        source: SessionExportRequest,
        context: SessionExportAccessContext,
    ) -> ClarificationOpenReceipt:
        """Publish one exact question; never launch or implicitly deliver service."""
        return await self._clarification_coordinator.open(command, source, context=context)

    @_tracked_entrance
    async def prepare_clarification_delivery(
        self,
        intent: ClarificationDeliveryIntent,
        *,
        context: SessionExportAccessContext,
    ) -> ClarificationDeliveryReceipt:
        """Retain an exact inert delivery intent without attempting peer append."""
        return await self._clarification_coordinator.deliver(
            intent, context=context, prepare_only=True
        )

    @_tracked_entrance
    async def deliver_clarification(
        self,
        intent: ClarificationDeliveryIntent,
        *,
        context: SessionExportAccessContext,
    ) -> ClarificationDeliveryReceipt:
        """Deliver through the peer owner without starting a service or exposing a model."""
        return await self._clarification_coordinator.deliver(intent, context=context)

    @_admitted_entrance
    async def service_clarification(
        self,
        request: ClarificationServiceRequest,
        *,
        context: SessionExportAccessContext,
        delivery_context: SessionExportAccessContext | None = None,
    ) -> ClarificationServiceReceipt:
        """Explicitly service an authenticated question on its existing recipient."""
        return await self._clarification_coordinator.service(
            self, request, context=context, delivery_context=delivery_context
        )

    @_tracked_entrance
    async def reconcile_clarification_service(
        self,
        request: ClarificationServiceRequest | ClarificationServiceRecovery,
        *,
        context: CollaborationAccessContext,
    ) -> ClarificationServiceReceipt:
        """Reconcile exact receiving evidence without granting disclosure or execution."""
        return await self._clarification_coordinator.reconcile_service(
            self, request, context=context
        )

    @_tracked_entrance
    async def list_due_clarification_questions(
        self,
        *,
        context: CollaborationAccessContext,
        cursor: ClarificationDueCursor | None = None,
        limit: int = 32,
    ) -> ClarificationDueQuestionPage:
        """Discover content-free due identities using the native owner's clock."""
        return await self._clarification_coordinator.due_questions(
            context=context, cursor=cursor, limit=limit
        )

    @_tracked_entrance
    async def expire_clarification_question(
        self, request: ClarificationExpiryRequest, *, context: CollaborationAccessContext
    ) -> ClarificationExpiryReceipt:
        """Expire an exact due question; pending service and delivery remain owned."""
        return await self._clarification_coordinator.expire_question(request, context=context)

    @_tracked_entrance
    async def list_pending_clarification_deliveries(
        self,
        *,
        context: CollaborationAccessContext,
        cursor: ClarificationDueCursor | None = None,
        limit: int = 32,
    ) -> ClarificationPendingDeliveryPage:
        """Discover content-free exact delivery identities for administrative recovery."""
        return await self._clarification_coordinator.pending_deliveries(
            context=context, cursor=cursor, limit=limit
        )

    @_tracked_entrance
    async def reconcile_clarification_delivery(
        self,
        recovery: ClarificationDeliveryRecovery,
        *,
        context: CollaborationAccessContext,
    ) -> ClarificationDeliveryReceipt:
        """Read exact receiving evidence; never append, disclose payloads or infer exclusion."""
        return await self._clarification_coordinator.reconcile_delivery(recovery, context=context)

    @_tracked_entrance
    async def list_pending_clarification_services(
        self,
        *,
        context: CollaborationAccessContext,
        cursor: ClarificationDueCursor | None = None,
        limit: int = 32,
    ) -> ClarificationPendingServicePage:
        """Discover bounded maintenance identities, never peer payloads or dispatch grants."""
        return await self._clarification_coordinator.pending_services(
            context=context, cursor=cursor, limit=limit
        )

    @_tracked_entrance
    async def exclude_clarification_delivery(
        self,
        recovery: ClarificationDeliveryRecovery,
        *,
        context: CollaborationAccessContext,
    ) -> ClarificationDeliveryReceipt:
        """Fence an exact prepared delivery under independent registered cleanup authority."""
        return await self._clarification_coordinator.reconcile_delivery(
            recovery, context=context, exclude=True
        )

    @_tracked_entrance
    async def inspect_clarification_services(
        self,
        ticket: ContinuationTicket,
        *,
        context: CollaborationAccessContext,
        cursor: ClarificationDueCursor | None = None,
        limit: int = 32,
    ) -> ClarificationServiceInspectionPage:
        """Inspect bounded native ticket history, including unregistered preparations."""
        return await self._clarification_coordinator.inspect_services(
            self, ticket, context=context, cursor=cursor, limit=limit
        )

    @_tracked_entrance
    async def exclude_clarification_service(
        self,
        request: ClarificationServiceRequest | ClarificationServiceRecovery,
        *,
        context: CollaborationAccessContext,
    ) -> ClarificationServiceReceipt:
        """Explicitly fence exact unadmitted service; never infer exclusion from interruption."""
        return await self._clarification_coordinator.reconcile_service(
            self, request, context=context, exclude=True
        )

    @_tracked_entrance
    async def reply_to_clarification(
        self, request: ClarificationReplyRequest, *, context: SessionExportAccessContext
    ) -> ClarificationReplyAcceptance:
        """Elect a source-authenticated service reply without dispatch or delivery."""
        return await self._clarification_coordinator.reply(self, request, context=context)

    @_tracked_entrance
    async def close_clarification(
        self,
        command: ClarificationCloseCommand,
        *,
        context: MandateAccessContext,
    ) -> ClarificationCloseReceipt:
        """Close a question, without cancelling or settling underlying service work."""
        return await self._request_coordinator.close_clarification(command, context=context)

    @_tracked_entrance
    async def inspect_clarification(
        self,
        expected: ClarificationOpenCommand,
        *,
        context: MandateAccessContext,
    ) -> ExactLookup[ClarificationQuestionState]:
        """Inspect current question state under exact historical request authority."""
        return await self._request_coordinator.inspect_clarification(expected, context=context)

    @_tracked_entrance
    async def lookup_clarification(
        self,
        expected: ClarificationOpenCommand | ClarificationCloseCommand,
        *,
        context: MandateAccessContext,
    ) -> ExactLookup[ClarificationOpenReceipt | ClarificationCloseReceipt]:
        """Read exact historical question metadata without renewing authority."""
        return await self._request_coordinator.lookup_clarification(expected, context=context)

    @_tracked_entrance
    async def inspect_clarification_source(
        self,
        request: SessionExportRequest,
        *,
        sender: ParticipantRef,
        audience: ParticipantRef,
        context: SessionExportAccessContext,
        expected: ClarificationSource | None = None,
    ) -> ClarificationSource:
        """Resolve exact source evidence under current export authorization.

        The immutable result contains identities and commitments, not text or
        private provider state. It cannot authorize later question publication,
        delivery or exposure; those operations acquire their own current guards.
        """
        return await self._session_export_coordinator.inspect_clarification_source(
            request, sender=sender, audience=audience, context=context, expected=expected
        )

    @_tracked_entrance
    async def settle_session_export(
        self,
        request: SessionExportSettlementRequest,
        *,
        context: SessionExportAccessContext,
    ) -> SessionExportSettlementReceipt:
        return await self._session_export_coordinator.settle(request, context=context)

    @_tracked_entrance
    async def reconcile_session_export(
        self,
        request: SessionExportRequest,
        *,
        context: SessionExportAccessContext,
    ) -> SessionExportReconciliation:
        """Settle published admission or exclude a retained unpublished preparation."""
        return await self._session_export_coordinator.reconcile(request, context=context)

    async def drain_browser_control(self, *, timeout_s: float = 5.0) -> bool:
        """Stop browser-control issuance and settle its guest channels and publications.

        Returns True when browser control is not configured. When a Cayu server
        hosts browser control, the server drains it before the application.
        """

        if type(timeout_s) not in {int, float} or not isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be a finite positive number.")
        runtime = self._browser_control_runtime
        if runtime is None:
            return True
        return await runtime.drain(timeout_s=float(timeout_s))

    async def drain_session_operations(self, *, timeout_s: float = 10.0) -> bool:
        """Wait for session store writes that outlived the call that started them.

        A store write that exceeds its bounded wait is cancelled and kept until
        it settles, a provider-operation reconciliation runs past the model step
        that started it, a terminal-finalization claim heartbeat no task
        accepted may still be renewing after it was stopped, a task worker
        cancelled mid-renewal leaves its lease write running, and a local
        execution attempt's supervisor wait or settlement write can outlive its
        caller. This waits for that work without cancelling it,
        and returns False if any is still running. A cancelled write is not
        reported: its caller already received a timeout and either reconciles it
        from durable state or treats it as best-effort. A reconciliation or final
        session accounting that fails, or a late provider cancellation that
        fails, raises ``RuntimeError`` naming the failure types, or an
        ``ExceptionGroup`` of them, once. A drain cancelled before it reports
        consumes no failure.
        """

        if type(timeout_s) not in {int, float} or not isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be a finite positive number.")
        compaction, executor = self._session_compaction, self._model_step_executor
        waits = await asyncio.gather(
            compaction.wait_for_session_operations(timeout_s=float(timeout_s)),
            self._automatic_compaction.drain_detached_writes(timeout_s=float(timeout_s)),
            executor.wait_for_provider_reconciliations(timeout_s=float(timeout_s)),
            wait_until_idle(self._detached_session_store_work, timeout_s=float(timeout_s)),
            return_exceptions=True,
        )
        # Failures are collected only after every wait, with no await in between,
        # so cancelling this drain leaves them for the next drain or shutdown.
        failures = collect_failures(
            (
                compaction.raise_session_operation_failures,
                executor.raise_provider_reconciliation_failures,
            )
        )
        return combine_drain_results([*waits, *failures])

    async def drain_event_watchers(self, *, timeout_s: float = 10.0) -> bool:
        """Wait for event watcher deliveries still running after their caller left.

        When a ``run_event_watchers()`` call is cancelled, its delivery keeps its
        lease until the handler settles and then records the outcome; a
        synchronous handler runs until it returns. This waits for that work
        without cancelling it, and returns False if any is still running. A
        delivery whose outcome could not be recorded raises ``RuntimeError``
        naming its status, once, including one a cancelled
        ``run_event_watchers()`` call had collected but never returned; a
        later drain or shutdown attempt does not report it again.
        """

        if type(timeout_s) not in {int, float} or not isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be a finite positive number.")
        return await self._event_watcher_supervisor.drain(timeout_s=float(timeout_s))

    async def drain_verified_completions(self, *, timeout_s: float = 10.0) -> bool:
        """Wait for completion verification and result resolution still running.

        A verifier or resolver can outlive the call that started it, for example
        after its execution timeout or a caller's cancellation, together with
        its claim heartbeat and final settlement. This waits for that work
        without cancelling it, and returns False if any is still running. Work
        that finished unsuccessfully has its failure raised by one drain or
        shutdown attempt only, and stays retained for the exact retry. Work that a
        verified task worker holds is reported by that worker instead.
        """

        if type(timeout_s) not in {int, float} or not isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be a finite positive number.")
        return await self._verified_completion.drain(timeout_s=float(timeout_s))

    async def drain_session_exports(self, *, timeout_s: float | None = None) -> None:
        """Seal new export work and wait, up to ``timeout_s``, for retained owners."""
        await self._session_export_coordinator.close(timeout_s=timeout_s)

    @_tracked_entrance
    async def initialize_collaboration(self) -> CollaborationInitialization:
        """Explicitly provision or recover the exact registered collaboration owner."""
        return await self._participant_coordinator.initialize()

    @_tracked_entrance
    async def inspect_collaboration_namespace(
        self, *, context: CollaborationAccessContext
    ) -> NamespaceInspection:
        return await self._participant_coordinator.inspect_namespace(context=context)

    @_tracked_entrance
    async def inspect_collaboration_retirement(
        self,
        namespace: NamespaceRef,
        *,
        context: CollaborationAccessContext,
    ) -> NamespaceRetirementEvidence | None:
        return await self._participant_coordinator.inspect_retirement(namespace, context=context)

    @_tracked_entrance
    async def seal_collaboration_namespace(
        self, request: NamespaceSeal, *, context: CollaborationAccessContext
    ) -> LifecycleReceipt:
        return await self._participant_coordinator.mutate_lifecycle(
            NamespaceSeal, request, context=context
        )

    @_tracked_entrance
    async def rotate_collaboration_namespace(
        self, request: NamespaceRotate, *, context: CollaborationAccessContext
    ) -> LifecycleReceipt:
        return await self._participant_coordinator.mutate_lifecycle(
            NamespaceRotate, request, context=context
        )

    @_tracked_entrance
    async def retire_collaboration_namespace(
        self, request: NamespaceRetire, *, context: CollaborationAccessContext
    ) -> LifecycleReceipt:
        return await self._participant_coordinator.mutate_lifecycle(
            NamespaceRetire, request, context=context
        )

    @_tracked_entrance
    async def prune_collaboration_namespace(
        self, request: NamespacePrune, *, context: CollaborationAccessContext
    ) -> LifecycleReceipt:
        return await self._participant_coordinator.mutate_lifecycle(
            NamespacePrune, request, context=context
        )

    @_tracked_entrance
    async def lookup_collaboration_lifecycle_operation(
        self, expected: LifecycleCommand, *, context: CollaborationAccessContext
    ) -> ExactLookup[LifecycleReceipt]:
        return await self._participant_coordinator.lookup_lifecycle(expected, context=context)

    @_tracked_entrance
    async def change_participant_lifecycle(
        self, request: ParticipantLifecycleChange, *, context: CollaborationAccessContext
    ) -> LifecycleReceipt:
        async with self._participant_session_authority_lock:
            return await self._participant_coordinator.mutate_lifecycle(
                ParticipantLifecycleChange, request, context=context
            )

    @_tracked_entrance
    async def list_participant_obligations(
        self,
        participant: ParticipantRef,
        *,
        context: CollaborationAccessContext,
        cursor: ParticipantObligationCursor | None = None,
        pending_only: bool = True,
        limit: int = 32,
    ) -> ParticipantObligationPage:
        return await self._participant_coordinator.obligations(
            participant,
            context=context,
            cursor=cursor,
            pending_only=pending_only,
            limit=limit,
        )

    @_tracked_entrance
    async def create_participant(
        self, request: ParticipantCreate, *, context: CollaborationAccessContext
    ) -> ParticipantReceipt:
        return await self._participant_coordinator.mutate(
            ParticipantCreate, request, context=context
        )

    @_tracked_entrance
    async def create_participant_session(
        self,
        creation: ParticipantSessionCreationRequest,
        *,
        participant: ParticipantRef,
        context: CollaborationAccessContext,
    ) -> tuple[Session, ParticipantSessionCreationReceipt]:
        if creation.metadata_json is not None:
            raise TypeError(
                "Recipient provenance may only be created through create_recipient_session()."
            )
        async with self._participant_session_authority_lock:
            return await self._create_participant_session_unserialized(
                creation,
                participant=participant,
                context=context,
            )

    @_tracked_entrance
    async def create_recipient_session(
        self,
        creation: RecipientSessionCreationRequest,
        *,
        context: CollaborationAccessContext,
        resource_owner: LocalArtifactResourceOwner | None = None,
        preparation: FreshRecipientPreparation
        | ForkRecipientCreationPreparation
        | ResourceRecipientCreationPreparation
        | None = None,
    ) -> tuple[Session, RecipientSessionCreationReceipt]:
        """Create one inert recipient child from fresh or exact retained material.

        The existing participant-session store remains the atomic identity and
        transcript owner. This boundary only prepares authenticated historical
        input and records recipient-specific provenance in its creation key.
        It never executes the prepared request.
        """
        if type(creation) is not RecipientSessionCreationRequest:
            raise TypeError("Recipient creation requires a typed request.")
        # Revalidate and detach nested mutable input before any await. All
        # admission checks and durable evidence must describe this one input.
        creation = replace(creation)
        participant = creation.recipient
        if preparation is not None:
            from cayu.sessions._recipient_preparation import checked_creation_preparation

            preparation = checked_creation_preparation(self, creation, preparation, context=context)
        # Replay is resolved from the durable child record before touching the
        # source view. A committed child must remain recoverable even if the
        # source has since compacted or become unavailable.
        existing = await self.lookup_recipient_session(
            creation, context=context, resource_owner=resource_owner
        )
        if existing is not None:
            from cayu.sessions._recipient_admission import (
                admit_recipient_creation,
                settle_recipient_creation,
            )

            previous = existing[1].participant_receipt
            if preparation is not None:
                from cayu.sessions._recipient_preparation import require_created_preparation

                require_created_preparation(preparation, previous)
            target = await admit_recipient_creation(
                self,
                creation.participant_request,
                participant,
                context,
                None,
                previous.initial_input_commitment,
                previous.binding.execution_profile_commitment,
                recovery=True,
                expected_target=None if preparation is None else preparation.creation,
            )
            await settle_recipient_creation(self, target)
            return existing
        if creation.resource_transfers:
            if not isinstance(resource_owner, LocalArtifactResourceOwner):
                raise PermissionError("Accepted resource transfers require their qualified owner.")
            for transfer in creation.resource_transfers:
                if transfer.command.destination != participant.owner:
                    raise PermissionError("Resource transfer destination conflicts with recipient.")
                found = await resource_owner.read_transfer(transfer.command)
                if not isinstance(found, ExactMatch) or found.receipt != transfer:
                    raise PermissionError("Resource transfer is not authenticated by its owner.")
            for transfer, resource_preparation in zip(
                creation.resource_transfers, creation.preparation_receipts, strict=True
            ):
                if await resource_owner.read_preparation(transfer.command) != resource_preparation:
                    raise PermissionError("Resource preparation authority is not authenticated.")
                if resource_preparation.permit.intent.request.participant != participant:
                    raise PermissionError("Resource preparation belongs to another recipient.")
        from cayu.sessions._fork_history import child_attachments, stored_history

        history: tuple[Message, ...] = ()
        attachments = child_attachments(creation, history)
        source_commitment = None
        if creation.mode == "fork":
            view = creation.selected_view
            assert view is not None
            manifest = view.view
            if view.owner_participant is not None and view.owner_participant != participant:
                raise PermissionError("The selected view is not owned by the recipient.")
            try:
                durable_selection = await self.session_store.lookup_context_view_selection(
                    view.selection_key
                )
            except NotImplementedError as exc:
                raise RuntimeError(
                    "The configured SessionStore cannot authenticate context-view selection."
                ) from exc
            if (
                durable_selection is None
                or durable_selection != view
                or durable_selection.state not in {"adopted", "transferred"}
                or durable_selection.owner_participant != participant
                or durable_selection.owner != participant.owner
            ):
                raise PermissionError("The selected context-view ownership is not authenticated.")
            # Never treat a caller-provided manifest as authority.  Read the
            # selected pin through the authenticated context-view owner and
            # require the exact receipt material to match that readback.
            readback = await self.read_context_view(
                manifest.view_id,
                source_session_id=manifest.source_session_id,
                participant=participant,
                context=context,
            )
            if readback.view != manifest:
                raise ValueError("Selected context-view receipt conflicts with durable readback.")
            manifest = readback.view
            history = stored_history(readback)
            attachments = child_attachments(creation, history)
            require_independent_context_view_material(
                manifest,
                body=readback.body,
                qualified_resources=tuple(
                    item.command.intent.receipt for item in creation.resource_transfers
                ),
            )
            source_commitment = source_view_commitment(manifest)
        participant_creation = creation.participant_request

        def build_receipt(
            session: Session, participant_receipt: ParticipantSessionCreationReceipt
        ) -> RecipientSessionCreationReceipt:
            material = {
                "session_id": session.id,
                "session_instance_id": session.instance_id,
                "recipient": participant.model_dump(mode="json"),
                "mode": creation.mode,
                "creation_key": creation.creation_key,
                "request_commitment": participant_creation.request_commitment,
                "source_view_commitment": source_commitment,
                "resource_transfer_commitments": [
                    item.operation_digest for item in creation.resource_transfers
                ],
                "resource_preparation_commitments": [
                    item.operation_digest for item in creation.preparation_receipts
                ],
                "participant_receipt": participant_receipt.model_dump(mode="json"),
            }
            receipt_commitment = (
                "sha256:"
                + sha256(
                    canonical_bounded_durable_json_bytes(
                        material,
                        "recipient receipt",
                        max_bytes=512 * 1024,
                        max_nodes=8192,
                        max_nesting=64,
                    )
                ).hexdigest()
            )
            return new_recipient_receipt(
                session_id=session.id,
                session_instance_id=session.instance_id,
                recipient=participant,
                mode=creation.mode,
                creation_key=creation.creation_key,
                request_commitment=participant_creation.request_commitment,
                source_view_commitment=source_commitment,
                resource_transfer_commitments=tuple(
                    item.operation_digest for item in creation.resource_transfers
                ),
                resource_preparation_commitments=tuple(
                    item.operation_digest for item in creation.preparation_receipts
                ),
                participant_receipt=participant_receipt,
                receipt_commitment=receipt_commitment,
            )

        async def commit_child():
            async with self._participant_session_authority_lock:
                return await self._create_participant_session_unserialized(
                    participant_creation,
                    participant=participant,
                    context=context,
                    recipient_metadata_json=participant_creation.metadata_json,
                    recipient_selection=creation.selected_view,
                    recipient_receipt_validator=build_receipt,
                    recipient_resource_owner=resource_owner,
                    recipient_attachments=attachments,
                    recipient_history=history,
                    recipient_preparation=preparation,
                )

        if creation.resource_transfers:
            assert resource_owner is not None
            session, participant_receipt = await resource_owner._run_recipient_commit(
                creation.resource_transfers,
                recipient=participant,
                operation=commit_child,
            )
        else:
            session, participant_receipt = await commit_child()
        return session, build_receipt(session, participant_receipt)

    @_tracked_entrance
    async def settle_recipient_resource_handoff(
        self,
        receipt: RecipientSessionCreationReceipt,
        *,
        resource_owner: LocalArtifactResourceOwner,
        source_owners: tuple[LocalArtifactResourceOwner, ...],
        context: CollaborationAccessContext,
    ) -> None:
        """Release source pins only after durable recipient commitment."""
        if type(receipt) is not RecipientSessionCreationReceipt:
            raise TypeError("Recipient handoff requires its typed receipt.")
        # Re-run validation after wrappers/model_copy so stale commitments
        # cannot become trusted handoff evidence.
        try:
            receipt = RecipientSessionCreationReceipt.model_validate(receipt)
        except ValueError as exc:
            raise PermissionError("Recipient handoff receipt is invalid.") from exc
        if not isinstance(resource_owner, LocalArtifactResourceOwner):
            raise TypeError("Recipient handoff requires a qualified destination owner.")
        if any(not isinstance(source, LocalArtifactResourceOwner) for source in source_owners):
            raise TypeError("Recipient handoff requires qualified source owners.")
        sources = {source.owner: source for source in source_owners}
        if len(sources) != len(source_owners):
            raise ValueError("Recipient source ownership is ambiguous.")
        await self._participant_coordinator.inspect(
            receipt.recipient, context=context, action="administration"
        )
        durable = await self.session_store.load_participant_session_creation_receipt(
            receipt.session_id
        )
        session = await self.session_store.load(receipt.session_id)
        if (
            durable is None
            or durable != receipt.participant_receipt
            or session is None
            or session.instance_id != receipt.session_instance_id
            or durable.binding.participant != receipt.recipient
            or durable.binding.request_commitment != receipt.request_commitment
        ):
            raise PermissionError("Recipient handoff lacks exact durable child evidence.")
        if durable.recipient_metadata_json is None:
            raise ResourceOwnerUnavailable("Recipient transfer evidence is unavailable.")
        try:
            metadata = json.loads(durable.recipient_metadata_json)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ResourceOwnerUnavailable("Recipient transfer evidence is malformed.") from exc
        selected_view = metadata.get("selected_view")
        source_commitment = None
        if selected_view is not None:
            if not isinstance(selected_view, dict) or not isinstance(
                selected_view.get("view"), dict
            ):
                raise ResourceOwnerUnavailable("Recipient context-view evidence is malformed.")
            source_commitment = source_view_commitment(selected_view["view"])
        transfer_commitments = tuple(
            item.get("operation_digest")
            for item in metadata.get("resource_transfers", ())
            if isinstance(item, dict)
        )
        preparation_commitments = tuple(
            item.get("operation_digest")
            for item in metadata.get("preparation_receipts", ())
            if isinstance(item, dict)
        )
        if (
            durable.binding.creation_key != "recipient:" + receipt.creation_key
            or metadata.get("mode") != receipt.mode
            or metadata.get("recipient") != receipt.recipient.model_dump(mode="json")
            or source_commitment != receipt.source_view_commitment
            or transfer_commitments != receipt.resource_transfer_commitments
            or preparation_commitments != receipt.resource_preparation_commitments
        ):
            raise PermissionError("Recipient handoff receipt conflicts with durable metadata.")
        transfers = tuple(
            ResourceTransferReceipt.model_validate(value)
            for value in metadata["resource_transfers"]
        )
        if any(
            transfer.command.source not in sources
            or transfer.command.destination != resource_owner.owner
            for transfer in transfers
        ):
            raise ResourceOwnerUnavailable("Recipient transfer owners are unavailable.")
        for transfer in transfers:
            await sources[transfer.command.source]._release_transferred_source_internal(
                transfer, destination_owner=resource_owner
            )

    @_tracked_entrance
    async def reconcile_recipient_resource_handoff(
        self,
        creation: RecipientSessionCreationRequest,
        *,
        resource_owner: LocalArtifactResourceOwner,
        source_owners: tuple[LocalArtifactResourceOwner, ...],
        context: CollaborationAccessContext,
    ) -> RecipientSessionCreationReceipt:
        """Recover handoff ownership when the caller lost the child receipt."""
        found = await self.lookup_recipient_session(
            creation, context=context, resource_owner=resource_owner
        )
        if found is None:
            raise LookupError("Recipient creation has not committed.")
        _session, receipt = found
        await self.settle_recipient_resource_handoff(
            receipt,
            resource_owner=resource_owner,
            source_owners=source_owners,
            context=context,
        )
        return receipt

    @_tracked_entrance
    async def lookup_recipient_session(
        self,
        creation: RecipientSessionCreationRequest,
        *,
        context: CollaborationAccessContext,
        resource_owner: LocalArtifactResourceOwner | None = None,
    ) -> tuple[Session, RecipientSessionCreationReceipt] | None:
        """Recover an exact recipient creation without rereading source state."""
        if type(creation) is not RecipientSessionCreationRequest:
            raise TypeError("Recipient lookup requires a typed request.")
        creation = replace(creation)
        inspection = await self._participant_coordinator.inspect(
            creation.recipient, context=context, action="readback"
        )
        if inspection.participant.reference != creation.recipient:
            raise PermissionError("Recipient inspection returned another identity.")
        found = await self.session_store.lookup_participant_session_creation(
            creation.participant_request
        )
        if found is None:
            return None
        session, participant_receipt = found
        if participant_receipt.binding.participant != creation.recipient:
            raise PermissionError("Recipient creation belongs to another participant.")
        expected_creator_commitment = (
            "sha256:"
            + sha256(
                canonical_durable_json_bytes(
                    {
                        "application_scope": creation.recipient.owner.application_scope,
                        "principal": context.principal,
                    },
                    "creator_authority",
                )
            ).hexdigest()
        )
        if participant_receipt.binding.creator_commitment != expected_creator_commitment:
            raise PermissionError("Recipient creation belongs to another initiator.")
        if participant_receipt.recipient_metadata_json != creation.metadata_json:
            raise ValueError("Recipient creation evidence conflicts with its receipt.")
        source_commitment = None
        if creation.selected_view is not None:
            source_commitment = source_view_commitment(creation.selected_view.view)
        material = {
            "session_id": session.id,
            "session_instance_id": session.instance_id,
            "recipient": creation.recipient.model_dump(mode="json"),
            "mode": creation.mode,
            "creation_key": creation.creation_key,
            "request_commitment": creation.participant_request.request_commitment,
            "source_view_commitment": source_commitment,
            "resource_transfer_commitments": [
                item.operation_digest for item in creation.resource_transfers
            ],
            "resource_preparation_commitments": [
                item.operation_digest for item in creation.preparation_receipts
            ],
            "participant_receipt": participant_receipt.model_dump(mode="json"),
        }
        receipt_commitment = (
            "sha256:"
            + sha256(
                canonical_bounded_durable_json_bytes(
                    material,
                    "recipient receipt",
                    max_bytes=512 * 1024,
                    max_nodes=8192,
                    max_nesting=64,
                )
            ).hexdigest()
        )
        return session, RecipientSessionCreationReceipt(
            session_id=session.id,
            session_instance_id=session.instance_id,
            recipient=creation.recipient,
            mode=creation.mode,
            creation_key=creation.creation_key,
            request_commitment=creation.participant_request.request_commitment,
            source_view_commitment=source_commitment,
            resource_transfer_commitments=tuple(
                item.operation_digest for item in creation.resource_transfers
            ),
            resource_preparation_commitments=tuple(
                item.operation_digest for item in creation.preparation_receipts
            ),
            participant_receipt=participant_receipt,
            receipt_commitment=receipt_commitment,
        )

    async def _create_participant_session_unserialized(
        self,
        creation: ParticipantSessionCreationRequest,
        *,
        participant: ParticipantRef,
        context: CollaborationAccessContext,
        recipient_metadata_json: str | None = None,
        recipient_selection=None,
        recipient_receipt_validator=None,
        recipient_resource_owner: LocalArtifactResourceOwner | None = None,
        recipient_attachments: tuple[FileAttachment, ...] = (),
        recipient_history: tuple[Message, ...] = (),
        recipient_preparation: FreshRecipientPreparation
        | ForkRecipientCreationPreparation
        | ResourceRecipientCreationPreparation
        | None = None,
    ) -> tuple[Session, ParticipantSessionCreationReceipt]:
        """Create one inert session bound to an active participant.

        Participant authorization is resolved before the SessionStore call. The
        store then mints the session incarnation and commits its binding and
        receipt atomically; no provider, tool, or environment work is started.
        """

        if type(creation) is not ParticipantSessionCreationRequest:
            raise TypeError("Participant session creation requires a typed creation request.")
        if type(participant) is not ParticipantRef:
            raise TypeError("Participant session creation requires a ParticipantRef.")
        if self.session_store.participant_session_binding_version != 1:
            raise RuntimeError(
                "The configured SessionStore does not support participant-owned sessions."
            )
        inspection = await self._participant_coordinator.inspect(
            participant,
            context=context,
            action="administration",
        )
        snapshot = inspection.participant
        if snapshot.reference != participant:
            raise RuntimeError("Participant inspection returned another identity.")
        existing = await self.session_store.lookup_participant_session_creation(creation)
        if existing is not None:
            existing_session, existing_receipt = existing
            if existing_receipt.binding.participant != participant:
                raise ValueError("Participant creation key belongs to another participant.")
            expected_creator_commitment = (
                "sha256:"
                + sha256(
                    canonical_durable_json_bytes(
                        {
                            "application_scope": participant.owner.application_scope,
                            "principal": context.principal,
                        },
                        "creator_authority",
                    )
                ).hexdigest()
            )
            if existing_receipt.binding.creator_commitment != expected_creator_commitment:
                raise ValueError("Participant creation key belongs to another creator.")
            if snapshot.lifecycle != "active":
                return existing_session, existing_receipt
        if snapshot.lifecycle != "active" and recipient_metadata_json is None:
            raise PermissionError("Only active participants can own a new session.")
        requested_session_id = creation.request.session_id
        from cayu.sessions._participant_creation_preflight import (
            prepare_participant_creation_material,
        )

        material = await prepare_participant_creation_material(
            self,
            creation,
            resource_owner=recipient_resource_owner,
            attachments=recipient_attachments,
            history=recipient_history,
        )
        if recipient_preparation is not None:
            from cayu.sessions._recipient_preparation import require_prepared_creation_material

            await require_prepared_creation_material(self, recipient_preparation, material)
        prepared = material.initial_run
        prepared_request = prepared.request
        profile_json = material.profile_json
        initial_input_json = material.initial_input_json
        historical_definition_json = material.historical_definition_json
        creator_material = {
            "application_scope": participant.owner.application_scope,
            "principal": context.principal,
        }
        authorization_material = {
            "participant": participant.model_dump(mode="json"),
            "lifecycle_revision": snapshot.lifecycle_revision,
            "configuration_revision": snapshot.configuration_revision,
            "admission_generation": snapshot.admission_generation,
            "configuration": snapshot.configuration.model_dump(mode="json"),
        }
        creator_commitment = (
            "sha256:"
            + sha256(
                canonical_durable_json_bytes(creator_material, "creator_authority")
            ).hexdigest()
        )
        authorization_commitment = (
            "sha256:"
            + sha256(
                canonical_durable_json_bytes(authorization_material, "participant_authority")
            ).hexdigest()
        )
        initial_input_commitment = json_commitment(initial_input_json, "initial_input")
        execution_profile_commitment = json_commitment(profile_json, "execution_profile")
        creation_target = None

        from cayu.sessions._participant_run_configuration import participant_configuration_json

        def binding_factory(
            session: Session,
        ) -> tuple[ParticipantSessionBinding, ParticipantSessionCreationReceipt]:
            binding = new_session_binding(
                recipient_metadata_json,
                application_scope=participant.owner.application_scope,
                participant=participant,
                session_id=session.id,
                session_instance_id=session.instance_id,
                lifecycle_revision=(
                    snapshot.lifecycle_revision
                    if creation_target is None
                    else creation_target.permit.intent.request.expected_lifecycle_revision
                ),
                configuration_revision=(
                    snapshot.configuration_revision
                    if creation_target is None
                    else creation_target.permit.intent.request.expected_configuration_revision
                ),
                admission_generation=(
                    snapshot.admission_generation
                    if creation_target is None
                    else creation_target.permit.intent.request.admission_generation
                ),
                creator_commitment=creator_commitment,
                authorization_commitment=authorization_commitment,
                initial_input_commitment=initial_input_commitment,
                request_commitment=creation.request_commitment,
                execution_profile_commitment=execution_profile_commitment,
                historical_definition_json=historical_definition_json,
                run_configuration_json=participant_configuration_json(self, prepared, session),
                creation_key=creation.creation_key,
                policy_evidence_json=(
                    None if prepared.policy_evidence is None else prepared.policy_evidence.decode()
                ),
            )
            material = {
                "binding": binding.model_dump(mode="json"),
                "requested_session_id": requested_session_id,
                "initial_input_commitment": initial_input_commitment,
                "execution_profile_json": profile_json,
                "recipient_metadata_json": recipient_metadata_json,
                "schema_version": 1,
            }
            if material["recipient_metadata_json"] is None:
                del material["recipient_metadata_json"]
            receipt_commitment = (
                "sha256:"
                + sha256(
                    canonical_durable_json_bytes(
                        material,
                        "participant_session_receipt",
                        max_bytes=512 * 1024,
                        max_nodes=8192,
                    )
                ).hexdigest()
            )
            receipt = new_creation_receipt(
                binding=binding,
                requested_session_id=requested_session_id,
                initial_input_commitment=initial_input_commitment,
                execution_profile_json=profile_json,
                recipient_metadata_json=recipient_metadata_json,
                receipt_commitment=receipt_commitment,
            )
            return binding, receipt

        if recipient_metadata_json is not None:
            from cayu.sessions._recipient_admission import (
                admit_recipient_creation,
                require_child_record_fits,
            )

            require_child_record_fits(
                binding_factory, recipient_receipt_validator, requested_session_id
            )
            creation_target = await admit_recipient_creation(
                self,
                creation,
                participant,
                context,
                snapshot,
                initial_input_commitment,
                execution_profile_commitment,
                expected_target=(
                    None if recipient_preparation is None else recipient_preparation.creation
                ),
            )
            admitted = creation_target.permit.intent.request
            authorization_material.update(
                lifecycle_revision=admitted.expected_lifecycle_revision,
                configuration_revision=admitted.expected_configuration_revision,
                admission_generation=admitted.admission_generation,
            )
            authorization_commitment = (
                "sha256:"
                + sha256(
                    canonical_durable_json_bytes(authorization_material, "participant_authority")
                ).hexdigest()
            )

        from cayu.sessions.creation_fence import SessionCreationExcluded

        try:
            session, receipt = await self.session_store.create_participant_owned_session(
                creation,
                resolved_request=prepared_request,
                identity=prepared.session_identity,
                binding_factory=binding_factory,
                recipient_provenance=(
                    _RECIPIENT_PROVENANCE_CAPABILITY
                    if recipient_metadata_json is not None
                    else None
                ),
                recipient_selection=recipient_selection,
                recipient_receipt_validator=recipient_receipt_validator,
                **({"creation_target": creation_target} if creation_target is not None else {}),
            )
        except (SessionCreationExcluded, ContextViewTooLarge) as rejected:
            if creation_target is not None:
                from cayu.sessions._recipient_admission import settle_recipient_creation

                try:
                    await settle_recipient_creation(
                        self, creation_target, exclude=isinstance(rejected, ContextViewTooLarge)
                    )
                except BaseException as cleanup:
                    if cleanup.__context__ is rejected:
                        cleanup.__context__ = None
                    if not isinstance(cleanup, Exception):
                        raise cleanup from rejected
                    raise BaseExceptionGroup(
                        "Creation exclusion settlement failed.", [rejected, cleanup]
                    ) from None
            raise
        if creation_target is not None:
            from cayu.sessions._recipient_admission import settle_recipient_creation

            await settle_recipient_creation(self, creation_target)
        return session, receipt

    @_admitted_entrance
    async def execute_participant_session(
        self,
        execution: ParticipantSessionExecutionRequest,
        *,
        participant: ParticipantRef,
        context: CollaborationAccessContext,
    ) -> AsyncIterator[Event]:
        """Activate an inert participant root through authenticated durable admission."""
        async with _close_delegated_event_stream(
            self._execute_participant_session(execution, participant=participant, context=context)
        ) as stream:
            async for event in stream:
                yield event

    @_admitted_entrance
    async def execute_participant_session_to_wait(
        self,
        execution: ParticipantSessionExecutionRequest,
        wait: CollaborationWait,
        *,
        participant: ParticipantRef,
        context: CollaborationAccessContext,
        wait_context: MandateAccessContext,
    ) -> AsyncIterator[Event]:
        """Execute an authenticated inert root to an explicit whole-turn wait.

        Request targets are authenticated by the registered wait owner. Only the
        engine's admitted context creates the delivery ticket; this entrance does
        not create a recipient or automatically service a clarification.
        """
        from cayu.runtime._execution_to_wait import prepare_execution_wait

        if type(execution) is not ParticipantSessionExecutionRequest:
            raise TypeError("Participant session execution requires a typed request.")
        handoff = await prepare_execution_wait(self, execution, wait, context=wait_context)
        async with _close_delegated_event_stream(
            self._execute_participant_session(
                execution, participant=participant, context=context, execution_to_wait=handoff
            )
        ) as stream:
            async for event in stream:
                yield event

    @_tracked_entrance
    async def exclude_participant_session_wait(
        self,
        execution: ParticipantSessionExecutionRequest,
        wait: CollaborationWait,
        *,
        participant: ParticipantRef,
        context: CollaborationAccessContext,
        wait_context: MandateAccessContext,
    ) -> ParticipantSessionWaitExclusionReceipt:
        """Exclude released, unfinished wait preparation without restarting execution."""
        from cayu.runtime._execution_to_wait import exclude_execution_wait

        return await exclude_execution_wait(
            self,
            execution,
            wait,
            participant=participant,
            context=context,
            wait_context=wait_context,
        )

    async def _execute_participant_session(
        self,
        execution: ParticipantSessionExecutionRequest,
        *,
        participant: ParticipantRef,
        context: CollaborationAccessContext,
        execution_to_wait: _ExecutionToWait | None = None,
        producer_output: _ProducerExecution | None = None,
    ) -> AsyncGenerator[Event, None]:
        """Activate one inert participant-owned root session exactly once.

        This is the sole execution entrance for sessions created by
        ``create_participant_session``.  It authenticates the current
        participant before handing the request to the ordinary session engine;
        it does not create children or publish context views implicitly.
        """

        if type(execution) is not ParticipantSessionExecutionRequest:
            raise TypeError("Participant session execution requires a typed request.")
        if type(participant) is not ParticipantRef:
            raise TypeError("Participant session execution requires a ParticipantRef.")
        if producer_output is not None and (
            type(producer_output) is not _ProducerExecution
            or producer_output.app is not self
            or execution_to_wait is not None
        ):
            raise PermissionError("Producer execution requires its exact registered owner.")
        if execution_to_wait is not None and (
            type(execution_to_wait) is not _ExecutionToWait
            or execution_to_wait.owner.store is not self.session_store
            or execution_to_wait.session_id != execution.request.session_id
            or execution_to_wait.session_instance_id != execution.session_instance_id
        ):
            raise PermissionError("Execution wait has a different registered receiving owner.")
        async with self._participant_session_authority_lock:
            inspection = await self._participant_coordinator.inspect(
                participant,
                context=context,
                action="administration",
            )
            request = execution.request
            if request.session_id is None:
                raise ValueError("Participant session execution requires a session_id.")
            session = await self.session_store.load(request.session_id)
            if session is None or session.instance_id != execution.session_instance_id:
                raise LookupError("The participant session incarnation is unavailable.")
            binding = await self.session_store.load_participant_session_binding(session.id)
            if binding is None or binding.participant != participant:
                raise PermissionError("The session is not bound to this participant.")
            creation_receipt = await self.session_store.load_participant_session_creation_receipt(
                session.id
            )
            if creation_receipt is None or creation_receipt.binding != binding:
                raise RuntimeError("Participant session receipt is inconsistent with its binding.")
            from cayu.sessions._participant_execution_identity import (
                participant_execution_identity,
                require_execution_creation,
            )

            require_execution_creation(execution, creation_receipt)

            expected_profile = execution_profile_from_session_metadata(session.metadata)
            execution_identity = participant_execution_identity(
                execution,
                binding,
                execution_profile_fingerprint=expected_profile.fingerprint,
                wait_commitment=None if execution_to_wait is None else execution_to_wait.commitment,
            )
            if producer_output is not None and (
                producer_output.command.execution_commitment
                != "sha256:" + execution_identity.admission_commitment
                or producer_output.command.admission.prepared is None
                or producer_output.command.admission.prepared.recipient != participant
            ):
                raise PermissionError("Producer handoff conflicts with native execution.")
            operation_key = execution_identity.operation_key
            if (
                execution_to_wait is not None
                and execution_to_wait.intent.execution_admission_sha256
                != execution_identity.admission_commitment
            ):
                raise ValueError("Execution wait does not match the admitted execution profile.")
            initialized = self._participant_coordinator._ready()[1]
            operation = initialized.operation(operation_key)
            admission_commitment = execution_identity.admission_commitment
            permit_receipt = await self._participant_coordinator._ready()[
                0
            ]._lookup_registered_permit(initialized, operation, redactor=self._secret_redactor)
            if permit_receipt is not None:
                permit = prepare_permit(initialized, permit_receipt.expected, self._secret_redactor)
                if permit.intent.request.admission_commitment != admission_commitment:
                    raise ValueError("Participant execution conflicts with its retained permit.")
            else:
                if inspection.participant.lifecycle != "active":
                    raise PermissionError("Only active participants can execute a session.")
                permit_request = PermitRegistration(
                    operation=operation,
                    participant=participant,
                    expected_lifecycle_revision=inspection.participant.lifecycle_revision,
                    expected_configuration_revision=inspection.participant.configuration_revision,
                    admission_commitment=admission_commitment,
                    admission_generation=inspection.participant.admission_generation,
                    source_operation=initialized.operation(operation_key + ":source"),
                    target=ObjectRef(
                        owner=participant.owner,
                        kind="participant_session",
                        object_id=session.id,
                        incarnation=session.instance_id,
                    ),
                    target_state="future",
                    effect_scope="participant_session_execution",
                    required_settlement="exclusion",
                    settlement_operation=initialized.operation(operation_key + ":settled"),
                )
                permit = prepare_permit(
                    initialized,
                    PermitCommand(
                        operation=operation,
                        source=initialized.owner,
                        destination=initialized.owner,
                        initiator=InitiatorBinding(
                            issuer=initialized.owner,
                            principal=context.principal,
                            participant=ObjectRef(
                                owner=participant.owner,
                                kind="participant",
                                object_id=participant.participant_id,
                                incarnation=participant.incarnation,
                            ),
                            mandate=None,
                            invocation_id=execution.execution_key,
                            interaction_id=None,
                        ),
                        intent=PermitIntent(
                            request=permit_request, limits=initialized.binding.limits
                        ),
                    ),
                    self._secret_redactor,
                )
                permit_receipt = await self._participant_coordinator._store_result(
                    self._participant_coordinator._ready()[0]._register_permit(
                        initialized, permit, redactor=self._secret_redactor
                    )
                )
                if not isinstance(permit_receipt, PermitReceipt):
                    raise RuntimeError("Participant execution permit receipt is unavailable.")
            permit_commitment = execution_identity.permit_commitment(permit_receipt)
            if execution_to_wait is not None and await execution_to_wait.parked_replay(
                permit_operation=operation.caller_key, permit_commitment=permit_commitment
            ):
                await self._participant_coordinator._store_result(
                    self._participant_coordinator._ready()[0]._settle_permit(
                        initialized,
                        permit,
                        reader=_ParticipantExecutionSettlementReader(
                            self, permit, permit_commitment
                        ),
                        redactor=self._secret_redactor,
                    )
                )
                return
            from cayu.sessions._fork_history import fork_execution_request

            stream = self._run_private(
                await fork_execution_request(
                    self.session_store, request, creation_receipt, session
                ),
                expected_execution_profile=expected_profile,
                participant_execution_key=execution.execution_key,
                participant_session_instance_id=execution.session_instance_id,
                participant_run_configuration_json=binding.run_configuration_json,
                participant_context=context,
                participant_permit_operation=operation.caller_key,
                participant_permit_commitment=permit_commitment,
                execution_to_wait=execution_to_wait,
                producer_output=producer_output,
            )
            async with self._participant_session_execution_lock_guard:
                lock, users = self._participant_session_execution_locks.get(
                    session.id, (asyncio.Lock(), 0)
                )
                self._participant_session_execution_locks[session.id] = (lock, users + 1)

        async def guarded_events() -> AsyncGenerator[Event, None]:
            # Serialize only this session's delegated stream. Two identical
            # callers may both pass the read-only preflight, but only one may
            # consume the pending root-session activation. Unrelated sessions
            # must not be blocked by a slow provider or tool stream.
            lock = self._participant_session_execution_locks[session.id][0]
            try:
                async with lock, _close_delegated_event_stream(stream) as owned_stream:
                    async for event in owned_stream:
                        yield await self._project_emitted_event_for_public_api(event)
                await self._participant_coordinator._store_result(
                    self._participant_coordinator._ready()[0]._settle_permit(
                        initialized,
                        permit,
                        reader=_ParticipantExecutionSettlementReader(
                            self, permit, permit_commitment
                        ),
                        redactor=self._secret_redactor,
                    )
                )
            except (
                PermissionError,
                LookupError,
                ValueError,
                SessionStatusConflict,
                CollaborationConflict,
            ):
                # Only a typed pre-admission rejection proves that no external
                # effect could have started. Cancellation, timeout, provider
                # failure and stream abandonment retain the pending permit for
                # exact later reconciliation.
                with suppress(Exception):
                    await self._participant_coordinator._store_result(
                        self._participant_coordinator._ready()[0]._exclude_permit(
                            initialized,
                            permit,
                            reader=_ParticipantExecutionSettlementReader(
                                self, permit, permit_commitment
                            ),
                            redactor=self._secret_redactor,
                        )
                    )
                raise
            except Exception:
                # A non-cancellation failure may have been durably recorded by
                # the receiving session store before its acknowledgement was
                # lost.  Reconcile that terminal evidence, but leave a pending
                # permit fenced when the reader cannot prove quiescence.
                with suppress(Exception):
                    await self._participant_coordinator._store_result(
                        self._participant_coordinator._ready()[0]._settle_permit(
                            initialized,
                            permit,
                            reader=_ParticipantExecutionSettlementReader(
                                self, permit, permit_commitment
                            ),
                            redactor=self._secret_redactor,
                        )
                    )
                raise
            finally:
                async with self._participant_session_execution_lock_guard:
                    current = self._participant_session_execution_locks.get(session.id)
                    if current is not None and current[0] is lock:
                        remaining = current[1] - 1
                        if remaining:
                            self._participant_session_execution_locks[session.id] = (
                                lock,
                                remaining,
                            )
                        else:
                            del self._participant_session_execution_locks[session.id]

        async with _close_delegated_event_stream(guarded_events()) as owned_stream:
            async for event in owned_stream:
                yield event

    @_tracked_entrance
    async def configure_participant(
        self, request: ParticipantConfigure, *, context: CollaborationAccessContext
    ) -> ParticipantReceipt:
        async with self._participant_session_authority_lock:
            return await self._participant_coordinator.mutate(
                ParticipantConfigure, request, context=context
            )

    @_tracked_entrance
    async def change_participant_alias(
        self, request: ParticipantAliasChange, *, context: CollaborationAccessContext
    ) -> ParticipantReceipt:
        return await self._participant_coordinator.mutate(
            ParticipantAliasChange, request, context=context
        )

    @_tracked_entrance
    async def inspect_participant(
        self, participant: ParticipantRef, *, context: CollaborationAccessContext
    ) -> ParticipantInspection:
        return await self._participant_coordinator.inspect(participant, context=context)

    @_tracked_entrance
    async def resolve_participant_alias(
        self, alias: str, *, context: CollaborationAccessContext
    ) -> ParticipantAlias | None:
        return await self._participant_coordinator.resolve_alias(alias, context=context)

    @_tracked_entrance
    async def discover_participants(
        self,
        *,
        context: CollaborationAccessContext,
        cursor: ParticipantCursor | None = None,
        limit: int = 32,
    ) -> ParticipantPage:
        return await self._participant_coordinator.discover(
            context=context, cursor=cursor, limit=limit
        )

    @_tracked_entrance
    async def list_participant_events(
        self,
        *,
        context: CollaborationAccessContext,
        cursor: ParticipantEventCursor | None = None,
        limit: int = 32,
    ) -> ParticipantEventPage:
        return await self._participant_coordinator.events(
            context=context, cursor=cursor, limit=limit
        )

    @_tracked_entrance
    async def lookup_participant_operation(
        self, expected: ExpectedOperation[ParticipantIntent], *, context: CollaborationAccessContext
    ) -> ExactLookup[ParticipantReceipt]:
        return await self._participant_coordinator.lookup(expected, context=context)

    @property
    def context_view_extensions(self) -> tuple[ContextViewExtensionRegistration, ...]:
        """Return detached application registrations for historical projections."""

        return tuple(self._context_view_extensions)

    def project_context_view_extensions(self, source: ContextViewProjectionSource):
        """Return the all-or-nothing detached extension projection for a view."""

        return project_context_view_extensions(self._context_view_extensions, source)

    @_tracked_entrance
    async def publish_completed_context_view(
        self,
        request: ContextViewPublicationRequest,
        *,
        participant: ParticipantRef,
        context: CollaborationAccessContext,
        resource_owner: LocalArtifactResourceOwner | None = None,
    ) -> ContextViewManifest:
        """Publish an immutable view from authoritative completed-turn evidence."""

        operation = context_views.publish_completed_context_view(
            request,
            participant=participant,
            context=context,
            resource_owner=resource_owner,
            session_store=self.session_store,
            participants=self._participant_coordinator,
            resolve_session=self._resolve_public_session_authority,
            redactor=self._secret_redactor,
            extensions=self._context_view_extensions,
            project_extensions=self.project_context_view_extensions,
            get_registered_environment=self._get_registered_environment_for_session,
            get_registered_agent=self._get_registered_agent,
            process_identity=self._execution_profile_process_identity,
        )
        del request, participant, context, resource_owner
        return await operation

    @_tracked_entrance
    async def transition_context_view_ownership(
        self,
        request: ContextViewOwnershipRequest,
        *,
        participant: ParticipantRef,
        destination_participant: ParticipantRef | None = None,
        context: CollaborationAccessContext,
    ):
        """Apply one authenticated, replay-safe context-view ownership transition."""

        operation = context_views.transition_context_view_ownership(
            request,
            participant=participant,
            destination_participant=destination_participant,
            context=context,
            session_store=self.session_store,
            participants=self._participant_coordinator,
        )
        del request, participant, destination_participant, context
        return await operation

    @_tracked_entrance
    async def select_context_view(
        self,
        request: ContextViewSelectionRequest,
        *,
        participant: ParticipantRef,
        context: CollaborationAccessContext,
    ):
        operation = context_views.select_context_view(
            request,
            participant=participant,
            context=context,
            session_store=self.session_store,
            participants=self._participant_coordinator,
            resolve_session=self._resolve_public_session_authority,
        )
        del request, participant, context
        return await operation

    @_tracked_entrance
    async def read_context_view(
        self,
        view_id: str,
        *,
        source_session_id: str,
        participant: ParticipantRef,
        context: CollaborationAccessContext,
    ) -> ContextViewReadback:
        operation = context_views.read_context_view(
            view_id,
            source_session_id=source_session_id,
            participant=participant,
            context=context,
            session_store=self.session_store,
            participants=self._participant_coordinator,
            resolve_session=self._resolve_public_session_authority,
        )
        del view_id, source_session_id, participant, context
        return await operation

    @_tracked_entrance
    async def read_context_view_lifecycle_events(
        self,
        view_id: str,
        *,
        source_session_id: str,
        participant: ParticipantRef,
        context: CollaborationAccessContext,
        limit: int = 256,
    ):
        operation = context_views.read_context_view_lifecycle_events(
            view_id,
            source_session_id=source_session_id,
            participant=participant,
            context=context,
            limit=limit,
            session_store=self.session_store,
            participants=self._participant_coordinator,
            resolve_session=self._resolve_public_session_authority,
        )
        del view_id, source_session_id, participant, context, limit
        return await operation

    @property
    def budget_policy(self) -> BudgetPolicy | None:
        """Return a defensive copy of the app-owned budget policy."""

        return copy_budget_policy(self._budget_policy)

    @_tracked_entrance
    async def resolve_budget_binding(self, *, request: object) -> BudgetBinding:
        """Resolve a trusted common-root binding for a bound operation.

        Public request values are never treated as authority. Applications
        must register a receiver that resolves and authenticates the binding.
        """

        receiver = self.budget_binding_receiver
        if receiver is None:
            raise RuntimeError("No trusted common-root budget binding receiver is configured.")
        resolver = getattr(receiver, "register", None) or getattr(
            receiver, "resolve_budget_binding", None
        )
        if resolver is None:
            raise RuntimeError("No trusted common-root budget binding receiver is configured.")
        binding = await resolver(request=request)
        if type(binding) is not BudgetBinding:
            raise TypeError("Budget binding receivers must return BudgetBinding instances.")
        return copy_budget_binding(binding)

    @budget_policy.setter
    def budget_policy(self, value: BudgetPolicy | None) -> None:
        """Install a complete, validated app budget-policy replacement."""

        copied = copy_budget_policy(value)
        self._budget_policy = self._managed_budget(copied)

    def redact_json(self, value: Any) -> Any:
        """Return a JSON-compatible value with configured secret values redacted."""
        return self._secret_redactor.redact_json(value)

    @property
    def redacts_secrets(self) -> bool:
        """Whether any configured secret value is redacted from what the app returns."""
        return self._secret_redactor.has_values

    def redact_uppercase_text(self, value: str) -> str:
        """Redact text after the same uppercase normalization used by authorities."""

        return self._secret_redactor.redact_uppercase_text(value)

    @_tracked_entrance
    async def inspect_session_closure(
        self,
        session_id: str,
        *,
        policy: SessionClosurePolicy | None = None,
    ):
        """Inspect all explicitly configured Cayu-owned closure stores."""

        manifest = await self._environment_registry.session_closure.inspect(
            session_id, policy=policy
        )
        return project_closure_manifest(
            manifest,
            redactor=self._secret_redactor,
            project_session_id=self.project_session_id_for_exposure,
        )

    @_tracked_entrance
    async def erase_session_closure(
        self,
        session_id: str,
        *,
        policy: SessionClosurePolicy | None = None,
        expected_plan_id: str | None = None,
    ) -> SessionClosureReport:
        """Perform a bounded, dependent-first session closure."""

        report = await self._environment_registry.session_closure.erase(
            session_id,
            policy=policy,
            expected_plan_id=expected_plan_id,
        )
        return project_closure_report(
            report,
            redactor=self._secret_redactor,
            project_session_id=self.project_session_id_for_exposure,
        )

    @_tracked_entrance
    async def release_session_closure(
        self, session_id: str, *, policy: SessionClosurePolicy | None = None
    ) -> bool:
        """Give up a stopped deletion that erased no descendant; ``docs/runtime-contracts.md``."""
        return await self._environment_registry.session_closure.release(session_id, policy=policy)

    async def _stop_parked_waits(self, session_id: str) -> None:
        """Stop what an interrupted session waits on: its sleep, or a task's external wait."""
        await _session_wakes._cancel_session_wake(self, session_id)
        await _external_wait_tasks.stop_parked_external_wait(self, session_id)

    @_tracked_entrance
    async def delete_session(
        self,
        session_id: str,
        *,
        finished_only: bool = True,
        child_policy: SessionClosureChildPolicy = SessionClosureChildPolicy.REJECT,
    ) -> SessionClosureReport | None:
        """Delete a session through dependent-first closure.

        By default only completed or failed sessions qualify. Running sessions or
        incomplete cleanup raise ValueError. Missing sessions return None.
        With an egress adoption handler, each call first retries a failed cleanup of the
        sessions it would delete once, and discards their parked sandboxes. If a discard
        fails, nothing is erased, but the deletion keeps its claim: repeat the same call
        to finish it, or give it up with ``release_session_closure``.
        A session with child sessions is refused unless ``child_policy`` says what
        the closure does with them (``RECURSIVE`` deletes them first, under the
        closure's own bounds and checks).
        Deleting a session asleep in ``sleep_until`` cancels its wake task; one
        whose owning task still runs is refused until that task is cancelled, as is
        one that waits on an external event inside a running task.
        See ``cayu guide anatomy#process-scoped-application-graph``.
        """
        await _session_wakes._require_deletable(self, session_id)
        await _external_wait_tasks.require_deletable(self, session_id)
        wake_id = await _session_wakes._open_wake_id(self, session_id)
        report = await delete_app_session(
            self, session_id, finished_only=finished_only, child_policy=child_policy
        )
        if wake_id is not None and await self.session_store.load(session_id) is None:
            await _session_wakes._cancel_session_wake_attempts(self, wake_id)
        return report

    @_tracked_entrance
    async def _delete_finished_session_set(self, session_ids: Sequence[str]) -> tuple[str, ...]:
        """Delete finished sessions' trees as one set; the roots it deleted.

        Each root it leaves is still for ``delete_session``; see
        ``cayu.sessions.bulk_deletion``.
        """

        return await delete_finished_app_session_set(self, session_ids)

    @_tracked_entrance
    async def session_descendant_ids(self, session_id: str) -> tuple[str, ...] | None:
        """The sessions below ``session_id``, parents before children, as the closure of
        ``delete_session(..., child_policy=RECURSIVE)`` would take them.

        The enumeration is bounded by the closure's default limits. ``None`` means the
        closure can't prove the whole set (a store without lineage, or past its bounds);
        never read that as an empty tree.
        """

        return await self._environment_registry.session_closure.descendant_ids(
            session_id,
            policy=SessionClosurePolicy(child_policy=SessionClosureChildPolicy.RECURSIVE),
        )

    @_tracked_entrance
    async def validate_session_closure(
        self,
        session_id: str,
        *,
        policy: SessionClosurePolicy | None = None,
    ):
        """Validate closure admission before any external cleanup begins."""
        manifest = await self._environment_registry.session_closure.validate(
            session_id, policy=policy
        )
        return project_closure_manifest(
            manifest,
            redactor=self._secret_redactor,
            project_session_id=self.project_session_id_for_exposure,
        )

    @_tracked_entrance
    async def export_session_closure(
        self,
        session_id: str,
        *,
        policy: SessionClosurePolicy | None = None,
        allow_partial: bool = False,
    ) -> SessionClosureExport:
        """Export bounded closure records, requiring opt-in for incomplete diagnostics."""

        return await export_app_session_closure(
            self, session_id, policy=policy, allow_partial=allow_partial
        )

    def stream_redacted_bytes(
        self,
        *,
        max_retained_bytes: int | None = None,
    ) -> SecretRedactionStream:
        """Create a chunk-safe redaction stream for application exposure boundaries."""

        return self._secret_redactor.stream_bytes(
            max_retained_bytes=max_retained_bytes,
        )

    def redact_utf8_head(
        self,
        value: bytes,
        *,
        max_bytes: int,
        source_complete: bool,
    ) -> tuple[str, bool]:
        """Project a bounded UTF-8 prefix through the application secret registry."""

        return self._secret_redactor.redact_utf8_head(
            value,
            max_bytes=max_bytes,
            source_complete=source_complete,
        )

    def project_event_record_for_exposure(self, record: EventRecord) -> EventRecord:
        """Project a caller-supplied record without granting persisted authority."""

        if type(record) is not EventRecord:
            raise TypeError("record must be an EventRecord.")
        return EventRecord(
            sequence=record.sequence,
            event=project_runtime_event(
                record.event,
                sequence=record.sequence,
                redactor=self._secret_redactor,
                public_authority_alias_codec=self._public_authority_alias_codec,
            ),
        )

    def _project_persisted_event_record_for_exposure(
        self,
        record: EventRecord,
    ) -> EventRecord:
        """Project a record obtained internally from the durable session store."""

        if type(record) is not EventRecord:
            raise TypeError("record must be an EventRecord.")
        return EventRecord(
            sequence=record.sequence,
            event=project_persisted_runtime_event(
                record.event,
                sequence=record.sequence,
                redactor=self._secret_redactor,
                public_authority_alias_codec=self._public_authority_alias_codec,
            ),
        )

    def _project_persisted_event_head_for_exposure(self, row: TraceEvent) -> dict[str, Any]:
        """Project a stored event's head as ``_project_persisted_event_record_for_exposure``
        projects its envelope, adding the stored payload's size."""

        from cayu.runtime._event_projection import project_persisted_event_head

        return {
            **project_persisted_event_head(
                row.event,
                sequence=row.sequence,
                redactor=self._secret_redactor,
                public_authority_alias_codec=self._public_authority_alias_codec,
            ),
            "payload_bytes": row.payload_bytes,
        }

    async def _project_emitted_event_for_public_api(self, event: Event) -> Event:
        """Project one emitted private event at the public application boundary."""

        sequence = event_durable_sequence(event)
        if sequence is None:
            records = await self.session_store.query_events(
                EventQuery(session_id=event.session_id, event_id=event.id, limit=2)
            )
            if len(records) != 1:
                raise RuntimeError(
                    "Runtime event has no unique durable record for public projection."
                )
            sequence = records[0].sequence
            event = records[0].event
        projected = project_persisted_runtime_event(
            event,
            sequence=sequence,
            redactor=self._secret_redactor,
            public_authority_alias_codec=self._public_authority_alias_codec,
        )
        return event_with_durable_sequence(projected, sequence)

    async def _project_incomplete_recovery_result_for_public_api(
        self,
        result: IncompleteSessionRecoveryResult,
    ) -> IncompleteSessionRecoveryResult:
        """Project recovery events and their actionable pending identifiers together."""

        projected_events = tuple(
            [await self._project_emitted_event_for_public_api(event) for event in result.events]
        )
        updates: dict[str, Any] = {
            "events": projected_events,
            "session_id": self.project_session_id_for_exposure(result.session_id),
            "pending_subagent_session_ids": tuple(
                self.project_session_id_for_exposure(child_id)
                for child_id in result.pending_subagent_session_ids
            ),
        }
        unavailable_linkage: list[str] = []
        for result_field, event_field in (
            ("pending_approval_id", "approval_id"),
            ("pending_user_input_id", "input_id"),
        ):
            private_value = getattr(result, result_field)
            if private_value is None:
                continue
            aliases = [
                public_event_linkage_id(sequence, event_field)
                for private_event, public_event in zip(
                    result.events,
                    projected_events,
                    strict=True,
                )
                if private_event_linkage_value(
                    private_event,
                    field_name=event_field,
                )
                == private_value
                and (sequence := event_durable_sequence(public_event)) is not None
            ]
            if not aliases:
                try:
                    records = await self.session_store.query_events(
                        EventQuery(
                            session_id=result.session_id,
                            order_by=EventOrder.SEQUENCE_DESC,
                            limit=5000,
                        )
                    )
                except Exception:
                    records = []
                aliases = [
                    public_event_linkage_id(record.sequence, event_field)
                    for record in reversed(records)
                    if private_event_linkage_value(
                        record.event,
                        field_name=event_field,
                    )
                    == private_value
                ]
            if not aliases:
                # Recovery has already committed before this public projection
                # boundary. A bounded legacy-history lookup may not locate an old
                # linkage record, but that must not turn the committed recovery
                # into a reported failure or expose the private action ID. Return
                # a safe non-actionable representation and an explicit diagnostic
                # in the result message instead.
                updates[result_field] = None
                unavailable_linkage.append(result_field)
                continue
            updates[result_field] = aliases[-1]
        if unavailable_linkage:
            fields = ", ".join(unavailable_linkage)
            updates["message"] = (
                f"{result.message} Public linkage unavailable for: {fields}; "
                "inspect pending session actions before continuing."
            )
        return result.model_copy(update=updates, deep=True)

    def project_session_id_for_exposure(self, value: str) -> str:
        """Project private session authority to one stable public identifier."""

        value = require_clean_nonblank(value, "session_id")
        if self._secret_redactor.redact_text(value) == value:
            return value
        return public_event_envelope_alias(
            value,
            field_name="session_id",
            codec=self._require_public_authority_alias_codec(),
        )

    def project_causal_budget_id_for_exposure(
        self,
        value: str,
        *,
        session_ids: Iterable[str],
    ) -> str:
        """Project session authority or redact an opaque causal-budget label."""

        value = require_clean_nonblank(value, "causal_budget_id")
        if any(
            require_clean_nonblank(session_id, "session_id") == value for session_id in session_ids
        ):
            return self.project_session_id_for_exposure(value)
        return self._secret_redactor.redact_text(value)

    async def _project_fork_source_authority_for_exposure(
        self,
        *,
        source_session_id: str,
        causal_budget_id: str,
    ) -> tuple[str, str]:
        """Durably project exact source authority before public exposure."""

        source_session_id = require_clean_nonblank(source_session_id, "source_session_id")
        causal_budget_id = require_clean_nonblank(causal_budget_id, "causal_budget_id")
        public_source_session_id = self.project_session_id_for_exposure(source_session_id)
        if public_source_session_id != source_session_id:
            await self.session_store.register_public_authority_alias(
                public_source_session_id,
                field_name="session_id",
                private_value=source_session_id,
            )
        if causal_budget_id == source_session_id:
            return public_source_session_id, public_source_session_id
        if self._secret_redactor.redact_text(causal_budget_id) == causal_budget_id:
            return public_source_session_id, causal_budget_id
        public_causal_budget_id = self._require_public_authority_alias_codec().encode(
            causal_budget_id,
            field_name="causal_budget_id",
        )
        await self.session_store.register_public_authority_alias(
            public_causal_budget_id,
            field_name="causal_budget_id",
            private_value=causal_budget_id,
        )
        return public_source_session_id, public_causal_budget_id

    def project_interaction_id_for_exposure(
        self,
        value: str,
        *,
        session_id: str,
    ) -> str:
        """Project private interaction authority to one stable public identifier."""

        value = require_clean_nonblank(value, "interaction_id")
        if self._secret_redactor.redact_text(value) == value:
            return value
        return public_event_envelope_alias(
            value,
            field_name="interaction_id",
            codec=self._require_public_authority_alias_codec(),
            session_id=require_clean_nonblank(session_id, "session_id"),
        )

    def _require_public_authority_alias_codec(self) -> PublicAuthorityAliasCodec:
        codec = self._public_authority_alias_codec
        if codec is None:
            raise RuntimeError(
                "Secret-bearing public authority requires a configured alias keyring."
            )
        return codec

    async def _resolve_public_action_linkage(
        self,
        *,
        session_id: str,
        value: str,
        field_name: str,
    ) -> str:
        """Resolve one public event alias back to private durable authority.

        The alias selects a record and schema field only. The durable event,
        rather than the caller-provided alias, remains the authority used by
        approval, input, and recovery operations.
        """

        if not value.startswith(PUBLIC_EVENT_ID_PREFIX):
            return value
        try:
            pending = await self.session_store.query_pending_actions(
                PendingActionQuery(session_id=session_id, limit=200)
            )
        except PendingActionResultTooLarge as exc:
            raise ValueError(
                f"{field_name} cannot be disambiguated from legacy private "
                "authority because the pending-action evidence is too large."
            ) from exc
        action_field_name = (
            "round_id" if field_name in {"round_id", "tool_round_id"} else field_name
        )
        raw_match = any(
            getattr(action, action_field_name, None) == value for action in pending.actions
        )
        sequence = public_event_linkage_sequence(value, field_name=field_name)
        if sequence is None:
            if raw_match:
                return value
            raise ValueError(f"Public {field_name} alias is malformed or field-mismatched.")
        records = await self.session_store.query_events(
            EventQuery(
                session_id=session_id,
                after_sequence=sequence - 1,
                limit=1,
            )
        )
        if (
            not records
            or records[0].sequence != sequence
            or records[0].event.session_id != session_id
        ):
            raise ValueError(f"Public {field_name} alias was not found in the requested session.")
        private_value = private_event_linkage_value(
            records[0].event,
            field_name=field_name,
        )
        if private_value is None:
            raise ValueError(f"Public {field_name} alias has no private durable authority.")
        if raw_match and private_value != value:
            raise ValueError(
                f"{field_name} is ambiguous between legacy private authority "
                "and a public event alias."
            )
        return private_value

    async def _resolve_public_session_id(self, value: str) -> str:
        """Resolve a stable public session alias to private store authority."""

        private_value, _store_resolved_value = await self._resolve_public_session_authority(value)
        return private_value

    async def _resolve_fork_source_causal_budget_authority(
        self,
        value: str,
        *,
        source_session_id: str,
    ) -> tuple[str, str | None]:
        """Resolve an exact public budget identity against its private fork source."""

        value = require_clean_nonblank(value, "expected_source.causal_budget_id")
        source_session_id = require_clean_nonblank(source_session_id, "source_session_id")
        source = await self.session_store.load(source_session_id)
        if source is None:
            parsed = parse_public_authority_alias(value)
            private_value: str | None = None
            if parsed is not None and parsed.field_name == "causal_budget_id":
                private_value = await self.session_store.resolve_public_authority_alias(
                    value,
                    field_name="causal_budget_id",
                )
            elif parsed is not None and parsed.field_name == "session_id":
                resolved_session_id = await self.session_store.resolve_public_authority_alias(
                    value,
                    field_name="session_id",
                )
                if resolved_session_id == source_session_id:
                    private_value = resolved_session_id
            return (value, None) if private_value is None else (private_value, private_value)
        if value == source.causal_budget_id:
            return value, None

        codec = self._public_authority_alias_codec
        parsed = parse_public_authority_alias(value)
        matched = bool(
            codec is not None
            and parsed is not None
            and (
                (
                    parsed.field_name == "causal_budget_id"
                    and codec.matches(
                        value,
                        source.causal_budget_id,
                        field_name="causal_budget_id",
                    )
                )
                or (
                    source.causal_budget_id == source.id
                    and parsed.field_name == "session_id"
                    and codec.matches(
                        value,
                        source.causal_budget_id,
                        field_name="session_id",
                    )
                )
            )
        )
        private_value = source.causal_budget_id if matched else value
        store_resolved_value = source.causal_budget_id if matched else None
        del source
        return private_value, store_resolved_value

    async def _resolve_public_causal_budget_id(self, value: str) -> str:
        """Disambiguate raw causal-budget authority from a public session alias."""

        return await self._resolve_public_session_backed_filter(
            value,
            field_name="causal_budget_id",
        )

    async def _resolve_public_parent_session_id(self, value: str) -> str:
        """Disambiguate raw parent authority from a public session alias."""

        return await self._resolve_public_session_backed_filter(
            value,
            field_name="parent_session_id",
        )

    async def _resolve_public_session_backed_filter(
        self,
        value: str,
        *,
        field_name: str,
    ) -> str:
        """Resolve a public session alias while preserving matching legacy linkage."""

        if field_name not in {"causal_budget_id", "parent_session_id"}:
            raise ValueError("Unsupported session-backed authority filter.")
        value = require_clean_nonblank(value, field_name)
        parsed = parse_public_authority_alias(value)
        if parsed is None or parsed.field_name != "session_id":
            return value

        query = (
            SessionQuery(causal_budget_id=value, limit=1)
            if field_name == "causal_budget_id"
            else SessionQuery(parent_session_id=value, limit=1)
        )
        raw_match = bool((await self.session_store.list_sessions(query)).sessions)
        private_value = await self.session_store.resolve_public_authority_alias(
            value,
            field_name="session_id",
        )
        if private_value is None:
            if raw_match:
                return value
            raise ValueError(f"Public {field_name} alias was not found.")
        if raw_match and private_value != value:
            raise ValueError(
                f"{field_name} is ambiguous between legacy private authority "
                "and a public session alias."
            )
        return value if raw_match else private_value

    async def _resolve_public_session_authority(
        self,
        value: str,
    ) -> tuple[str, str | None]:
        """Return private authority plus positive store-resolution evidence."""

        if not public_authority_alias_is_reserved(value):
            return value, None
        raw_session = await self.session_store.load(value)
        parsed = parse_public_authority_alias(value)
        if parsed is None or parsed.field_name != "session_id":
            if raw_session is not None:
                return value, value
            raise ValueError("Public session_id alias is malformed or field-mismatched.")
        private_value = await self.session_store.resolve_public_authority_alias(
            value,
            field_name="session_id",
        )
        if private_value is None:
            if raw_session is not None:
                return value, value
            raise PublicSessionAliasNotFound("Public session_id alias was not found.")
        if raw_session is not None and private_value != value:
            raise ValueError(
                "session_id is ambiguous between legacy private authority and a public event alias."
            )
        return private_value, private_value

    async def _resolve_public_interaction_id(
        self,
        *,
        session_id: str,
        value: str,
    ) -> str:
        """Resolve a stable interaction alias inside one private session."""

        if not public_authority_alias_is_reserved(value):
            return value
        raw_value_exists = await self.session_store.public_authority_private_value_exists(
            value,
            field_name="interaction_id",
            scope_session_id=session_id,
        )
        parsed = parse_public_authority_alias(value)
        if parsed is None or parsed.field_name != "interaction_id":
            if raw_value_exists:
                return value
            raise ValueError("Public interaction_id alias is malformed or field-mismatched.")
        private_value = await self.session_store.resolve_public_authority_alias(
            value,
            field_name="interaction_id",
            scope_session_id=session_id,
        )
        if private_value is None:
            if raw_value_exists:
                return value
            raise ValueError("Public interaction_id alias was not found in the requested session.")
        if raw_value_exists and private_value != value:
            raise ValueError(
                "interaction_id is ambiguous between legacy private authority "
                "and a public event alias."
            )
        return private_value

    def redact_exception_diagnostic(
        self,
        error: BaseException,
        *,
        empty_message: str,
        nonportable_message: str,
    ) -> ExceptionDiagnostic:
        """Snapshot a dispatch diagnostic with workload secrets removed before bounding."""

        return exception_diagnostic(
            error,
            empty_message=empty_message,
            nonportable_message=nonportable_message,
            redactor=self._secret_redactor,
        )

    def redact_dispatch_request(self, request: DispatchRequest) -> DispatchRequest:
        """Return a durable dispatch request scrubbed with this app's redactor."""

        return redact_dispatch_request(request, redactor=self._secret_redactor)

    def _pending_tool_approval_from_checkpoint(
        self,
        checkpoint: dict[str, Any] | None,
        *,
        consume_on_rejection: bool = False,
    ) -> PendingToolApproval | None:
        """Parse trusted approval state through this app's secret boundary."""

        return pending_approval_reader.pending_approval_from_checkpoint(
            checkpoint,
            redactor=self._secret_redactor,
            consume_on_rejection=consume_on_rejection,
        )

    def describe(self, *, project_root: str | Path | None = None) -> AppManifest:
        """Return this application's deterministic public manifest.

        Description is structural only: it never invokes providers, tools,
        environment factories, stores, workers, watchers, or recovery paths.
        """

        return describe_app(self, project_root=project_root)

    @property
    def lifecycle_state(self) -> ApplicationLifecycleState:
        """``open``, ``closing`` once sealed, or ``closed`` after a settled shutdown."""

        return self._shutdown.state

    @property
    def shutdown_outcome(self) -> ApplicationShutdownOutcome | None:
        """The outcome of the most recent shutdown attempt, if any."""

        return self._shutdown.outcome

    def seal_admissions(self) -> None:
        """Refuse new runs, recoveries, dispatches and other execution entrances.

        Idempotent and never reopened. Operations already admitted keep running,
        as do reads, inspections, cleanup and the drains. ``aclose`` seals first.
        """

        self._admission.seal()

    async def aclose(
        self, *, timeout_s: float = DEFAULT_APPLICATION_SHUTDOWN_TIMEOUT_SECONDS
    ) -> ApplicationShutdownOutcome:
        """Seal admissions and drain every subsystem under one shared deadline.

        Returns the outcome; it never raises merely because work is unfinished.
        A settled outcome is final. After an incomplete or failed outcome a later
        call runs another attempt. Caller-supplied stores and providers stay open;
        only ``owned_resources`` are closed, and only once everything settled. Knowledge
        checks the app created stop taking work then (``KnowledgeChecks.close``); a
        registry passed in stays open.
        """

        outcome = await self._shutdown.aclose(timeout_s=timeout_s)
        if outcome.settled and self._owns_knowledge_checks:
            self._knowledge_checks.close()
        return outcome

    async def __aenter__(self) -> Self:
        if self.lifecycle_state != "open":
            raise RuntimeError("A closing or closed CayuApp cannot be entered again.")
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        outcome = await self.aclose()
        if not outcome.settled:
            logger.warning("CayuApp %s; see app.shutdown_outcome.", outcome.summary())

    @_tracked_entrance
    async def _run_worker_step(
        self, step: Callable[[], Awaitable[_WorkerStepResult]]
    ) -> _WorkerStepResult:
        """Run one step of a Cayu worker loop so shutdown waits for it to finish."""

        return await step()

    def _shutdown_stages(self) -> tuple[ShutdownStage, ...]:
        # Most steps drain through the app's public drain, looked up on the
        # instance so it stays individually replaceable; a few steps also seal
        # internal owners that have no public seal, and the provider
        # reconciliation, session operation and MCP steps use internal owners.
        async def background_interruptions(budget: float) -> bool:
            # Sealed only now: admitted operations that just finished may still
            # have started cascades and deliveries, which this step drains.
            self._background_interruption_coordinator.seal()
            self._foreground_child_delivery_owner.seal()
            return await self.drain_background_interruptions(timeout_s=budget)

        async def provider_operation_cancellations(budget: float) -> bool:
            # The drain seals, and only after interruptions settled: an
            # interrupted provider operation still needs a cancellation owner.
            loop = asyncio.get_running_loop()
            deadline = loop.time() + budget
            drained = await self.drain_provider_operation_cancellations(timeout_s=budget)
            if self._admission.in_flight:
                # A running operation may still hold a claim its heartbeat renews.
                return False
            # With nothing in flight, a surviving heartbeat is orphaned: stop it
            # and wait for it and its renewal writes before stores close.
            claims_settled = (
                await self._model_step_executor.stop_and_wait_for_provider_cancellation_claims(
                    timeout_s=max(0.0, deadline - loop.time())
                )
            )
            return drained and claims_settled

        async def collaboration_requests(budget: float) -> bool:
            try:
                await self.drain_collaboration_requests(timeout_s=budget)
            except CollaborationUnavailable:
                return False
            return True

        async def session_exports(budget: float) -> bool:
            try:
                await self.drain_session_exports(timeout_s=budget)
            except CollaborationUnavailable:
                return False
            return True

        async def runtime_timing(_budget: float) -> None:
            await self.close_runtime_timing()

        async def cloud_workers(_budget: float) -> None:
            # The Cayu Cloud pollers hold no work; stop them before anything drains.
            await self.stop_managed_settings()
            await self.stop_model_slots()

        async def provider_reconciliations(budget: float) -> bool:
            # A hung provider start must not starve the independent cleanup
            # after it; one that finishes after the seal is reported as
            # unowned_cancellations.
            return await self._model_step_executor.drain_provider_reconciliations(
                timeout_s=budget * _PROVIDER_RECONCILIATION_BUDGET_SHARE
            )

        async def session_operations(budget: float) -> bool:
            compaction = self._session_compaction
            waits = await asyncio.gather(
                compaction.wait_for_session_operations(timeout_s=budget),
                self._automatic_compaction.drain_detached_writes(timeout_s=budget),
                wait_until_idle(self._detached_session_store_work, timeout_s=budget),
                return_exceptions=True,
            )
            # No await from here, so an interrupted wait consumes no failure.
            return combine_drain_results(
                [*waits, *collect_failures((compaction.raise_session_operation_failures,))]
            )

        async def browser_control(budget: float) -> bool:
            runtime = self._browser_control_runtime
            if runtime is None:
                return True
            host = runtime.host_drain
            if host is not None:
                # A server drains it first: report that drain once, waiting for
                # it if it still runs, instead of repeating it; a retry drains here.
                try:
                    await asyncio.wait_for(asyncio.shield(host), budget)
                except TimeoutError:
                    return False
                if runtime.host_drain is host:
                    runtime.host_drain = None
                return host.result()
            return await self.drain_browser_control(timeout_s=budget)

        return (
            # Floor-protected: hosts leave stopping the Cloud pollers to aclose(),
            # so it must run even when in-flight work used up the deadline.
            (ShutdownStepSpec("cloud_workers", cloud_workers, floor_protected=True),),
            # Like a server, which drains browser control before the application.
            (ShutdownStepSpec("browser_control", browser_control),),
            # A late provider start found here needs a cancellation owner, so
            # this runs before provider cancellation is sealed.
            (ShutdownStepSpec("provider_reconciliations", provider_reconciliations),),
            (
                ShutdownStepSpec(
                    "background_interruptions", background_interruptions, floor_protected=True
                ),
            ),
            (
                ShutdownStepSpec(
                    "recovery_cleanups",
                    lambda budget: self.drain_recovery_cleanups(timeout_s=budget),
                ),
            ),
            (
                ShutdownStepSpec(
                    "provider_operation_cancellations",
                    provider_operation_cancellations,
                    floor_protected=True,
                ),
            ),
            (
                ShutdownStepSpec(
                    "environment_cleanups",
                    lambda budget: self.drain_environment_cleanups(timeout_s=budget),
                ),
            ),
            (
                ShutdownStepSpec(
                    "idle_environment_resources",
                    lambda budget: self.close_idle_environment_resources(timeout_s=budget),
                ),
            ),
            (
                ShutdownStepSpec(
                    "knowledge_publications",
                    lambda budget: self.drain_knowledge_publications(timeout_s=budget),
                    seal=self.seal_knowledge_publications,
                ),
                ShutdownStepSpec(
                    "collaboration_requests",
                    collaboration_requests,
                    seal=self._request_coordinator.owners.seal,
                ),
                ShutdownStepSpec(
                    "session_exports",
                    session_exports,
                    seal=self._session_export_coordinator.owners.seal,
                ),
                ShutdownStepSpec(
                    "verified_completions",
                    lambda budget: self.drain_verified_completions(timeout_s=budget),
                ),
                ShutdownStepSpec(
                    "event_watchers",
                    lambda budget: self.drain_event_watchers(timeout_s=budget),
                ),
                ShutdownStepSpec("session_operations", session_operations),
                # Cancelling records nothing, so this runs even after the deadline is used
                # up: no recheck this app started may outlive it.
                ShutdownStepSpec(
                    "knowledge_rechecks",
                    self._knowledge_check_binding.rechecks.drain,
                    floor_protected=True,
                    seal=self._knowledge_check_binding.rechecks.seal,
                ),
                # Runs even after the deadline is used up: otherwise a host that
                # never retries would keep the caller's toolsets owned.
                ShutdownStepSpec("mcp_toolsets", self._release_mcp_toolsets, floor_protected=True),
            ),
            (ShutdownStepSpec("runtime_timing", runtime_timing, floor_protected=True),),
        )

    def _shutdown_late_work(self) -> dict[str, ApplicationShutdownStepReason]:
        late: dict[str, ApplicationShutdownStepReason] = {}
        if (
            self._background_interruption_coordinator.pending
            or self._foreground_child_delivery_owner.pending
        ):
            late["background_interruptions"] = "late_work"
        if (
            self.recovery_cleanup_status().active_tasks
            or self._session_control.execution_presence.releasing
            or any(not task.done() for task in self._detached_recovery_work())
        ):
            late["recovery_cleanups"] = "late_work"
        if self._knowledge_publication_scope.pending:
            late["knowledge_publications"] = "late_work"
        if self._request_coordinator.owners.outstanding():
            late["collaboration_requests"] = "late_work"
        if self._session_export_coordinator.owners.pending:
            late["session_exports"] = "late_work"
        if self._verified_completion.pending:
            late["verified_completions"] = "late_work"
        if self._event_watcher_supervisor.pending:
            late["event_watchers"] = "late_work"
        if self._knowledge_check_binding.rechecks.busy:
            late["knowledge_rechecks"] = "late_work"
        if self._agent_registry.mcp_refreshes_pending:
            late["mcp_toolsets"] = "late_work"
        if self._model_step_executor.provider_reconciliations_pending:
            late["provider_reconciliations"] = "late_work"
        if (
            self._session_compaction.session_operations_pending
            or self._automatic_compaction.detached_writes_pending
            or any(not task.done() for task in self._detached_session_store_work())
        ):
            late["session_operations"] = "late_work"
        if self._model_step_executor.provider_cancellation_claims_pending:
            late["provider_operation_cancellations"] = "late_work"
        if any(
            not task.done() for task in self._detached_environment_work()
        ) or retained_isolated_tool_cleanups_unresolved(self._admission):
            late["environment_cleanups"] = "late_work"
        if self._tool_round_executor.invocation.resources.process_stops_unconfirmed():
            late["environment_cleanups"] = "late_work"
        provider = self.provider_operation_cancellation_status()
        # A rejection after sealing is a provider operation left without a
        # cancellation owner; report each one in the attempt that saw it.
        rejections = provider.admission_rejections - self._reported_provider_admission_rejections
        self._reported_provider_admission_rejections = provider.admission_rejections
        if rejections:
            late["provider_operation_cancellations"] = "unowned_cancellations"
        elif provider.active_owners:
            late["provider_operation_cancellations"] = "late_work"
        return late

    async def drain_background_interruptions(self, *, timeout_s: float = 10.0) -> bool:
        results = await asyncio.gather(
            self._background_interruption_coordinator.drain(timeout_s=timeout_s),
            self._foreground_child_delivery_owner.drain(timeout_s=timeout_s),
            return_exceptions=True,
        )
        # Both drains always finish; report every failure instead of leaving one
        # sibling running unobserved behind the other's exception.
        failures = [result for result in results if isinstance(result, BaseException)]
        if len(failures) == 1:
            raise failures[0]
        if failures:
            raise BaseExceptionGroup("Background interruption drains failed.", failures)
        return all(results)

    def provider_operation_cancellation_status(
        self,
    ) -> ProviderOperationCancellationLifecycleSnapshot:
        """Return content-free process-local provider-cancellation ownership state."""

        return self._provider_operation_cancellation_lifecycle.snapshot()

    def seal_provider_operation_cancellations(self) -> None:
        """Reject new cancellation owners and request cancellation from active owners."""

        self._provider_operation_cancellation_lifecycle.seal()

    async def drain_provider_operation_cancellations(
        self,
        *,
        timeout_s: float = 10.0,
    ) -> bool:
        """Seal and boundedly drain every Runtime-owned provider cancellation.

        Also waits, without cancelling, for claim renewal writes that outlived
        their lease. It does not stop or wait for claim heartbeats, which an
        operation may still need; ``aclose()`` stops those once nothing runs.
        """

        if type(timeout_s) not in {int, float} or not isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be a finite positive number.")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        drained = await self._provider_operation_cancellation_lifecycle.drain(timeout_s=timeout_s)
        claims_settled = await self._model_step_executor.wait_for_provider_cancellation_renewals(
            timeout_s=max(0.0, deadline - loop.time())
        )
        return drained and claims_settled

    def recovery_cleanup_status(self) -> RecoveryCleanupSupervisorSnapshot:
        """Return content-free process-local cleanup supervision state."""

        return self._recovery_cleanup_supervisor.snapshot()

    def session_recovery_cleanup_status(
        self,
        *,
        session_id: str,
        session_instance_id: str,
        run_epoch: int,
    ) -> RecoveryCleanupSessionSnapshot:
        """Inspect exact local run cleanup; this does not authorize recovery or prove settlement."""
        return self._recovery_cleanup_supervisor.session_snapshot(
            session_id=session_id,
            session_instance_id=session_instance_id,
            run_epoch=run_epoch,
        )

    async def drain_session_recovery_cleanups(
        self,
        owner: RecoveryCleanupOwner,
        *,
        timeout_s: float = 10.0,
    ) -> bool:
        """Await only an observed local owner. New work and remote effects remain independent."""
        return await self._recovery_cleanup_supervisor.drain_session(owner, timeout_s=timeout_s)

    def tool_terminal_publication_status(self) -> ToolTerminalPublicationMetricsSnapshot:
        """Return content-free staged-terminal backlog and fairness measurements."""

        return self._tool_round_executor.invocation.terminals.metrics()

    async def drain_recovery_cleanups(self, *, timeout_s: float = 10.0) -> bool:
        """Wait boundedly for recovery cleanup, stopped execution-presence writes,
        recovery claim renewals that outlived their heartbeat, and artifact reads
        and tool-effect reconciliation lookups whose caller stopped waiting."""

        if type(timeout_s) not in {int, float} or not isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be a finite positive number.")
        deadline = asyncio.get_running_loop().time() + timeout_s
        recovered = await self._recovery_cleanup_supervisor.drain(timeout_s=timeout_s)
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            return False
        presence_released = await self._session_control.execution_presence.drain(
            timeout_s=remaining,
        )
        detached_settled = await wait_until_idle(
            self._detached_recovery_work,
            timeout_s=max(0.0, deadline - asyncio.get_running_loop().time()),
        )
        return recovered and presence_released and detached_settled

    async def drain_environment_cleanups(self, *, timeout_s: float = 10.0) -> bool:
        """Settle this process's retained cleanup without cancelling live mutations.

        Also waits for tool-result projections that outlived their timeout and
        artifact writes whose caller stopped waiting, which may still write into
        an environment's artifact store, for abandoned
        secret resolutions, which may still use its vault or credential proxy,
        and for isolated tool process cleanups, retrying failed ones once.
        So it does for interactive processes a tool left open and whose stop the
        runner hasn't confirmed: it returns False while one may still run.

        It retries each cleanup that failed once, then discards parked egress sandboxes.
        It returns False while a finalization still runs, or failed again and so kept its
        environment; a turn that still runs isn't counted.

        This is not a durable allocation census. After restart, use
        ``recover_incomplete_session`` (including for terminal sessions) to
        reconcile pending allocation intents before treating cleanup as closed.
        """

        if type(timeout_s) not in {int, float} or not isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be a finite positive number.")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + float(timeout_s)

        process_stops = self._tool_round_executor.invocation.resources
        process_stops.retry_unconfirmed_process_stops()
        # Hung detached work must not skip environment cleanup; it only has to
        # settle before owned resources close, which this result also gates.
        # Cleanup runs in this task so a caller's cancellation reaches it as is.
        detached_work = asyncio.create_task(
            wait_until_idle(self._detached_environment_work, timeout_s=float(timeout_s))
        )
        try:
            cleanup: bool | BaseException
            try:
                cleanup = await drain_application_environments(
                    self, timeout_s=float(timeout_s), deadline=deadline
                )
            except Exception as error:
                cleanup = error
            await asyncio.wait((detached_work,))
        finally:
            # The waiter only observes; stopping it cancels no work.
            detached_work.cancel()
        stopped = not process_stops.process_stops_unconfirmed()
        return combine_drain_results((cleanup, detached_work.result(), stopped))

    def _detached_session_store_work(self) -> set[asyncio.Future[Any]]:
        """Claim and lease writes that outlived the work that started them."""

        return {
            *self._session_control.stopped_handoff_heartbeats(),
            *abandoned_task_lease_operations(self._admission),
            *retained_local_execution_tasks(self._admission),
            *(self._early_wakes.pending() if self._early_wakes is not None else ()),
        }

    def _detached_recovery_work(self) -> set[asyncio.Future[Any]]:
        """Recovery work that outlived its caller, including observation reads."""

        return {
            *self._recovery_coordinator.detached_recovery_work(),
            *self._recovery_ownership.detached_recovery_work(),
            *self._workspace_observation_recovery.detached_recovery_work,
            *abandoned_workspace_observation_reads(self._admission),
        }

    def _detached_environment_work(self) -> set[asyncio.Future[Any]]:
        """Work using an environment's resources that outlived its caller."""

        return {
            *self._tool_round_executor.invocation.detached_environment_work(),
            *late_artifact_writes(self._admission),
        }

    async def close_idle_environment_resources(self, *, timeout_s: float = 10.0) -> bool:
        """Close factory-held idle resources, such as warm spares, at shutdown.

        ``drain_environment_cleanups`` only trims them, so an application may
        drain while idle and keep using its factories. Call this once the
        application stops serving; afterwards factories create no new idle
        resources and sessions that still run start cold. Application shutdown
        calls it after its environment drain. Returns whether every factory
        released cleanly within ``timeout_s``; a release still running then is
        not cancelled, and a later call waits for it.
        """

        if type(timeout_s) not in {int, float} or not isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be a finite positive number.")
        deadline = asyncio.get_running_loop().time() + float(timeout_s)
        return await release_idle_environment_resources(
            self._environment_registry,
            self._idle_resource_releases,
            close=True,
            deadline=deadline,
        )

    def seal_knowledge_publications(self) -> None:
        """Refuse this application's new knowledge publications before shutdown drains.

        Registered knowledge tools may be shared with other applications, so
        they stay open; close a tool with its own ``aclose`` when it is retired.
        """

        self._knowledge_publication_scope.seal()

    async def drain_knowledge_publications(self, *, timeout_s: float = 10.0) -> bool:
        """Seal, then wait for publications this application started through its tools."""

        return await self._knowledge_publication_scope.drain(timeout_s=timeout_s)

    @_tracked_entrance
    async def discard_parked_egress_allocations(
        self,
        session_id: str,
        *,
        timeout_s: float = 10.0,
    ) -> bool:
        """Discard parked external allocations before abandoning one session.

        Returns True only if this process has no sandbox of the session left that is
        parked or that could still be. A finalization that is about to park one finishes
        first, and one that failed, for example to copy files back, is tried once more.
        Returns False if the session's turn still runs, or if any of this outlasts
        ``timeout_s`` or fails again. A failed save is never given up: fix what it needs
        and call again.
        An environment that another application with the same handler keeps is only
        reported; that application's ``drain_environment_cleanups`` retries it.
        """

        return await discard_session_parked_egress(self, session_id, timeout_s=timeout_s)

    @_admitted_entrance
    async def resume_pending_interruption_cascades(
        self,
        *,
        interrupting_inactive_for_seconds: int | None = None,
    ) -> int:
        return await self._session_recovery.resume_pending_interruption_cascades(
            interrupting_inactive_for_seconds=interrupting_inactive_for_seconds,
            startup_preflight=self._recovery_plan_coordinator.startup_interruption_blockers,
        )

    @_tracked_entrance
    async def get_startup_recovery_status(self) -> StartupRecoveryResult:
        """Return the latest process-local sweep with safe exposed session identities."""
        result = self._session_recovery.get_startup_recovery_status()
        return result.model_copy(
            update={
                "blocked_sessions": tuple(
                    item.model_copy(
                        update={"session_id": self.project_session_id_for_exposure(item.session_id)}
                    )
                    for item in result.blocked_sessions
                )
            }
        )

    @_tracked_entrance
    async def interruption_cascade_status(self, session_id: str) -> str:
        session_id = await self._resolve_public_session_id(
            require_clean_nonblank(session_id, "session_id")
        )
        return await self._background_interruption_coordinator.cascade_status(session_id=session_id)

    @_tracked_entrance
    async def inspect_targeted_tool_grants(
        self,
        session_id: str,
        *,
        interaction_id: str | None = None,
        limit: int = TARGETED_TOOL_GRANT_INSPECTION_MAX_RECORDS,
    ) -> tuple[TargetedToolGrantInspection, ...]:
        """Return bounded grant state through authenticated public aliases."""

        if not self.session_store.supports_targeted_tool_grants:
            raise RuntimeError("The configured SessionStore does not support targeted grants.")
        private_session_id = await self._resolve_public_session_id(
            require_clean_nonblank(session_id, "session_id")
        )
        private_interaction_id = (
            None
            if interaction_id is None
            else await self._resolve_public_interaction_id(
                session_id=private_session_id,
                value=require_clean_nonblank(interaction_id, "interaction_id"),
            )
        )
        records = await self.session_store.list_targeted_tool_grants(
            private_session_id,
            interaction_id=private_interaction_id,
            limit=limit,
        )
        codec = self.session_store.public_authority_alias_codec
        if codec is None:
            raise RuntimeError("Targeted grant inspection requires public alias authority.")
        return tuple(targeted_tool_grant_inspection(record, codec) for record in records)

    @_tracked_entrance
    async def get_human_attention_state(
        self,
        reference: HumanAttentionReference,
    ) -> HumanAttentionObservation:
        """Read exact attention state; notification acknowledgement cannot resume work.

        SDK callers must independently authorize access to the referenced session.
        Unavailable reads or missing terminal evidence never imply resolution.
        """
        return await observe_human_attention(self._runtime_session_store, reference)

    @_tracked_entrance
    async def query_supervision_events(
        self,
        query: SupervisionEventQuery,
        *,
        include_content: bool = False,
    ) -> SupervisionEventPage:
        """Page settled approvals, answers, recoveries, interrupts and steering across sessions.

        This trusted SDK read is store-wide; use ``access(...).sessions`` for scoped reads.
        ``include_content`` adds runtime-published content and is available only here.
        """
        return await self._runtime_session_store.query_supervision_events(
            query, include_content=include_content
        )

    @_tracked_entrance
    async def inspect_tool_discovery_view(
        self,
        session_id: str,
        *,
        limit: int = TOOL_DISCOVERY_INSPECTION_MAX_GRANTS,
    ) -> ToolDiscoveryViewInspection:
        """Return the current bounded view without refs, schemas, or query evidence."""

        if type(limit) is not int or not 1 <= limit <= TOOL_DISCOVERY_INSPECTION_MAX_GRANTS:
            raise ValueError(
                f"limit must be an integer from 1 through {TOOL_DISCOVERY_INSPECTION_MAX_GRANTS}."
            )
        private_session_id = await self._resolve_public_session_id(
            require_clean_nonblank(session_id, "session_id")
        )
        session = await self.session_store.load(private_session_id)
        if session is None:
            raise KeyError("Session not found.")
        return await self._inspect_tool_discovery_view_for_session(session, limit=limit)

    async def _inspect_tool_discovery_view_for_session(
        self,
        session: Session,
        *,
        limit: int = TOOL_DISCOVERY_INSPECTION_MAX_GRANTS,
    ) -> ToolDiscoveryViewInspection:
        """Inspect a view fenced to one already-authorized session incarnation."""

        if type(limit) is not int or not 1 <= limit <= TOOL_DISCOVERY_INSPECTION_MAX_GRANTS:
            raise ValueError(
                f"limit must be an integer from 1 through {TOOL_DISCOVERY_INSPECTION_MAX_GRANTS}."
            )
        session = copy_session(session)
        registered_agent = self._agent_registry.registrations.get(session.agent_name)
        if registered_agent is None:
            raise ToolDiscoveryViewInconsistentError(
                "The session's registered specialist is unavailable."
            )
        if registered_agent.tool_discovery_mode is None:
            raise ToolDiscoveryViewNotEnabledError(
                "Tool discovery is not enabled for this session."
            )
        try:
            ceiling = tool_capability_ceiling_from_session_metadata(session.metadata)
            state = current_tool_discovery_view(
                await self.session_store.load_session_operation(
                    session.id,
                    TOOL_DISCOVERY_VIEW_OPERATION_KEY,
                ),
                session_id=session.id,
                generation_id=tool_discovery_generation_id(
                    session_id=session.id,
                    root_invocation_id=session.invocation.root_invocation_id,
                ),
                agent_name=registered_agent.spec.name,
                catalogue=registered_agent.tool_catalogue,
                ceiling=ceiling,
            )
            current_session = await self.session_store.load(session.id)
            if current_session is None or current_session.instance_id != session.instance_id:
                raise ToolDiscoveryViewInconsistentError(
                    "The session incarnation changed during tool-view inspection."
                )
            return tool_discovery_view_inspection(
                state,
                session_id=self.project_session_id_for_exposure(session.id),
                limit=limit,
            )
        except ToolDiscoveryViewInconsistentError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise ToolDiscoveryViewInconsistentError(
                "The durable discovery view conflicts with current session authority."
            ) from exc

    @property
    def _agents(self) -> dict[str, runtime_records.RegisteredAgentState]:
        return self._agent_registry._agents

    host_external_waits = _host_external_waits
    external_wait_hosting = property(_external_wait_hosting)
    host_tool_authorization_grants = _host_tool_authorization_grants
    tool_authorization_grant_hosting = property(_tool_authorization_grant_hosting)
    host_tool_call_preauthorizations = _host_tool_call_preauthorizations
    tool_call_preauthorization_hosting = property(_tool_call_preauthorization_hosting)

    def on_webhook_endpoint(
        self, name: str, *, task: TaskCreate | Callable[[CloudWebhookDelivery], TaskCreate]
    ) -> None:
        """Make each delivery Cayu Cloud sends from webhook endpoint ``name`` one task.

        ``task`` is a ``TaskCreate`` template without ``task_id`` or ``input``, whose input
        each delivery fills, or a function building one from the
        :class:`~cayu.server.cloud_webhooks.CloudWebhookDelivery`. ``name`` is the
        endpoint's name on Cayu Cloud. ``cayu serve`` and ``create_agent_service`` (not a
        bare ``create_server``) serve ``POST /.cayu/webhooks/...`` outside their auth, as
        Cloud's signed token authenticates each delivery. Call it before
        ``create_agent_service``.
        """

        self._cloud_webhooks().add_endpoint(name, task=task)

    def on_connection_event(
        self,
        slot: str,
        *,
        events: Iterable[str],
        task: TaskCreate | Callable[[CloudWebhookDelivery], TaskCreate],
        check: DeliveryStep | None = None,
        confirm: DeliveryStep | None = None,
        default: bool = False,
    ) -> None:
        """Make each of ``events`` Cayu Cloud sends through connection slot ``slot`` one task.

        ``events`` are the sender's: ``app_mention`` for a Slack mention, or an event and
        action such as ``pull_request.opened``, where ``pull_request`` takes every action.
        The slot must be declared (``require_connection`` or an agent's connector tools) by
        the time the service is built. ``task`` and the route are as
        :meth:`on_webhook_endpoint`'s; one slot may send different events to different tasks.

        ``check`` and ``confirm`` are async functions of the delivery, run before the receiver
        answers. ``check`` runs before there is a task, and ``confirm`` on every send of the
        delivery once its task is kept. Either raises ``DeliveryRefused`` for an answer Cloud
        drops the delivery on; after any other exception Cloud sends it again. With ``default``
        the handler takes only those events no handler without it takes, whichever came first.
        """

        self._cloud_webhooks().add_connection_event(
            slot, events=events, task=task, check=check, confirm=confirm, default=default
        )

    def _cloud_webhooks(self) -> CloudWebhookReceiver:
        from cayu.server.cloud_webhooks import CloudWebhookReceiver

        if self._cloud_webhooks_closed:
            raise ValueError(
                "Subscribe to Cayu Cloud webhooks before create_agent_service(...) or "
                "cayu serve builds the service."
            )
        if self._cloud_webhook_receiver is None:
            self._cloud_webhook_receiver = CloudWebhookReceiver(self)
        return self._cloud_webhook_receiver

    def _cloud_webhook_router(self, *, allow_insecure_loopback: bool) -> APIRouter | None:
        """Close webhook subscriptions, subscribed or not, and build their route, if any."""

        self._cloud_webhooks_closed = True
        receiver = self._cloud_webhook_receiver
        if receiver is None:
            return None
        return receiver.router(allow_insecure_loopback=allow_insecure_loopback)

    def register_task_type(self, spec: TaskTypeSpec) -> TaskTypeSpec:
        """Declare a public task type without starting or scheduling work."""
        return self._task_types.register(spec)

    def get_task_type(self, name: str) -> TaskTypeSpec:
        """Return a detached host declaration, or raise KeyError."""
        return self._task_types.get(name)

    def list_task_types(self) -> list[TaskTypeSpec]:
        """Return detached public task declarations."""
        return self._task_types.list_types()

    def register_structured_output_check(
        self,
        name: str,
        check: StructuredOutputCheck | StructuredOutputContextCheck,
        *,
        with_context: bool = False,
    ) -> None:
        """Let ``StructuredOutputSpec(check=name)`` refuse an output its schema accepts.

        ``check`` takes the output and returns why it is refused, or ``None`` to accept it;
        it may be async. The refusal text goes to the model in the same repair turn as a
        schema failure. Register it in every process that runs or resumes such sessions.

        With ``with_context=True`` it is called with a second argument, a
        ``StructuredOutputCheckContext``: the session's id and labels, and the spec's
        ``check_argument``.
        """

        self._structured_output_checks.register(name, check, with_context=with_context)

    def register_completion_verifier(
        self,
        reference: CompletionVerifierRef,
        verifier: DeterministicCompletionVerifier | ProviderCompletionVerifier,
    ) -> CompletionVerifierRef:
        """Register one verifier under its complete durable identity.

        Deterministic references take a ``DeterministicCompletionVerifier``.
        Provider references take a ``ProviderCompletionVerifier`` whose target
        provider must already be registered with this application.
        """

        try:
            registered = self._verified_completion.verifier.register(reference, verifier)
        except BaseException:
            del reference, verifier
            raise
        del reference, verifier
        return registered

    def register_completion_evaluator(
        self,
        reference: CompletionEvaluatorRef,
        evaluator: CompletionEvaluator,
    ) -> CompletionEvaluatorRef:
        """Register one independent evaluator under its complete durable identity.

        Work contracts name the evaluator in their ``evaluation`` policy. Every
        worker that may verify such a contract must register it at startup.
        """

        return self._verified_completion.verifier.register_evaluator(reference, evaluator)

    def register_completion_result_resolver(
        self,
        reference: CompletionResultResolverRef,
        resolver: CompletionResultResolver,
    ) -> CompletionResultResolverRef:
        """Register one result resolver under its complete durable identity."""

        try:
            registered = self._verified_completion.resolver.register(
                reference,
                resolver,
            )
        except BaseException:
            del reference, resolver
            raise
        del reference, resolver
        return registered

    def register_verified_task_handler(
        self, contract_id: str, handler: VerifiedTaskHandler
    ) -> None:
        """Let task workers run tasks bound to this work contract.

        ``run_task_worker`` runs a claimed task whose contract has a registered
        handler through the verified-work runner, with the verifier and result
        resolver the contract names; it parks a task whose contract has none.
        """

        from cayu.verification.verified_task_worker import VerifiedTaskHandler

        contract_id = require_clean_nonblank(contract_id, "contract_id")
        if not isinstance(handler, VerifiedTaskHandler):
            raise TypeError("handler must implement VerifiedTaskHandler.")
        if contract_id in self._verified_task_handlers:
            raise ValueError(f"A handler is already registered for contract {contract_id!r}.")
        self._verified_task_handlers[contract_id] = handler

    def _registered_verified_task_worker(
        self,
        task_store: object,
        *,
        worker_id: str,
        query: TaskQuery | None,
        lease_seconds: int,
        poll_interval_s: float,
    ) -> VerifiedTaskWorker | None:
        """The verified worker a task worker hands registered contracted tasks to."""

        from cayu.verification.verified_task_worker import registered_verified_task_worker

        return registered_verified_task_worker(
            self,
            task_store,
            worker_id=worker_id,
            query=query,
            lease_seconds=lease_seconds,
            poll_interval_s=poll_interval_s,
        )

    async def _release_mcp_toolsets(self, timeout_s: float) -> bool:
        return await self._agent_registry.release_mcp_toolsets(timeout_s)

    async def _refresh_mcp_toolset_after_notification(self, source_key: int) -> None:
        if self._admission.sealed:
            # Fail rather than return: the toolset retries a refresh that returns
            # while its source is still dirty, and that retry never yields.
            raise ApplicationAdmissionsSealed("The application is shutting down.")
        current = self._agent_registry.current_mcp_toolset(source_key)
        if current is None:
            return
        await self.refresh_mcp_toolset(current)

    @_admitted_entrance
    async def refresh_mcp_toolset(
        self,
        toolset: McpToolset,
    ) -> McpToolsetRefreshResult:
        """Re-list and atomically publish one explicitly registered MCP source."""
        return await self._agent_registry.refresh_mcp_toolset(toolset)

    def register_workspace_source(self, source: WorkspaceSource) -> WorkspaceSource:
        """Let eval cases name ``source`` as the repository of a workspace fixture.

        Each trial of a case whose ``workspace`` names this source gets a fresh
        checkout of the fixture's revision with its files written in. Sources are
        local preparation authority, so the app manifest doesn't list them.
        """

        if not isinstance(source, WorkspaceSource):
            raise TypeError("register_workspace_source requires a WorkspaceSource.")
        if source.name in self._workspace_sources:
            raise ValueError(f"A workspace source named {source.name!r} is already registered.")
        self._workspace_sources[source.name] = source
        return source

    def get_workspace_source(self, name: str) -> WorkspaceSource:
        """Return the workspace source registered as ``name``; raise ``KeyError`` without one."""

        try:
            return self._workspace_sources[name]
        except KeyError:
            raise KeyError(f"Workspace source not registered: {name}") from None

    def register_environment(
        self,
        environment: Environment,
        *,
        default: bool = False,
    ) -> Environment:
        return self._environment_registry.register(
            environment, default=default, registration_site=_registration_site()
        )

    def register_environment_factory(
        self,
        spec: EnvironmentSpec,
        factory: EnvironmentFactory,
        *,
        artifact_store: ArtifactStore | None = None,
        default: bool = False,
        settings: Iterable[ManagedSetting] | None = None,
        allocation_scope: str = "session",
    ) -> EnvironmentFactory:
        declared = self._part_managed_settings(settings, part="environment", name=spec.name)
        registered = self._environment_registry.register_factory(
            spec,
            factory,
            artifact_store=artifact_store,
            default=default,
            registration_site=_registration_site(),
            allocation_scope=allocation_scope,
        )
        self._add_managed_settings(declared)
        return registered

    def get_agent(self, name: str) -> runtime_records.RegisteredAgent:
        return self._agent_registry.get_agent(name)

    async def _fork_lineage_tool_allowed(
        self,
        session: Session,
        registered_agent: runtime_records.RegisteredAgentState,
        tool_name: str,
    ) -> bool:
        """Whether ``session`` may run ``tool_name`` for real under its controller now.

        Decided from the session's own row, with no read: a session outside every
        fork lineage, as every session of an app that never had a controller
        is, is allowed after one metadata lookup. In a controller's lineage,
        nothing runs once the controller is no longer enrolled or may no longer
        run models; a fork the controller made (it carries the overlay record)
        is also held to its allowance, which a tool its own simulation record
        names meets: that call never runs for real, it is simulated. A
        malformed record or marker refuses.
        """

        if not session_metadata_in_fork_lineage(session.metadata):
            return True
        try:
            lineage = resolve_fork_lineage(session, None)
            simulated = fork_simulated_tools(session.metadata)
        except (TypeError, ValueError):
            return False
        owner = lineage.owner() if lineage.settled else None
        return owner is None or self._agent_registry.fork_lineage_holds_tool(
            owner,
            registered_agent,
            tool_name,
            own_fork=carries_fork_overlay(session.metadata),
            simulated=simulated,
        )

    def resolve_run_model_target(self, request: RunRequest) -> ModelTarget:
        """Resolve initial provider/model routing without preparing runtime state."""

        return self._session_preparation.resolve_initial_model_target(request)

    @_tracked_entrance
    async def inspect_run_execution_profile(self, request: RunRequest) -> str:
        """Return the exact initial profile fingerprint without admitting a session.

        The inspection performs the ordinary bounded, read-only run preflights but
        creates no session and dispatches no provider, tool, hook, or environment
        factory work. Applications can bind product authority to the returned
        fingerprint before exposing an advanced execution surface.
        """

        return (
            await self.inspect_effective_run_configuration(request)
        ).execution_profile.fingerprint

    @property
    def work_attempt_execution(self) -> WorkAttemptOperations:
        """Execution and settlement operations for coordinated work-attempt workers.

        Admission and recovery remain owned by the work-attempt coordinator.
        These operations consume its durable admission authority.
        """
        return self._work_attempt_execution

    @property
    def execution_profile_policy_identity(self) -> str | None:
        """Return the configured ``ExecutionProfilePolicy`` identity, if any."""

        return self._execution_profile_classifier.policy_identity

    @property
    def release_identity(self) -> ReleaseIdentity | None:
        """Return the Release this process records on the work it runs, if one is stated."""

        return self._release_identity

    @property
    def default_environment_name(self) -> str | None:
        """Return the application default environment; an agent's own default overrides it."""

        return self._environment_registry.default_name

    @property
    def application_stores(self) -> ApplicationStores | None:
        """The ``ApplicationStores`` this app was built on, or ``None``.

        Set when ``owned_resources`` hands over an ``ApplicationStores`` whose
        ``session_store`` is the app's, as generated projects do, so a worker,
        router or tool given the app can call ``knowledge_store_for(scope)`` on
        the same database and pool. The app still closes them at shutdown; parts
        must not close them. ``None`` when the app runs on stores it was given
        without that handover.
        """

        return self._application_stores

    @property
    def task_store(self) -> TaskStore | None:
        """The task store this app was built with, for example for ``run_task_worker``."""

        return self._task_store

    @property
    def task_progress_store(self) -> TaskProgressStore | None:
        """Where the app's tasks report progress (``cayu.tasks.progress``), or ``None``.

        An app on the stores of ``open_application_stores(..., task_progress=True)`` has
        the one built beside its task store.
        """

        return self._task_progress_store

    @property
    def task_step_store(self) -> TaskStepStore | None:
        """Where the app's task handlers save finished steps (``cayu.tasks.steps``), or ``None``.

        Pass it to ``task_steps(app.task_step_store, task)``. An app on the stores of
        ``open_application_stores`` has the one built beside its task store.
        """

        return self._task_step_store

    @property
    def knowledge_store(self) -> KnowledgeStore | None:
        """The knowledge store this app was built with, or ``None``."""

        return self._knowledge_store

    @property
    def knowledge_checks(self) -> KnowledgeChecks:
        """The checks run on kept knowledge (``cayu.knowledge.checks``); register more with
        ``app.knowledge_checks.register(check)``."""

        return self._knowledge_checks

    @property
    def knowledge_outcome_signals(self) -> KnowledgeOutcomeSignals:
        """Which of Cayu's own signals count as rejected work
        (``cayu.knowledge.outcome_signals``)."""

        return self._knowledge_outcome_signals

    @_tracked_entrance
    async def unregister_environment(self, name: str) -> None:
        """Remove a registered environment once no session can still need it here.

        Raises ``cayu.exceptions.EnvironmentInUse``, changing nothing, while it
        is the default (the app's or an agent's), while this process owns setup
        or cleanup for a session in it, while a stored session in it is not
        completed or failed, or while a terminal one still owes it cleanup.
        Its artifact store stays in the deletion inventory.
        """

        await unregister_application_environment(self, name)
        self._drop_managed_settings(owner=f"environment:{name}")

    def register_environment_rebuilder(
        self, kind: str, rebuilder: EnvironmentRebuilder
    ) -> EnvironmentRebuilder:
        """Recreate unregistered environments whose sessions' rebuild record names ``kind``.

        Forks, resumes and recoveries rebuild first; see ``cayu.environments.rebuild``.
        """

        return self._environment_registry.register_rebuilder(kind, rebuilder)

    @_tracked_entrance
    async def inspect_candidate_execution_profile(
        self,
        agent_name: str,
        *,
        environment_name: str | None = None,
        target: ModelTarget | None = None,
        causal_budget_id: str | None = None,
    ) -> CandidateExecutionProfile:
        """Return the profile Runtime would compare a session of ``agent_name`` with.

        Pass the session's recorded values. ``environment_name`` is used as a
        stored session uses it, so ``None`` means no environment; pass the
        agent's or application default for what a new run would get. ``target`` is
        the session's provider and model, and ``causal_budget_id`` selects the
        causal-scoped application budget limits; without it a fresh session id
        stands in, as it does for a new run.

        Inspection runs the ordinary bounded, read-only initial-run preflight
        with the application's run defaults. It neither loads nor creates a
        session and dispatches no provider, tool, hook, or environment-factory
        work.
        """

        request = self._with_application_run_defaults(
            RunRequest(
                agent_name=agent_name,
                messages=[Message.text("user", "Inspect the candidate execution profile.")],
                environment_name=environment_name,
                target=target,
                causal_budget_id=causal_budget_id,
            )
        )
        prepared = await self._session_preparation.prepare_initial_run(
            request,
            admit_session=False,
            inspect_only=True,
            session_environment=True,
        )
        if prepared is None:
            raise RuntimeError("Candidate inspection cannot resolve a contracted task run.")
        return CandidateExecutionProfile(
            agent_name=prepared.registered_agent.spec.name,
            environment_name=prepared.request.environment_name,
            provider_name=prepared.session_identity.provider_name,
            model=prepared.session_identity.model,
            causal_budget_id=causal_budget_id,
            execution_profile=prepared.execution_profile,
        )

    @_tracked_entrance
    async def inspect_session_execution_profiles(
        self,
        session_id: str,
    ) -> SessionExecutionProfiles:
        """Return the stored profiles a later invocation of a session must match.

        This reads the session record, its checkpoint and its active
        model-completion stage only. It never resolves a candidate, consults an
        ``ExecutionProfilePolicy``, or claims the session.
        """

        session_id = require_clean_nonblank(session_id, "session_id")
        store = self._runtime_session_store
        session = await store.load(session_id)
        if session is None:
            raise KeyError(session_id)
        checkpoint = await store.load_checkpoint(session_id)
        stage = await store.load_active_model_completion_stage(session_id)
        return session_execution_profiles(
            session, checkpoint, model_completion_pending=stage is not None
        )

    async def _compare_session_execution_profile(
        self,
        session_id: str,
    ) -> SessionExecutionProfileComparison:
        """Build this registration's candidate for one session's next boundary, read-only.

        Used by ``cayu execution-profile compare``. Raises
        ``ComparedSessionNotFound`` for an unknown session,
        ``SessionRegistrationMissing`` when a registration the session needs is
        missing, and ``SessionExecutionProfileUnavailable`` when the session has
        no comparable stored profile.
        """

        session_id = require_clean_nonblank(session_id, "session_id")
        store = self._runtime_session_store
        session = await store.load(session_id)
        if session is None:
            raise ComparedSessionNotFound(session_id)
        return await compare_session_execution_profile(
            store=store,
            session=session,
            continuation=self._execution_profile_continuation,
            get_registered_agent=self._get_registered_agent,
            get_registered_provider=self._get_registered_provider,
            get_registered_environment=self._get_registered_environment,
            runtime_hooks=self._runtime_hooks,
            loop_policies=self._loop_policies,
            loop_policy_identities=self._loop_policy_execution_profile_identities,
            budget_policy=self.budget_policy,
            effective_retry_policy=self._effective_retry_policy,
            process_identity=self._execution_profile_process_identity,
            redactor=self._secret_redactor,
        )

    @_tracked_entrance
    async def inspect_effective_run_configuration(
        self,
        request: RunRequest,
    ) -> EffectiveRunConfiguration:
        """Return redacted effective run controls and their durable profile identity.

        Inspection performs the ordinary bounded, read-only initial-run preflight.
        It neither creates nor loads the session the request names and dispatches
        no provider, tool, hook, or environment factory work. A named parent
        session or task, and a work contract bound to a named session, are still
        read because they shape the run.
        """

        if type(request) is not RunRequest:
            raise TypeError("Effective-configuration inspection requires a RunRequest.")
        explicit_fields = frozenset(request.model_fields_set)
        request = self._with_application_run_defaults(request)
        prepared = await self._session_preparation.prepare_initial_run(
            request,
            admit_session=False,
            inspect_only=True,
        )
        if prepared is None:
            raise TaskCompletionDecisionRequired(
                "Contracted tasks require the verifier-aware execution entrance."
            ) from None
        effective_request = prepared.request
        effective_thinking = (
            effective_request.thinking
            if effective_request.thinking is not None
            else prepared.registered_agent.spec.thinking
        )
        thinking_source: CayuConfigSource
        if effective_request.thinking is not None:
            thinking_source = "explicit"
        else:
            thinking_source = self._agent_registry.thinking_source(
                prepared.registered_agent.spec.name
            )
        retry_policy = self._effective_retry_policy(effective_request.retry_policy)
        return EffectiveRunConfiguration.model_validate(
            {
                "max_steps": {
                    "value": effective_request.max_steps,
                    "owner": self._config_owners["run.max_steps"],
                    "source": (
                        "explicit"
                        if "max_steps" in explicit_fields
                        else self._config_sources["run.max_steps"]
                    ),
                },
                "limits": {
                    "value": effective_request.limits.model_dump(
                        mode="python",
                        warnings=False,
                    ),
                    "owner": self._config_owners["run.limits"],
                    "source": (
                        "explicit"
                        if "limits" in explicit_fields
                        else self._config_sources["run.limits"]
                    ),
                },
                "retry_policy": {
                    "value": retry_policy,
                    "owner": self._config_owners["run.retry_policy"],
                    "source": (
                        "explicit"
                        if "retry_policy" in explicit_fields
                        else self._config_sources["run.retry_policy"]
                    ),
                },
                "thinking": {
                    "value": effective_thinking,
                    "owner": self._config_owners["run.thinking"],
                    "source": thinking_source,
                },
                "execution_profile": prepared.execution_profile,
            }
        )

    @_tracked_entrance
    async def current_prompt_anatomy_sha256(
        self,
        *,
        agent_name: str,
        environment_name: str | None,
    ) -> str:
        """Return a content-free digest of the prompt the current body would install."""

        registered_agent = self._get_registered_agent(agent_name)
        registered_environment = (
            None if environment_name is None else self._get_registered_environment(environment_name)
        )
        if registered_environment is not None and registered_environment.factory is not None:
            raise RuntimeError(
                "Prompt anatomy cannot be inspected for a factory-backed environment before "
                "session materialization."
            )
        workspace_instructions = await self._environment_lifecycle.load_workspace_instructions(
            registered_environment
        )
        rendered = render_initial_system_prompt(
            agent_system_prompt=registered_agent.spec.system_prompt,
            workspace_instructions=workspace_instructions,
        )
        messages = [] if rendered is None else [Message.text("system", rendered)]
        return system_prompt_messages_sha256(messages)

    def list_agents(self) -> tuple[str, ...]:
        """Return the names of all registered specialists, sorted."""
        return self._agent_registry.list_agents()

    def list_providers(self) -> tuple[str, ...]:
        """Return the names of all registered providers, sorted."""
        return self._provider_registry.names()

    def list_environments(self) -> tuple[str, ...]:
        """Return the names of all registered environments (concrete or factory), sorted."""
        return self._environment_registry.names()

    @_tracked_entrance
    async def apply_storage_retention(
        self,
        policy: StorageRetentionPolicy,
        *,
        eval_store: Any = None,
        snapshot_stores: Iterable[Any] = (),
        progress: RetentionProgressCallback | None = None,
    ) -> StorageRetentionReport:
        """Apply an application-level storage retention policy on demand.

        Uses the configured session store, task store, knowledge store and every
        registered artifact store. Pass the application's eval store and agent snapshot
        stores, if any, so their references protect what they name. Retention
        is off by default and never runs implicitly.
        """

        from cayu.runtime.storage_retention import apply_storage_retention

        return await apply_storage_retention(
            policy,
            session_store=self.session_store,
            task_store=self.task_store,
            eval_store=eval_store,
            artifact_stores=self._environment_registry.registered_artifact_stores(),
            snapshot_stores=snapshot_stores,
            knowledge_store=self.knowledge_store,
            knowledge_access_scope=self.knowledge_access_scope,
            app=self,
            progress=progress,
        )

    def has_registered_artifact_store(self) -> bool:
        """Return whether any registered environment exposes artifact storage.

        The registration paths maintain this value, so the check is constant-time
        and does not copy registration metadata or materialize environment factories.
        """
        return self._environment_registry.has_registered_artifact_store()

    def artifact_store_registration_count(self) -> int:
        """Return the exact registration count without projecting store identities."""
        return self._environment_registry.artifact_store_registration_count()

    def artifact_store_registration_fingerprints(
        self,
        *,
        limit: int,
    ) -> tuple[tuple[str, ...], int]:
        """Return a bounded snapshot of opaque store identities and the exact count.

        Fingerprints are fixed-size SHA-256 correlations of the store identities
        accepted at registration. They let protected diagnostics correlate shared
        registrations without returning a local path or application-defined id.
        """
        return self._environment_registry.artifact_store_registration_fingerprints(limit=limit)

    def list_environment_registrations(self) -> tuple[runtime_records.RegisteredEnvironment, ...]:
        """Return registered environment metadata without materializing factories."""
        return self._environment_registry.list_registrations()

    def _get_registered_agent(self, name: str) -> runtime_records.RegisteredAgentState:
        return self._agent_registry._get_registered_agent(name)

    def _trusted_stand_ins(self, controller: str) -> frozenset[str]:
        """The stand-in tools a controller is enrolled with now.

        None once it isn't enrolled or may no longer run models: its lineage
        then runs nothing, a stand-in's author code included, so a call still
        answered (a recovered start) gets the fixed result.
        """

        try:
            enrolled = self._agent_registry.fork_controller(controller)
        except KeyError:
            return frozenset()
        return frozenset(enrolled.stand_in_tools) if enrolled.allow_model_runs else frozenset()

    def get_provider(self, name: str | None = None) -> ModelProvider:
        return self._get_registered_provider(name).provider

    def get_environment(self, name: str | None = None) -> runtime_records.RegisteredEnvironment:
        return self._environment_registry.get_concrete(name)

    def get_environment_factory(self, name: str | None = None) -> EnvironmentFactory:
        return self._environment_registry.get_factory(name)

    @_tracked_entrance
    async def attach_file(
        self,
        content: bytes,
        *,
        filename: str,
        kind: FileAttachmentKind | str,
        content_type: str | None = None,
        environment_name: str | None = None,
        scope: ArtifactScope = ArtifactScope.SESSION,
        session_id: str | None = None,
        agent_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> FilePart:
        """Save a file to the artifact store and return a user-prompt `FilePart` referencing it.

        Attach the returned part to a user `Message` alongside text; the runtime inlines the file
        into the provider request on the turn it is attached (and re-enforces the per-file/per-request
        limits). `kind` is `"image"` (jpeg/png/gif/webp) or `"document"` (pdf). For a session-scoped
        attachment, pass the same `session_id` you will use in the `RunRequest`.

        The bytes are parsed to confirm they are a valid image/PDF whose detected format matches the
        declared/inferred content type before being stored, which requires the optional file
        dependencies (`cayu[files]`); without them this raises. The
        (default or named) environment registration must expose an artifact store. For a
        factory-backed environment, pass the durable store to
        `register_environment_factory(..., artifact_store=...)`; `attach_file` uses that stable
        handle without materializing a session environment.
        """
        if type(content) is not bytes:
            raise TypeError("attach_file content must be bytes.")
        if not content:
            raise ValueError("attach_file content cannot be empty.")
        if len(content) > self._max_file_attachment_bytes:
            raise ValueError(
                "File exceeds the prompt attachment byte limit: "
                f"{len(content)} > {self._max_file_attachment_bytes}"
            )
        resolved_kind = FileAttachmentKind(kind)
        if content_type is None:
            guessed_type, guessed_encoding = mimetypes.guess_type(filename)
            if guessed_encoding is not None:
                raise ValueError(
                    f"Cannot infer a content type for {filename!r} (encoding {guessed_encoding!r}); "
                    "pass content_type explicitly."
                )
            content_type = guessed_type
        if content_type is None:
            raise ValueError(
                f"Could not infer a content type for {filename!r}; pass content_type explicitly."
            )
        resolved_content_type = require_clean_nonblank(content_type, "content_type")
        validate_file_attachment_content_type(
            kind=resolved_kind,
            content_type=resolved_content_type,
        )
        await asyncio.to_thread(
            validate_file_attachment_bytes,
            kind=resolved_kind,
            content=content,
            content_type=resolved_content_type,
            image_decode_limits=self._image_decode_policy.as_dict(),
        )
        registered_environment = self._get_registered_environment(environment_name)
        artifact_store = _artifact_store(registered_environment)
        if artifact_store is None:
            raise RuntimeError(
                "attach_file requires an environment registration with an artifact store; "
                "pass artifact_store when registering a factory-backed environment."
            )
        artifact = await artifact_store.put_bytes(
            content,
            filename=filename,
            content_type=resolved_content_type,
            scope=scope,
            session_id=session_id,
            agent_name=agent_name,
            environment_name=_environment_name(registered_environment),
            metadata=metadata,
        )
        return FilePart(
            attachment=file_attachment(
                artifact_id=artifact.id,
                kind=resolved_kind,
                filename=artifact.filename,
                content_type=artifact.content_type,
                size_bytes=artifact.size_bytes,
                metadata=artifact.metadata,
            )
        )

    def _get_registered_provider(
        self, name: str | None = None
    ) -> runtime_records.RegisteredProvider:
        return self._provider_registry.get(name)

    def _route_registered_provider_for_model(
        self,
        *,
        model: str,
    ) -> runtime_records.RegisteredProvider | None:
        return self._provider_registry.route(model=model)

    def _get_registered_environment(
        self, name: str | None = None
    ) -> runtime_records.RegisteredEnvironment | None:
        return self._environment_registry.get(name)

    def _get_registered_environment_for_session(
        self, name: str | None
    ) -> runtime_records.RegisteredEnvironment | None:
        return None if name is None else self._get_registered_environment(name)

    async def _fork_workspace_scope(
        self, session: Session | str | None, *, required: bool = True
    ) -> Any:
        """The branch scope an isolated fork, or its descendant, continues in."""
        if isinstance(session, str):
            session = await self.session_store.load(session)
        return await self._session_fork.fork_workspaces.scope(
            session, environments=self._environment_registry, required=required
        )

    def _effective_retry_policy(self, request_policy: RetryPolicy | None) -> RetryPolicy:
        if request_policy is not None:
            return copy_retry_policy(request_policy)
        return copy_retry_policy(self._config.run.retry_policy)

    @property
    def config(self) -> CayuConfig:
        """Return the immutable effective application configuration."""

        return copy_cayu_config(self._config)

    @_admitted_entrance
    @runtime_stream_entrance
    async def run(self, request: RunRequest) -> AsyncIterator[Event]:
        stream = self._run_with_public_projection(request)
        del request
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                yield event
        await self._event_writer.recover_persisted_side_effects()

    @_admitted_entrance
    async def _run_with_public_projection(
        self,
        request: RunRequest,
        *,
        expected_execution_profile: ExecutionProfileIdentity | None = None,
    ) -> AsyncGenerator[Event, None]:
        """Run with pinned authority while retaining the public event contract."""

        stream = self._run_private(
            request,
            expected_execution_profile=expected_execution_profile,
        )
        del request
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                yield await self._project_emitted_event_for_public_api(event)

    @_admitted_entrance
    async def replay_session(self, request: RuntimeReplayRequest) -> RuntimeReplayReport:
        """Re-drive one promoted trajectory against this app without live effects."""

        from cayu.evals.runtime_replay import replay_session

        return await replay_session(self, request)

    def _current_work_attempt_execution_owner_id(self) -> str:
        return self._work_attempt_coordinator.current_execution_owner_id()

    @_admitted_entrance
    async def admit_work_attempt(
        self,
        request: RunRequest | ResumeRequest,
        *,
        execution: WorkAttemptExecutionRequest,
    ) -> WorkAttemptAdmission:
        """Durably admit an initial or rejected/continue contracted attempt.

        Admission starts and profiles the exact interaction but deliberately
        dispatches no provider, tool, hook, or mutating environment work. The
        automatic verified-work worker consumes this authority separately.
        """

        operation = self._work_attempt_coordinator.admit(request, execution=execution)
        del request, execution
        try:
            return await operation
        finally:
            del operation

    @_admitted_entrance
    async def _execute_work_attempt(self, request: WorkAttemptRunRequest) -> AsyncIterator[Event]:
        """Resolve this process's exact claim and delegate governed execution.

        Kept internal until the complete verified-worker capability and
        recovery contract are exposed together. No caller admission object,
        source settings or execution-owner identity cross this entrance.
        """

        stream = self._work_attempt_coordinator.execute(request)
        del request
        # Advance in the caller's context so the coordinator can clear inherited
        # admission fences before entering its owned stream.
        async with _close_delegated_event_stream(stream, capture_run_fences=False) as owned_stream:
            async for event in owned_stream:
                yield event

    @_tracked_entrance
    async def renew_work_attempt_claim(
        self,
        request: WorkAttemptClaimRenewalRequest,
    ) -> WorkAttemptAdmission:
        """Renew the exact live execution generation owned by this process."""

        operation = self._work_attempt_coordinator.renew_claim(request)
        del request
        try:
            return await operation
        finally:
            del operation

    @_admitted_entrance
    async def recover_work_attempt(
        self,
        request: WorkAttemptRecoveryRequest,
    ) -> WorkAttemptAdmission:
        """Replace an expired generation after positive session quiescence."""

        operation = self._work_attempt_coordinator.recover(request)
        del request
        try:
            return await operation
        finally:
            del operation

    @_admitted_entrance
    async def _claim_work_attempt_recovery(
        self, request: WorkAttemptRecoveryRequest
    ) -> WorkAttemptRecoveryOwnership:
        """Acknowledge an exact claim before the worker starts its heartbeat."""

        operation = self._work_attempt_coordinator.claim_recovery(request)
        del request
        try:
            return await operation
        finally:
            del operation

    @_admitted_entrance
    async def _recover_claimed_work_attempt(
        self, ownership: WorkAttemptRecoveryOwnership
    ) -> WorkAttemptAdmission:
        """Continue existing cleanup under acknowledged same-runtime ownership."""

        operation = self._work_attempt_coordinator.recover_claimed(ownership)
        del ownership
        try:
            return await operation
        finally:
            del operation

    @_tracked_entrance
    async def submit_work_attempt_proposal(
        self,
        request: WorkAttemptProposalRequest,
    ) -> CompletionProposal:
        """Publish one proposal under the exact live attempt execution claim."""

        operation = self._work_attempt_coordinator.submit_proposal(request)
        del request
        try:
            return await operation
        finally:
            del operation

    @_tracked_entrance
    async def access(self, subject: str):
        """Bind a subject already authenticated by trusted application code."""
        from cayu.resource_access import admit_access

        return await admit_access(self, subject)

    @_admitted_entrance
    async def _run_private(
        self,
        request: RunRequest,
        *,
        expected_execution_profile: ExecutionProfileIdentity | None = None,
        expected_registered_environment: runtime_records.RegisteredEnvironment | None = None,
        expected_context_policy: object | None = None,
        pause_after_initial_transcript: bool = False,
        participant_execution_key: str | None = None,
        participant_session_instance_id: str | None = None,
        participant_run_configuration_json: str | None = None,
        participant_context: CollaborationAccessContext | None = None,
        participant_permit_operation: str | None = None,
        participant_permit_commitment: str | None = None,
        execution_to_wait: _ExecutionToWait | _ExternalExecutionToWait | None = None,
        producer_output: _ProducerExecution | None = None,
        creation_handoff: Any = None,
    ) -> AsyncGenerator[Event, None]:
        if type(request) is not RunRequest:
            raise TypeError("Runtime run requires a RunRequest.")
        if creation_handoff is not None:
            from cayu.runtime._first_delivery import _FirstDeliveryHandoff

            if (
                type(creation_handoff) is not _FirstDeliveryHandoff
                or creation_handoff.app is not self
            ):
                raise PermissionError("First-message creation requires the exact private handoff.")
            creation_handoff.validate_request(request)
        request = with_event_base_deadline(request)
        if "execution_deadline" in request.model_fields_set:
            request = request.model_copy(
                update={"execution_deadline": request.execution_deadline.with_origin("explicit")}
            )
        elif request.parent_session_id is None:
            request = request.model_copy(
                update={
                    "execution_deadline": effective_deadline(
                        request.execution_deadline.with_origin("enclosing"),
                        new_run_execution_deadline(),
                    )
                }
            )
        request = self._with_application_run_defaults(
            request,
            expected=expected_execution_profile,
            participant_configuration_json=participant_run_configuration_json,
            participant_session_instance_id=participant_session_instance_id,
        )
        request = _validate_run_request(request)
        parent = (
            await self.session_store.load(request.parent_session_id)
            if request.parent_session_id is not None
            else None
        )
        enclosing = current_execution_deadline()
        boundary = effective_deadline(
            request.execution_deadline,
            enclosing.with_origin("enclosing") if parent is None else enclosing,
            parent.execution_deadline if parent is not None else ExecutionDeadline(),
        )
        boundary.require_admission("child_run" if parent is not None else "run")
        if parent is None:
            refuse_run_after_task_cancellation()
        handler_limit = admit_handler_run() if parent is None else None
        request = request.model_copy(update={"execution_deadline": boundary})
        if request.session_id is None:
            request = run_request_with_runtime_generated_authority(
                request.model_copy(update={"session_id": str(uuid4())}), "session_id"
            )
        from cayu.resource_access import current_binding, current_execution_labels, guard_stream

        binding = (
            parent.invocation.resource_access
            if parent is not None
            else request._runtime_task_invocation.invocation.resource_access
            if request._runtime_task_invocation is not None
            else current_binding()
        )
        if binding is not None:
            request = request.model_copy(
                update={
                    "labels": request.labels
                    or (
                        dict(parent.labels)
                        if parent is not None
                        else dict(request._runtime_task_invocation.invocation.access_labels)
                        if request._runtime_task_invocation is not None
                        else current_execution_labels()
                    ),
                }
            )
        if parent is not None and runtime_prepared_session_authority(request) is None:
            request = child_request_from_parent(
                request, parent, binding is None, self.knowledge_access_scope, self._agent_registry
            )
        admission = DeadlineOutcomeAdmission(handler_limit=handler_limit)
        stream = self._session_engine.run(
            request=request,
            expected_execution_profile=expected_execution_profile,
            expected_registered_environment=expected_registered_environment,
            expected_context_policy=expected_context_policy,
            pause_after_initial_transcript=pause_after_initial_transcript,
            participant_execution_key=participant_execution_key,
            participant_session_instance_id=participant_session_instance_id,
            participant_context=participant_context,
            participant_permit_operation=participant_permit_operation,
            participant_permit_commitment=participant_permit_commitment,
            execution_to_wait=execution_to_wait,
            producer_output=producer_output,
            on_admitted=admission.observe,
            creation_handoff=creation_handoff,
        )
        if binding is not None:
            stream = guard_stream(
                stream,
                binding=binding,
                policy=self.resource_access_policy,
                labels=request.labels,
                store=self.session_store,
                session_id=request.session_id,
            )
        session_id = request.session_id
        del request
        assert session_id is not None
        outcome_stream = deadline_outcome_stream(
            stream, boundary, session_id=session_id, store=self.session_store, admission=admission
        )
        async with _close_delegated_event_stream(outcome_stream) as owned_outcome:
            async for item in owned_outcome:
                yield item

    async def _require_participant_execution(
        self, session: Session, context: CollaborationAccessContext | None
    ) -> None:
        if session.invocation.resource_access is not None:
            from cayu.resource_access import effective_bounds

            bounds = await effective_bounds(
                session.invocation.resource_access, self.resource_access_policy
            )
            bounds.require_action(session, "execute")
        if self.session_store.participant_session_binding_version is None:
            return
        binding = await self.session_store.load_participant_session_binding(session.id)
        if binding is None:
            return
        if binding.session_instance_id != session.instance_id:
            raise PermissionError("Participant session incarnation changed.")
        if context is None:
            raise PermissionError(
                "Participant session continuation requires administration access."
            )
        inspection = await self._participant_coordinator.inspect(
            binding.participant, context=context, action="administration"
        )
        if inspection.participant.lifecycle != "active":
            raise PermissionError("Only active participants can execute a session.")

    @_admitted_entrance
    @runtime_stream_entrance
    async def resume(
        self, request: ResumeRequest, *, context: CollaborationAccessContext | None = None
    ) -> AsyncIterator[Event]:
        if type(request) is not ResumeRequest:
            raise TypeError("Runtime resume requires a ResumeRequest.")
        request = copy_resume_request(request)
        session_id, store_resolved_session_id = await self._resolve_public_session_authority(
            request.session_id
        )
        request = request.model_copy(update={"session_id": session_id})
        stream = self._resume_private(
            request,
            store_resolved_session_id=store_resolved_session_id,
            participant_context=context,
        )
        del request
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                yield await self._project_emitted_event_for_public_api(event)

    @_admitted_entrance
    @says_closed
    async def _resume_private(
        self,
        request: ResumeRequest,
        *,
        store_resolved_session_id: str | None = None,
        continuation_handoff: _ResumeAdmissionHandoff | None = None,
        participant_context: CollaborationAccessContext | None = None,
        execution_to_wait: _ExternalExecutionToWait | None = None,
    ) -> AsyncGenerator[Event, None]:
        if type(request) is not ResumeRequest:
            raise TypeError("Runtime resume requires a ResumeRequest.")
        stored = await self.session_store.load(request.session_id)
        require_native_session(stored, "resume")
        await ensure_session_environment(self, stored)
        fork_workspace = await self._fork_workspace_scope(stored)
        request = self._with_application_run_defaults(request, stored)
        request = _validate_resume_request(request)
        from cayu.runtime._settled_delivery import _SettledDeliveryHandoff

        deadline_plan = (
            None
            if stored is None
            else await plan_continuation_deadline(
                self,
                stored,
                request,
                participant_context=participant_context,
                standing_turn=(
                    type(continuation_handoff) is _SettledDeliveryHandoff
                    and continuation_handoff.app is self
                    and continuation_handoff.election.elected
                    and continuation_handoff.standing_turn
                ),
            )
        )
        if deadline_plan is not None:
            stored = deadline_plan.timed_session()
        target_deadline = stored.execution_deadline if stored is not None else ExecutionDeadline()
        if (
            deadline_plan is not None
            and deadline_plan.deadline_admission is not None
            and deadline_plan.deadline is not None
        ):
            target_deadline = effective_deadline(target_deadline, deadline_plan.deadline)
        boundary = resumed_execution_deadline(target_deadline)
        boundary.require_admission("resume")
        admission = request._observed_admission or DeadlineOutcomeAdmission()
        stream = self._session_recovery.resume(
            request=request,
            store_resolved_session_id=store_resolved_session_id,
            continuation_handoff=continuation_handoff,
            participant_context=participant_context,
            execution_to_wait=execution_to_wait,
            resume_deadline=(
                _ResumeDeadlineState() if deadline_plan is None else deadline_plan.resume_state
            ),
            on_admitted=admission.observe,
        )
        session_id = request.session_id
        del request
        from cayu.resource_access import current_binding

        if current_binding() is not None and (
            stored is None or stored.invocation.resource_access is None
        ):
            from cayu._resource_access_errors import ResourceAccessDenied

            raise ResourceAccessDenied()
        if stored is not None and stored.invocation.resource_access is not None:
            from cayu.resource_access import guard_stream

            stream = guard_stream(
                stream,
                binding=stored.invocation.resource_access,
                policy=self.resource_access_policy,
                labels=stored.labels,
                store=self.session_store,
                session_id=stored.id,
            )
        outcome_stream = deadline_outcome_stream(
            stream, boundary, session_id=session_id, store=self.session_store, admission=admission
        )
        if fork_workspace is not None:
            outcome_stream = scoped_event_stream(outcome_stream, fork_workspace)
        async with _close_delegated_event_stream(outcome_stream) as owned_outcome:
            async for item in owned_outcome:
                yield item

    @_admitted_entrance
    @runtime_stream_entrance
    async def compact_session(
        self,
        request: CompactSessionRequest,
        *,
        context: CollaborationAccessContext | None = None,
    ) -> AsyncIterator[Event]:
        if type(request) is not CompactSessionRequest:
            raise TypeError("Runtime compaction requires a CompactSessionRequest.")
        session_id, store_resolved_session_id = await self._resolve_public_session_authority(
            request.session_id
        )
        request = request.model_copy(update={"session_id": session_id}, deep=True)
        stream = self._compact_session_private(
            request,
            store_resolved_session_id=store_resolved_session_id,
            participant_context=context,
        )
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                yield await self._project_emitted_event_for_public_api(event)

    @_admitted_entrance
    async def _compact_session_private(
        self,
        request: CompactSessionRequest,
        *,
        store_resolved_session_id: str | None = None,
        participant_context: CollaborationAccessContext | None = None,
    ) -> AsyncGenerator[Event, None]:
        if type(request) is not CompactSessionRequest:
            raise TypeError("Runtime compaction requires a CompactSessionRequest.")
        stored = await self.session_store.load(request.session_id)
        if stored is not None:
            await self._require_participant_execution(stored, participant_context)
        if getattr(self.session_store, "context_view_version", None) is not None:
            try:
                await self.session_store.validate_context_view_compaction(
                    request.session_id,
                    request.expected_transcript_cursor,
                )
            except NotImplementedError as exc:
                raise RuntimeError(
                    "The configured SessionStore cannot prove context-view compaction safety."
                ) from exc
        boundary = resumed_execution_deadline(
            stored.execution_deadline if stored is not None else ExecutionDeadline()
        )
        boundary.require_admission("compaction")
        stream = self._session_engine.compact_session(
            request=request,
            store_resolved_session_id=store_resolved_session_id,
            participant_context=participant_context,
        )
        from cayu.resource_access import current_binding

        if current_binding() is not None and (
            stored is None or stored.invocation.resource_access is None
        ):
            from cayu._resource_access_errors import ResourceAccessDenied

            raise ResourceAccessDenied()
        if stored is not None and stored.invocation.resource_access is not None:
            from cayu.resource_access import guard_stream

            stream = guard_stream(
                stream,
                binding=stored.invocation.resource_access,
                policy=self.resource_access_policy,
                labels=stored.labels,
                store=self.session_store,
                session_id=stored.id,
            )
        if boundary.expires_at is not None:
            stream = deadline_stream(stream, boundary)
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for item in owned_stream:
                yield item

    @_tracked_entrance
    async def enqueue_session_message(
        self,
        request: EnqueueSessionMessageRequest,
        *,
        context: SessionMessageAccessContext | None = None,
    ) -> EnqueueSessionMessageResult:
        """Queue steering; scoped/provenance admission requires trusted context."""
        return await self._session_message_coordinator.enqueue(request, context=context)

    @_tracked_entrance
    async def inspect_session_messages(
        self,
        query: SessionMessageQuery,
        *,
        context: SessionMessageAccessContext,
    ) -> SessionMessageInspection:
        """Inspect protected queue content without claiming or executing work."""
        return await self._session_message_coordinator.inspect(query, context=context)

    async def _authorize_session_message_enqueue(
        self,
        request: EnqueueSessionMessageRequest,
        *,
        context: SessionMessageAccessContext,
    ) -> None:
        """Authorize HTTP replay before exposing an earlier acceptance stream."""
        await self._session_message_coordinator.prepare_enqueue(request, context=context)

    @_tracked_entrance
    async def _enqueue_session_message_from_http(
        self,
        request: EnqueueSessionMessageRequest,
        *,
        context: SessionMessageAccessContext,
    ) -> EnqueueSessionMessageResult:
        """Trusted server entrance; never pass caller-supplied actor objects."""
        return await self._session_message_coordinator.enqueue_from_http(request, context=context)

    @_tracked_entrance
    async def _enqueue_session_message_from_scenario(
        self, request: EnqueueSessionMessageRequest
    ) -> EnqueueSessionMessageResult:
        """Trusted scenario driver entrance; actor identity is runtime-authored."""
        return await self._session_message_coordinator.enqueue_from_scenario(request)

    @_tracked_entrance
    async def _apply_session_message_action_from_http(
        self,
        request: SessionMessageActionRequest,
        *,
        context: SessionMessageAccessContext,
    ) -> SessionMessageActionResult:
        """Trusted server entrance for authenticated terminal-action actors."""
        return await self._session_message_coordinator.apply_action_from_http(
            request, context=context
        )

    @_tracked_entrance
    async def apply_session_message_action(
        self,
        request: SessionMessageActionRequest,
        *,
        context: SessionMessageAccessContext,
    ) -> SessionMessageActionResult:
        """Withdraw/quarantine an exact record under application-owned authority."""
        return await self._session_message_coordinator.apply_action(request, context=context)

    @_tracked_entrance
    async def snapshot_session_message_source(
        self,
        session_id: str,
        *,
        context: SessionMessageAccessContext,
        include_transcript_digest: bool = False,
        include_checkpoint_digest: bool = False,
    ) -> SessionMessageSource:
        """Authorize a source before reading its protected transcript/checkpoint."""
        return await self._session_message_coordinator.snapshot_source(
            session_id,
            context=context,
            include_transcript_digest=include_transcript_digest,
            include_checkpoint_digest=include_checkpoint_digest,
        )

    async def _enqueue_session_message_private(
        self,
        request: EnqueueSessionMessageRequest,
        *,
        store_resolved_session_id: str | None = None,
        store_resolved_source_session_id: str | None = None,
        expected_authorized_target_instance_id: str | None = None,
    ) -> EnqueueSessionMessageResult:
        if type(request) is not EnqueueSessionMessageRequest:
            raise TypeError("Runtime queued input requires an EnqueueSessionMessageRequest.")
        return await self._session_engine.enqueue_session_message(
            request=request,
            store_resolved_session_id=store_resolved_session_id,
            store_resolved_source_session_id=store_resolved_source_session_id,
            expected_authorized_target_instance_id=expected_authorized_target_instance_id,
        )

    @_tracked_entrance
    async def stop_after_current_tool_round(
        self, request: StopAfterCurrentToolRoundRequest
    ) -> SessionSteeringReceipt:
        """Accept a durable cooperative stop without cancelling the current round."""

        from cayu.runtime._session_steering import accept_session_steering

        return await accept_session_steering(
            request, session_store=self._runtime_session_store, redactor=self._secret_redactor
        )

    @_tracked_entrance
    async def interrupt_session(self, request: InterruptSessionRequest) -> AsyncIterator[Event]:
        if type(request) is not InterruptSessionRequest:
            raise TypeError("Runtime interruption requires an InterruptSessionRequest.")
        session_id, store_resolved_session_id = await self._resolve_public_session_authority(
            request.session_id
        )
        request = request.model_copy(update={"session_id": session_id}, deep=True)
        stream = self._interrupt_session_private(
            request,
            store_resolved_session_id=store_resolved_session_id,
        )
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                yield await self._project_emitted_event_for_public_api(event)

    def _interrupt_session_private(
        self,
        request: InterruptSessionRequest,
        *,
        store_resolved_session_id: str | None = None,
    ) -> AsyncGenerator[Event, None]:
        from cayu.external_agents._session_control import interrupt

        return interrupt(self, request, store_resolved_session_id=store_resolved_session_id)

    @_admitted_entrance
    @execution_owned_by("recovery")
    async def recover_incomplete_session(
        self,
        request: IncompleteSessionRecoveryRequest,
        *,
        context: CollaborationAccessContext | None = None,
    ) -> IncompleteSessionRecoveryResult:
        if type(request) is not IncompleteSessionRecoveryRequest:
            raise TypeError(
                "Runtime incomplete-session recovery requires an IncompleteSessionRecoveryRequest."
            )
        from cayu.collaboration._preparation import prepare_contract

        context = (
            None
            if context is None
            else prepare_contract(
                CollaborationAccessContext, context, redactor=self._secret_redactor
            )
        )
        request = request.model_copy(
            update={"session_id": await self._resolve_public_session_id(request.session_id)},
            deep=True,
        )
        if context is not None:
            session = await self._runtime_session_store.load(request.session_id)
            if session is None:
                raise KeyError("Recovery session is unavailable.")
            # Authenticate before recovery can claim a new epoch. The execution
            # callback checks again immediately before any native continuation.
            await self._require_participant_execution(session, context)
        recovery = self._recover_incomplete_session_private(request, participant_context=context)
        session_id, inactive_for_seconds = request.session_id, request.inactive_for_seconds
        del request
        with recovering_now(session_id, inactive_for_seconds):
            result = await recovery
        result = await _sandbox_discard.with_left_behind(self._environment_lifecycle, result)
        return await self._project_incomplete_recovery_result_for_public_api(result)

    @_tracked_entrance
    async def plan_recovery(self, request: RecoveryPlanRequest) -> RecoveryPlan:
        """Build a bounded, read-only recovery plan for this registered app."""

        if type(request) is not RecoveryPlanRequest:
            raise TypeError("Recovery planning requires a RecoveryPlanRequest.")
        return await self._recovery_plan_coordinator.plan_recovery(request)

    @_admitted_entrance
    async def execute_recovery(self, request: RecoveryExecutionRequest) -> RecoveryReceipt:
        """Execute exact recovery-plan decisions with durable per-session receipts."""

        if type(request) is not RecoveryExecutionRequest:
            raise TypeError("Recovery execution requires a RecoveryExecutionRequest.")
        return await self._recovery_plan_coordinator.execute_recovery(request)

    @_admitted_entrance
    @execution_owned_by("recovery")
    async def recover_model_completion_stage(
        self,
        request: ModelCompletionManualRecoveryRequest,
    ) -> ModelCompletionManualRecoveryResult:
        """Settle ambiguous provider work and linked budgets under runtime ownership."""

        if type(request) is not ModelCompletionManualRecoveryRequest:
            raise TypeError(
                "Runtime model-completion recovery requires a ModelCompletionManualRecoveryRequest."
            )
        session_id = await self._resolve_public_session_id(request.session_id)
        request = copy_model_completion_manual_recovery_request(
            request,
            session_id=session_id,
        )
        return await self._recover_model_completion_stage_private(request)

    async def _recover_model_completion_stage_private(
        self,
        request: ModelCompletionManualRecoveryRequest,
    ) -> ModelCompletionManualRecoveryResult:
        request = copy_model_completion_manual_recovery_request(request)
        (
            requires_completion_decision,
            admission_failure,
        ) = await self._verifier_aware_recovery_execution_outcome(
            session_id=request.session_id,
            admit_session=False,
        )
        if admission_failure is not None:
            del request
            raise_task_store_operation_failure(admission_failure)
        if requires_completion_decision:
            del request
            raise TaskCompletionDecisionRequired(
                "Contracted tasks require the verifier-aware execution entrance."
            ) from None
        return await self._manual_model_completion_recovery.recover_model_completion_stage(request)

    @_admitted_entrance
    async def _recover_incomplete_session_private(
        self,
        request: IncompleteSessionRecoveryRequest,
        *,
        participant_context: CollaborationAccessContext | None = None,
    ) -> IncompleteSessionRecoveryResult:
        request = copy_incomplete_session_recovery_request(request)
        recovery = self._session_recovery.recover_incomplete_session(
            request, participant_context=participant_context
        )
        del request
        return await recovery

    @_admitted_entrance
    @execution_owned_by("recovery")
    async def _recover_expired_attached_task_session(
        self,
        session: Session,
        task: Task,
    ) -> IncompleteSessionRecoveryResult:
        """Settle the exact run selected by the expired-task handoff owner.

        The worker validates its store-discovered expired task claim before this
        private entrance. The native recovery reservation rechecks the captured
        session incarnation and epoch before fencing it. Public recovery never
        enables the automatic unknown-model settlement used by this owner.
        """
        from cayu.runtime._abandoned_session_recovery import _abandoned_execution

        with _abandoned_execution(session, expired_attached_task=task):
            return await self._session_recovery.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session.id,
                    inactive_for_seconds=None,
                    reason="expired_attached_task_owner",
                    metadata={"recovery_scope": "attached_task"},
                ),
                recover_abandoned_models=True,
            )

    @execution_owned_by("foreground_child_delivery")
    async def _continue_foreground_parent(self, claim: PersistedEventSideEffectClaim) -> bool:
        from cayu.runtime._foreground_child_continuation import continue_foreground_parent

        return await continue_foreground_parent(
            self, claim.event, run=partial(self._foreground_child_delivery_owner.run, claim)
        )

    @_tracked_entrance
    async def inspect_session_execution(self, session_id: str) -> SessionExecutionState:
        """Inspect durable execution presence without renewing or claiming any authority."""
        state = await self._runtime_session_store.inspect_session_execution(session_id)
        return state.model_copy(
            update={
                "session_id": self.project_session_id_for_exposure(state.session_id),
                "local_owner": state.state == "executing"
                and state.owner_id == process_owner_id()
                and self._session_control.has_active_tasks(session_id),
            }
        )

    @_tracked_entrance
    async def get_persisted_event_side_effect_health(self) -> PersistedEventSideEffectHealth:
        """Read the store-wide durable fan-out snapshot; never emit or retry events."""
        return await self._runtime_session_store.get_persisted_event_side_effect_health()

    @_tracked_entrance
    async def inspect_recent_tool_round_timing(
        self, session_id: str, *, limit: int = 20
    ) -> tuple[ToolRoundTiming, ...]:
        """Read the bounded, process-local recent round timings; never touch a store."""
        session_id = require_clean_nonblank(session_id, "session_id")
        return self._event_writer.timing.inspect(session_id, limit, ToolRoundTiming)

    @_tracked_entrance
    async def inspect_recent_model_step_preparation_timing(
        self, session_id: str, *, limit: int = 20
    ) -> tuple[ModelStepPreparationTiming, ...]:
        session_id = require_clean_nonblank(session_id, "session_id")
        return self._event_writer.timing.inspect(session_id, limit, ModelStepPreparationTiming)

    def runtime_timing_status(self) -> RuntimeTimingStatus:
        return self._event_writer.timing.status()

    async def flush_runtime_timing(self) -> None:
        """Wait for bounded best-effort timing deliveries; adds no durable writes."""
        await self._event_writer.timing.flush()

    async def close_runtime_timing(self) -> None:
        """Stop timing delivery at shutdown after one flush bounded by the sink timeout.

        Undelivered records are counted as dropped. OpenTelemetry records still
        waiting for their session or tool span are exported under the best
        known parent. Later records start a new delivery worker on the running
        event loop.
        """
        await self._event_writer.timing.aclose()

    @_tracked_entrance
    async def query_persisted_event_side_effect_deliveries(
        self,
        query: PersistedEventSideEffectQuery,
    ) -> PersistedEventSideEffectPage:
        """Inspect bounded, sanitized delivery records without acquiring ownership."""
        return await self._runtime_session_store.query_persisted_event_side_effect_deliveries(query)

    @_admitted_entrance
    async def recover_persisted_event_side_effects(self, *, limit: int = 1000) -> list[Event]:
        """Retry committed event fan-out that was not acknowledged before a crash.

        Delivery is at-least-once and returns only events whose configured
        budget and sink side effects completed during this sweep. Failed and
        dead-lettered deliveries remain inspectable through ``session_store``.
        An event whose claim is slow is claimed again after the others, so an
        empty result doesn't hide it; if the store still can't, its error is raised.
        """
        return await self._event_writer.recover_persisted_side_effects(
            limit=limit, finish_slow_claims=True
        )

    @_admitted_entrance
    @execution_owned_by("recovery")
    async def recover_incomplete_sessions(
        self,
        request: IncompleteSessionsRecoveryRequest,
    ) -> IncompleteSessionsRecoveryPage:
        """Sweep one bounded page of requested states, fault-isolated.

        ``results`` contains one result per repaired or otherwise reportable
        session. ``inspected_session_count`` includes healthy terminal rows
        omitted from those results. When ``next_cursor`` is present, pass it in
        a new request with the same statuses, inactivity boundary, reason, and
        metadata to continue without rescanning earlier candidates.

        A session whose agent is not
        registered in this process is reported as
        ``SKIPPED_UNREGISTERED_AGENT``; an unexpected per-session failure is
        reported as ``FAILED`` with the error in ``message`` — neither aborts
        the sweep, so one bad row cannot strand every healthy session. A
        ``FAILED`` entry's ``previous_status`` comes from the sweep's listing
        snapshot; its ``status`` is the current stored status when the session
        can still be reloaded (a failed recovery may have progressed it),
        falling back to the snapshot when it cannot. Session listing failures
        and cancellation still raise. Every invocation inspects at most
        ``request.inspection_limit`` rows, using at most ten store keyset pages
        of at most 1,000 rows each. Terminal sessions are inspected through
        bounded event queries. They are repaired only when their current run
        lacks matching terminal evidence or retains incomplete recovery state.
        Healthy terminal inspection candidates are omitted from the result and
        do not consume ``request.limit``.
        """
        page = await self._recover_incomplete_sessions_private(request)
        projected: list[IncompleteSessionRecoveryResult] = []
        for result in page.results:
            projected.append(await self._project_incomplete_recovery_result_for_public_api(result))
        return page.model_copy(update={"results": tuple(projected)}, deep=True)

    async def _recover_incomplete_sessions_private(
        self,
        request: IncompleteSessionsRecoveryRequest,
    ) -> IncompleteSessionsRecoveryPage:
        request = copy_incomplete_sessions_recovery_request(request)
        return await self._session_recovery.recover_incomplete_sessions(request)

    @_admitted_entrance
    async def dispatch(self, request: DispatchRequest) -> DispatchHandle:
        if type(request) is not DispatchRequest:
            raise TypeError("Runtime dispatch requires a DispatchRequest.")
        submission = inline_dispatch.submit_dispatch(self, request)
        del request  # An error's traceback must not hold it.
        handle, private_session_id = await submission
        return handle.model_copy(
            update={"session_id": self.project_session_id_for_exposure(private_session_id)},
            deep=True,
        )

    @_tracked_entrance
    async def session_invocation_for_dispatch(
        self,
        session_id: str,
    ) -> SessionInvocationBinding:
        """Return immutable private provenance for a trusted dispatcher boundary."""

        private_session_id, _ = await self._resolve_public_session_authority(session_id)
        snapshot = await self.session_store.load_invocation_snapshot(private_session_id)
        if snapshot is None:
            raise KeyError(f"Session not found: {private_session_id}")
        return copy_session_invocation_binding(snapshot)

    async def _prepare_durable_subagent_run(
        self,
        request: RunRequest,
    ) -> DurableSubagentPreparedRun:
        request = self._with_application_run_defaults(request, seeded=True)
        preparation = self._session_preparation.prepare_initial_run(
            request, session_environment=True
        )
        del request
        prepared = await preparation
        del preparation
        if prepared is None:
            raise TaskCompletionDecisionRequired(
                "Contracted tasks require the verifier-aware execution entrance."
            ) from None
        try:
            return DurableSubagentPreparedRun(
                request=prepared.request,
                provider_name=prepared.registered_provider.name,
                model=prepared.session_identity.model,
                runtime_name=prepared.session_identity.runtime_name,
                runtime_version=prepared.session_identity.runtime_version,
                runtime_build_provenance=(prepared.session_identity.runtime_build_provenance),
                execution_profile=prepared.execution_profile,
                policy_evidence=(
                    None
                    if prepared.policy_evidence is None
                    else json.loads(prepared.policy_evidence)
                ),
                model_slot=runtime_model_slot(prepared.request),
            )
        finally:
            del prepared

    async def _submit_durable_subagent(
        self,
        *,
        context: ToolContext,
        request: RunRequest,
        agent_alias: str,
        tool_name: str,
        spawn_fingerprint: str,
        effective_arguments: dict[str, Any],
    ) -> DispatchHandle:
        if self._managed_settings_controller is not None:
            # Seed the child with today's retry policy: Cloud may change it before it runs.
            request = with_resolved_retry_policy(request, self._config)
        return await self._durable_subagent_coordinator.submit(
            context=context,
            request=request,
            agent_alias=agent_alias,
            tool_name=tool_name,
            spawn_fingerprint=spawn_fingerprint,
            effective_arguments=effective_arguments,
        )

    async def _ensure_durable_subagent_submission(
        self,
        intent: DurableSubagentSubmissionIntent,
    ) -> tuple[Session, DispatchHandle]:
        return await self._durable_subagent_coordinator.ensure_submission(intent)

    async def _reconcile_durable_subagent(
        self,
        *,
        parent_session: Session,
        tool_name: str,
        tool_round_id: str,
        tool_call_id: str,
        idempotency_key: str,
        effective_arguments: dict[str, Any],
    ) -> Session | ToolResult | None:
        return await self._durable_subagent_coordinator.reconcile(
            parent_session=parent_session,
            tool_name=tool_name,
            tool_round_id=tool_round_id,
            tool_call_id=tool_call_id,
            idempotency_key=idempotency_key,
            effective_arguments=effective_arguments,
        )

    @_admitted_entrance
    async def dispatch_inline(self, request: DispatchRequest) -> AsyncIterator[Event]:
        if type(request) is not DispatchRequest:
            raise TypeError("Inline dispatch requires a DispatchRequest.")
        session_id, store_resolved_session_id = await self._resolve_public_session_authority(
            request.session_id
        )
        stream = inline_dispatch.dispatch_inline(
            self, request, session_id, store_resolved_session_id=store_resolved_session_id
        )
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                yield await self._project_emitted_event_for_public_api(event)

    async def _prepare_queued_dispatch(
        self,
        request: DispatchRequest,
        *,
        queue_task_id: str,
    ) -> _QueuedDispatchEnvelope:
        """Freeze runtime-owned profile authority before a queue task is published."""

        operation = self._queued_dispatch_coordinator.prepare(request, queue_task_id=queue_task_id)
        del request
        try:
            return await operation
        finally:
            del operation

    async def _queued_dispatch_requests_match(
        self,
        existing: DispatchRequest,
        candidate: DispatchRequest,
    ) -> bool:
        """Compare retries by private session authority, not rotating public aliases."""

        operation = self._queued_dispatch_coordinator.requests_match(existing, candidate)
        del existing, candidate
        try:
            return await operation
        finally:
            del operation

    async def _acknowledge_queued_dispatch(
        self,
        envelope: _QueuedDispatchEnvelope,
        *,
        dispatch_status: DispatchStatus,
        receipt: QueuedDispatchTerminalReceipt | None = None,
    ) -> None:
        """Release exact terminal retention after the queue outcome is durable."""

        operation = self._queued_dispatch_coordinator.acknowledge(
            envelope, dispatch_status=dispatch_status, receipt=receipt
        )
        del envelope, receipt
        try:
            return await operation
        finally:
            del operation

    async def _list_queued_dispatch_terminal_receipts(
        self,
        query: QueuedDispatchTerminalReceiptQuery,
    ) -> list[QueuedDispatchTerminalReceipt]:
        """Delegate bounded restart discovery to the durable session store."""

        operation = self._queued_dispatch_coordinator.list_terminal_receipts(query)
        del query
        try:
            return await operation
        finally:
            del operation

    async def _queued_dispatch_settlement_state(
        self,
        envelope: _QueuedDispatchEnvelope,
    ) -> _QueuedDispatchSettlement:
        """Classify the exact event/ownership evidence for one queued operation."""

        operation = self._queued_dispatch_coordinator.settlement_state(envelope)
        del envelope
        try:
            return await operation
        finally:
            del operation

    @_admitted_entrance
    @says_closed
    async def _dispatch_queued(
        self,
        envelope: _QueuedDispatchEnvelope,
    ) -> AsyncGenerator[Event, None]:
        """Run or replay one queue-owned dispatch under its frozen profile."""

        stream = self._queued_dispatch_coordinator.execute(envelope)
        del envelope
        async with _close_delegated_event_stream(stream, capture_run_fences=False) as owned_stream:
            async for event in owned_stream:
                yield event

    @says_closed
    async def _dispatch_inline_private(
        self,
        request: DispatchRequest,
        *,
        store_resolved_session_id: str | None = None,
        source_execution_profile: ExecutionProfileIdentity | None = None,
        required_execution_profile: ExecutionProfileIdentity | None = None,
        required_session_instance_fingerprint: str | None = None,
        dispatch_operation_id: str | None = None,
        dispatch_terminal_event_id: str | None = None,
        queue_task_id: str | None = None,
        start: inline_dispatch.ChosenStart | None = None,
    ) -> AsyncGenerator[Event, None]:
        if type(request) is not DispatchRequest:
            raise TypeError("Inline dispatch requires a DispatchRequest.")
        request = copy_dispatch_request(request)
        if request.task_id is not None and self.task_store is None:
            raise RuntimeError("task_store is required when DispatchRequest.task_id is set.")
        resume_request = ResumeRequest(
            session_id=request.session_id,
            messages=request.messages,
            target=request.target,
            failover=request.failover,
            tool_capability_ceiling=request.tool_capability_ceiling,
            tool_grants=request.tool_grants,
            profile_adoption=request.profile_adoption,
            metadata=request.metadata,
            max_steps=request.max_steps,
            limits=request.limits,
            budget_limits=request.budget_limits,
            retry_policy=request.retry_policy,
            structured_output=request.structured_output,
            thinking=request.thinking,
            loop_policies=request.loop_policies,
        )
        resume_request = session_request_boundary.prepare_resume_request(
            resume_request,
            redactor=self._secret_redactor,
            store_resolved_session_id=store_resolved_session_id,
        )
        start_event_payload_extra: dict[str, Any] = {"dispatch_id": request.dispatch_id}
        if request.task_id is not None:
            start_event_payload_extra["task_id"] = request.task_id
        if dispatch_operation_id is not None:
            start_event_payload_extra.update(
                {
                    "dispatch_operation_id": dispatch_operation_id,
                    "queue_task_id": queue_task_id,
                    "source_execution_profile_fingerprint": (
                        None
                        if source_execution_profile is None
                        else source_execution_profile.fingerprint
                    ),
                    "required_execution_profile_fingerprint": (
                        None
                        if required_execution_profile is None
                        else required_execution_profile.fingerprint
                    ),
                }
            )
        session_stream = self._session_recovery.resume_session(
            request=inline_dispatch.named_start(resume_request, start),
            task_id=request.task_id,
            start_event_payload_extra=start_event_payload_extra,
            start_task_on_enter=True,
            source_execution_profile=source_execution_profile,
            required_execution_profile=required_execution_profile,
            required_session_instance_fingerprint=(required_session_instance_fingerprint),
            run_operation_id=dispatch_operation_id,
            terminal_event_id=dispatch_terminal_event_id,
            queue_task_id=queue_task_id,
            queued_dispatch_id=(None if dispatch_operation_id is None else request.dispatch_id),
        )
        async with _close_delegated_event_stream(session_stream) as owned_stream:
            forwarded_stream = self._session_control.stream_with_out_of_band_events(
                request.session_id,
                owned_stream,
            )
            async with _close_delegated_event_stream(forwarded_stream) as owned_forwarded_stream:
                async for event in owned_forwarded_stream:
                    yield event

    @_admitted_entrance
    async def verify_completion_proposal(
        self,
        request: CompletionVerifierExecutionRequest,
    ) -> CompletionDecision:
        """Run the registered deterministic verifier and persist its decision."""

        operation = self._verified_completion.verifier.verify(request)
        del request
        return await operation

    @_tracked_entrance
    async def list_completion_verifier_dispatches(
        self,
        proposal_id: str,
    ) -> tuple[CompletionVerifierDispatch, ...]:
        """List the provider-verifier attempts recorded for one proposal.

        These records are the verifier's own accounting: provider, model,
        usage, latency and outcome per attempt, kept apart from the worker
        session that produced the proposal.
        """

        store = self.task_store
        if store is None or not task_store_completion_verifier_dispatch_capability_is_complete(
            store
        ):
            raise NotImplementedError(
                "The task store does not support provider-verifier dispatch records."
            )
        return await store.list_completion_verifier_dispatches(proposal_id)

    @_tracked_entrance
    async def list_completion_evaluation_runs(
        self,
        proposal_id: str,
    ) -> tuple[CompletionEvaluationRun, ...]:
        """List the independent evaluator runs recorded for one proposal.

        A completed run is the proposal's evaluation receipt. Run outcome,
        latency and evaluator-reported usage are kept apart from the worker
        session and from provider-verifier attempts.
        """

        store = self.task_store
        if store is None or not task_store_completion_evaluation_capability_is_complete(store):
            raise NotImplementedError(
                "The task store does not support completion evaluation records."
            )
        return await store.list_completion_evaluation_runs(proposal_id)

    @_tracked_entrance
    async def apply_completion_decision(
        self,
        request: CompletionDecisionApplicationRequest,
    ) -> Task:
        """Apply or exactly replay one durable verifier decision."""

        operation = self._verified_completion.application.apply(request)
        del request
        return await operation

    @_admitted_entrance
    async def resolve_completion_result(
        self,
        request: CompletionResultResolutionRequest,
    ) -> Task:
        """Resolve and exactly apply the accepted result for one durable decision."""

        operation = self._verified_completion.resolver.resolve(request)
        del request
        return await operation

    @_tracked_entrance
    async def create_work_contract(self, request: WorkContractDraft) -> WorkContract:
        operation = task_creation.create_work_contract(
            request,
            task_store=self.task_store,
            redactor=self._secret_redactor,
        )
        del request
        return await operation

    @_tracked_entrance
    async def load_work_contract(self, reference: WorkContractRef) -> WorkContract | None:
        operation = task_creation.load_work_contract(
            reference,
            task_store=self.task_store,
            redactor=self._secret_redactor,
        )
        del reference
        return await operation

    @_tracked_entrance
    async def create_task_operation(
        self, request: TaskCreate, operation: TaskCreationOperation
    ) -> Task:
        """Create declared work with a durable exact-operation receipt."""
        return await self._task_types.create_operation(
            request,
            operation,
            agent_lookup=self.get_agent,
            task_store=self.task_store,
            session_store=self.session_store,
        )

    @_tracked_entrance
    async def create_task(self, request: TaskCreate) -> Task:
        """Create a task under its durable event budget.

        Resubmission raises ``TaskRetryBudgetExhausted`` after the shared budget
        runs out, or ``TaskEventAlreadyCompleted`` after the event succeeds.
        Reconciliation loops must handle both. Root tasks infer identity from
        nonblank ``input["event_id"]``; choose ``retry_budget`` on the first
        submission, or ``TaskRetryBudget.unlimited()`` for unlimited attempts.
        """
        operation = task_creation.create_task(
            request,
            task_store=self.task_store,
            session_store=self.session_store,
            redactor=self._secret_redactor,
        )
        del request
        return await operation

    @_tracked_entrance
    async def create_task_group(self, request: TaskGroupCreate) -> TaskGroupCreationReceipt:
        """Atomically create a graph and a completion policy over selected members."""
        from cayu.runtime._task_groups import create_task_group

        return await create_task_group(self, request)

    @_tracked_entrance
    async def load_task_group(self, group_id: str) -> TaskGroupSnapshot | None:
        """Inspect a durable group decision without implying member quiescence."""
        from cayu.runtime._task_groups import load_task_group

        return await load_task_group(self, group_id)

    @_tracked_entrance
    async def reconcile_task_group(self, group_id: str) -> TaskGroupSnapshot:
        """Advance the durable barrier without overriding a timeout latch."""
        from cayu.runtime._task_groups import reconcile_task_group

        return await reconcile_task_group(self, group_id)

    @_tracked_entrance
    async def resolve_task_group_quiescence(
        self,
        request: TaskGroupQuiescenceResolution,
    ) -> TaskGroupSnapshot:
        """Release timed-out group work only from positive exact settlement evidence."""
        from cayu.runtime._task_groups import resolve_task_group_quiescence

        return await resolve_task_group_quiescence(self, request)

    @_tracked_entrance
    async def list_task_group_events(
        self, group_id: str, *, after_sequence: int = 0, limit: int = 100
    ) -> list[TaskGroupEvent]:
        """Read ordered group evidence from the task store."""
        from cayu.runtime._task_groups import list_task_group_events

        return await list_task_group_events(
            self, group_id, after_sequence=after_sequence, limit=limit
        )

    @_tracked_entrance
    async def create_task_graph(self, request: TaskGraphCreate) -> TaskGraphCreationReceipt:
        """Atomically submit a bounded self-contained graph through the Python SDK."""
        from cayu.runtime._task_graphs import create_task_graph

        return await create_task_graph(self, request)

    @_tracked_entrance
    async def load_task_graph(self, graph_id: str) -> TaskGraphSnapshot | None:
        """Inspect current graph state and retained terminal member evidence."""
        from cayu.runtime._task_graphs import load_task_graph

        return await load_task_graph(self, graph_id)

    @_tracked_entrance
    async def list_task_graph_events(
        self, graph_id: str, *, after_sequence: int = 0, limit: int = 100
    ) -> list[TaskGraphEvent]:
        """Read a bounded page of task-store-owned graph events."""
        from cayu.runtime._task_graphs import list_task_graph_events

        return await list_task_graph_events(
            self, graph_id, after_sequence=after_sequence, limit=limit
        )

    @_tracked_entrance
    async def reschedule_task(self, request: TaskRescheduleRequest) -> TaskScheduleReceipt:
        """Replace an unadmitted one-shot schedule at its exact durable revision."""
        if type(request) is not TaskRescheduleRequest:
            raise TypeError("Task rescheduling requires a TaskRescheduleRequest.")
        if self.task_store is None:
            raise RuntimeError("task_store is required to reschedule tasks.")
        return await publish_task_schedule(self.task_store, request, redactor=self._secret_redactor)

    @_tracked_entrance
    async def list_task_schedule_events(
        self, task_id: str, *, after_sequence: int = 0, limit: int = 100
    ) -> list[TaskScheduleEvent]:
        """Inspect a bounded, sequence-ordered page of durable scheduling decisions."""
        if self.task_store is None:
            raise RuntimeError("task_store is required to inspect schedules.")
        return await inspect_task_schedule_events(
            self.task_store,
            task_id,
            after_sequence=after_sequence,
            limit=limit,
            redactor=self._secret_redactor,
        )

    @_tracked_entrance
    async def cancel_scheduled_task(
        self, request: TaskScheduleCancelRequest
    ) -> TaskScheduleReceipt:
        """Request exact schedule cancellation while preserving live execution ownership."""
        if type(request) is not TaskScheduleCancelRequest:
            raise TypeError("Schedule cancellation requires a TaskScheduleCancelRequest.")
        if self.task_store is None:
            raise RuntimeError("task_store is required to cancel scheduled tasks.")
        return await publish_task_schedule(self.task_store, request, redactor=self._secret_redactor)

    @_tracked_entrance
    async def pause_task(
        self,
        task_id: str,
        *,
        reason: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> Task:
        if self.task_store is None:
            raise RuntimeError("task_store is required to pause tasks.")
        return await self.task_store.pause_task(task_id, reason=reason, payload=payload)

    @_tracked_entrance
    async def block_task(
        self,
        task_id: str,
        *,
        reason: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> Task:
        if self.task_store is None:
            raise RuntimeError("task_store is required to block tasks.")
        return await self.task_store.block_task(task_id, reason=reason, payload=payload)

    @_tracked_entrance
    async def mark_task_needs_attention(
        self,
        task_id: str,
        *,
        reason: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> Task:
        if self.task_store is None:
            raise RuntimeError("task_store is required to mark tasks needs-attention.")
        return await self.task_store.mark_task_needs_attention(
            task_id,
            reason=reason,
            payload=payload,
        )

    @_tracked_entrance
    async def resume_task(self, task_id: str) -> Task:
        if self.task_store is None:
            raise RuntimeError("task_store is required to resume tasks.")
        return await self.task_store.resume_task(task_id)

    @_tracked_entrance
    async def get_session_usage(self, session_id: str) -> SessionUsageSummary:
        operation = accounting.read_session_usage_snapshot(
            session_id,
            session_store=self.session_store,
            resolve_session=self._resolve_public_session_id,
            project_session=self.project_session_id_for_exposure,
        )
        del session_id
        return (await operation).summary

    @_tracked_entrance
    async def get_causal_budget_usage(
        self,
        causal_budget_id: str,
    ) -> CausalBudgetUsageSummary:
        operation = accounting.read_causal_budget_usage(
            causal_budget_id,
            session_store=self.session_store,
            resolve_budget=self._resolve_public_causal_budget_id,
            project_session=self.project_session_id_for_exposure,
            project_budget=self.project_causal_budget_id_for_exposure,
        )
        del causal_budget_id
        return await operation

    @_tracked_entrance
    async def get_session_cost(
        self,
        session_id: str,
        pricing: PriceBook,
        *,
        currency: str = "USD",
    ) -> SessionCostSummary:
        operation = accounting.read_session_cost(
            session_id,
            pricing,
            currency=currency,
            session_store=self.session_store,
            resolve_session=self._resolve_public_session_id,
            project_session=self.project_session_id_for_exposure,
        )
        del session_id, pricing, currency
        return await operation

    @_tracked_entrance
    async def get_causal_budget_cost(
        self,
        causal_budget_id: str,
        pricing: PriceBook,
        *,
        currency: str = "USD",
    ) -> CausalBudgetCostSummary:
        operation = accounting.read_causal_budget_cost(
            causal_budget_id,
            pricing,
            currency=currency,
            session_store=self.session_store,
            resolve_budget=self._resolve_public_causal_budget_id,
            project_session=self.project_session_id_for_exposure,
            project_budget=self.project_causal_budget_id_for_exposure,
        )
        del causal_budget_id, pricing, currency
        return await operation

    @_tracked_entrance
    async def get_sessions_cost(
        self,
        query: EventQuery,
        pricing: PriceBook,
        *,
        currency: str = "USD",
    ) -> CostAccountingSnapshot:
        """Price every session ``query`` selects, such as all with one label, in one snapshot.

        ``totals`` covers the whole set and ``session_totals`` has one row per session
        with cost evidence; their unpriced counters say when a total is partial. Like
        the other cost reads, it reads the app's store under the caller's current
        access bounds; use ``access(...).sessions.costs`` for a subject's scoped read.
        """
        operation = accounting.read_sessions_cost(
            query,
            pricing,
            currency=currency,
            session_store=self.session_store,
            resolve_session=self._resolve_public_session_id,
            resolve_budget=self._resolve_public_causal_budget_id,
            project_session=self.project_session_id_for_exposure,
            project_budget=self.project_causal_budget_id_for_exposure,
        )
        del query, pricing, currency
        return await operation

    @_tracked_entrance
    async def emit_hook_event(
        self,
        *,
        session_id: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> Event:
        emitted = await _hook_actions.emit_hook_event(
            self._event_writer, self.session_store, session_id, event_type, payload, idempotency_key
        )
        return await self._project_emitted_event_for_public_api(emitted)

    @_admitted_entrance
    @runtime_stream_entrance
    async def fork_session(
        self,
        request: ForkSessionRequest,
        *,
        _fork_controller: VerifiedForkController | None = None,
    ) -> AsyncIterator[Event]:
        if type(request) is not ForkSessionRequest:
            raise TypeError("Runtime fork requires a ForkSessionRequest.")
        if request.overlay is not None:
            verified = require_verified_fork_controller(_fork_controller)
            if not any(c is verified.controller for c in self._agent_registry.fork_controllers):
                raise ForkControllerDenied("The fork controller is not the enrolled controller.")
        source_session_id: str | None = None
        store_resolved_source_session_id: str | None = None
        store_resolved_expected_source_causal_budget_id: str | None = None
        expected_source_causal_budget_id: str | None = None
        expected_source: ForkSourceSnapshot | None = None
        private_request: ForkSessionRequest | None = None
        events: tuple[Event, ...] | None = None
        try:
            (
                source_session_id,
                store_resolved_source_session_id,
            ) = await self._resolve_public_session_authority(request.source_session_id)
            require_native_session(await self.session_store.load(source_session_id), "fork")
            expected_source = request.expected_source
            if expected_source is not None:
                (
                    expected_source_causal_budget_id,
                    store_resolved_expected_source_causal_budget_id,
                ) = await self._resolve_fork_source_causal_budget_authority(
                    expected_source.causal_budget_id,
                    source_session_id=source_session_id,
                )
                expected_source = expected_source.model_copy(
                    update={
                        "source_session_id": source_session_id,
                        "causal_budget_id": expected_source_causal_budget_id,
                    },
                    deep=True,
                )
            private_request = request.model_copy(
                update={
                    "source_session_id": source_session_id,
                    "expected_source": expected_source,
                },
                deep=True,
            )
            events = await self._collect_public_fork_events(
                private_request,
                store_resolved_source_session_id=store_resolved_source_session_id,
                store_resolved_expected_source_causal_budget_id=(
                    store_resolved_expected_source_causal_budget_id
                ),
                fork_controller=_fork_controller,
            )
        finally:
            del request
            source_session_id = store_resolved_source_session_id = None
            store_resolved_expected_source_causal_budget_id = None
            expected_source_causal_budget_id = None
            expected_source = None
            private_request = None
        if events is None:
            raise RuntimeError("Session fork ended without events or a failure.")
        for event in events:
            yield event

    @_tracked_entrance
    async def snapshot_fork_source(self, source_session_id: str) -> ForkSourceSnapshot:
        """Return exact public authority for one currently safe fork source."""

        private_session_id = ""
        source: Session | None = None
        checkpoint: dict[str, Any] | None = None
        transcript: TranscriptSnapshot | None = None
        snapshot: ForkSourceSnapshot | None = None
        current_source: Session | None = None
        current_checkpoint: dict[str, Any] | None = None
        current_transcript: TranscriptSnapshot | None = None
        current: ForkSourceSnapshot | None = None
        result: ForkSourceSnapshot | None = None
        public_source_session_id = ""
        public_causal_budget_id = ""
        failure: BaseException | None = None
        try:
            private_session_id, _ = await self._resolve_public_session_authority(source_session_id)
            await self._session_fork.preflight_source(private_session_id)
            source, checkpoint = await load_runtime_session_checkpoint_snapshot(
                self._runtime_session_store,
                private_session_id,
            )
            await self._session_fork.preflight_fork_source_checkpoint_state(source, checkpoint)
            transcript = await self.session_store.load_transcript_snapshot(private_session_id)
            snapshot = _fork_source_snapshot_from_material(
                source,
                checkpoint,
                transcript,
                redactor=self._secret_redactor,
            )
            # A terminal source may be resumed concurrently with inspection. Re-read all
            # asserted material and fail closed instead of returning a mixed snapshot.
            current_source, current_checkpoint = await load_runtime_session_checkpoint_snapshot(
                self._runtime_session_store,
                private_session_id,
            )
            await self._session_fork.preflight_fork_source_checkpoint_state(
                current_source,
                current_checkpoint,
            )
            current_transcript = await self.session_store.load_transcript_snapshot(
                private_session_id
            )
            current = _fork_source_snapshot_from_material(
                current_source,
                current_checkpoint,
                current_transcript,
                redactor=self._secret_redactor,
            )
            if current != snapshot:
                raise SessionRunFenced("Fork source changed while its exact snapshot was captured.")
            (
                public_source_session_id,
                public_causal_budget_id,
            ) = await self._project_fork_source_authority_for_exposure(
                source_session_id=private_session_id,
                causal_budget_id=snapshot.causal_budget_id,
            )
            result = snapshot.model_copy(
                update={
                    "source_session_id": public_source_session_id,
                    "causal_budget_id": public_causal_budget_id,
                },
                deep=True,
            )
        except (asyncio.CancelledError, Exception) as exc:
            failure = _detached_fork_source_snapshot_failure(
                exc,
                redactor=self._secret_redactor,
            )
        finally:
            source_session_id = private_session_id = ""
            source = current_source = None
            if type(checkpoint) is dict:
                checkpoint.clear()
            checkpoint = None
            if type(current_checkpoint) is dict:
                current_checkpoint.clear()
            current_checkpoint = None
            transcript = current_transcript = None
            snapshot = current = None
            public_source_session_id = public_causal_budget_id = ""
        if failure is not None:
            raise failure from None
        if result is None:  # pragma: no cover - defensive totality guard
            raise AssertionError("Fork source snapshot capture returned no result.")
        return result

    async def _fork_session_from_runtime_context(
        self,
        request: ForkSessionRequest,
        *,
        source_session_id: str,
    ) -> AsyncIterator[Event]:
        """Fork a hook-owned source without granting that trust to public callers."""

        if type(request) is not ForkSessionRequest:
            raise TypeError("Runtime fork requires a ForkSessionRequest.")
        private_request: ForkSessionRequest | None = None
        events: tuple[Event, ...] | None = None
        try:
            source_session_id = require_clean_nonblank(
                source_session_id,
                "runtime hook source_session_id",
            )
            if request.source_session_id != source_session_id:
                raise ValueError(
                    "Runtime hook fork source_session_id does not match its context session."
                )
            private_request = copy_fork_session_request(request)
            events = await self._collect_public_fork_events(
                private_request,
                store_resolved_source_session_id=source_session_id,
            )
        finally:
            del request
            source_session_id = ""
            private_request = None
        if events is None:
            raise RuntimeError("Runtime-hook session fork ended without events or a failure.")
        for event in events:
            yield event

    async def _collect_public_fork_events(
        self,
        request: ForkSessionRequest,
        *,
        store_resolved_source_session_id: str | None,
        store_resolved_expected_source_causal_budget_id: str | None = None,
        fork_controller: VerifiedForkController | None = None,
    ) -> tuple[Event, ...]:
        """Detach fork-authority failures before they cross the public boundary."""

        failure: Exception | None = None
        projected_events: list[Event] = []
        stream: AsyncGenerator[Event, None] | None = None
        owned_stream: _RunFenceOwnedEventStream | None = None
        try:
            try:
                session_request_boundary.require_store_resolved_or_secret_free_session_authority(
                    request.source_session_id,
                    store_resolved_value=store_resolved_source_session_id,
                    field_name="source_session_id",
                    redactor=self._secret_redactor,
                )
            except ValueError as exc:
                failure = ValueError(str(exc))
            if failure is None:
                stream = self._fork_session_private(
                    request,
                    store_resolved_source_session_id=store_resolved_source_session_id,
                    store_resolved_expected_source_causal_budget_id=(
                        store_resolved_expected_source_causal_budget_id
                    ),
                    fork_controller=fork_controller,
                )
                async with _close_delegated_event_stream(stream) as owned_stream:
                    async for event in owned_stream:
                        projected_events.append(
                            await self._project_emitted_event_for_public_api(event)
                        )
        except session_request_boundary.ForkSourceNotFoundError:
            failure = KeyError("Fork source session was not found.")
        except session_request_boundary.ForkActiveModelStageError:
            failure = _fork_active_model_stage()
        except session_request_boundary.ForkAuthorityError as exc:
            failure = ValueError(str(exc))
        finally:
            del request
            store_resolved_source_session_id = None
            store_resolved_expected_source_causal_budget_id = None
            stream = owned_stream = None
        if failure is not None:
            projected_events.clear()
            raise failure from None
        return tuple(projected_events)

    async def _fork_session_private(
        self,
        request: ForkSessionRequest,
        *,
        store_resolved_source_session_id: str | None = None,
        store_resolved_expected_source_causal_budget_id: str | None = None,
        fork_controller: VerifiedForkController | None = None,
    ) -> AsyncGenerator[Event, None]:
        if type(request) is not ForkSessionRequest:
            raise TypeError("Runtime fork requires a ForkSessionRequest.")
        prepared = session_request_boundary.prepare_fork_session_request_with_identity(
            request,
            redactor=self._secret_redactor,
            public_authority_alias_codec=self._public_authority_alias_codec,
            store_resolved_source_session_id=store_resolved_source_session_id,
            store_resolved_expected_source_causal_budget_id=(
                store_resolved_expected_source_causal_budget_id
            ),
        )
        del request
        fork, initial = prepared.request, prepared.request.initial_invocation
        if initial is not None:  # Capped before its hash is frozen, as its dispatch will be.
            initial = with_run_ceiling(initial, self._config.run.ceiling)
            fork = fork.model_copy(update={"initial_invocation": initial})
        stream = self._session_fork.fork(
            request=fork,
            request_sha256=prepared.request_sha256,
            accepted_request_sha256s=prepared.accepted_request_sha256s,
            store_resolved_source_session_id=store_resolved_source_session_id,
            fork_controller=fork_controller,
        )
        stream = await self._resource_session_stream.restore(
            stream, prepared.request.source_session_id
        )
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for item in owned_stream:
                yield item

    async def _verifier_aware_recovery_execution_outcome(
        self,
        *,
        session_id: str,
        task_id: str | None = None,
        admit_session: bool = True,
    ) -> tuple[bool, BaseException | None]:
        return await verifier_aware_task_execution_outcome(
            task_id,
            task_store=self._recovery_task_store,
            redactor=self._secret_redactor,
            session_id=session_id,
            admit_session=admit_session,
        )

    async def _require_ordinary_recovery_execution(
        self,
        *,
        session_id: str,
        task_id: str | None = None,
        admit_session: bool,
    ) -> None:
        (
            requires_completion_decision,
            admission_failure,
        ) = await self._verifier_aware_recovery_execution_outcome(
            session_id=session_id,
            task_id=task_id,
            admit_session=admit_session,
        )
        if admission_failure is not None:
            raise_task_store_operation_failure(admission_failure)
        if requires_completion_decision:
            raise TaskCompletionDecisionRequired(
                "Contracted tasks require the verifier-aware execution entrance."
            ) from None

    async def _require_continuation_recovery_execution(
        self,
        *,
        session_id: str,
        session_instance_id: str | None,
        task_id: str | None,
        task_worker_id: str | None,
        admit_session: bool,
        task_handoff_id: str | None = None,
        enforce_task_handoff_identity: bool = False,
        allow_terminal_failure_replay: bool = False,
        allow_deadline_settlement: bool = False,
        approval_failure_identity: ApprovalTaskFailureIdentity | None = None,
        participant_context: CollaborationAccessContext | None = None,
    ) -> None:
        session = await self.session_store.load(session_id)
        if session is not None:
            await self._require_participant_execution(session, participant_context)
        await self._session_tasks.require_continuation_task_authority(
            session_id=session_id,
            session_instance_id=session_instance_id,
            task_id=task_id,
            task_worker_id=task_worker_id,
            task_handoff_id=task_handoff_id,
            allow_terminal_failure_replay=allow_terminal_failure_replay,
            allow_deadline_settlement=allow_deadline_settlement,
            approval_failure_identity=approval_failure_identity,
        )
        await self._require_ordinary_recovery_execution(
            session_id=session_id,
            task_id=task_id,
            admit_session=admit_session,
        )

    @_admitted_entrance
    async def resolve_user_input(
        self,
        response: UserInputResponse,
        *,
        context: CollaborationAccessContext | None = None,
    ) -> AsyncIterator[Event]:
        if type(response) is not UserInputResponse:
            raise TypeError("Runtime user input resolution requires a UserInputResponse.")
        session_id = await self._resolve_public_session_id(response.session_id)
        await self._recovery_coordinator.require_human_review_resolution_authority(
            session_id,
            response.review_reference,
        )
        response = copy_user_input_response(response).model_copy(
            update={
                "session_id": session_id,
                "input_id": await self._resolve_public_action_linkage(
                    session_id=session_id,
                    value=response.input_id,
                    field_name="input_id",
                ),
            },
        )
        stream = self._resolve_user_input_private(response, participant_context=context)
        del response
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                yield await self._project_emitted_event_for_public_api(event)

    @says_closed
    @says_early
    async def _resolve_user_input_private(
        self,
        response: UserInputResponse,
        *,
        participant_context: CollaborationAccessContext | None = None,
        wake_delivery: bool = False,
    ) -> AsyncGenerator[Event, None]:
        """Resume a session paused by ``ask_user`` with the user's answer.

        The answer becomes the ``ask_user`` tool result; any other tool calls in the same
        round (none ran before the pause) execute now, and the session continues.
        """
        if type(response) is not UserInputResponse:
            raise TypeError("Runtime user input resolution requires a UserInputResponse.")
        response = copy_user_input_response(response)
        session = await self.session_store.load(response.session_id)
        if session is not None:
            await self._require_participant_execution(session, participant_context)
        (
            task_id,
            task_session_instance_id,
            replay_events,
        ) = await self._session_tasks.prepare_continuation_recovery_authority(
            require_ordinary_execution=self._require_ordinary_recovery_execution,
            session_id=response.session_id,
            task_worker_id=response.task_worker_id,
            task_handoff_id=response.task_handoff_id,
        )
        if replay_events is not None:
            for event in replay_events:
                yield event
            return
        if session is not None:
            for event in await self._session_recovery.recover_abandoned_execution(
                session, participant_context=participant_context
            ):
                yield event
        deadline_plan = (
            None
            if session is None
            else await plan_continuation_deadline(
                self, session, response, participant_context=participant_context
            )
        )
        session_id = response.session_id
        task_worker_id = response.task_worker_id
        task_handoff_id = response.task_handoff_id
        admission = DeadlineOutcomeAdmission()
        stream = self._recovery_coordinator.resolve_user_input(
            task_id=task_id,
            on_admitted=admission.observe,
            response=response,
            participant_context=participant_context,
            wake_delivery=wake_delivery,
            before_mutation=lambda: self._require_continuation_recovery_execution(
                participant_context=participant_context,
                session_id=session_id,
                session_instance_id=task_session_instance_id,
                task_id=task_id,
                task_worker_id=task_worker_id,
                task_handoff_id=task_handoff_id,
                admit_session=True,
            ),
            after_admission=after_settle_admission(
                self.session_store,
                deadline_plan,
                admission,
                None
                if task_id is None
                else lambda: self._session_tasks.require_continuation_task_authority(
                    session_id=session_id,
                    session_instance_id=task_session_instance_id,
                    task_id=task_id,
                    task_worker_id=task_worker_id,
                    task_handoff_id=task_handoff_id,
                ),
            ),
        )
        del response
        stream = await self._resource_session_stream.restore(stream, session_id)
        # Time the continuation under the planned deadline; it is stored at admission.
        timed = session if deadline_plan is None else deadline_plan.timed_session()
        stream = continuation_deadline_outcome(
            stream, self.session_store, timed, admission=admission
        )
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                yield event
        await self._event_writer.recover_persisted_side_effects()

    @_admitted_entrance
    @execution_owned_by("recovery")
    async def recover_user_input(
        self,
        request: UserInputRecoveryRequest,
        *,
        context: CollaborationAccessContext | None = None,
    ) -> AsyncIterator[Event]:
        if type(request) is not UserInputRecoveryRequest:
            raise TypeError("Runtime user input recovery requires a UserInputRecoveryRequest.")
        session_id = await self._resolve_public_session_id(request.session_id)
        await self._recovery_coordinator.require_human_review_resolution_authority(
            session_id, request.review_reference
        )
        input_id = await self._resolve_public_action_linkage(
            session_id=session_id,
            value=request.input_id,
            field_name="input_id",
        )
        accepted = request.accepted_answer
        request = copy_user_input_recovery_request(request).model_copy(
            update={
                "session_id": session_id,
                "input_id": input_id,
                "tool_call_id": await self._resolve_public_action_linkage(
                    session_id=session_id,
                    value=request.tool_call_id,
                    field_name="tool_call_id",
                ),
                "accepted_answer": None
                if accepted is None
                else copy_user_input_response(accepted).model_copy(
                    update={"session_id": session_id, "input_id": input_id}
                ),
            },
        )
        stream = self._recover_user_input_private(request, participant_context=context)
        del request
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                yield await self._project_emitted_event_for_public_api(event)

    @says_closed
    async def _recover_user_input_private(
        self,
        request: UserInputRecoveryRequest,
        *,
        participant_context: CollaborationAccessContext | None = None,
    ) -> AsyncGenerator[Event, None]:
        """Recover a user-input round stuck on `manual_recovery_required`.

        A tool in the paused round started on a prior resume but recorded no terminal event
        (a crash mid-tool), so it cannot be re-run automatically. The caller supplies the
        externally verified outcome for that `tool_call_id`; Cayu persists it as the tool's
        terminal result and continues the round (re-supplying `answer` in case the `ask_user`
        result was not recorded before the crash). Cayu does not infer the outcome itself.
        """
        if type(request) is not UserInputRecoveryRequest:
            raise TypeError("Runtime user input recovery requires a UserInputRecoveryRequest.")
        request = copy_user_input_recovery_request(request)
        session = await self.session_store.load(request.session_id)
        deadline_settlement = session is not None and session.execution_deadline.expired
        if session is not None:
            await self._require_participant_execution(session, participant_context)
        (
            task_id,
            task_session_instance_id,
            replay_events,
        ) = await self._session_tasks.prepare_continuation_recovery_authority(
            require_ordinary_execution=self._require_ordinary_recovery_execution,
            session_id=request.session_id,
            task_worker_id=request.task_worker_id,
            task_handoff_id=request.task_handoff_id,
            allow_deadline_settlement=deadline_settlement,
        )
        if replay_events is not None:
            for event in replay_events:
                yield event
            return
        session_id = request.session_id
        task_worker_id = request.task_worker_id
        task_handoff_id = request.task_handoff_id
        stream = self._recovery_coordinator.recover_user_input_request(
            task_id=task_id,
            request=request,
            participant_context=participant_context,
            before_mutation=lambda: self._require_continuation_recovery_execution(
                participant_context=participant_context,
                session_id=session_id,
                session_instance_id=task_session_instance_id,
                task_id=task_id,
                task_worker_id=task_worker_id,
                task_handoff_id=task_handoff_id,
                allow_deadline_settlement=deadline_settlement,
                admit_session=True,
            ),
            after_admission=(
                None
                if task_id is None
                else lambda: self._session_tasks.require_continuation_task_authority(
                    session_id=session_id,
                    session_instance_id=task_session_instance_id,
                    task_id=task_id,
                    task_worker_id=task_worker_id,
                    task_handoff_id=task_handoff_id,
                    allow_deadline_settlement=deadline_settlement,
                )
            ),
        )
        del request
        stream = await self._resource_session_stream.restore(stream, session_id)
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                yield event

    @_admitted_entrance
    async def resolve_tool_approval(
        self,
        request: ToolApprovalRequest,
        *,
        context: CollaborationAccessContext | None = None,
    ) -> AsyncIterator[Event]:
        """Record a person's decision on a waiting call, then run or deny the call.

        The session keeps the decision, who made it and any edited arguments; what an
        application need not store, and when to keep the request, is under ``ToolApprovalRequest``.
        """
        request = copy_public_tool_approval_request(request)
        decision_under_way(request.session_id)
        session_id = await self._resolve_public_session_id(request.session_id)
        decision_under_way(session_id)
        await self._recovery_coordinator.require_human_review_resolution_authority(
            session_id,
            request.review_reference,
        )
        request = request.model_copy(
            update={
                "session_id": session_id,
                "approval_id": await self._resolve_public_action_linkage(
                    session_id=session_id,
                    value=request.approval_id,
                    field_name="approval_id",
                ),
                "tool_round_id": await self._resolve_public_action_linkage(
                    session_id=session_id,
                    value=request.tool_round_id,
                    field_name="tool_round_id",
                ),
                "tool_call_id": await self._resolve_public_action_linkage(
                    session_id=session_id,
                    value=request.tool_call_id,
                    field_name="tool_call_id",
                ),
            },
        )
        stream = self._resolve_tool_approval_private(request, participant_context=context)
        del request
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                yield await self._project_emitted_event_for_public_api(event)

    @_admitted_entrance
    async def resolve_provider_operation(
        self,
        request: ProviderOperationResolutionRequest,
        *,
        context: CollaborationAccessContext | None = None,
    ) -> AsyncIterator[Event]:
        """Resolve unavailable provider work by explicit fallback retry or failure."""

        if type(request) is not ProviderOperationResolutionRequest:
            raise TypeError(
                "Runtime provider-operation resolution requires a "
                "ProviderOperationResolutionRequest."
            )
        session_id = await self._resolve_public_session_id(request.session_id)
        request = copy_provider_operation_resolution_request(
            request,
            session_id=session_id,
        )
        session = await self.session_store.load(session_id)
        if session is not None:
            await self._require_participant_execution(session, context)
        allow_terminal_failure_replay = request.action is ProviderOperationResolutionAction.FAIL
        (
            task_id,
            task_session_instance_id,
            replay_events,
        ) = await self._session_tasks.prepare_continuation_recovery_authority(
            require_ordinary_execution=self._require_ordinary_recovery_execution,
            session_id=request.session_id,
            task_worker_id=request.task_worker_id,
            task_handoff_id=request.task_handoff_id,
            allow_terminal_failure_replay=allow_terminal_failure_replay,
        )
        if replay_events is not None:
            for event in replay_events:
                yield await self._project_emitted_event_for_public_api(event)
            return
        # An elected task continuation carries the disposition's successor
        # authority into its own recovery protocol below. Generic recovery
        # cannot substitute for that worker/handoff authority. An exact retry
        # of an accepted disposition is a receipt replay: the coordinator
        # returns the recorded resolution without continuing the session, so
        # it must not wait for (or take over) the execution that disposition
        # started.
        if session is not None and not await self._is_provider_resolution_replay(request):
            recovery = self._session_recovery
            # Files of the ended turn are saved for a task's continuation as well.
            recover = (
                recovery.recover_abandoned_execution
                if task_id is None
                else recovery.save_owed_files
            )
            for event in await recover(session, participant_context=context):
                yield await self._project_emitted_event_for_public_api(event)
        session_id = request.session_id
        task_worker_id = request.task_worker_id
        task_handoff_id = request.task_handoff_id
        stream = self._recovery_coordinator.resolve_provider_operation(
            request,
            participant_context=context,
            task_id=task_id,
            task_handoff_id=task_handoff_id,
            before_mutation=lambda: self._require_continuation_recovery_execution(
                session_id=session_id,
                participant_context=context,
                session_instance_id=task_session_instance_id,
                task_id=task_id,
                task_worker_id=task_worker_id,
                admit_session=True,
                task_handoff_id=task_handoff_id,
                allow_terminal_failure_replay=allow_terminal_failure_replay,
            ),
            after_admission=(
                None
                if task_id is None
                else lambda: self._session_tasks.require_continuation_task_authority(
                    session_id=session_id,
                    session_instance_id=task_session_instance_id,
                    task_id=task_id,
                    task_worker_id=task_worker_id,
                    task_handoff_id=task_handoff_id,
                    allow_terminal_failure_replay=allow_terminal_failure_replay,
                )
            ),
        )
        del request
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                yield await self._project_emitted_event_for_public_api(event)

    async def _is_provider_resolution_replay(
        self, request: ProviderOperationResolutionRequest
    ) -> bool:
        existing = await load_provider_operation_resolution(
            self.session_store, request.session_id, request.stage_id
        )
        if existing is None:
            return False
        prepared = prepare_provider_operation_resolution_request(
            request, redactor=self._secret_redactor
        )
        return existing.record.request_digest == provider_operation_resolution_request_digest(
            prepared
        )

    @says_closed
    @says_early
    async def _resolve_tool_approval_private(
        self,
        request: ToolApprovalRequest,
        *,
        participant_context: CollaborationAccessContext | None = None,
        stored: StoredApproval | None = None,
    ) -> AsyncGenerator[Event, None]:
        if type(request) is not ToolApprovalRequest:
            raise TypeError("Runtime approval resolution requires a ToolApprovalRequest.")
        request = copy_tool_approval_request(request)
        session = await self.session_store.load(request.session_id)
        if session is not None:
            await self._require_participant_execution(session, participant_context)
            request, read = await stored_approvals.as_decided(self, request)
        if replayed := await stranded.replay_stranded_denial(self, session, request, stored):
            for event in replayed:
                yield event
            return
        approval_failure_identity = stored_approvals.failure_identity(request, stored)
        (
            task_id,
            task_session_instance_id,
            replay_events,
        ) = await self._session_tasks.prepare_continuation_recovery_authority(
            require_ordinary_execution=self._require_ordinary_recovery_execution,
            session_id=request.session_id,
            task_worker_id=request.task_worker_id,
            task_handoff_id=request.task_handoff_id,
            approval_failure_identity=approval_failure_identity,
        )
        if replay_events is not None:
            for event in replay_events:
                yield event
            return
        # As for provider resolution, an elected task continuation keeps its own
        # recovery and approval-failure replay authority (approval-close and
        # task-failure receipts); generic recovery must not fence it first.
        if session is not None:
            recovery = self._session_recovery
            # Files of the ended turn are saved for a task's continuation as well.
            recover = (
                recovery.recover_abandoned_execution
                if task_id is None
                else recovery.save_owed_files
            )
            for event in await recover(session, participant_context=participant_context):
                yield event
        await stored_approvals.require_continuable(self, request, stored)
        try:
            deadline_plan = (
                None
                if session is None
                else await plan_continuation_deadline(
                    self, session, request, participant_context=participant_context, read=read
                )
            )
        except ExecutionDeadlineExceeded as refusal:
            if stored or task_id is not None or request.decision is not ToolApprovalDecision.DENY:
                raise
            for event in await self._incomplete_recovery.deny_stranded_approval(
                request,
                refusal=refusal,
                require_review=self._recovery_coordinator.require_tool_approval_review,
            ):
                yield event
            await self._event_writer.recover_persisted_side_effects()
            return
        session_id = request.session_id
        task_worker_id = request.task_worker_id
        task_handoff_id = request.task_handoff_id
        admission = DeadlineOutcomeAdmission()
        stream = self._recovery_coordinator.resolve_tool_approval(
            on_admitted=admission.observe,
            request=request,
            stored=stored,
            participant_context=participant_context,
            task_id=task_id,
            before_mutation=lambda: self._require_continuation_recovery_execution(
                participant_context=participant_context,
                session_id=session_id,
                session_instance_id=task_session_instance_id,
                task_id=task_id,
                task_worker_id=task_worker_id,
                task_handoff_id=task_handoff_id,
                admit_session=True,
                approval_failure_identity=approval_failure_identity,
            ),
            after_admission=after_settle_admission(
                self.session_store,
                deadline_plan,
                admission,
                None
                if task_id is None
                else lambda: self._session_tasks.require_continuation_task_authority(
                    session_id=session_id,
                    session_instance_id=task_session_instance_id,
                    task_id=task_id,
                    task_worker_id=task_worker_id,
                    task_handoff_id=task_handoff_id,
                    approval_failure_identity=approval_failure_identity,
                ),
            ),
        )
        denial = None if stored or task_id else request  # see deny_when_stranded below
        del request
        stream = await self._resource_session_stream.restore(stream, session_id)
        # Time the continuation under the planned deadline; it is stored at admission.
        timed = session if deadline_plan is None else deadline_plan.timed_session()
        stream = continuation_deadline_outcome(
            stream, self.session_store, timed, admission=admission
        )
        stream = stranded.deny_when_stranded(stream, self, denial)
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                yield event
        await self._event_writer.recover_persisted_side_effects()

    @_admitted_entrance
    @execution_owned_by("recovery")
    async def recover_tool_approval(
        self,
        request: ToolApprovalRecoveryRequest,
        *,
        context: CollaborationAccessContext | None = None,
    ) -> AsyncIterator[Event]:
        if type(request) is not ToolApprovalRecoveryRequest:
            raise TypeError("Runtime approval recovery requires a ToolApprovalRecoveryRequest.")
        session_id = await self._resolve_public_session_id(request.session_id)
        await self._recovery_coordinator.require_human_review_resolution_authority(
            session_id, request.review_reference
        )
        request = copy_tool_approval_recovery_request(request).model_copy(
            update={
                "session_id": session_id,
                "approval_id": await self._resolve_public_action_linkage(
                    session_id=session_id,
                    value=request.approval_id,
                    field_name="approval_id",
                ),
                "tool_round_id": await self._resolve_public_action_linkage(
                    session_id=session_id,
                    value=request.tool_round_id,
                    field_name="tool_round_id",
                ),
                "tool_call_id": await self._resolve_public_action_linkage(
                    session_id=session_id,
                    value=request.tool_call_id,
                    field_name="tool_call_id",
                ),
            },
        )
        stream = self._recover_tool_approval_private(request, participant_context=context)
        del request
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                yield await self._project_emitted_event_for_public_api(event)

    @says_closed
    async def _recover_tool_approval_private(
        self,
        request: ToolApprovalRecoveryRequest,
        *,
        participant_context: CollaborationAccessContext | None = None,
    ) -> AsyncGenerator[Event, None]:
        if type(request) is not ToolApprovalRecoveryRequest:
            raise TypeError("Runtime approval recovery requires a ToolApprovalRecoveryRequest.")
        request = copy_tool_approval_recovery_request(request)
        session = await self.session_store.load(request.session_id)
        deadline_settlement = session is not None and session.execution_deadline.expired
        if session is not None:
            await self._require_participant_execution(session, participant_context)
        (
            task_id,
            task_session_instance_id,
            replay_events,
        ) = await self._session_tasks.prepare_continuation_recovery_authority(
            require_ordinary_execution=self._require_ordinary_recovery_execution,
            session_id=request.session_id,
            task_worker_id=request.task_worker_id,
            task_handoff_id=request.task_handoff_id,
            allow_deadline_settlement=deadline_settlement,
        )
        if replay_events is not None:
            for event in replay_events:
                yield event
            return
        session_id = request.session_id
        task_worker_id = request.task_worker_id
        task_handoff_id = request.task_handoff_id
        stream = self._recovery_coordinator.recover_tool_approval_request(
            request=request,
            participant_context=participant_context,
            task_id=task_id,
            before_mutation=lambda: self._require_continuation_recovery_execution(
                participant_context=participant_context,
                session_id=session_id,
                session_instance_id=task_session_instance_id,
                task_id=task_id,
                task_worker_id=task_worker_id,
                task_handoff_id=task_handoff_id,
                allow_deadline_settlement=deadline_settlement,
                admit_session=True,
            ),
            after_admission=(
                None
                if task_id is None
                else lambda: self._session_tasks.require_continuation_task_authority(
                    session_id=session_id,
                    session_instance_id=task_session_instance_id,
                    task_id=task_id,
                    task_worker_id=task_worker_id,
                    task_handoff_id=task_handoff_id,
                    allow_deadline_settlement=deadline_settlement,
                )
            ),
        )
        del request
        stream = await self._resource_session_stream.restore(stream, session_id)
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                yield event

    @_tracked_entrance
    async def inspect_tool_effect(
        self, session_id: str, *, tool_round_id: str, tool_call_id: str
    ) -> ToolEffectReconciliationTarget:
        """Inspect an external call without claiming work or validating a receipt.

        Use round/call identifiers from public events. The snapshot may become
        stale; submission never refreshes its versions or grants retry authority.
        """
        private_session_id = await self._resolve_public_session_id(session_id)
        public_ids = {
            "tool_round_id": require_clean_nonblank(tool_round_id, "tool_round_id"),
            "tool_call_id": require_clean_nonblank(tool_call_id, "tool_call_id"),
        }
        if any(self._secret_redactor.redact_text(value) != value for value in public_ids.values()):
            raise ToolEffectConflict("Inspection requires safe public event identifiers.")
        private_ids = {
            name: await self._resolve_public_action_linkage(
                session_id=private_session_id, value=value, field_name=name
            )
            for name, value in public_ids.items()
        }
        target = await self._recovery_coordinator.inspect_tool_effect_target(
            session_id=private_session_id, **private_ids
        )
        if self._secret_redactor.redact_text(target.tool_name) != target.tool_name:
            raise ToolEffectConflict("The tool identity cannot be safely exposed.")
        codec = self._require_public_authority_alias_codec()
        return ToolEffectReconciliationTarget.model_validate(
            {
                **target.model_dump(),
                **public_ids,
                "session_id": self.project_session_id_for_exposure(private_session_id),
                **{
                    name: codec.encode(
                        getattr(target, name), field_name=name, session_id=private_session_id
                    )
                    for name in ("session_instance_id", "idempotency_key")
                },
            }
        )

    @_admitted_entrance
    async def reconcile_tool_effect(
        self,
        request: ToolEffectReconciliationRequest,
        *,
        context: CollaborationAccessContext | None = None,
    ) -> AsyncIterator[Event]:
        """Validate external evidence and continue an existing uncertain tool call."""
        if type(request) is not ToolEffectReconciliationRequest:
            raise TypeError("Effect reconciliation requires an exact reconciliation request.")
        request = ToolEffectReconciliationRequest(
            **{
                name: getattr(request, name)
                for name in ToolEffectReconciliationRequest.model_fields
            }
        )
        session_id = await self._resolve_public_session_id(request.session_id)
        round_id = await self._resolve_public_action_linkage(
            session_id=session_id, value=request.tool_round_id, field_name="tool_round_id"
        )
        call_id = await self._resolve_public_action_linkage(
            session_id=session_id, value=request.tool_call_id, field_name="tool_call_id"
        )
        resolved_identities = {}
        response = request.user_input_response
        if response is not None:
            if response.session_id != request.session_id or (
                response.task_worker_id != request.task_worker_id
                or response.task_handoff_id != request.task_handoff_id
            ):
                raise ToolEffectConflict(
                    "User-input continuation has different session/task authority."
                )
            response = copy_user_input_response(response).model_copy(
                update={
                    "session_id": session_id,
                    "input_id": await self._resolve_public_action_linkage(
                        session_id=session_id, value=response.input_id, field_name="input_id"
                    ),
                }
            )
        aliased_fields = [
            name
            for name in ("session_instance_id", "idempotency_key")
            if parse_public_authority_alias(getattr(request, name)) is not None
        ]
        if aliased_fields:
            target = await self._recovery_coordinator.inspect_tool_effect_target(
                session_id=session_id, tool_round_id=round_id, tool_call_id=call_id
            )
            codec = self._require_public_authority_alias_codec()
            for name in aliased_fields:
                if not codec.matches(
                    getattr(request, name),
                    getattr(target, name),
                    field_name=name,
                    session_id=session_id,
                ):
                    raise ToolEffectConflict("Effect identity alias conflicts with its call.")
                resolved_identities[name] = getattr(target, name)
        receipt = request.receipt
        if receipt is not None:
            receipt = ToolEffectReceipt.model_validate(
                {
                    name: call_id
                    if name == "tool_call_id"
                    else resolved_identities.get(name, getattr(receipt, name))
                    for name in ToolEffectReceipt.model_fields
                }
            )
        request = ToolEffectReconciliationRequest.model_validate(
            {
                **{
                    name: getattr(request, name)
                    for name in ToolEffectReconciliationRequest.model_fields
                },
                "session_id": session_id,
                "tool_round_id": round_id,
                "tool_call_id": call_id,
                **resolved_identities,
                "receipt": receipt,
                "user_input_response": response,
            }
        )
        stream = self._recover_tool_round_private(request, participant_context=context)
        del request
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                yield await self._project_emitted_event_for_public_api(event)

    @_admitted_entrance
    @execution_owned_by("recovery")
    async def recover_tool_round(
        self,
        request: ToolRoundRecoveryRequest,
        *,
        context: CollaborationAccessContext | None = None,
    ) -> AsyncIterator[Event]:
        if type(request) is not ToolRoundRecoveryRequest:
            raise TypeError("Runtime tool round recovery requires a ToolRoundRecoveryRequest.")
        session_id = await self._resolve_public_session_id(request.session_id)
        request = copy_tool_round_recovery_request(request).model_copy(
            update={
                "session_id": session_id,
                "round_id": await self._resolve_public_action_linkage(
                    session_id=session_id,
                    value=request.round_id,
                    field_name="tool_round_id",
                ),
                "tool_call_id": await self._resolve_public_action_linkage(
                    session_id=session_id,
                    value=request.tool_call_id,
                    field_name="tool_call_id",
                ),
            },
        )
        stream = self._recover_tool_round_private(request, participant_context=context)
        del request
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                yield await self._project_emitted_event_for_public_api(event)

    @says_closed
    async def _recover_tool_round_private(
        self,
        request: ToolRoundRecoveryRequest | ToolEffectReconciliationRequest,
        *,
        participant_context: CollaborationAccessContext | None = None,
    ) -> AsyncGenerator[Event, None]:
        """Recover a crashed ordinary tool round with an operator-verified outcome.

        A tool call in a non-approval round started but recorded no terminal event
        (a crash mid-tool), so an automatic resume would close it as an
        unknown-outcome failure. The caller supplies the externally verified outcome
        for that `tool_call_id`; Cayu persists it as the call's terminal result and
        never re-runs the tool. One call per invocation: if other
        started-but-unresolved calls remain, the session returns to INTERRUPTED with
        `manual_recovery_required` naming the next call; otherwise the round closes
        from the recorded outcomes and the model loop continues. A crashed round can
        leave the session FAILED (an in-process persistence error) or in a stale live
        status (a process kill), so FAILED and RUNNING are accepted alongside
        INTERRUPTED. An existing INTERRUPTING transition wins rather than being
        reopened by recovery. The in-process claim registered while this recovery
        streams blocks duplicate work in this process, while a durable recovery
        claim serializes other workers and fences an expired owner. If this call
        fails after claiming a stale live session, the session closes to the
        resumable INTERRUPTED state. When the recovered terminal event is already
        durable, the evidence remains authoritative: do not retry the same
        `tool_call_id` — `resume(...)` finishes the round from the persisted outcome.
        """
        if type(request) is ToolEffectReconciliationRequest:
            request = ToolEffectReconciliationRequest(
                **{
                    name: getattr(request, name)
                    for name in ToolEffectReconciliationRequest.model_fields
                }
            )
        elif type(request) is ToolRoundRecoveryRequest:
            request = copy_tool_round_recovery_request(request)
        else:
            raise TypeError("Runtime tool round recovery requires a ToolRoundRecoveryRequest.")
        session = await self.session_store.load(request.session_id)
        deadline_settlement = session is not None and session.execution_deadline.expired
        if session is not None:
            await self._require_participant_execution(session, participant_context)
        if type(request) is ToolEffectReconciliationRequest:
            replay = await self._recovery_coordinator.replay_consumed_tool_effect(request)
            if replay is not None:
                yield replay
                return
        (
            task_id,
            task_session_instance_id,
            replay_events,
        ) = await self._session_tasks.prepare_continuation_recovery_authority(
            require_ordinary_execution=self._require_ordinary_recovery_execution,
            session_id=request.session_id,
            task_worker_id=request.task_worker_id,
            task_handoff_id=request.task_handoff_id,
            allow_deadline_settlement=deadline_settlement,
        )
        if replay_events is not None:
            for event in replay_events:
                yield event
            return
        if session is not None:
            for event in await self._session_recovery.save_owed_files(
                session, participant_context=participant_context
            ):
                yield event
        session_id = request.session_id
        task_worker_id = request.task_worker_id
        task_handoff_id = request.task_handoff_id
        stream = self._recovery_coordinator.recover_tool_round_request(
            task_id=task_id,
            request=request,
            participant_context=participant_context,
            before_mutation=lambda: self._require_continuation_recovery_execution(
                participant_context=participant_context,
                session_id=session_id,
                session_instance_id=task_session_instance_id,
                task_id=task_id,
                task_worker_id=task_worker_id,
                task_handoff_id=task_handoff_id,
                allow_deadline_settlement=deadline_settlement,
                admit_session=True,
            ),
            after_admission=(
                None
                if task_id is None
                else lambda: self._session_tasks.require_continuation_task_authority(
                    session_id=session_id,
                    session_instance_id=task_session_instance_id,
                    task_id=task_id,
                    task_worker_id=task_worker_id,
                    task_handoff_id=task_handoff_id,
                    allow_deadline_settlement=deadline_settlement,
                )
            ),
        )
        del request
        stream = await self._resource_session_stream.restore(stream, session_id)
        async with _close_delegated_event_stream(stream) as owned_stream:
            async for event in owned_stream:
                yield event

    def scoped_event_emitter(
        self,
        *,
        event_types: Iterable[EventType | str],
    ) -> Callable[[Event], Awaitable[Event]]:
        """Return an out-of-band emitter constrained to specific event types."""
        allowed = frozenset(str(event_type) for event_type in event_types)
        if not allowed:
            raise ValueError("scoped_event_emitter requires at least one event type.")

        async def emit(event: Event) -> Event:
            if str(event.type) not in allowed:
                raise ValueError(f"Event type {event.type!r} is not allowed for this emitter.")
            return await self.emit_event(event)

        return emit

    def _workflow_event_emitter(
        self,
        session_id: str,
    ) -> Callable[[list[Event]], Awaitable[list[Event]]]:
        """Return a trusted private emitter for workflow-owned runtime internals.

        Results remain private authority because workflow execution feeds them
        back into runtime control flow. Public callers use ``emit_event`` or the
        server projection boundary instead.
        """

        async def emit(events: list[Event]) -> list[Event]:
            event_batches.validate_workflow_event_batch(events, allow_cayu_internal=True)
            return await self._event_writer.emit_many(session_id, events)

        return emit

    def _workflow_step_reserver(
        self,
        session_id: str,
        workflow_name: str,
    ) -> Callable[[Event, str], Awaitable[bool]]:
        """Return the atomic reservation boundary for one workflow journal."""

        async def reserve(event: Event, attempt_id: str) -> bool:
            event_batches.validate_workflow_event_batch([event], allow_cayu_internal=True)
            if event.session_id != session_id:
                raise ValueError("Workflow reservation event has the wrong session_id.")
            return await self._event_writer.reserve_workflow_step_started(
                event,
                workflow_name=workflow_name,
                attempt_id=attempt_id,
            )

        return reserve

    @_tracked_entrance
    async def emit_event(self, event: Event) -> Event:
        """Publish an event to the session store and all sinks.

        Low-level seam for runtime-owned out-of-band session events. Prefer
        ``scoped_event_emitter`` when handing an emitter to a component. Redaction
        is applied by the sinks; callers must not place raw secrets in the payload.
        """
        emitted = await self._emit_event_private(event)
        return await self._project_emitted_event_for_public_api(emitted)

    @_tracked_entrance
    async def _emit_event_private(self, event: Event) -> Event:
        if not isinstance(event, Event):
            raise TypeError("emit_event requires an Event instance.")
        emitted = await self._event_writer.emit(event)
        self._session_control.queue_out_of_band_event(emitted)
        return emitted

    @_tracked_entrance
    async def emit_events(self, session_id: str, events: list[Event]) -> list[Event]:
        """Persist events for one session and fan them out to runtime sinks.

        Restricted to the ``workflow.`` and ``custom.`` namespaces: runtime
        event namespaces encode Cayu-owned lifecycle and accounting evidence,
        so application callers must not forge them even though every accepted
        batch uses the same durable budget/sink handoff.
        """
        event_batches.validate_workflow_event_batch(events, allow_cayu_internal=False)
        emitted = await self._event_writer.emit_many(session_id, events)
        return [await self._project_emitted_event_for_public_api(event) for event in emitted]


def _artifact_store(registered_environment: runtime_records.RegisteredEnvironment | None) -> Any:
    if registered_environment is None:
        return None
    return registered_environment.environment.artifact_store
