"""In-process task storage with store-owned state, locking and atomic transitions."""

from __future__ import annotations

import asyncio
from bisect import bisect_left, bisect_right, insort
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timedelta
from decimal import Decimal
from itertools import islice
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NamedTuple, cast
from uuid import uuid4

from cayu._resource_store_surface import model_store_surface
from cayu.tasks._concurrency_keys import DISPATCH_KEY_PREFIX, is_dispatch_key
from cayu.tasks._series_store import (
    advance_series,
    advances_after,
    as_withdrawn,
    finished_occurrence,
    keeps_queued,
    leftover_occurrence,
    needs_occurrence,
    paused_series_state,
    saved_series_state,
    series_page,
    withdrawable,
    withdrawal,
)
from cayu.tasks.continuation_claims import (
    TaskContinuationExpectation,
    prepare_continuation_expectation,
    require_expected_continuation,
)
from cayu.tasks.series import TaskSeries, TaskSeriesReconciliation, TaskSeriesState
from cayu.tasks.single_worker import SingleWorkerDeclaration
from cayu.tasks.worker_stops import TaskWorkerStop

if TYPE_CHECKING:
    from cayu.tasks.graphs import (
        TaskGraphCreate,
        TaskGraphCreationReceipt,
        TaskGraphEvent,
        TaskGraphMember,
        TaskGraphSnapshot,
    )
    from cayu.tasks.groups import (
        TaskGroupCreate,
        TaskGroupCreationReceipt,
        TaskGroupEvent,
        TaskGroupInvocationObligation,
        TaskGroupQuiescenceResolution,
        TaskGroupQuiescenceStatus,
        TaskGroupSnapshot,
    )
    from cayu.tasks.handler_cancellation import TaskStopRequest
    from cayu.tasks.operations import TaskCreationOperation
    from cayu.tasks.restart import AbandonedTaskRestartRequest
from cayu._clock import normalize_utc_datetime, utc_clock
from cayu._validation import copy_durable_json_object, revalidate_model_input
from cayu._validation import require_durable_clean_nonblank as require_clean_nonblank
from cayu.budgets.aggregates import (
    _IN_MEMORY_AGGREGATE_CANCELLATION_INTERVAL,
    EXACT_AGGREGATE,
    _cooperate_with_in_memory_aggregate_cancellation,
)
from cayu.runtime._task_lease_authority import managed_task_lease_mutation
from cayu.runtime.local_execution_attempts import (
    LocalExecutionAttemptAuthority,
    LocalExecutionAttemptConflict,
    LocalExecutionAttemptListCursor,
    LocalExecutionAttemptRecord,
    LocalExecutionAttemptRecoveryClaim,
    LocalExecutionAttemptSettlement,
    LocalExecutionAttemptStart,
    _copy_authenticated_local_execution_attempt_settlement,
    _copy_local_execution_attempt_authority,
    _copy_local_execution_attempt_list_cursor,
    _copy_local_execution_attempt_recovery_claim,
    _copy_local_execution_attempt_start,
    advance_local_execution_attempt_start,
    claim_local_execution_attempt_recovery_record,
    local_execution_effect_scope,
    prepare_local_execution_attempt_record,
    require_local_execution_recovery_eligible,
    require_local_execution_task_authority,
    settle_local_execution_attempt_record,
)
from cayu.runtime.service_manifest import RuntimeStoreDurability
from cayu.runtime.work_attempt_lifecycle import (
    WorkAttemptLifecycleSettlement,
    WorkAttemptPreparationHold,
    copy_work_attempt_lifecycle_settlement,
    copy_work_attempt_preparation_hold,
    work_attempt_lifecycle_settlement_sha256,
    work_attempt_preparation_hold_sha256,
)
from cayu.sessions.invocation import SessionInvocationBinding
from cayu.tasks._active_keys import TaskKeyActive, key_holder, unscoped_active_key
from cayu.tasks._cancellation import (
    _accepts_cancellation_request,
    _expired_dispatched_task_cancellation,
    _reclaim_dispatched_task,
    _reconciled_task_cancellation,
    _reconciled_task_retry_cancellation,
    _task_cancellation_requested_task,
    _task_retry_cancellation_requested_task,
    _validate_ordinary_task_terminalization_against_cancellation,
    _validated_task_cancellation,
    _validated_task_retry_cancellation,
)
from cayu.tasks._claim_fence import (
    TaskClaimFence,
    ensure_claim_fence,
    fenced_claim_lease,
    released_claim_lease,
    validate_claim_generation,
)
from cayu.tasks._deferral import (
    checked_dispatch_event,
    deferred_availability,
    deferred_recovery,
    dispatch_event_key,
    refuse_fenced_deferral,
    require_dispatch_claim,
)
from cayu.tasks._failure_scrub import (
    TaskFailureScrub,
    TaskFailureScrubResult,
    scrub_skip_reason,
    scrub_snapshot,
    scrub_task_failure,
)
from cayu.tasks._failure_scrub import (
    failure_scrub_page_limit as _failure_scrub_page_limit,
)
from cayu.tasks._lifecycle import (
    _can_attach_claimed_task,
    _copy_optional_status_payload,
    _copy_optional_status_reason,
    _copy_release_reason,
    _ensure_active_task_lease,
    _ensure_can_hold_task,
    _ensure_can_resume_task,
    _ensure_can_transition,
    _ensure_exact_owned_active_task_lease,
    _ensure_owned_active_task_lease,
    _ensure_recovered_attached_task_authority,
    _ensure_recovered_attached_task_session,
    _ensure_retry_series_queue_attempt,
    _ensure_task_handoff_authority,
    _ensure_task_terminalization_lease_authority,
    _raise_task_claim_attach_error,
    _require_active_attached_task_worker,
    _require_direct_attached_task_resume,
    claimed_execution,
    recovered_completion_execution,
    work_attempt_claim_execution,
)
from cayu.tasks._scheduling import (
    admitted_schedule,
    require_schedule_mutation,
    rescheduled_task,
    schedule_creation_digest,
    schedule_mutation_digest,
    schedule_receipt,
    schedule_revision_after,
    schedule_transition_events,
)
from cayu.tasks.access import (
    runtime_collection_read,
    runtime_task_creation,
    runtime_task_mutation,
    visible_blocking_task,
)
from cayu.tasks.admission import (
    WORK_ATTEMPT_RENEWABLE_STATES,
    AdmittedCompletionProposalRequest,
    WorkAttemptAdmission,
    WorkAttemptAdmissionActivate,
    WorkAttemptAdmissionConflict,
    WorkAttemptAdmissionPrepare,
    WorkAttemptAdmissionState,
    WorkAttemptContinuationContext,
    WorkAttemptExecutionClaim,
    WorkAttemptExecutionClaimLost,
    WorkAttemptExecutionClaimRequest,
    WorkAttemptExecutionEntryDisposition,
    WorkAttemptExecutionEntryRequest,
    WorkAttemptExecutionEntryResult,
    WorkAttemptExecutionStopRequest,
    WorkAttemptRecoveryActivate,
    _WorkAttemptConcurrencyKeyBusy,
    copy_admitted_completion_proposal_request,
    copy_work_attempt_admission_activate,
    copy_work_attempt_admission_prepare,
    copy_work_attempt_execution_claim_request,
    copy_work_attempt_execution_entry_request,
    copy_work_attempt_execution_stop_request,
    copy_work_attempt_recovery_activate,
    renewed_work_attempt_execution_claim,
    work_attempt_admission_prepare_matches_sha256,
    work_attempt_admission_prepare_sha256,
    work_attempt_execution_claim_request_sha256,
)
from cayu.tasks.cancellation import (
    _TASK_CANCELLATION_REQUESTED_REASON,
    TaskCancellationReconciliationRequest,
    TaskCancellationReconciliationResult,
    TaskRetryCancellationReconciliationRequest,
    _copy_task_cancellation_reconciliation_result,
    _rejected_task_cancellation_reconciliation,
    _rejected_task_retry_cancellation_reconciliation,
    _replay_task_cancellation_reconciliation,
    _replay_task_cancellation_reconciliation_rejection,
    _replay_task_retry_cancellation_reconciliation_rejection,
    _task_cancellation_reconciliation_conflict,
    _task_cancellation_reconciliation_rejection_record,
    _task_cancellation_requested,
    _task_retry_cancellation_reconciliation_conflict,
    _task_retry_cancellation_reconciliation_rejection_record,
    _task_retry_cancellation_requested,
    _task_retry_reconciliation_identity_is_bounded,
    _TaskCancellationReconciliationRejectionRecord,
    _TaskRetryCancellationReconciliationRejectionRecord,
    prepare_task_cancellation_reconciliation,
    prepare_task_retry_cancellation_reconciliation,
)
from cayu.tasks.completion_evaluations import (
    CompletionEvaluationRun,
    CompletionEvaluationRunRequest,
    CompletionEvaluationSettlementRequest,
    completion_evaluation_run_from_request,
    copy_completion_evaluation_run,
    copy_completion_evaluation_run_request,
    copy_completion_evaluation_settlement_request,
    replay_completion_evaluation_run,
    require_completion_evaluation_admission,
    settle_completion_evaluation_run_record,
)
from cayu.tasks.completion_verifier_dispatches import (
    CompletionVerifierDispatch,
    CompletionVerifierDispatchRequest,
    CompletionVerifierDispatchSettlementRequest,
    completion_verifier_dispatch_from_request,
    copy_completion_verifier_dispatch,
    copy_completion_verifier_dispatch_request,
    copy_completion_verifier_dispatch_settlement_request,
    replay_completion_verifier_dispatch,
    require_completion_verifier_dispatch_admission,
    settle_completion_verifier_dispatch_record,
)
from cayu.tasks.completion_verifier_profiles import (
    CompletionVerifierProfilePreparationRequest,
    CompletionVerifierProfileRecord,
    completion_verifier_profile_preparation_request_sha256,
    completion_verifier_profile_record_from_preparation,
    copy_completion_verifier_profile_preparation_request,
    copy_completion_verifier_profile_record,
    require_completion_verifier_profile_transition,
)
from cayu.tasks.contracts import (
    CompletionDecision,
    CompletionDecisionApplicationRequest,
    CompletionDecisionCreate,
    CompletionProposal,
    CompletionProposalCreate,
    CompletionRejectionAction,
    CompletionVerdict,
    CompletionVerificationClaim,
    CompletionVerificationClaimLost,
    CompletionVerificationClaimRequest,
    TaskCompletionDecisionRequired,
    WorkAttempt,
    WorkAttemptCreate,
    WorkCompletionConflict,
    WorkContract,
    WorkContractConflict,
    WorkContractRef,
    _GroupVerificationAdmissionRefused,
    completion_decision_application_request_sha256,
    completion_decision_request_sha256,
    completion_gap_fingerprint,
    completion_proposal_request_sha256,
    completion_verification_claim_authority_sha256,
    completion_verification_claim_request_sha256,
    copy_completion_decision_application_request,
    copy_completion_decision_create,
    copy_completion_proposal_create,
    copy_completion_verification_claim_request,
    copy_work_attempt_create,
    copy_work_contract,
    copy_work_contract_ref,
    validate_completion_decision_contract,
    validate_work_completion_idempotency_key,
    validate_work_completion_linked_id,
    work_attempt_request_sha256,
)
from cayu.tasks.creation import (
    TaskCreate,
    TaskInvocationSnapshot,
    _copy_optional_session_binding,
    _copy_required_session_binding,
    _running_task_from_create,
    _task_from_create,
    _task_invocation_for_attachment,
    _task_session_id_for_start,
    _task_session_instance_for_attachment,
    copy_task_create,
)
from cayu.tasks.groups import TaskGroupConflict
from cayu.tasks.handoff import (
    _TASK_INTERRUPTED_HANDOFF_RECOVERY_MAX_PAGE_SIZE,
    InterruptedTaskContinuationClaimPage,
    TaskInterruptedHandoffConflict,
    TaskInterruptedHandoffReceipt,
    TaskInterruptedHandoffRequest,
    _copy_interrupted_task_handoff_receipt,
    _interrupted_task_continuation_handoff_id_sha256,
    _replay_interrupted_task_handoff_receipt,
    _require_interrupted_task_handoff_authority,
    prepare_interrupted_task_continuation_claim_page,
    prepare_interrupted_task_handoff,
    prepare_interrupted_task_handoff_candidate_page,
    prepare_interrupted_task_handoff_receipt_lookup,
    prepare_parked_handoff_page,
    require_parked_continuation_trigger,
)
from cayu.tasks.index import (
    TaskIndexPredicate,
    TaskIndexQuery,
    TaskIndexResult,
    TaskSearchMatch,
)
from cayu.tasks.queries import (
    TaskAggregateFilter,
    TaskOperationalSnapshot,
    TaskOrder,
    TaskQuery,
    TaskStatusCounts,
    _ensure_claim_query_supported,
    _sort_tasks,
    _task_matches,
    _task_matches_claim_filter,
    _work_attempt_discovery_query,
    copy_task_aggregate_filter,
    copy_task_query,
    latest_tasks_key_path,
    select_latest_tasks,
    task_query_from_aggregate_filter,
)
from cayu.tasks.records import (
    Task,
    TaskClaimLost,
    TaskSessionClosureClaim,
    TaskStatus,
    _validate_positive_int,
    copy_task,
    copy_task_session_closure_claim,
)
from cayu.tasks.retry import (
    TaskRetrySettlementRequest,
    TaskRetrySettlementResult,
    _cancelled_task_retry_settlement,
    _claimed_task_retry_attempt_elapsed,
    _elapsed_claimed_task_retry_settlement,
    _expired_task_retry_settlement,
    _replay_task_retry_cancellation_reconciliation,
    _replay_task_retry_settlement,
    _scheduled_task_nonexecution,
    _settled_task_retry_attempt,
    _task_retry_attempt_elapsed,
    _task_retry_events,
    _validated_task_retry_terminal_accounting,
    prepare_task_retry_settlement,
)
from cayu.tasks.retry_budgets import (
    TaskRetryKeyState,
    admit_task_retry_key,
    expire_task_retry_key,
    observe_task_retry_key_transition,
    raise_task_retry_key_closed,
    retry_key_task_holds,
    task_event_retry_refusal,
    task_retry_key_request,
    warn_implicit_event_budget,
)
from cayu.tasks.retry_budgets import unscoped_task_retry_key as _unscoped_task_retry_key
from cayu.tasks.scheduling import (
    TaskRescheduleRequest,
    TaskScheduleCancelRequest,
    TaskScheduleConflict,
    TaskScheduleEligibility,
    TaskScheduleEvent,
    TaskScheduleEventType,
    TaskScheduleReceipt,
    TaskScheduleWakeup,
    task_schedule_eligibility,
)
from cayu.tasks.store import TaskReclaimResult, TaskStore
from cayu.tasks.terminalization import (
    TaskTerminalizationConflict,
    TaskTerminalizationReceipt,
    TaskTerminalizationRequest,
    TaskTerminalKind,
    _replay_task_terminalization_receipt,
    prepare_task_terminalization,
    prepare_task_terminalization_receipt_lookup,
)
from cayu.tasks.topology import (
    TaskTopologyInconsistent,
    TaskTopologyNode,
    TaskTopologyQuery,
    TaskTopologyStoreResult,
    _allocate_task_topology_branch_limits,
    _bounded_optional_task_topology_parent_id,
    _validate_task_topology_ancestry,
    build_task_topology_result,
    decode_task_topology_cursor,
)
from cayu.tasks.work_receipts import (
    CompletionDecisionApplicationReceipt,
    WorkAttemptLifecycleReceipt,
    WorkAttemptPreparationHoldReceipt,
)

# Statuses whose unadmitted schedule the expiry sweep settles; the wakeup
# observation must report exactly these.
_UNADMITTED_SCHEDULE_STATUSES = frozenset(
    {
        TaskStatus.PENDING,
        TaskStatus.WAITING_DEPENDENCIES,
        TaskStatus.WAITING_GROUP,
        TaskStatus.PAUSED,
        TaskStatus.BLOCKED,
        TaskStatus.NEEDS_ATTENTION,
    }
)


class _PreparedMemoryTaskWrite(NamedTuple):
    task: Task
    prior: Task | None
    events: tuple[TaskScheduleEvent, ...]


@model_store_surface("tasks")
class InMemoryTaskStore(TaskStore):
    """In-process task store for tests, local development, and examples."""

    task_access_version: ClassVar[int | None] = 1

    @runtime_collection_read
    async def task_replay_sources_for_session(
        self,
        session_id: str,
        session_instance_id: str,
        root_invocation_id: str,
    ) -> list[Task]:
        from cayu.tasks.operations import checked_replay_sources

        async with self._lock:
            matches = []
            for _, task_id in self._task_keys_by_session.get(session_id, ()):
                task = self._tasks[task_id]
                if task.session_instance_id == session_instance_id and (
                    task.invocation.root_invocation_id == root_invocation_id
                ):
                    matches.append(task)
                    if len(matches) == 2:
                        break
            return checked_replay_sources(matches)

    supports_task_creation_operations: ClassVar[bool] = True

    supports_delayed_availability: ClassVar[bool] = True
    supports_task_graphs: ClassVar[bool] = True
    records_task_operation_ids: ClassVar[bool] = True
    supports_task_groups: ClassVar[bool] = True
    supports_task_group_quiescence: ClassVar[bool] = True

    async def list_task_group_reconciliation_candidates(
        self,
        *,
        after_group_id: str | None = None,
        limit: int = 100,
    ) -> list[str]:
        from cayu.tasks._memory_groups import reconciliation_candidates

        return await reconciliation_candidates(self, after_group_id=after_group_id, limit=limit)

    async def _settle_task_group_execution(self, task: Task) -> None:
        from cayu.tasks._memory_groups import settle_execution

        await settle_execution(self, task)

    async def _task_group_cancellation_requested(self, task_id: str) -> bool:
        from cayu.tasks._memory_groups import cancellation_requested

        return await cancellation_requested(self, task_id)

    async def _task_group_retains_execution(self, task_id: str) -> bool:
        from cayu.tasks._memory_groups import retains_execution

        return await retains_execution(self, task_id)

    async def _observe_task_group_invocation(
        self, invocation: TaskGroupInvocationObligation
    ) -> None:
        from cayu.tasks._memory_groups import observe_invocation

        await observe_invocation(self, invocation)

    async def _observe_task_group_result_resolution(
        self, task_id: str, decision_id: str, owner_id: str, *, settled: bool
    ) -> None:
        from cayu.tasks._memory_groups import observe_result_resolution

        await observe_result_resolution(self, task_id, decision_id, owner_id, settled=settled)

    async def reconcile_task_group(self, group_id: str) -> TaskGroupSnapshot:
        from cayu.tasks._memory_groups import reconcile

        return await reconcile(self, group_id)

    async def resolve_task_group_quiescence(
        self,
        request: TaskGroupQuiescenceResolution,
    ) -> TaskGroupSnapshot:
        from cayu.tasks._memory_groups import reconcile

        return await reconcile(self, request.group_id, resolution=request)

    @runtime_task_creation
    async def create_task_group(self, request: TaskGroupCreate) -> TaskGroupCreationReceipt:
        from cayu.tasks._memory_groups import create_group

        return await create_group(self, request, submitted_digest=request._submitted_request_sha256)

    @runtime_collection_read
    async def load_task_group(self, group_id: str) -> TaskGroupSnapshot | None:
        from cayu.tasks._memory_groups import load_group

        return await load_group(self, group_id)

    @runtime_collection_read
    async def list_task_group_events(
        self, group_id: str, *, after_sequence: int = 0, limit: int = 100
    ) -> list[TaskGroupEvent]:
        from cayu.tasks._memory_groups import list_events

        return await list_events(self, group_id, after_sequence=after_sequence, limit=limit)

    async def list_task_groups(
        self,
        *,
        quiescence_statuses: Sequence[TaskGroupQuiescenceStatus] | None = None,
        after_group_id: str | None = None,
        limit: int = 100,
    ) -> list[TaskGroupSnapshot]:
        from cayu.tasks._memory_groups import list_groups

        return await list_groups(
            self,
            quiescence_statuses=quiescence_statuses,
            after_group_id=after_group_id,
            limit=limit,
        )

    @runtime_collection_read
    async def find_task_group_id(self, task_id: str) -> str | None:
        from cayu.tasks._memory_groups import find_group_id

        return await find_group_id(self, task_id)

    supports_release_reasons: ClassVar[bool] = True
    supports_task_scheduling: ClassVar[bool] = True
    supports_lease_clock: ClassVar[bool] = True
    supports_task_topology: ClassVar[bool] = True
    supports_idempotent_terminalization: ClassVar[bool] = True
    supports_attached_task_recovery_terminalization: ClassVar[bool] = True
    supports_interrupted_task_handoffs: ClassVar[bool] = True
    supports_exact_interrupted_task_handoffs: ClassVar[bool] = True
    supports_bound_interrupted_task_handoffs: ClassVar[bool] = True
    supports_parked_interrupted_task_handoffs: ClassVar[bool] = True
    supports_task_cancellation_reconciliation: ClassVar[bool] = True
    supports_task_retry_series: ClassVar[bool] = True
    supports_task_retry_keys: ClassVar[bool] = True
    supports_task_series: ClassVar[bool] = True
    supports_single_worker_declarations: ClassVar[bool] = True
    supports_task_worker_stops: ClassVar[bool] = True
    supports_task_event_execution: ClassVar[bool] = True
    supports_verified_work_contracts: ClassVar[bool] = True
    supports_completion_verifier_dispatches: ClassVar[bool] = True
    supports_completion_evaluations: ClassVar[bool] = True
    supports_work_attempt_admission: ClassVar[bool] = True
    supports_verified_task_worker: ClassVar[bool] = True
    supports_local_execution_attempts: ClassVar[bool] = True
    supports_session_closure_deletion: ClassVar[bool] = True
    supports_native_task_index: ClassVar[bool] = True
    supports_session_closure_claims: ClassVar[bool] = True
    supports_session_retention_epochs: ClassVar[bool] = True
    supports_session_retention_plan_release: ClassVar[bool] = True
    verified_work_mutations_are_cancellation_quiescent: ClassVar[bool] = True
    service_durability: RuntimeStoreDurability = RuntimeStoreDurability.DEVELOPMENT

    def __init__(
        self,
        *,
        clock: Callable[[], datetime] | None = None,
        ownership_clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._enable_task_admission_wakeups()
        self._lock = asyncio.Lock()
        self._clock = utc_clock(clock)
        self._ownership_clock = utc_clock(ownership_clock)
        self._creation_operation_receipts: dict[str, str] = {}
        self._task_retry_keys: dict[str, TaskRetryKeyState] = {}
        # The event of the last task queued for each key of create_task_unless_active.
        self._active_key_events: dict[str, str] = {}
        self._task_series: dict[str, TaskSeriesState] = {}
        self._single_workers: dict[str, SingleWorkerDeclaration] = {}
        self._task_worker_stops: dict[str, TaskWorkerStop] = {}
        self._tasks: dict[str, Task] = {}
        self._retired_task_sessions: set[str] = set()
        self._task_groups: dict[str, TaskGroupSnapshot] = {}
        self._task_group_by_graph: dict[str, str] = {}
        self._task_group_events: dict[str, list[TaskGroupEvent]] = {}
        self._task_group_resolutions: dict[tuple[str, str], tuple[str, TaskGroupSnapshot]] = {}
        self._task_graph_receipts: dict[str, TaskGraphCreationReceipt] = {}
        self._task_graph_members: dict[str, dict[str, tuple[str, ...]]] = {}
        self._task_graph_events: dict[str, list[TaskGraphEvent]] = {}
        self._task_graph_by_task: dict[str, str] = {}
        self._task_group_retry_lineage: dict[str, tuple[str, str]] = {}
        self._task_graph_terminal_members: dict[str, TaskGraphMember] = {}
        self._schedule_receipts: dict[tuple[str, str], TaskScheduleReceipt] = {}
        self._schedule_events: dict[str, list[TaskScheduleEvent]] = {}
        self._session_closure_claims: dict[str, TaskSessionClosureClaim] = {}
        self._session_retention_epochs: dict[str, tuple[str, int]] = {}
        self._retired_retention_instances: set[tuple[str, str]] = set()
        self._task_id_by_interrupted_handoff_id: dict[str, str] = {}
        self._interrupted_continuation_claims: dict[str, tuple[str, str, str | None]] = {}
        self._terminalization_receipts: dict[tuple[str, str], TaskTerminalizationReceipt] = {}
        self._interrupted_handoff_receipts: dict[
            tuple[str, str], TaskInterruptedHandoffReceipt
        ] = {}
        self._retry_settlements: dict[tuple[str, str], TaskRetrySettlementResult] = {}
        self._retry_reconciliation_rejections: dict[
            tuple[str, str],
            _TaskRetryCancellationReconciliationRejectionRecord,
        ] = {}
        self._cancellation_reconciliation_rejections: dict[
            tuple[str, str],
            _TaskCancellationReconciliationRejectionRecord,
        ] = {}
        self._work_contracts: dict[tuple[str, int], WorkContract] = {}
        self._work_attempts: dict[str, WorkAttempt] = {}
        self._attempt_ids_by_task: dict[str, list[str]] = {}
        self._work_attempt_admissions: dict[str, WorkAttemptAdmission] = {}
        self._admission_id_by_attempt: dict[str, str] = {}
        self._admission_id_by_session_interaction: dict[tuple[str, str], str] = {}
        self._unreleased_admission_id_by_session: dict[str, str] = {}
        self._latest_admission_id_by_task: dict[str, str] = {}
        self._work_attempt_lifecycle_receipts: dict[str, WorkAttemptLifecycleReceipt] = {}
        self._lifecycle_admission_by_settlement_id: dict[str, str] = {}
        self._work_attempt_preparation_holds: dict[str, WorkAttemptPreparationHoldReceipt] = {}
        self._work_attempt_execution_claims: dict[str, WorkAttemptExecutionClaim] = {}
        self._local_execution_attempts: dict[str, LocalExecutionAttemptRecord] = {}
        self._local_execution_attempt_by_lineage: dict[tuple[str, str], str] = {}
        self._completion_proposals: dict[str, CompletionProposal] = {}
        self._proposal_id_by_attempt: dict[str, str] = {}
        self._completion_verifier_profiles: dict[str, CompletionVerifierProfileRecord] = {}
        self._completion_verifier_dispatches: dict[str, list[CompletionVerifierDispatch]] = {}
        self._completion_verifier_dispatch_proposals: dict[str, str] = {}
        self._completion_evaluation_runs: dict[str, list[CompletionEvaluationRun]] = {}
        self._completion_evaluation_run_proposals: dict[str, str] = {}
        self._completion_verification_claims: dict[str, CompletionVerificationClaim] = {}
        self._verification_claims_by_id: dict[str, CompletionVerificationClaim] = {}
        self._completion_decisions: dict[str, CompletionDecision] = {}
        self._decision_id_by_proposal: dict[str, str] = {}
        self._decision_application_receipts: dict[
            tuple[str, str], CompletionDecisionApplicationReceipt
        ] = {}
        self._decision_application_key_by_decision: dict[str, tuple[str, str]] = {}
        self._ordinary_execution_session_ids: set[str] = set()
        self._contracted_task_ids_by_session: dict[str, dict[str, None]] = {}
        self._task_keys_by_session: dict[str, list[tuple[datetime, str]]] = {}
        self._task_keys_by_parent: dict[str, list[tuple[datetime, str]]] = {}

    @runtime_task_creation
    async def create_task_graph(self, request: TaskGraphCreate) -> TaskGraphCreationReceipt:
        from cayu.tasks._memory_graphs import create_graph

        return await create_graph(self, request)

    @runtime_collection_read
    async def load_task_graph(self, graph_id: str) -> TaskGraphSnapshot | None:
        from cayu.tasks._memory_graphs import load_graph

        return await load_graph(self, graph_id)

    @runtime_collection_read
    async def list_task_graph_events(
        self, graph_id: str, *, after_sequence: int = 0, limit: int = 100
    ) -> list[TaskGraphEvent]:
        from cayu.tasks._memory_graphs import list_graph_events

        return await list_graph_events(self, graph_id, after_sequence=after_sequence, limit=limit)

    async def publish_work_contract(self, contract: WorkContract) -> WorkContract:
        contract = copy_work_contract(contract)
        key = (contract.contract_id, contract.version)
        async with self._lock:
            existing = self._work_contracts.get(key)
            if existing is not None:
                if existing != contract:
                    raise WorkContractConflict(
                        "Work-contract identity is already bound to different content."
                    )
                return copy_work_contract(existing)
            if contract.supersedes is not None:
                predecessor = self._work_contracts.get(
                    (contract.supersedes.contract_id, contract.supersedes.version)
                )
                if predecessor is None:
                    raise WorkContractConflict("Work-contract predecessor has not been published.")
                if predecessor.reference() != contract.supersedes:
                    raise WorkContractConflict(
                        "Work-contract predecessor fingerprint conflicts with durable history."
                    )
            self._work_contracts[key] = contract
            return copy_work_contract(contract)

    async def load_work_contract(self, reference: WorkContractRef) -> WorkContract | None:
        copied_reference = copy_work_contract_ref(reference)
        if copied_reference is None:  # pragma: no cover - excluded by the public type
            raise TypeError("reference must be a WorkContractRef.")
        async with self._lock:
            contract = self._work_contracts.get(
                (copied_reference.contract_id, copied_reference.version)
            )
            if contract is None:
                return None
            if contract.fingerprint != copied_reference.fingerprint:
                raise WorkContractConflict(
                    "Work-contract reference conflicts with the published fingerprint."
                )
            return copy_work_contract(contract)

    async def load_active_work_contract_task_for_session(
        self,
        session_id: str,
    ) -> Task | None:
        session_id = require_clean_nonblank(session_id, "session_id")
        async with self._lock:
            task = self._active_work_contract_task_for_session(session_id)
            return None if task is None else task.model_copy(deep=True)

    async def admit_ordinary_session_execution(self, session_id: str) -> None:
        await self._admit_ordinary_session(session_id, cleanup_only=False)

    async def require_unretired_task_session(self, session_id: str) -> None:
        session_id = require_clean_nonblank(session_id, "session_id")
        async with self._lock:
            if session_id in self._retired_task_sessions:
                raise TaskClaimLost("A retired task session cannot execute again.")

    async def admit_ordinary_session_cleanup(self, session_id: str) -> None:
        await self._admit_ordinary_session(session_id, cleanup_only=True)

    async def _admit_ordinary_session(self, session_id: str, *, cleanup_only: bool) -> None:
        session_id = require_clean_nonblank(session_id, "session_id")
        async with self._lock:
            if not cleanup_only and session_id in self._retired_task_sessions:
                raise TaskClaimLost("A retired task session cannot execute again.")
            contracted_task = self._active_work_contract_task_for_session(session_id)
            requires_completion_decision = contracted_task is not None
            del contracted_task
            if requires_completion_decision:
                raise TaskCompletionDecisionRequired(
                    "Contracted tasks require the verifier-aware execution entrance."
                ) from None
            self._ordinary_execution_session_ids.add(session_id)

    async def hold_claimed_work_contract_task(
        self,
        task_id: str,
        *,
        worker_id: str,
        lease_expires_at: datetime | None = None,
        claim_generation: int | None = None,
        contract: WorkContractRef,
    ) -> Task:
        task_id = require_clean_nonblank(task_id, "task_id")
        worker_id = require_clean_nonblank(worker_id, "worker_id")
        expected_lease = (
            None
            if lease_expires_at is None
            else normalize_utc_datetime(lease_expires_at, "lease_expires_at")
        )
        claim_generation = validate_claim_generation(claim_generation)
        copied_contract = copy_work_contract_ref(contract)
        if copied_contract is None:  # pragma: no cover - excluded by the public type
            raise TypeError("contract must be a WorkContractRef.")
        async with self._lock:
            task = self._require_task(task_id)
            now = self._ownership_clock()
            if expected_lease is None and claim_generation is None:
                raise TaskClaimLost("Contracted task parking requires its exact worker lease.")
            fenced_claim_lease(
                task,
                worker_id,
                lease_expires_at=expected_lease,
                claim_generation=claim_generation,
                now=now,
            )
            if task.status is not TaskStatus.CLAIMED or task.session_id is not None:
                raise TaskClaimLost("Only the current worker may park its unattached claimed task.")
            self._ensure_task_contract_matches(task, copied_contract)
            updated = task.model_copy(
                update={
                    "status": TaskStatus.NEEDS_ATTENTION,
                    "status_reason": "verified_work_contract_runner_required",
                    "status_payload": {
                        "contract_id": copied_contract.contract_id,
                        "contract_version": copied_contract.version,
                    },
                    "worker_id": None,
                    "lease_expires_at": None,
                    "claim_generation": task.claim_generation + 1,
                    "updated_at": now,
                }
            )
            self._store_task(updated)
            return updated.model_copy(deep=True)

    async def begin_work_attempt(self, request: WorkAttemptCreate) -> WorkAttempt:
        request = copy_work_attempt_create(request)
        request_sha256 = work_attempt_request_sha256(request)
        async with self._lock:
            if request.attempt_id in self._admission_id_by_attempt:
                raise WorkAttemptAdmissionConflict(
                    "Admitted work attempts must be created through their exact admission."
                )
            existing = self._work_attempts.get(request.attempt_id)
            if existing is not None:
                if existing.request_sha256 != request_sha256:
                    raise WorkCompletionConflict(
                        "Work-attempt identity is already bound to another request."
                    )
                return existing.model_copy(deep=True)
            task = self._require_task(request.task_id)
            if task.id in self._latest_admission_id_by_task:
                raise WorkAttemptAdmissionConflict(
                    "Task is permanently governed by runtime-owned work-attempt admission."
                )
            contract = self._ensure_task_contract_matches(task, request.contract)
            if task.status is not TaskStatus.RUNNING:
                raise ValueError("Work attempts require a running contracted task.")
            if task.session_id != request.session_id:
                raise WorkCompletionConflict("Work attempt is bound to a different task session.")
            self._ensure_attempt_worker_matches(task, request.worker_id)
            attempt_ids = self._attempt_ids_by_task.get(task.id, [])
            if len(attempt_ids) >= contract.continuation_policy.max_attempts:
                raise WorkCompletionConflict(
                    "Work-contract attempt limit forbids another work attempt."
                )
            if attempt_ids:
                prior_attempt_id = attempt_ids[-1]
                prior_proposal_id = self._proposal_id_by_attempt.get(prior_attempt_id)
                prior_decision_id = (
                    None
                    if prior_proposal_id is None
                    else self._decision_id_by_proposal.get(prior_proposal_id)
                )
                if prior_decision_id is None:
                    raise WorkCompletionConflict(
                        "A prior work attempt has not reached a durable decision."
                    )
                if prior_decision_id not in self._decision_application_key_by_decision:
                    raise WorkCompletionConflict(
                        "A prior verifier decision has not reached durable task application."
                    )
            attempt = WorkAttempt(
                attempt_id=request.attempt_id,
                task_id=request.task_id,
                session_id=request.session_id,
                contract=request.contract,
                execution_profile_fingerprint=request.execution_profile_fingerprint,
                worker_id=request.worker_id,
                ordinal=len(attempt_ids) + 1,
                request_sha256=request_sha256,
                started_at=self._clock(),
            )
            self._work_attempts[attempt.attempt_id] = attempt
            self._attempt_ids_by_task.setdefault(task.id, []).append(attempt.attempt_id)
            return attempt.model_copy(deep=True)

    async def prepare_work_attempt_admission(
        self,
        request: WorkAttemptAdmissionPrepare,
    ) -> WorkAttemptAdmission:
        from cayu.tasks._memory_groups import cancellation_requested_unlocked

        request = copy_work_attempt_admission_prepare(request)
        if request.generation != 1:
            raise WorkAttemptAdmissionConflict(
                "A new work-attempt admission must start at execution generation 1."
            )
        request_sha256 = work_attempt_admission_prepare_sha256(request)
        async with self._lock:
            existing = self._work_attempt_admissions.get(request.admission_id)
            if existing is not None:
                if not work_attempt_admission_prepare_matches_sha256(
                    request,
                    existing.prepare_request_sha256,
                ):
                    raise WorkAttemptAdmissionConflict(
                        "Work-attempt admission identity is bound to another request."
                    )
                return self._copy_work_attempt_admission(existing)
            prior_admission_id = self._admission_id_by_attempt.get(request.attempt_id)
            if prior_admission_id is not None:
                raise WorkAttemptAdmissionConflict(
                    "Work-attempt identity is already bound to another admission."
                )
            if request.attempt_id in self._work_attempts:
                raise WorkAttemptAdmissionConflict(
                    "Work-attempt identity already exists without this admission."
                )
            if request.claim_id in self._work_attempt_execution_claims:
                raise WorkAttemptAdmissionConflict(
                    "Execution-claim identity is bound to another admission."
                )
            if (
                request.session_id,
                request.interaction_id,
            ) in self._admission_id_by_session_interaction:
                raise WorkAttemptAdmissionConflict(
                    "Session interaction is already bound to another admission."
                )
            if request.session_id in self._unreleased_admission_id_by_session:
                raise WorkAttemptAdmissionConflict(
                    "Session already has an unreleased work-attempt admission."
                )
            latest_admission_id = self._latest_admission_id_by_task.get(request.task_id)
            if latest_admission_id is not None:
                latest_admission = self._work_attempt_admissions[latest_admission_id]
                if latest_admission.state is not WorkAttemptAdmissionState.RELEASED:
                    raise WorkAttemptAdmissionConflict(
                        "Task already has an unreleased work-attempt admission."
                    )

            task = self._require_task(request.task_id)
            contract = self._ensure_task_contract_matches(task, request.contract)
            lease_now = self._ownership_clock()
            availability_now = self._clock()
            if cancellation_requested_unlocked(self, task.id):
                raise WorkAttemptAdmissionConflict(
                    "A decided group loser cannot admit another execution."
                )
            continuation = self._work_attempt_continuation_context(task, contract, request)
            schedule = task.schedule
            if continuation is None:
                if request.kind != "initial":
                    raise WorkAttemptAdmissionConflict(
                        "Continuation admission requires a rejected/continue decision."
                    )
                if task.status not in {TaskStatus.PENDING, TaskStatus.CLAIMED}:
                    raise WorkAttemptAdmissionConflict(
                        "Initial admission requires a pending or claimed contracted task."
                    )
                if task.available_at is not None and task.available_at > availability_now:
                    raise WorkAttemptAdmissionConflict(
                        "Contracted task is not yet available for admission."
                    )
                if task.status is TaskStatus.CLAIMED:
                    if request.task_lease_expires_at is None:
                        raise TaskClaimLost(
                            "Work-attempt admission requires the claimed task's exact lease."
                        )
                    _ensure_exact_owned_active_task_lease(
                        task,
                        request.worker_id,
                        request.task_lease_expires_at,
                        now=lease_now,
                    )
                elif task.worker_id is not None or task.lease_expires_at is not None:
                    raise WorkAttemptAdmissionConflict(
                        "Pending contracted task has conflicting worker ownership."
                    )
                elif request.task_lease_expires_at is not None:
                    raise WorkAttemptAdmissionConflict(
                        "Pending work-attempt admission cannot consume worker lease authority."
                    )
                if task.session_id not in {None, request.session_id}:
                    raise WorkAttemptAdmissionConflict(
                        "Initial admission conflicts with the task's session."
                    )
                schedule = admitted_schedule(task, now=availability_now)
            else:
                if request.task_lease_expires_at is not None:
                    raise WorkAttemptAdmissionConflict(
                        "Continuation admission cannot consume prior worker lease authority."
                    )
                if request.kind != "continuation":
                    raise WorkAttemptAdmissionConflict(
                        "Initial admission cannot consume continuation authority."
                    )
                if continuation.prior_admission_id != request.predecessor_admission_id:
                    raise WorkAttemptAdmissionConflict(
                        "Continuation admission selected another predecessor admission."
                    )
                if (
                    task.status is not TaskStatus.RUNNING
                    or task.session_id != request.session_id
                    or task.worker_id is not None
                    or task.lease_expires_at is not None
                ):
                    raise WorkAttemptAdmissionConflict(
                        "Continuation admission requires an unowned running task on its exact session."
                    )
                if (
                    contract.continuation_policy.rejection_action
                    is not CompletionRejectionAction.CONTINUE
                ):
                    raise WorkAttemptAdmissionConflict(
                        "The frozen contract does not authorize continuation."
                    )

            self._ensure_contract_session_accepts_attachment(
                request.contract,
                request.session_id,
            )
            _task_invocation_for_attachment(
                task.invocation,
                session_id=request.session_id,
                session_binding=request.session_invocation,
            )
            session_instance_id = _task_session_instance_for_attachment(
                stored_session_instance_id=task.session_instance_id,
                session_id=request.session_id,
                session_binding=request.session_invocation,
            )
            if not self._concurrency_key_available(task, lease_now):
                raise _WorkAttemptConcurrencyKeyBusy("Task concurrency key is already leased.")
            claim_request = WorkAttemptExecutionClaimRequest(
                admission_id=request.admission_id,
                claim_id=request.claim_id,
                worker_id=request.worker_id,
                execution_owner_id=request.execution_owner_id,
                generation=request.generation,
                lease_seconds=request.lease_seconds,
            )
            claim = WorkAttemptExecutionClaim(
                admission_id=request.admission_id,
                claim_id=request.claim_id,
                worker_id=request.worker_id,
                execution_owner_id=request.execution_owner_id,
                generation=request.generation,
                request_sha256=work_attempt_execution_claim_request_sha256(claim_request),
                claimed_at=lease_now,
                lease_expires_at=lease_now + timedelta(seconds=request.lease_seconds),
            )
            admission = WorkAttemptAdmission(
                admission_id=request.admission_id,
                prepare_request_sha256=request_sha256,
                state=WorkAttemptAdmissionState.PREPARING,
                attempt_id=request.attempt_id,
                task_id=request.task_id,
                session_id=request.session_id,
                interaction_id=request.interaction_id,
                kind=request.kind,
                source_request_sha256=request.source_request_sha256,
                contract=request.contract,
                session_invocation=request.session_invocation,
                source_execution_profile_fingerprint=(request.source_execution_profile_fingerprint),
                run_semantics=request.run_semantics,
                source_request=request.source_request,
                claim=claim,
                continuation=continuation,
                prepared_at=lease_now,
            )
            updated_task = task.model_copy(
                update={
                    "status": TaskStatus.RUNNING,
                    "schedule": schedule,
                    "session_id": request.session_id,
                    "session_instance_id": session_instance_id,
                    "worker_id": request.worker_id,
                    "lease_expires_at": claim.lease_expires_at,
                    "started_at": task.started_at or lease_now,
                    "updated_at": lease_now,
                }
            )
            self._store_task(updated_task)
            self._work_attempt_admissions[admission.admission_id] = admission
            self._admission_id_by_attempt[admission.attempt_id] = admission.admission_id
            self._admission_id_by_session_interaction[
                (admission.session_id, admission.interaction_id)
            ] = admission.admission_id
            self._unreleased_admission_id_by_session[admission.session_id] = admission.admission_id
            self._latest_admission_id_by_task[admission.task_id] = admission.admission_id
            self._work_attempt_execution_claims[claim.claim_id] = claim
            return self._copy_work_attempt_admission(admission)

    async def activate_work_attempt_admission(
        self,
        request: WorkAttemptAdmissionActivate,
    ) -> WorkAttemptAdmission:
        request = copy_work_attempt_admission_activate(request)
        async with self._lock:
            admission = self._require_work_attempt_admission(request.admission_id)
            if admission.prepare_request_sha256 != request.prepare_request_sha256:
                raise WorkAttemptAdmissionConflict(
                    "Admission activation conflicts with its prepared request."
                )
            if admission.claim.claim_id != request.claim_id:
                raise WorkAttemptExecutionClaimLost(
                    "Admission activation no longer owns the prepared execution claim."
                )
            task = self._require_task(admission.task_id)
            if (
                task.session_id != admission.session_id
                or task.session_instance_id != admission.session_invocation.session_instance_id
            ):
                raise WorkAttemptExecutionClaimLost(
                    "Prepared admission conflicts with exact task-session authority."
                )
            if admission.state is WorkAttemptAdmissionState.ACTIVE:
                if admission.session_evidence_sha256 != request.session_evidence_sha256:
                    raise WorkAttemptAdmissionConflict(
                        "Admission activation conflicts with durable session evidence."
                    )
                return self._copy_work_attempt_admission(admission)
            if admission.state is not WorkAttemptAdmissionState.PREPARING:
                raise WorkAttemptAdmissionConflict(
                    "Only a prepared admission can publish its work attempt."
                )
            lease_now = self._ownership_clock()
            self._ensure_live_work_attempt_claim(admission, now=lease_now)
            if (
                task.status is not TaskStatus.RUNNING
                or task.worker_id != admission.claim.worker_id
                or task.lease_expires_at != admission.claim.lease_expires_at
            ):
                raise WorkAttemptExecutionClaimLost(
                    "Prepared admission conflicts with current task ownership."
                )
            attempt_ids = self._attempt_ids_by_task.get(task.id, [])
            if (
                len(attempt_ids)
                >= self._require_work_contract(admission.contract).continuation_policy.max_attempts
            ):
                raise WorkAttemptAdmissionConflict(
                    "Work-contract attempt limit forbids activation."
                )
            attempt_request = WorkAttemptCreate(
                attempt_id=admission.attempt_id,
                task_id=admission.task_id,
                session_id=admission.session_id,
                contract=admission.contract,
                execution_profile_fingerprint=(admission.source_execution_profile_fingerprint),
                worker_id=admission.claim.worker_id,
            )
            attempt = WorkAttempt(
                **attempt_request.model_dump(mode="python"),
                ordinal=len(attempt_ids) + 1,
                request_sha256=work_attempt_request_sha256(attempt_request),
                started_at=(evidence_now := self._clock()),
            )
            activated = admission.model_copy(
                update={
                    "state": WorkAttemptAdmissionState.ACTIVE,
                    "attempt": attempt,
                    "session_evidence_sha256": request.session_evidence_sha256,
                    "activated_at": evidence_now,
                }
            )
            activated = self._copy_work_attempt_admission(activated)
            self._work_attempts[attempt.attempt_id] = attempt
            self._attempt_ids_by_task.setdefault(task.id, []).append(attempt.attempt_id)
            self._work_attempt_admissions[activated.admission_id] = activated
            return self._copy_work_attempt_admission(activated)

    async def load_work_attempt_admission(
        self,
        admission_id: str,
    ) -> WorkAttemptAdmission | None:
        admission_id = require_clean_nonblank(admission_id, "admission_id")
        async with self._lock:
            admission = self._work_attempt_admissions.get(admission_id)
            return None if admission is None else self._copy_work_attempt_admission(admission)

    async def load_latest_work_attempt_admission(
        self,
        task_id: str,
    ) -> WorkAttemptAdmission | None:
        task_id = require_clean_nonblank(task_id, "task_id")
        async with self._lock:
            admission_id = self._latest_admission_id_by_task.get(task_id)
            if admission_id is None:
                return None
            admission = self._require_work_attempt_admission(admission_id)
            if admission.task_id != task_id:
                raise WorkAttemptAdmissionConflict("Latest admission conflicts with its task.")
            return self._copy_work_attempt_admission(admission)

    async def load_work_attempt_lifecycle_receipt(
        self, admission_id: str
    ) -> WorkAttemptLifecycleReceipt | None:
        admission_id = require_clean_nonblank(admission_id, "admission_id")
        async with self._lock:
            receipt = self._work_attempt_lifecycle_receipts.get(admission_id)
            return None if receipt is None else receipt.model_copy(deep=True)

    async def list_unsettled_work_attempt_admissions(
        self,
        *,
        task_filter: TaskAggregateFilter | None = None,
        limit: int = 100,
        after: str | None = None,
    ) -> list[WorkAttemptAdmission]:
        query, after = _work_attempt_discovery_query(task_filter, limit=limit, after=after)
        async with self._lock:
            selected: list[str] = []
            for index, (task_id, admission_id) in enumerate(
                self._latest_admission_id_by_task.items()
            ):
                if index % 128 == 0:
                    await asyncio.sleep(0)
                if (after is not None and admission_id <= after) or (
                    admission_id in self._work_attempt_lifecycle_receipts
                ):
                    continue
                task = self._require_task(task_id)
                if not _task_matches(task, query):
                    continue
                insort(selected, admission_id)
                if len(selected) > limit:
                    selected.pop()
            return [
                self._copy_work_attempt_admission(self._require_work_attempt_admission(identity))
                for identity in selected
            ]

    async def enter_work_attempt_execution(
        self, request: WorkAttemptExecutionEntryRequest
    ) -> WorkAttemptExecutionEntryResult:
        from cayu.runtime._work_attempt_lifecycle_policy import plan_work_attempt_execution_entry
        from cayu.tasks._memory_groups import cancellation_requested_unlocked

        request = copy_work_attempt_execution_entry_request(request)
        async with self._lock:
            admission = self._require_work_attempt_admission(request.admission_id)
            result = plan_work_attempt_execution_entry(
                request,
                admission=admission,
                task=self._require_task(admission.task_id),
                now=self._ownership_clock(),
                group_cancelled=cancellation_requested_unlocked(self, admission.task_id),
            )
            if result.disposition is WorkAttemptExecutionEntryDisposition.ENTERED:
                self._work_attempt_admissions[admission.admission_id] = (
                    self._copy_work_attempt_admission(result.admission)
                )
            return result.model_copy(deep=True)

    async def record_work_attempt_execution_stop(
        self, request: WorkAttemptExecutionStopRequest
    ) -> WorkAttemptAdmission:
        from cayu.runtime._work_attempt_lifecycle_policy import plan_work_attempt_execution_stop

        request = copy_work_attempt_execution_stop_request(request)
        async with self._lock:
            admission = self._require_work_attempt_admission(request.admission_id)
            result = plan_work_attempt_execution_stop(
                request,
                admission=admission,
                task=self._require_task(admission.task_id),
                now=self._ownership_clock(),
            )
            if admission.execution_stop is None:
                self._work_attempt_admissions[admission.admission_id] = (
                    self._copy_work_attempt_admission(result)
                )
            return self._copy_work_attempt_admission(result)

    async def load_work_attempt_preparation_hold_receipt(
        self, hold_id: str
    ) -> WorkAttemptPreparationHoldReceipt | None:
        hold_id = validate_work_completion_idempotency_key(hold_id)
        async with self._lock:
            receipt = self._work_attempt_preparation_holds.get(hold_id)
            return None if receipt is None else receipt.model_copy(deep=True)

    async def hold_work_attempt_preparation(
        self, request: WorkAttemptPreparationHold
    ) -> WorkAttemptPreparationHoldReceipt:
        from cayu.runtime._work_attempt_lifecycle_policy import plan_work_attempt_preparation_hold
        from cayu.tasks._memory_groups import cancellation_requested_unlocked

        request = copy_work_attempt_preparation_hold(request)
        digest = work_attempt_preparation_hold_sha256(request)
        async with self._lock:
            existing = self._work_attempt_preparation_holds.get(request.hold_id)
            if existing is not None:
                if existing.request_sha256 != digest:
                    raise WorkAttemptAdmissionConflict(
                        "Preparation hold conflicts with its receipt."
                    )
                return existing.model_copy(deep=True)
            task = self._require_task(request.task_id)
            self._ensure_task_contract_matches(task, request.contract)
            updated, receipt = plan_work_attempt_preparation_hold(
                request,
                task=task,
                has_attempt=bool(self._attempt_ids_by_task.get(task.id)),
                now=self._ownership_clock(),
                group_cancelled=cancellation_requested_unlocked(self, task.id),
            )
            self._store_task(
                updated,
                settled_execution=work_attempt_claim_execution(task, request.worker_id),
            )
            self._work_attempt_preparation_holds[request.hold_id] = receipt
            return receipt.model_copy(deep=True)

    async def settle_work_attempt_lifecycle(
        self, request: WorkAttemptLifecycleSettlement
    ) -> WorkAttemptLifecycleReceipt:
        from cayu.runtime._work_attempt_lifecycle_policy import (
            plan_work_attempt_lifecycle_settlement,
        )

        request = copy_work_attempt_lifecycle_settlement(request)
        request_sha256 = work_attempt_lifecycle_settlement_sha256(request)
        async with self._lock:
            existing = self._work_attempt_lifecycle_receipts.get(request.admission_id)
            if existing is not None:
                if existing.request_sha256 != request_sha256:
                    raise WorkAttemptAdmissionConflict(
                        "Lifecycle settlement conflicts with its receipt."
                    )
                return existing.model_copy(deep=True)
            if request.settlement_id in self._lifecycle_admission_by_settlement_id:
                raise WorkAttemptAdmissionConflict(
                    "Lifecycle settlement identity is already bound."
                )
            admission = self._require_work_attempt_admission(request.admission_id)
            task = self._require_task(request.task_id)
            proposal_id = self._proposal_id_by_attempt.get(admission.attempt_id)
            proposal = None if proposal_id is None else self._completion_proposals.get(proposal_id)
            decision_id = (
                None if proposal_id is None else self._decision_id_by_proposal.get(proposal_id)
            )
            decision = None if decision_id is None else self._completion_decisions.get(decision_id)
            application = self._decision_application_receipts.get(
                (task.id, request.application_idempotency_key or "")
            )
            from cayu.tasks._memory_groups import cancellation_requested_unlocked

            updated, settled_admission, receipt = plan_work_attempt_lifecycle_settlement(
                request,
                task=task,
                admission=admission,
                latest_admission_id=self._latest_admission_id_by_task.get(task.id, ""),
                proposal=proposal,
                decision=decision,
                application=application,
                now=self._ownership_clock(),
                group_cancelled=cancellation_requested_unlocked(self, task.id),
                verification_claim=None
                if proposal_id is None
                else self._completion_verification_claims.get(proposal_id),
            )
            settled_admission = self._copy_work_attempt_admission(settled_admission)
            self._store_task(
                updated,
                settled_execution=work_attempt_claim_execution(task, admission.claim.worker_id),
            )
            if receipt.retired_contract_binding:
                self._remove_contracted_session_index_entry(updated)
            self._work_attempt_admissions[admission.admission_id] = settled_admission
            if (
                self._unreleased_admission_id_by_session.get(admission.session_id)
                == admission.admission_id
            ):
                del self._unreleased_admission_id_by_session[admission.session_id]
            self._work_attempt_lifecycle_receipts[admission.admission_id] = receipt
            self._lifecycle_admission_by_settlement_id[request.settlement_id] = (
                admission.admission_id
            )
            return receipt.model_copy(deep=True)

    async def load_work_attempt_execution_claim(
        self,
        claim_id: str,
    ) -> WorkAttemptExecutionClaim | None:
        claim_id = require_clean_nonblank(claim_id, "claim_id")
        async with self._lock:
            claim = self._work_attempt_execution_claims.get(claim_id)
            return (
                None
                if claim is None
                else WorkAttemptExecutionClaim.model_validate(
                    claim.model_dump(mode="python", warnings=False)
                )
            )

    async def renew_work_attempt_execution_claim(
        self,
        request: WorkAttemptExecutionClaimRequest,
    ) -> WorkAttemptAdmission:
        request = copy_work_attempt_execution_claim_request(request)
        async with self._lock:
            admission = self._require_work_attempt_admission(request.admission_id)
            if admission.state not in WORK_ATTEMPT_RENEWABLE_STATES:
                raise WorkAttemptExecutionClaimLost(
                    "A released admission cannot renew execution authority."
                )
            claim = admission.claim
            if (
                claim.claim_id != request.claim_id
                or claim.worker_id != request.worker_id
                or claim.execution_owner_id != request.execution_owner_id
                or claim.generation != request.generation
            ):
                raise WorkAttemptExecutionClaimLost(
                    "Execution-claim renewal conflicts with current authority."
                )
            lease_now = self._ownership_clock()
            self._ensure_live_work_attempt_claim(admission, now=lease_now)
            if admission.attempt_id in self._proposal_id_by_attempt:
                raise WorkAttemptExecutionClaimLost(
                    "Completion proposal has already closed execution authority."
                )
            renewed_claim = renewed_work_attempt_execution_claim(claim, request, now=lease_now)
            renewed = self._copy_work_attempt_admission(
                admission.model_copy(update={"claim": renewed_claim})
            )
            task = self._require_task(admission.task_id)
            if (
                task.status is not TaskStatus.RUNNING
                or task.session_id != admission.session_id
                or task.session_instance_id != admission.session_invocation.session_instance_id
                or task.worker_id != claim.worker_id
                or task.lease_expires_at != claim.lease_expires_at
            ):
                raise WorkAttemptExecutionClaimLost(
                    "Execution-claim renewal lost exact task ownership."
                )
            self._store_task(
                task.model_copy(
                    update={
                        "lease_expires_at": renewed_claim.lease_expires_at,
                        "updated_at": lease_now,
                    }
                )
            )
            self._work_attempt_admissions[renewed.admission_id] = renewed
            self._work_attempt_execution_claims[renewed_claim.claim_id] = renewed_claim
            return self._copy_work_attempt_admission(renewed)

    async def claim_work_attempt_recovery(
        self,
        request: WorkAttemptExecutionClaimRequest,
    ) -> WorkAttemptAdmission:
        request = copy_work_attempt_execution_claim_request(request)
        request_sha256 = work_attempt_execution_claim_request_sha256(request)
        async with self._lock:
            admission = self._require_work_attempt_admission(request.admission_id)
            preparing = admission.state is WorkAttemptAdmissionState.PREPARING
            if not preparing and (
                admission.attempt is None
                or admission.state
                not in {
                    WorkAttemptAdmissionState.ACTIVE,
                    WorkAttemptAdmissionState.RECOVERING,
                }
            ):
                raise WorkAttemptAdmissionConflict(
                    "Only a prepared or published admission can enter recovery."
                )
            current = admission.claim
            now = self._ownership_clock()
            exact_current_request = (
                current.claim_id == request.claim_id
                and current.worker_id == request.worker_id
                and current.execution_owner_id == request.execution_owner_id
                and current.generation == request.generation
                and current.request_sha256 == request_sha256
            )
            task = self._require_task(admission.task_id)
            if (
                task.status is not TaskStatus.RUNNING
                or task.session_id != admission.session_id
                or task.session_instance_id != admission.session_invocation.session_instance_id
                or task.worker_id != current.worker_id
                or task.lease_expires_at != current.lease_expires_at
            ):
                raise WorkAttemptExecutionClaimLost(
                    "Recovery conflicts with current task ownership."
                )
            if preparing and exact_current_request:
                if current.lease_expires_at <= now:
                    raise WorkAttemptExecutionClaimLost(
                        "The prepared execution claim expired and must be replaced."
                    )
                return self._copy_work_attempt_admission(admission)
            if admission.state is WorkAttemptAdmissionState.ACTIVE and exact_current_request:
                if current.lease_expires_at <= now:
                    raise WorkAttemptExecutionClaimLost(
                        "The active execution claim expired and must be replaced."
                    )
                return self._copy_work_attempt_admission(admission)
            if admission.state is WorkAttemptAdmissionState.RECOVERING:
                if exact_current_request:
                    if current.lease_expires_at <= now:
                        raise WorkAttemptExecutionClaimLost(
                            "The recovery claim expired and must be replaced."
                        )
                    return self._copy_work_attempt_admission(admission)
                if current.lease_expires_at > now:
                    raise WorkAttemptExecutionClaimLost(
                        "Another execution generation already owns live recovery."
                    )
            if current.lease_expires_at > now:
                raise WorkAttemptExecutionClaimLost(
                    "The prior execution generation still owns a live lease."
                )
            if request.generation != current.generation + 1:
                raise WorkAttemptAdmissionConflict(
                    "Recovery must advance the execution generation exactly once."
                )
            from cayu.tasks._memory_groups import cancellation_requested_unlocked

            # Exact live replay above does not acquire new authority. A losing
            # execution must retain its original owner until positive settlement.
            if cancellation_requested_unlocked(self, admission.task_id):
                raise WorkAttemptAdmissionConflict(
                    "Task-group cancellation forbids replacement execution authority."
                )
            if admission.attempt_id in self._proposal_id_by_attempt:
                raise WorkAttemptAdmissionConflict(
                    "A proposed attempt cannot acquire replacement execution authority."
                )
            if request.claim_id in self._work_attempt_execution_claims:
                raise WorkAttemptAdmissionConflict("Execution-claim identity is already bound.")
            if not self._concurrency_key_available(task, now):
                raise _WorkAttemptConcurrencyKeyBusy("Task concurrency key is already leased.")
            replacement = WorkAttemptExecutionClaim(
                admission_id=request.admission_id,
                claim_id=request.claim_id,
                worker_id=request.worker_id,
                execution_owner_id=request.execution_owner_id,
                generation=request.generation,
                request_sha256=request_sha256,
                claimed_at=now,
                lease_expires_at=now + timedelta(seconds=request.lease_seconds),
            )
            replacement_state = (
                WorkAttemptAdmissionState.PREPARING
                if preparing
                else WorkAttemptAdmissionState.RECOVERING
            )
            recovering = self._copy_work_attempt_admission(
                admission.model_copy(
                    update={
                        "state": replacement_state,
                        "claim": replacement,
                        "recovery_evidence_sha256": None,
                    }
                )
            )
            self._store_task(
                task.model_copy(
                    update={
                        "worker_id": request.worker_id,
                        "lease_expires_at": replacement.lease_expires_at,
                        "updated_at": now,
                    }
                )
            )
            self._work_attempt_admissions[recovering.admission_id] = recovering
            self._work_attempt_execution_claims[replacement.claim_id] = replacement
            return self._copy_work_attempt_admission(recovering)

    async def activate_work_attempt_recovery(
        self,
        request: WorkAttemptRecoveryActivate,
    ) -> WorkAttemptAdmission:
        request = copy_work_attempt_recovery_activate(request)
        async with self._lock:
            admission = self._require_work_attempt_admission(request.admission_id)
            if admission.state is WorkAttemptAdmissionState.ACTIVE:
                if not (
                    admission.claim.claim_id == request.claim_id
                    and admission.claim.generation == request.generation
                    and admission.recovery_evidence_sha256 == request.recovery_evidence_sha256
                ):
                    raise WorkAttemptAdmissionConflict(
                        "Recovery activation conflicts with current active authority."
                    )
            elif (
                admission.state is not WorkAttemptAdmissionState.RECOVERING
                or admission.claim.claim_id != request.claim_id
                or admission.claim.generation != request.generation
            ):
                raise WorkAttemptExecutionClaimLost(
                    "Recovery activation no longer owns the replacement claim."
                )
            task = self._require_task(admission.task_id)
            if (
                task.session_id != admission.session_id
                or task.session_instance_id != admission.session_invocation.session_instance_id
            ):
                raise WorkAttemptExecutionClaimLost(
                    "Recovery activation conflicts with exact task-session authority."
                )
            if admission.state is WorkAttemptAdmissionState.ACTIVE:
                return self._copy_work_attempt_admission(admission)
            lease_now = self._ownership_clock()
            self._ensure_live_work_attempt_claim(admission, now=lease_now)
            if (
                task.status is not TaskStatus.RUNNING
                or task.worker_id != admission.claim.worker_id
                or task.lease_expires_at != admission.claim.lease_expires_at
            ):
                raise WorkAttemptExecutionClaimLost(
                    "Recovery activation conflicts with current task ownership."
                )
            if admission.attempt is None:
                raise WorkAttemptAdmissionConflict(
                    "Recovery activation requires a published work attempt."
                )
            self._ensure_attempt_state_is_current(task, admission.attempt)
            active = self._copy_work_attempt_admission(
                admission.model_copy(
                    update={
                        "state": WorkAttemptAdmissionState.ACTIVE,
                        "recovery_evidence_sha256": request.recovery_evidence_sha256,
                    }
                )
            )
            self._work_attempt_admissions[active.admission_id] = active
            return self._copy_work_attempt_admission(active)

    async def load_work_attempt(self, attempt_id: str) -> WorkAttempt | None:
        attempt_id = require_clean_nonblank(attempt_id, "attempt_id")
        async with self._lock:
            attempt = self._work_attempts.get(attempt_id)
            return None if attempt is None else attempt.model_copy(deep=True)

    async def submit_completion_proposal(
        self,
        request: CompletionProposalCreate,
    ) -> CompletionProposal:
        request = copy_completion_proposal_create(request)
        request_sha256 = completion_proposal_request_sha256(request)
        async with self._lock:
            admission_id = self._admission_id_by_attempt.get(request.attempt_id)
            if admission_id is not None:
                raise WorkAttemptAdmissionConflict(
                    "Admitted work attempts require claim-fenced proposal publication."
                )
            existing = self._completion_proposals.get(request.proposal_id)
            if existing is not None:
                if existing.request_sha256 != request_sha256:
                    raise WorkCompletionConflict(
                        "Completion-proposal identity is already bound to another request."
                    )
                return existing.model_copy(deep=True)
            prior_proposal_id = self._proposal_id_by_attempt.get(request.attempt_id)
            if prior_proposal_id is not None:
                raise WorkCompletionConflict(
                    "Work attempt already has a different completion proposal."
                )
            attempt = self._require_work_attempt(request.attempt_id)
            task = self._require_task(attempt.task_id)
            self._ensure_attempt_is_current(task, attempt)
            proposal = CompletionProposal(
                proposal_id=request.proposal_id,
                attempt_id=request.attempt_id,
                result=request.result,
                evidence_references=request.evidence_references,
                task_id=attempt.task_id,
                contract=attempt.contract,
                request_sha256=request_sha256,
                proposed_at=self._clock(),
            )
            self._completion_proposals[proposal.proposal_id] = proposal
            self._proposal_id_by_attempt[attempt.attempt_id] = proposal.proposal_id
            return proposal.model_copy(deep=True)

    async def submit_admitted_completion_proposal(
        self,
        request: AdmittedCompletionProposalRequest,
    ) -> CompletionProposal:
        from cayu.tasks._memory_groups import cancellation_requested_unlocked

        request = copy_admitted_completion_proposal_request(request)
        proposal_request = request.proposal
        proposal_sha256 = completion_proposal_request_sha256(proposal_request)
        async with self._lock:
            admission = self._require_work_attempt_admission(request.admission_id)
            exact_claim_authority = (
                admission.attempt is not None
                and admission.attempt_id == proposal_request.attempt_id
                and admission.claim.claim_id == request.claim_id
                and admission.claim.generation == request.generation
            )
            if not exact_claim_authority:
                raise WorkAttemptExecutionClaimLost(
                    "Completion proposal no longer owns the exact active admission."
                )
            existing = self._completion_proposals.get(proposal_request.proposal_id)
            if admission.state is WorkAttemptAdmissionState.RELEASED:
                if (
                    existing is None
                    or existing.request_sha256 != proposal_sha256
                    or self._proposal_id_by_attempt.get(admission.attempt_id)
                    != proposal_request.proposal_id
                ):
                    raise WorkCompletionConflict(
                        "Released admission conflicts with the requested proposal replay."
                    )
                return existing.model_copy(deep=True)
            if (
                admission.state is not WorkAttemptAdmissionState.ACTIVE
                or admission.claim.execution_owner_id != request.execution_owner_id
                or admission.execution_stop is not None
            ):
                raise WorkAttemptExecutionClaimLost(
                    "Completion proposal no longer owns the exact active admission."
                )
            lease_now = self._ownership_clock()
            self._ensure_live_work_attempt_claim(admission, now=lease_now)
            if existing is not None:
                if existing.request_sha256 != proposal_sha256:
                    raise WorkCompletionConflict(
                        "Completion-proposal identity is bound to another request."
                    )
                return existing.model_copy(deep=True)
            prior_proposal_id = self._proposal_id_by_attempt.get(admission.attempt_id)
            if prior_proposal_id is not None:
                raise WorkCompletionConflict(
                    "Work attempt already has a different completion proposal."
                )
            task = self._require_task(admission.task_id)
            if cancellation_requested_unlocked(self, task.id):
                raise WorkAttemptAdmissionConflict(
                    "A decided group loser cannot submit a new proposal."
                )
            self._ensure_attempt_state_is_current(task, admission.attempt)
            if (
                task.session_instance_id != admission.session_invocation.session_instance_id
                or task.worker_id != admission.claim.worker_id
                or task.lease_expires_at != admission.claim.lease_expires_at
            ):
                raise WorkAttemptExecutionClaimLost(
                    "Completion proposal lost exact task-worker lease ownership."
                )
            proposal = CompletionProposal(
                proposal_id=proposal_request.proposal_id,
                attempt_id=proposal_request.attempt_id,
                result=proposal_request.result,
                evidence_references=proposal_request.evidence_references,
                task_id=admission.task_id,
                contract=admission.contract,
                request_sha256=proposal_sha256,
                proposed_at=self._clock(),
            )
            released = self._copy_work_attempt_admission(
                admission.model_copy(update={"state": WorkAttemptAdmissionState.RELEASED})
            )
            self._store_task(
                task.model_copy(
                    update={
                        "worker_id": None,
                        "lease_expires_at": None,
                        "updated_at": lease_now,
                    }
                )
            )
            self._completion_proposals[proposal.proposal_id] = proposal
            self._proposal_id_by_attempt[admission.attempt_id] = proposal.proposal_id
            self._work_attempt_admissions[released.admission_id] = released
            if (
                self._unreleased_admission_id_by_session.get(released.session_id)
                == released.admission_id
            ):
                del self._unreleased_admission_id_by_session[released.session_id]
            return proposal.model_copy(deep=True)

    async def load_completion_proposal(self, proposal_id: str) -> CompletionProposal | None:
        proposal_id = require_clean_nonblank(proposal_id, "proposal_id")
        async with self._lock:
            proposal = self._completion_proposals.get(proposal_id)
            return None if proposal is None else proposal.model_copy(deep=True)

    async def load_completion_proposal_for_attempt(
        self, attempt_id: str
    ) -> CompletionProposal | None:
        attempt_id = require_clean_nonblank(attempt_id, "attempt_id")
        async with self._lock:
            proposal_id = self._proposal_id_by_attempt.get(attempt_id)
            if proposal_id is None:
                return None
            proposal = self._require_completion_proposal(proposal_id)
            if proposal.attempt_id != attempt_id:
                raise WorkCompletionConflict("Proposal index conflicts with its attempt.")
            return proposal.model_copy(deep=True)

    async def prepare_completion_verifier_profile(
        self,
        request: CompletionVerifierProfilePreparationRequest,
    ) -> CompletionVerifierProfileRecord:
        request = copy_completion_verifier_profile_preparation_request(request)
        request_sha256 = completion_verifier_profile_preparation_request_sha256(request)
        async with self._lock:
            existing = self._completion_verifier_profiles.get(request.proposal_id)
            if existing is not None:
                if existing.request_sha256 != request_sha256:
                    raise WorkCompletionConflict(
                        "Completion-verifier profile is already bound to another request."
                    )
                return copy_completion_verifier_profile_record(existing)

            proposal = self._require_completion_proposal(request.proposal_id)
            attempt = self._require_work_attempt(proposal.attempt_id)
            contract = self._require_work_contract(proposal.contract)
            if (
                request.task_id != proposal.task_id
                or request.attempt_id != attempt.attempt_id
                or request.attempt_request_sha256 != attempt.request_sha256
                or request.source_execution_profile_fingerprint
                != attempt.execution_profile_fingerprint
                or request.proposal_request_sha256 != proposal.request_sha256
                or request.contract != contract.reference()
                or request.profile.verifier != contract.verifier
            ):
                raise WorkCompletionConflict(
                    "Completion-verifier profile conflicts with its durable proposal authority."
                )

            attempt_ids = self._attempt_ids_by_task.get(request.task_id, [])
            try:
                attempt_index = attempt_ids.index(attempt.attempt_id)
            except ValueError:
                raise WorkCompletionConflict(
                    "Completion-verifier profile refers to an unindexed work attempt."
                ) from None
            prior_profile: CompletionVerifierProfileRecord | None = None
            if attempt_index > 0:
                prior_attempt_id = attempt_ids[attempt_index - 1]
                prior_proposal_id = self._proposal_id_by_attempt.get(prior_attempt_id)
                if prior_proposal_id is None:
                    raise WorkCompletionConflict(
                        "Prior work attempt has no completion proposal authority."
                    )
                prior_profile = self._completion_verifier_profiles.get(prior_proposal_id)
                if prior_profile is None:
                    raise WorkCompletionConflict(
                        "Prior work attempt has no verifier-profile authority."
                    )
            require_completion_verifier_profile_transition(request, prior_profile)

            adoption = request.adoption
            if adoption is not None and any(
                profile.task_id == request.task_id
                and profile.adoption is not None
                and profile.adoption.idempotency_key == adoption.idempotency_key
                for profile in self._completion_verifier_profiles.values()
            ):
                raise WorkCompletionConflict(
                    "Completion-verifier profile adoption idempotency key is already "
                    "bound to another proposal."
                )

            record = completion_verifier_profile_record_from_preparation(
                request,
                request_sha256=request_sha256,
                prepared_at=self._clock(),
            )
            self._completion_verifier_profiles[request.proposal_id] = record
            return copy_completion_verifier_profile_record(record)

    async def load_completion_verifier_profile(
        self,
        proposal_id: str,
    ) -> CompletionVerifierProfileRecord | None:
        proposal_id = require_clean_nonblank(proposal_id, "proposal_id")
        async with self._lock:
            profile = self._completion_verifier_profiles.get(proposal_id)
            return None if profile is None else copy_completion_verifier_profile_record(profile)

    async def load_prior_completion_verifier_profile(
        self,
        proposal_id: str,
    ) -> CompletionVerifierProfileRecord | None:
        proposal_id = require_clean_nonblank(proposal_id, "proposal_id")
        async with self._lock:
            proposal = self._require_completion_proposal(proposal_id)
            attempt_ids = self._attempt_ids_by_task.get(proposal.task_id, [])
            try:
                attempt_index = attempt_ids.index(proposal.attempt_id)
            except ValueError:
                raise WorkCompletionConflict(
                    "Completion proposal refers to an unindexed work attempt."
                ) from None
            if attempt_index == 0:
                return None
            prior_proposal_id = self._proposal_id_by_attempt.get(attempt_ids[attempt_index - 1])
            if prior_proposal_id is None:
                raise WorkCompletionConflict(
                    "Prior work attempt has no completion proposal authority."
                )
            profile = self._completion_verifier_profiles.get(prior_proposal_id)
            if profile is None:
                raise WorkCompletionConflict(
                    "Prior work attempt has no verifier-profile authority."
                )
            return copy_completion_verifier_profile_record(profile)

    async def claim_completion_verification(
        self,
        request: CompletionVerificationClaimRequest,
    ) -> CompletionVerificationClaim:
        from cayu.tasks._memory_groups import cancellation_requested_unlocked

        request = copy_completion_verification_claim_request(request)
        request_sha256 = completion_verification_claim_request_sha256(request)
        async with self._lock:
            claim_by_id = self._verification_claims_by_id.get(request.claim_id)
            if claim_by_id is not None and (
                claim_by_id.proposal_id != request.proposal_id
                or claim_by_id.request_sha256 != request_sha256
            ):
                raise WorkCompletionConflict(
                    "Verification-claim identity is already bound to another request."
                )
            proposal = self._require_completion_proposal(request.proposal_id)
            contract = self._require_work_contract(proposal.contract)
            profile = self._completion_verifier_profiles.get(request.proposal_id)
            if request.verifier != contract.verifier:
                raise WorkCompletionConflict(
                    "Verification claim uses a verifier other than the frozen contract verifier."
                )
            if (
                profile is None
                or request.verifier_profile_fingerprint != profile.profile.fingerprint
            ):
                raise WorkCompletionConflict(
                    "Verification claim requires the exact prepared verifier profile."
                )
            now = self._ownership_clock()
            current = self._completion_verification_claims.get(request.proposal_id)
            if (
                proposal.proposal_id not in self._decision_id_by_proposal
                and cancellation_requested_unlocked(self, proposal.task_id)
            ):
                raise _GroupVerificationAdmissionRefused(
                    "A decided group loser cannot dispatch verification."
                )
            if (
                current is not None
                and current.claim_id == request.claim_id
                and current.request_sha256 == request_sha256
            ):
                if (
                    current.lease_expires_at > now
                    or proposal.proposal_id in self._decision_id_by_proposal
                ):
                    return current.model_copy(deep=True)
                raise CompletionVerificationClaimLost(
                    "Verification claim expired and cannot regain authority by replay."
                )
            if proposal.proposal_id in self._decision_id_by_proposal:
                raise WorkCompletionConflict("Completion proposal already has a durable decision.")
            if current is not None and current.lease_expires_at > now:
                raise CompletionVerificationClaimLost(
                    "Completion proposal is owned by another live verifier claim."
                )
            if claim_by_id is not None:
                raise CompletionVerificationClaimLost(
                    "Verification claim expired and cannot regain authority by replay."
                )
            self._ensure_completion_proposal_is_current(proposal)
            attempt_number = 1 if current is None else current.attempt_number + 1
            claim = CompletionVerificationClaim(
                claim_id=request.claim_id,
                lease_seconds=request.lease_seconds,
                proposal_id=request.proposal_id,
                worker_id=request.worker_id,
                execution_owner_id=request.execution_owner_id,
                execution_timeout_seconds=request.execution_timeout_seconds,
                verifier=request.verifier,
                verifier_profile_fingerprint=request.verifier_profile_fingerprint,
                attempt_number=attempt_number,
                request_sha256=request_sha256,
                claimed_at=now,
                lease_expires_at=now + timedelta(seconds=request.lease_seconds),
            )
            self._completion_verification_claims[proposal.proposal_id] = claim
            self._verification_claims_by_id[claim.claim_id] = claim
            return claim.model_copy(deep=True)

    async def load_completion_verification_claim(
        self,
        proposal_id: str,
    ) -> CompletionVerificationClaim | None:
        proposal_id = require_clean_nonblank(proposal_id, "proposal_id")
        async with self._lock:
            claim = self._completion_verification_claims.get(proposal_id)
            return None if claim is None else claim.model_copy(deep=True)

    async def renew_completion_verification_claim(
        self,
        request: CompletionVerificationClaimRequest,
    ) -> CompletionVerificationClaim:
        request = copy_completion_verification_claim_request(request)
        request_sha256 = completion_verification_claim_request_sha256(request)
        async with self._lock:
            proposal = self._require_completion_proposal(request.proposal_id)
            current = self._completion_verification_claims.get(request.proposal_id)
            lease_now = self._ownership_clock()
            if (
                current is None
                or current.claim_id != request.claim_id
                or current.proposal_id != request.proposal_id
                or current.worker_id != request.worker_id
                or current.execution_owner_id != request.execution_owner_id
                or current.execution_timeout_seconds != request.execution_timeout_seconds
                or current.verifier != request.verifier
                or current.verifier_profile_fingerprint != request.verifier_profile_fingerprint
                or current.request_sha256 != request_sha256
                or current.lease_expires_at <= lease_now
                or proposal.proposal_id in self._decision_id_by_proposal
            ):
                raise CompletionVerificationClaimLost(
                    "Verification claim cannot be renewed without exact current live authority."
                )
            self._ensure_completion_proposal_is_current(proposal)
            renewed = CompletionVerificationClaim(
                claim_id=current.claim_id,
                lease_seconds=current.lease_seconds,
                proposal_id=current.proposal_id,
                worker_id=current.worker_id,
                execution_owner_id=current.execution_owner_id,
                execution_timeout_seconds=current.execution_timeout_seconds,
                verifier=current.verifier,
                verifier_profile_fingerprint=current.verifier_profile_fingerprint,
                attempt_number=current.attempt_number,
                request_sha256=current.request_sha256,
                claimed_at=current.claimed_at,
                lease_expires_at=max(
                    current.lease_expires_at,
                    lease_now + timedelta(seconds=request.lease_seconds),
                ),
            )
            self._completion_verification_claims[proposal.proposal_id] = renewed
            self._verification_claims_by_id[renewed.claim_id] = renewed
            return renewed.model_copy(deep=True)

    async def record_completion_decision(
        self,
        request: CompletionDecisionCreate,
    ) -> CompletionDecision:
        request = copy_completion_decision_create(request)
        request_sha256 = completion_decision_request_sha256(request)
        async with self._lock:
            existing = self._completion_decisions.get(request.decision_id)
            if existing is not None:
                if existing.request_sha256 != request_sha256:
                    raise WorkCompletionConflict(
                        "Completion-decision identity is already bound to another request."
                    )
                return existing.model_copy(deep=True)
            prior_decision_id = self._decision_id_by_proposal.get(request.proposal_id)
            if prior_decision_id is not None:
                raise WorkCompletionConflict(
                    "Completion proposal already has a different durable decision."
                )
            proposal = self._require_completion_proposal(request.proposal_id)
            profile = self._completion_verifier_profiles.get(request.proposal_id)
            claim = self._completion_verification_claims.get(proposal.proposal_id)
            lease_now = self._ownership_clock()
            evidence_now = self._clock()
            if (
                claim is None
                or claim.claim_id != request.claim_id
                or claim.worker_id != request.worker_id
                or claim.verifier != request.verifier
                or claim.verifier_profile_fingerprint != request.verifier_profile_fingerprint
                or profile is None
                or profile.profile.fingerprint != request.verifier_profile_fingerprint
                or claim.lease_expires_at <= lease_now
            ):
                raise CompletionVerificationClaimLost(
                    "Completion decision requires the current live verifier claim."
                )
            self._ensure_completion_proposal_is_current(proposal)
            contract = self._require_work_contract(proposal.contract)
            validate_completion_decision_contract(contract, request)
            decision = CompletionDecision(
                decision_id=request.decision_id,
                proposal_id=request.proposal_id,
                claim_id=request.claim_id,
                worker_id=request.worker_id,
                verifier=request.verifier,
                verifier_profile_fingerprint=request.verifier_profile_fingerprint,
                decision_version=request.decision_version,
                verdict=request.verdict,
                criterion_outcomes=request.criterion_outcomes,
                constraint_outcomes=request.constraint_outcomes,
                gaps=request.gaps,
                evidence_references=request.evidence_references,
                task_id=proposal.task_id,
                attempt_id=proposal.attempt_id,
                contract=proposal.contract,
                claim_authority_sha256=completion_verification_claim_authority_sha256(claim),
                request_sha256=request_sha256,
                gap_fingerprint=completion_gap_fingerprint(request),
                decided_at=evidence_now,
            )
            self._completion_decisions[decision.decision_id] = decision
            self._decision_id_by_proposal[proposal.proposal_id] = decision.decision_id
            return decision.model_copy(deep=True)

    async def load_completion_decision(self, decision_id: str) -> CompletionDecision | None:
        decision_id = require_clean_nonblank(decision_id, "decision_id")
        async with self._lock:
            decision = self._completion_decisions.get(decision_id)
            return None if decision is None else decision.model_copy(deep=True)

    async def load_completion_decision_for_proposal(
        self,
        proposal_id: str,
    ) -> CompletionDecision | None:
        proposal_id = require_clean_nonblank(proposal_id, "proposal_id")
        async with self._lock:
            decision_id = self._decision_id_by_proposal.get(proposal_id)
            decision = None if decision_id is None else self._completion_decisions.get(decision_id)
            return None if decision is None else decision.model_copy(deep=True)

    async def record_completion_verifier_dispatch(
        self,
        request: CompletionVerifierDispatchRequest,
    ) -> CompletionVerifierDispatch:
        request = copy_completion_verifier_dispatch_request(request)
        async with self._lock:
            existing_proposal_id = self._completion_verifier_dispatch_proposals.get(
                request.dispatch_id
            )
            if existing_proposal_id is not None:
                existing = next(
                    item
                    for item in self._completion_verifier_dispatches[existing_proposal_id]
                    if item.dispatch_id == request.dispatch_id
                )
                return replay_completion_verifier_dispatch(existing, request)
            proposal = self._require_completion_proposal(request.proposal_id)
            contract = self._require_work_contract(proposal.contract)
            profile = self._completion_verifier_profiles.get(proposal.proposal_id)
            prior = tuple(self._completion_verifier_dispatches.get(proposal.proposal_id, ()))
            require_completion_verifier_dispatch_admission(
                request,
                proposal=proposal,
                contract_verifier=contract.verifier,
                claim=self._completion_verification_claims.get(proposal.proposal_id),
                profile_fingerprint=None if profile is None else profile.profile.fingerprint,
                decided=proposal.proposal_id in self._decision_id_by_proposal,
                existing=prior,
                lease_now=self._ownership_clock(),
            )
            self._ensure_completion_proposal_is_current(proposal)
            record = completion_verifier_dispatch_from_request(
                request,
                proposal=proposal,
                ordinal=len(prior) + 1,
                dispatched_at=self._clock(),
            )
            self._completion_verifier_dispatches.setdefault(proposal.proposal_id, []).append(record)
            self._completion_verifier_dispatch_proposals[record.dispatch_id] = proposal.proposal_id
            return copy_completion_verifier_dispatch(record)

    async def settle_completion_verifier_dispatch(
        self,
        request: CompletionVerifierDispatchSettlementRequest,
    ) -> CompletionVerifierDispatch:
        request = copy_completion_verifier_dispatch_settlement_request(request)
        async with self._lock:
            proposal_id = self._completion_verifier_dispatch_proposals.get(request.dispatch_id)
            if proposal_id is None:
                raise KeyError(f"Completion verifier dispatch not found: {request.dispatch_id}")
            dispatches = self._completion_verifier_dispatches[proposal_id]
            index = next(
                position
                for position, item in enumerate(dispatches)
                if item.dispatch_id == request.dispatch_id
            )
            updated, changed = settle_completion_verifier_dispatch_record(
                dispatches[index],
                request,
                settled_at=self._clock(),
            )
            if changed:
                dispatches[index] = updated
            return copy_completion_verifier_dispatch(updated)

    async def list_completion_verifier_dispatches(
        self,
        proposal_id: str,
    ) -> tuple[CompletionVerifierDispatch, ...]:
        proposal_id = require_clean_nonblank(proposal_id, "proposal_id")
        async with self._lock:
            return tuple(
                copy_completion_verifier_dispatch(item)
                for item in self._completion_verifier_dispatches.get(proposal_id, ())
            )

    async def record_completion_evaluation_run(
        self,
        request: CompletionEvaluationRunRequest,
    ) -> CompletionEvaluationRun:
        request = copy_completion_evaluation_run_request(request)
        async with self._lock:
            existing_proposal_id = self._completion_evaluation_run_proposals.get(request.effect_id)
            if existing_proposal_id is not None:
                existing = next(
                    item
                    for item in self._completion_evaluation_runs[existing_proposal_id]
                    if item.effect_id == request.effect_id
                )
                return replay_completion_evaluation_run(existing, request)
            proposal = self._require_completion_proposal(request.proposal_id)
            contract = self._require_work_contract(proposal.contract)
            prior = tuple(self._completion_evaluation_runs.get(proposal.proposal_id, ()))
            require_completion_evaluation_admission(
                request,
                proposal=proposal,
                contract_evaluation=contract.evaluation,
                claim=self._completion_verification_claims.get(proposal.proposal_id),
                decided=proposal.proposal_id in self._decision_id_by_proposal,
                existing=prior,
                lease_now=self._ownership_clock(),
            )
            self._ensure_completion_proposal_is_current(proposal)
            record = completion_evaluation_run_from_request(
                request, proposal=proposal, started_at=self._clock()
            )
            self._completion_evaluation_runs.setdefault(proposal.proposal_id, []).append(record)
            self._completion_evaluation_run_proposals[record.effect_id] = proposal.proposal_id
            return copy_completion_evaluation_run(record)

    async def settle_completion_evaluation_run(
        self,
        request: CompletionEvaluationSettlementRequest,
    ) -> CompletionEvaluationRun:
        request = copy_completion_evaluation_settlement_request(request)
        async with self._lock:
            proposal_id = self._completion_evaluation_run_proposals.get(request.effect_id)
            if proposal_id is None:
                raise KeyError(f"Completion evaluation run not found: {request.effect_id}")
            runs = self._completion_evaluation_runs[proposal_id]
            index = next(
                position
                for position, item in enumerate(runs)
                if item.effect_id == request.effect_id
            )
            updated, changed = settle_completion_evaluation_run_record(
                runs[index], request, settled_at=self._clock()
            )
            if changed:
                runs[index] = updated
            return copy_completion_evaluation_run(updated)

    async def list_completion_evaluation_runs(
        self,
        proposal_id: str,
    ) -> tuple[CompletionEvaluationRun, ...]:
        proposal_id = require_clean_nonblank(proposal_id, "proposal_id")
        async with self._lock:
            return tuple(
                copy_completion_evaluation_run(item)
                for item in self._completion_evaluation_runs.get(proposal_id, ())
            )

    async def apply_completion_decision(
        self,
        request: CompletionDecisionApplicationRequest,
    ) -> Task:
        try:
            copied_request = copy_completion_decision_application_request(request)
        except BaseException:
            del request
            raise
        request = copied_request
        del copied_request
        request_sha256 = completion_decision_application_request_sha256(request)
        receipt_key = (request.task_id, request.idempotency_key)
        async with self._lock:
            receipt = self._decision_application_receipts.get(receipt_key)
            if receipt is not None:
                if receipt.request_sha256 != request_sha256:
                    raise WorkCompletionConflict(
                        "Decision-application identity is already bound to another request."
                    )
                return receipt.task.model_copy(deep=True)
            prior_receipt_key = self._decision_application_key_by_decision.get(request.decision_id)
            if prior_receipt_key is not None:
                raise WorkCompletionConflict(
                    "Completion decision was already applied under another identity."
                )
            task = self._require_task(request.task_id)
            decision = self._completion_decisions.get(request.decision_id)
            if decision is None:
                raise KeyError(f"Completion decision not found: {request.decision_id}")
            if decision.task_id != task.id:
                raise WorkCompletionConflict("Completion decision belongs to another task.")
            contract = self._ensure_task_contract_matches(task, decision.contract)
            attempt = self._require_work_attempt(decision.attempt_id)
            # The durable verifier decision, exact application tuple, and latest
            # attempt identity authorize this transition. The originating task
            # worker may have crashed or its lease may have expired while an
            # independent verifier was running.
            self._ensure_decision_attempt_is_current(task, attempt)
            proposal = self._require_completion_proposal(decision.proposal_id)
            profile = self._completion_verifier_profiles.get(proposal.proposal_id)
            if (
                profile is None
                or profile.profile.fingerprint != decision.verifier_profile_fingerprint
            ):
                raise WorkCompletionConflict(
                    "Completion decision has no exact verifier-profile authority."
                )
            from cayu.tasks._verified_work_policy import plan_decision_application

            updated, receipt = plan_decision_application(
                request,
                request_sha256=request_sha256,
                task=task,
                decision=decision,
                proposal=proposal,
                attempt=attempt,
                contract=contract,
                matching_gap_count=self._matching_completion_gap_count(decision),
                now=self._ownership_clock(),
            )
            if updated != task:
                self._store_task(updated)
            task = updated
            self._decision_application_receipts[receipt_key] = receipt
            self._decision_application_key_by_decision[decision.decision_id] = receipt_key
            return task.model_copy(deep=True)

    async def load_completion_decision_application_receipt(
        self,
        task_id: str,
        idempotency_key: str,
    ) -> CompletionDecisionApplicationReceipt | None:
        task_id = require_clean_nonblank(task_id, "task_id")
        idempotency_key = validate_work_completion_idempotency_key(idempotency_key)
        async with self._lock:
            receipt = self._decision_application_receipts.get((task_id, idempotency_key))
            if receipt is None:
                return None
            return CompletionDecisionApplicationReceipt.model_validate(
                receipt.model_dump(mode="python", warnings=False)
            )

    @runtime_task_creation
    async def create_task_operation(
        self, request: TaskCreate, operation: TaskCreationOperation
    ) -> Task:
        from cayu.tasks.operations import copy_creation_operation

        return await self._create_task(request, operation=copy_creation_operation(operation))

    @runtime_task_creation
    async def create_task(self, request: TaskCreate) -> Task:
        return await self._create_task(request)

    async def _create_task(
        self, request: TaskCreate, *, operation: TaskCreationOperation | None = None
    ) -> Task:
        from cayu.tasks.operations import (
            creation_operation_digest,
            prepare_creation_operation,
            verify_creation_receipt,
        )

        request = copy_task_create(request)
        digest = None if operation is None else creation_operation_digest(request, operation)
        async with self._lock:
            if request._active_key is not None:
                active = self._active_task(request._active_key)
                if active is not None:
                    raise TaskKeyActive(active.model_copy(deep=True))
            task_id = request.task_id or str(uuid4())
            retained = self._creation_operation_receipts.get(task_id)
            if retained is not None:
                return verify_creation_receipt(retained, digest, self._tasks.get(task_id))
            if operation is not None:
                source = (
                    None
                    if operation.replay_source is None
                    else self._tasks.get(operation.replay_source.task_id)
                )
                request = prepare_creation_operation(request, operation, source)
            if task_id in self._task_graph_by_task or task_id in self._task_group_retry_lineage:
                from cayu.tasks.graphs import TaskGraphConflict

                raise TaskGraphConflict("Retained graph member identity cannot be reused.")
            if request.schedule_policy is not None and task_id in self._tasks:
                existing = self._require_task(task_id)
                if (
                    existing.schedule is None
                    or existing.schedule.creation_sha256 != schedule_creation_digest(request)
                ):
                    raise TaskScheduleConflict(
                        "Task schedule creation conflicts with retained intent."
                    )
                return existing.model_copy(deep=True)
            parent = self._task_parent_for_create(request, task_id=task_id)
            if request.work_contract is not None:
                self._require_work_contract(request.work_contract)
                self._ensure_contract_session_accepts_attachment(
                    request.work_contract,
                    request.session_id,
                )
            admission_now = self._clock()
            task = _task_from_create(
                request,
                task_id=task_id,
                parent_task=parent,
                retry_started_at=admission_now,
                supports_verified_work_contracts=True,
                event_budget=True,
            )
            if task.id in self._tasks:
                raise ValueError(f"Task already exists: {task.id}")
            keyed = task_retry_key_request(request, task)
            key_state = None
            if keyed is not None:
                prior = self._task_retry_keys.get(keyed[0])
                key_state, admitted = admit_task_retry_key(
                    prior,
                    held=prior is not None
                    and retry_key_task_holds(request, self._tasks.get(prior.latest_task_id)),
                    retry_key=keyed[0],
                    budget=keyed[1],
                    budget_is_explicit=request.retry_budget is not None
                    and not request._one_task_per_retry_key,
                    implicit_budget=request.retry_budget is None and request.retry_policy is None,
                    task_id=task.id,
                    now=self._clock(),  # Read right before the decision.
                )
                if not admitted:
                    self._task_retry_keys[keyed[0]] = key_state
                    raise_task_retry_key_closed(key_state)
            prepared = self._prepare_task_write(task)
            if key_state is not None:
                self._task_retry_keys[key_state.retry_key] = key_state
            self._publish_prepared_task_write(prepared, event_now=admission_now)
            if request._active_key is not None:
                assert key_state is not None
                self._active_key_events[request._active_key] = key_state.retry_key
            if operation is not None:
                assert digest is not None
                self._creation_operation_receipts[task_id] = digest
            created = task.model_copy(deep=True)
        warn_implicit_event_budget(request, key_state)
        self._publish_task_admission_wakeup(task, now=admission_now)
        return created

    async def task_event_remaining_seconds(self, retry_key: str) -> float | None:
        retry_key = await _unscoped_task_retry_key(retry_key)
        async with self._lock:
            state = self._task_retry_keys.get(retry_key)
            if state is None:
                raise RuntimeError("Task event association has no durable budget record.")
            if state.status.value != "active":
                return 0.0
            deadline = state.elapsed_deadline
            return (
                None if deadline is None else max(0.0, (deadline - self._clock()).total_seconds())
            )

    async def check_claimed_task_event(self, opened: Task) -> tuple[Task, TaskRetryKeyState]:
        key = await dispatch_event_key(opened)
        async with self._lock:
            current = self._require_task(opened.id)
            fence = require_dispatch_claim(opened, current)
            updated = checked_dispatch_event(
                fence,
                current,
                self._task_retry_keys.get(key),
                event_now=self._clock(),
                lease_now=self._ownership_clock(),
            )
            self._task_retry_keys[key] = updated
            return current.model_copy(deep=True), updated.model_copy(deep=True)

    async def refresh_task_retry_key(self, retry_key: str) -> TaskRetryKeyState | None:
        retry_key = await _unscoped_task_retry_key(retry_key)
        async with self._lock:
            state = self._task_retry_keys.get(retry_key)
            if state is None:
                return None
            state = expire_task_retry_key(state, now=self._clock())
            self._task_retry_keys[retry_key] = state
            return state.model_copy(deep=True)

    async def expired_task_event_ids(self, *, limit: int = 100) -> list[str]:
        await _unscoped_task_retry_key("maintenance")
        limit = _validate_positive_int(limit, "limit")
        async with self._lock:
            now = self._clock()
            result = []
            for task in self._tasks.values():
                state = self._task_retry_keys.get(task.invocation.event_retry_key or "")
                if (
                    state is None
                    or task.status
                    in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}
                    or _task_cancellation_requested(task)
                    or _task_retry_cancellation_requested(task)
                ):
                    continue
                if state.status.value != "active" or (
                    state.elapsed_deadline is not None and now >= state.elapsed_deadline
                ):
                    result.append(task.id)
                    if len(result) == limit:
                        break
            return result

    async def load_task_retry_key(self, retry_key: str) -> TaskRetryKeyState | None:
        retry_key = await _unscoped_task_retry_key(retry_key)
        async with self._lock:
            state = self._task_retry_keys.get(retry_key)
            return None if state is None else state.model_copy(deep=True)

    async def load_active_task(self, key: str) -> Task | None:
        key = await unscoped_active_key(key)
        async with self._lock:
            task = self._active_task(key)
            return None if task is None else task.model_copy(deep=True)

    async def load_blocking_task(self, task: Task, *, _access_bounds=None) -> Task | None:
        key = task.concurrency_key
        if key is None or task.status is not TaskStatus.PENDING:
            return None
        async with self._lock:
            now = self._ownership_clock()
            others = [
                other
                for other in self._tasks.values()
                if other.concurrency_key == key and other.id != task.id
            ]
            holder = next(
                (other for other in others if self._holds_live_key_lease(other, now)), None
            )
            if holder is None and is_dispatch_key(key):
                earliest = self._earliest_dispatches().get(key)
                if earliest is not None and (earliest.created_at, earliest.id) < (
                    task.created_at,
                    task.id,
                ):
                    holder = earliest
            blocking = None if holder is None else holder.model_copy(deep=True)
        return visible_blocking_task(blocking, _access_bounds)

    def _active_task(self, key: str) -> Task | None:
        event_key = self._active_key_events.get(key)
        if event_key is None:
            return None
        event = self._task_retry_keys.get(event_key)
        return key_holder(
            key, event, None if event is None else self._tasks.get(event.latest_task_id)
        )

    async def reschedule_task(self, request: TaskRescheduleRequest) -> TaskScheduleReceipt:
        if type(request) is not TaskRescheduleRequest:
            raise TypeError("A typed task reschedule request is required.")
        request = revalidate_model_input(request, TaskRescheduleRequest)
        digest = schedule_mutation_digest(request)
        async with self._lock:
            key = (request.task_id, request.operation_id)
            retained = self._schedule_receipts.get(key)
            if retained is not None:
                if retained.request_sha256 != digest:
                    raise TaskScheduleConflict("Schedule operation identity has different content.")
                return retained.model_copy(deep=True)
            current = self._require_task(request.task_id)
            if self._task_has_unsettled_local_execution_attempt(current.id):
                raise TaskScheduleConflict("Task has unsettled execution authority.")
            now = self._clock()
            updated = rescheduled_task(current, request, now=now)
            receipt = schedule_receipt(
                updated, request, now=now, kind=TaskScheduleEventType.RESCHEDULED
            )
            self._store_task(updated, schedule_operation_id=request.operation_id)
            self._schedule_receipts[key] = receipt
        # A changed future deadline can shorten an existing worker wait. The
        # edge is advisory and contains no task data; claims recheck the store.
        self._publish_task_admission_broadcast()
        return receipt.model_copy(deep=True)

    async def cancel_scheduled_task(
        self, request: TaskScheduleCancelRequest
    ) -> TaskScheduleReceipt:
        if type(request) is not TaskScheduleCancelRequest:
            raise TypeError("A typed task schedule cancellation is required.")
        request = revalidate_model_input(request, TaskScheduleCancelRequest)
        async with self._lock:
            return self._cancel_scheduled_task(request, error=None)

    def _cancel_scheduled_task(
        self, request: TaskScheduleCancelRequest, *, error: dict[str, Any] | None
    ) -> TaskScheduleReceipt:
        digest = schedule_mutation_digest(request)
        key = (request.task_id, request.operation_id)
        retained = self._schedule_receipts.get(key)
        if retained is not None:
            if retained.request_sha256 != digest:
                raise TaskScheduleConflict("Schedule operation identity has different content.")
            return retained.model_copy(deep=True)
        current = self._require_task(request.task_id)
        state = require_schedule_mutation(current, request.expected_revision, cancel=True)
        now = self._ownership_clock()
        updated, retry_settlement = self._prepare_finished_task(
            current.id,
            TaskStatus.CANCELLED,
            result=None,
            error=error,
            now=now,
            worker_id=None,
            expected_lease_expires_at=None,
            accepted_decision_id=None,
        )
        updated = updated.model_copy(
            update={
                "schedule": state.model_copy(update={"revision": schedule_revision_after(state)})
            }
        )
        kind = (
            TaskScheduleEventType.CANCELLED
            if updated.status is TaskStatus.CANCELLED
            else TaskScheduleEventType.CANCELLATION_REQUESTED
        )
        receipt = schedule_receipt(updated, request, now=now, kind=kind)
        if retry_settlement is not None:
            retry_settlement = retry_settlement.model_copy(update={"task": updated}, deep=True)
        self._store_task(updated, schedule_operation_id=request.operation_id)
        if retry_settlement is not None:
            self._retry_settlements[(updated.id, retry_settlement.idempotency_key)] = (
                retry_settlement
            )
        self._schedule_receipts[key] = receipt
        return receipt.model_copy(deep=True)

    async def list_task_schedule_events(
        self, task_id: str, *, after_sequence: int = 0, limit: int = 100
    ) -> list[TaskScheduleEvent]:
        task_id = require_clean_nonblank(task_id, "task_id")
        if type(after_sequence) is not int or not 0 <= after_sequence <= 9007199254740991:
            raise ValueError("after_sequence must be a bounded nonnegative integer.")
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("Schedule event limit must be between 1 and 1000.")
        async with self._lock:
            events = self._schedule_events.get(task_id, ())
            return [
                event.model_copy(deep=True)
                for event in events[after_sequence : after_sequence + limit]
            ]

    async def next_task_schedule_wakeup(self, query: TaskQuery | None = None) -> TaskScheduleWakeup:
        query = copy_task_query(query)
        _ensure_claim_query_supported(query)
        async with self._lock:
            now = self._clock()
            if query.status is not None and query.status is not TaskStatus.PENDING:
                return TaskScheduleWakeup(as_of=now)
            due: datetime | None = None
            expiry: datetime | None = None
            maintenance = False
            for task in self._tasks.values():
                if (
                    task.session_id is not None
                    or task.status not in _UNADMITTED_SCHEDULE_STATUSES
                    or not _task_matches_claim_filter(task, query)
                    or self._task_has_unsettled_local_execution_attempt(task.id)
                ):
                    continue
                if (
                    task.status is TaskStatus.PENDING
                    and task.available_at is not None
                    and task.available_at > now
                    and (task.schedule is None or task.schedule.admitted_at is None)
                    and not _task_retry_attempt_elapsed(task, series_now=now)
                ):
                    due = task.available_at if due is None else min(due, task.available_at)
                if task.schedule is not None and task.schedule.admitted_at is None:
                    if task.schedule.policy.expires_at is not None:
                        candidate_expiry = task.schedule.policy.expires_at
                        if candidate_expiry > now:
                            expiry = (
                                candidate_expiry
                                if expiry is None
                                else min(expiry, candidate_expiry)
                            )
                    assert task.available_at is not None
                    eligibility = task_schedule_eligibility(
                        available_at=task.available_at, policy=task.schedule.policy, as_of=now
                    )
                    maintenance |= eligibility in {
                        TaskScheduleEligibility.EXPIRED,
                        TaskScheduleEligibility.SKIPPED,
                    }
            return TaskScheduleWakeup(
                as_of=now,
                next_available_at=due,
                next_expiry_at=expiry,
                maintenance_required=maintenance,
            )

    async def lease_clock(self) -> datetime:
        return self._ownership_clock()

    @runtime_task_creation
    async def create_running_task(
        self,
        request: TaskCreate,
        *,
        session_invocation: SessionInvocationBinding,
    ) -> Task:
        request = copy_task_create(request)
        session_binding = _copy_required_session_binding(session_invocation)
        async with self._lock:
            task_id = request.task_id or str(uuid4())
            parent = self._task_parent_for_create(request, task_id=task_id)
            if request.work_contract is not None:
                self._require_work_contract(request.work_contract)
                self._ensure_contract_session_accepts_attachment(
                    request.work_contract,
                    request.session_id,
                )
            task = _running_task_from_create(
                request,
                task_id=task_id,
                parent_task=parent,
                session_invocation=session_binding,
                retry_started_at=self._clock(),
                supports_verified_work_contracts=True,
            )
            if task.id in self._tasks:
                raise ValueError(f"Task already exists: {task.id}")
            self._store_task(task)
            return task.model_copy(deep=True)

    async def load_task(self, task_id: str, *, _access_bounds=None) -> Task | None:
        if _access_bounds is None:
            from cayu.resource_access import current_data_bounds

            _access_bounds = await current_data_bounds("tasks")
        task_id = require_clean_nonblank(task_id, "task_id")
        async with self._lock:
            task = self._tasks.get(task_id)
            if _access_bounds is not None:
                from cayu.tasks.access import require_read

                require_read(task, _access_bounds)
            if task is None:
                return None
            return task.model_copy(deep=True)

    async def load_task_stop_request(self, task_id: str) -> TaskStopRequest | None:
        from cayu.tasks.restart import _task_stop_request

        task_id = require_clean_nonblank(task_id, "task_id")
        async with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            return _task_stop_request(
                task.status, task.status_reason, task.status_payload, task.error
            )

    async def load_active_attached_task_worker(
        self,
        task_id: str,
        worker_id: str,
        *,
        session_id: str,
        session_instance_id: str,
    ) -> Task:
        task_id = require_clean_nonblank(task_id, "task_id")
        worker_id = require_clean_nonblank(worker_id, "worker_id")
        session_id = require_clean_nonblank(session_id, "session_id")
        session_instance_id = require_clean_nonblank(
            session_instance_id,
            "session_instance_id",
        )
        async with self._lock:
            task = self._require_task(task_id)
            return _require_active_attached_task_worker(
                task,
                worker_id=worker_id,
                session_id=session_id,
                session_instance_id=session_instance_id,
                now=self._ownership_clock(),
            )

    async def load_direct_attached_task_resume(
        self,
        task_id: str,
        *,
        session_id: str,
        session_instance_id: str,
    ) -> Task:
        task_id = require_clean_nonblank(task_id, "task_id")
        session_id = require_clean_nonblank(session_id, "session_id")
        session_instance_id = require_clean_nonblank(
            session_instance_id,
            "session_instance_id",
        )
        async with self._lock:
            return _require_direct_attached_task_resume(
                self._require_task(task_id),
                session_id=session_id,
                session_instance_id=session_instance_id,
            )

    async def load_invocation_snapshot(
        self,
        task_id: str,
    ) -> TaskInvocationSnapshot | None:
        task_id = require_clean_nonblank(task_id, "task_id")
        async with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            return TaskInvocationSnapshot(
                id=task.id,
                session_id=task.session_id,
                session_instance_id=task.session_instance_id,
                invocation=task.invocation,
            )

    async def list_tasks(
        self, query: TaskQuery | None = None, *, _access_bounds=None
    ) -> list[Task]:
        if _access_bounds is None:
            from cayu.resource_access import current_data_bounds

            _access_bounds = await current_data_bounds("tasks")
        query = copy_task_query(query)
        async with self._lock:
            tasks = self._matching_tasks_unlocked(query, _access_bounds)
            tasks = _sort_tasks(tasks, query.order_by)
            page = tasks[query.offset : query.offset + query.limit]
            return [task.model_copy(deep=True) for task in page]

    async def latest_tasks(
        self, query: TaskQuery | None = None, *, by: str | None = None, _access_bounds=None
    ) -> list[Task]:
        path = None if by is None else latest_tasks_key_path(by)
        query = copy_task_query(query)
        if _access_bounds is None:
            from cayu.resource_access import current_data_bounds

            _access_bounds = await current_data_bounds("tasks")
        async with self._lock:
            matching = self._matching_tasks_unlocked(query, _access_bounds)
            page = select_latest_tasks(matching, query, path)
            return [task.model_copy(deep=True) for task in page]

    def _matching_tasks_unlocked(self, query: TaskQuery, access_bounds) -> list[Task]:
        """The tasks ``list_tasks`` and ``latest_tasks`` select from, before ordering."""

        from cayu.tasks.abandoned import is_fenced_after_worker_loss
        from cayu.tasks.access import visible

        fenced_now = self._ownership_clock()
        return [
            task
            for task in self._tasks.values()
            if _task_matches(task, query)
            and (
                query.fenced_after_worker_loss is None
                or is_fenced_after_worker_loss(task, fenced_now) is query.fenced_after_worker_loss
            )
            and (access_bounds is None or visible(task, access_bounds))
        ]

    async def claim_session_closure(
        self, claim: TaskSessionClosureClaim
    ) -> TaskSessionClosureClaim:
        claim = copy_task_session_closure_claim(claim)
        async with self._lock:
            from cayu.tasks._memory_graphs import require_graph_deletion_ready

            if claim.purpose == "deletion":
                require_graph_deletion_ready(self, claim.task_ids)
            from cayu.tasks._session_retention_fence import (
                admit_retained_claim,
                require_current_retention_claim,
            )

            require_current_retention_claim(
                claim, self._session_retention_epochs.get(claim.session_id)
            )
            existing = self._session_closure_claims.get(claim.session_id)
            if existing is not None:
                existing = copy_task_session_closure_claim(existing)
                admitted = admit_retained_claim(
                    existing, claim, plan_release=self.supports_session_retention_plan_release
                )
                if admitted != existing:
                    self._session_closure_claims[claim.session_id] = admitted
                return claim
            if claim.additional_plan_ids:
                raise ValueError("Cannot create a closure with multiple plans.")
            indexed = self._task_keys_by_session.get(claim.session_id, ())
            if len(indexed) != len(claim.task_ids) or {item[1] for item in indexed} != set(
                claim.task_ids
            ):
                raise ValueError("Task closure set changed before admission.")
            for task_id in claim.task_ids:
                task = self._tasks.get(task_id)
                if task is None or task.session_id != claim.session_id:
                    raise ValueError("Task closure source is unavailable.")
                if (
                    task.status
                    not in {
                        TaskStatus.COMPLETED,
                        TaskStatus.FAILED,
                        TaskStatus.CANCELLED,
                        TaskStatus.DEPENDENCY_SKIPPED,
                    }
                    or task.worker_id is not None
                    or task.lease_expires_at is not None
                ):
                    raise ValueError("Task closure requires quiescent terminal tasks.")
            if claim.retention_run_epoch is not None:
                assert claim.retention_instance_id is not None
                self._session_retention_epochs.setdefault(
                    claim.session_id, (claim.retention_instance_id, claim.retention_run_epoch)
                )
            self._session_closure_claims[claim.session_id] = claim
            return copy_task_session_closure_claim(claim)

    async def load_session_retention_epoch(self, session_id: str) -> tuple[str, int] | None:
        session_id = require_clean_nonblank(session_id, "session_id")
        async with self._lock:
            return self._session_retention_epochs.get(session_id)

    async def advance_session_retention_epoch(
        self,
        session_id: str,
        *,
        session_instance_id: str,
        run_epoch: int,
        expected_session_instance_id: str | None = None,
        release_plan_id: str | None = None,
    ) -> None:
        from cayu.tasks._session_retention_fence import (
            remaining_retention_claim,
            require_retention_predecessor,
            retention_epoch,
        )

        session_id, session_instance_id, run_epoch = retention_epoch(
            session_id, session_instance_id, run_epoch
        )
        async with self._lock:
            if (session_id, session_instance_id) in self._retired_retention_instances:
                raise ValueError("Task retention epoch belongs to a retired session instance.")
            floor = self._session_retention_epochs.get(session_id)
            require_retention_predecessor(floor, session_instance_id, expected_session_instance_id)
            if floor is not None and floor[0] != session_instance_id:
                self._retired_retention_instances.add((session_id, floor[0]))
                floor = None
            floor_epoch = max(run_epoch, 0 if floor is None else floor[1])
            self._session_retention_epochs[session_id] = (session_instance_id, floor_epoch)
            claim = self._session_closure_claims.get(session_id)
            if claim is not None:
                remaining = remaining_retention_claim(
                    claim, session_instance_id, run_epoch, release_plan_id=release_plan_id
                )
                if remaining is None:
                    del self._session_closure_claims[session_id]
                else:
                    self._session_closure_claims[session_id] = remaining

    async def load_session_closure_claim(self, session_id: str) -> TaskSessionClosureClaim | None:
        session_id = require_clean_nonblank(session_id, "session_id")
        async with self._lock:
            claim = self._session_closure_claims.get(session_id)
            return None if claim is None else copy_task_session_closure_claim(claim)

    async def delete_session_tasks(
        self,
        session_id: str,
        *,
        task_ids: tuple[str, ...],
        policy: Any,
    ) -> None:
        session_id = require_clean_nonblank(session_id, "session_id")
        task_id_set = set(task_ids)
        async with self._lock:
            claim = self._session_closure_claims.get(session_id)
            if claim is not None and task_id_set != set(claim.task_ids):
                raise ValueError("Task deletion conflicts with the retained closure set.")
            tasks = [self._tasks.get(task_id) for task_id in task_ids]
            from cayu.tasks._memory_graphs import require_graph_deletion_ready

            require_graph_deletion_ready(self, task_ids)
            if any(
                (task is None and claim is None)
                or (task is not None and task.session_id != session_id)
                for task in tasks
            ):
                raise ValueError("Task closure authority changed during deletion.")
            tasks = [task for task in tasks if task is not None]
            if any(
                task.status
                not in {
                    TaskStatus.COMPLETED,
                    TaskStatus.FAILED,
                    TaskStatus.CANCELLED,
                    TaskStatus.DEPENDENCY_SKIPPED,
                }
                or task.worker_id is not None
                or task.lease_expires_at is not None
                for task in tasks
            ):
                raise ValueError("Task closure requires quiescent terminal tasks.")
            self._remove_tasks(tasks, task_id_set)

    def _remove_tasks(self, tasks: Sequence[Task], task_id_set: set[str]) -> None:
        """Remove finished tasks and every record they own, under the store's lock."""

        # Resolve ownership before mutation. Equal strings in other identity
        # namespaces (sessions, contracts, workers) do not confer task ownership.
        attempt_ids = {
            key for key, value in self._work_attempts.items() if value.task_id in task_id_set
        }
        admission_ids = {
            key
            for key, value in self._work_attempt_admissions.items()
            if value.task_id in task_id_set
        }
        attempt_ids.update(self._work_attempt_admissions[key].attempt_id for key in admission_ids)
        proposal_ids = {
            key
            for key, value in self._completion_proposals.items()
            if value.attempt_id in attempt_ids
        }
        decision_ids = {
            key
            for key, value in self._completion_decisions.items()
            if value.proposal_id in proposal_ids
        }
        local_attempt_ids = {
            key
            for key, value in self._local_execution_attempts.items()
            if value.authority.task_id in task_id_set
        }
        owned_entries: tuple[tuple[dict[Any, Any], set[Any]], ...] = (
            (self._schedule_events, task_id_set),
            (self._task_worker_stops, task_id_set),
            (
                self._schedule_receipts,
                {key for key in self._schedule_receipts if key[0] in task_id_set},
            ),
            (self._work_attempts, attempt_ids),
            (self._work_attempt_admissions, admission_ids),
            (self._completion_proposals, proposal_ids),
            (self._completion_decisions, decision_ids),
            (self._local_execution_attempts, local_attempt_ids),
            (self._attempt_ids_by_task, task_id_set),
            (self._latest_admission_id_by_task, task_id_set),
            (self._admission_id_by_attempt, attempt_ids),
            (self._proposal_id_by_attempt, attempt_ids),
            (self._completion_verifier_profiles, proposal_ids),
            (self._completion_verifier_dispatches, proposal_ids),
            (self._completion_evaluation_runs, proposal_ids),
            (
                self._completion_evaluation_run_proposals,
                {
                    key
                    for key, value in self._completion_evaluation_run_proposals.items()
                    if value in proposal_ids
                },
            ),
            (
                self._completion_verifier_dispatch_proposals,
                {
                    key
                    for key, value in self._completion_verifier_dispatch_proposals.items()
                    if value in proposal_ids
                },
            ),
            (self._completion_verification_claims, proposal_ids),
            (self._decision_id_by_proposal, proposal_ids),
            (self._decision_application_key_by_decision, decision_ids),
            (self._work_attempt_lifecycle_receipts, admission_ids),
            (
                self._admission_id_by_session_interaction,
                {
                    key
                    for key, value in self._admission_id_by_session_interaction.items()
                    if value in admission_ids
                },
            ),
            (
                self._unreleased_admission_id_by_session,
                {
                    key
                    for key, value in self._unreleased_admission_id_by_session.items()
                    if value in admission_ids
                },
            ),
            (
                self._lifecycle_admission_by_settlement_id,
                {
                    key
                    for key, value in self._lifecycle_admission_by_settlement_id.items()
                    if value in admission_ids
                },
            ),
            (
                self._local_execution_attempt_by_lineage,
                {
                    key
                    for key, value in self._local_execution_attempt_by_lineage.items()
                    if value in local_attempt_ids
                },
            ),
            (
                self._work_attempt_preparation_holds,
                {
                    key
                    for key, value in self._work_attempt_preparation_holds.items()
                    if value.task.id in task_id_set
                },
            ),
            (
                self._work_attempt_execution_claims,
                {
                    key
                    for key, value in self._work_attempt_execution_claims.items()
                    if value.admission_id in admission_ids
                },
            ),
            (
                self._verification_claims_by_id,
                {
                    key
                    for key, value in self._verification_claims_by_id.items()
                    if value.proposal_id in proposal_ids
                },
            ),
        )
        for mapping in (
            self._terminalization_receipts,
            self._interrupted_handoff_receipts,
            self._retry_settlements,
            self._retry_reconciliation_rejections,
            self._cancellation_reconciliation_rejections,
            self._decision_application_receipts,
        ):
            # These exact-replay indexes are keyed by (task_id, operation_id).
            for key in tuple(mapping):
                if key[0] in task_id_set:
                    mapping.pop(key, None)
        for mapping, removed_ids in owned_entries:
            for key in removed_ids:
                cast("dict[Any, Any]", mapping).pop(key, None)
        for topology_index, scope_ids in (
            (self._task_keys_by_session, {task.session_id for task in tasks}),
            (self._task_keys_by_parent, {task.parent_task_id for task in tasks}),
        ):
            for scope_id in scope_ids:
                if scope_id is None:
                    continue
                entries = [
                    entry
                    for entry in topology_index.get(scope_id, ())
                    if entry[1] not in task_id_set
                ]
                if entries:
                    topology_index[scope_id] = entries
                else:
                    topology_index.pop(scope_id, None)
        for scope_id in {task.session_id for task in tasks}:
            if scope_id is None:
                continue
            contracted = self._contracted_task_ids_by_session.get(scope_id)
            if contracted is not None:
                for task_id in task_id_set:
                    contracted.pop(task_id, None)
                if not contracted:
                    self._contracted_task_ids_by_session.pop(scope_id, None)
        for task_id in task_id_set:
            self._tasks.pop(task_id, None)
        self._task_id_by_interrupted_handoff_id = {
            key: value
            for key, value in self._task_id_by_interrupted_handoff_id.items()
            if value not in task_id_set
        }
        self._interrupted_continuation_claims = {
            key: value
            for key, value in self._interrupted_continuation_claims.items()
            if value[0] not in task_id_set
        }

    async def delete_task(
        self, task_id: str, *, allow_repeat: bool = False, check_only: bool = False
    ) -> tuple[str, ...]:
        from cayu.tasks.deletion import (
            child_refusal,
            closed_retry_key,
            deleted_task_receipt,
            graph_refusal,
            load_attempts,
            occurrence_series_id,
            require_deletable,
            require_deletion_access,
            require_key_releasable,
            require_occurrence_deletable,
            unsettled_attempt_refusal,
        )

        await require_deletion_access()
        task_id = require_clean_nonblank(task_id, "task_id")
        async with self._lock:
            tasks = load_attempts(task_id, self._tasks.get)
            if not tasks:
                return ()
            require_deletable(tasks)
            ids = tuple(task.id for task in tasks)
            if any(
                key in self._task_graph_by_task or key in self._task_group_retry_lineage
                for key in ids
            ):
                raise graph_refusal()
            for parent_id in ids:
                for _, child_id in self._task_keys_by_parent.get(parent_id, ()):
                    raise child_refusal(child_id)
            if any(
                not record.retry_admissible and record.authority.task_id in ids
                for record in self._local_execution_attempts.values()
            ):
                raise unsettled_attempt_refusal()
            state = self._task_series.get(occurrence_series_id(tasks) or "")
            now = self._clock()
            require_occurrence_deletable(tasks, state, now=now, allow_repeat=allow_repeat)
            retry_key = tasks[0].invocation.event_retry_key
            if retry_key is not None:
                require_key_releasable(
                    sorted(
                        (task.id, task.status)
                        for task in self._tasks.values()
                        if task.invocation.event_retry_key == retry_key and task.id not in ids
                    ),
                    allow_repeat=allow_repeat,
                )
            if check_only:
                return ids
            self._remove_tasks(tasks, set(ids))
            receipt = deleted_task_receipt(retry_key)
            if allow_repeat:
                self._creation_operation_receipts = {
                    key: kept
                    for key, kept in self._creation_operation_receipts.items()
                    if key not in ids and (retry_key is None or kept != receipt)
                }
            else:
                for deleted in ids:
                    self._creation_operation_receipts[deleted] = receipt
            if retry_key is not None and allow_repeat:
                self._task_retry_keys.pop(retry_key, None)
                self._active_key_events = {
                    key: event
                    for key, event in self._active_key_events.items()
                    if event != retry_key
                }
            elif retry_key is not None:
                closed = closed_retry_key(self._task_retry_keys.get(retry_key), now=now)
                if closed is not None:
                    self._task_retry_keys[retry_key] = closed
            return ids

    async def query_task_topology(
        self,
        query: TaskTopologyQuery,
    ) -> TaskTopologyStoreResult:
        if type(query) is not TaskTopologyQuery:
            raise TypeError("Task topology queries must be TaskTopologyQuery instances.")
        query = TaskTopologyQuery.model_validate(query.model_dump(mode="python"))
        async with self._lock:
            session_branch_limits, child_branch_limits = _allocate_task_topology_branch_limits(
                query
            )
            expanded_parents: list[TaskTopologyNode] = []
            for parent_id in query.expanded_parent_ids:
                parent = self._tasks.get(parent_id)
                if parent is None:
                    raise KeyError(f"Task not found: {parent_id}")
                expanded_parents.append(TaskTopologyNode.from_task(parent))

            session_candidates: list[list[TaskTopologyNode]] = []
            for session_id, branch_limit in zip(
                query.linked_session_ids,
                session_branch_limits,
                strict=True,
            ):
                session_candidates.append(
                    [
                        TaskTopologyNode.from_task(task)
                        for task in self._task_topology_candidates(
                            self._task_keys_by_session.get(session_id, ()),
                            cursor=query.session_cursors.get(session_id),
                            scope_kind="session",
                            scope_id=session_id,
                            limit=branch_limit,
                        )
                    ]
                )

            child_candidates: list[list[TaskTopologyNode]] = []
            for parent, branch_limit in zip(
                expanded_parents,
                child_branch_limits,
                strict=True,
            ):
                child_candidates.append(
                    [
                        TaskTopologyNode.from_task(task)
                        for task in self._task_topology_candidates(
                            self._task_keys_by_parent.get(parent.id, ()),
                            cursor=query.child_cursors.get(parent.id),
                            scope_kind="parent_task",
                            scope_id=parent.id,
                            limit=branch_limit,
                        )
                    ]
                )

            async def load_parent_links(task_ids: tuple[str, ...]) -> Mapping[str, str | None]:
                links: dict[str, str | None] = {}
                for task_id in task_ids:
                    task = self._tasks.get(task_id)
                    if task is None:
                        continue
                    links[task_id] = _bounded_optional_task_topology_parent_id(task.parent_task_id)
                return links

            await _validate_task_topology_ancestry(
                (
                    *expanded_parents,
                    *(task for branch in session_candidates for task in branch),
                    *(task for branch in child_candidates for task in branch),
                ),
                load_parent_links,
            )
            result = build_task_topology_result(
                observed_at=self._ownership_clock(),
                linked_session_ids=query.linked_session_ids,
                session_branch_candidates=session_candidates,
                session_branch_limits=session_branch_limits,
                expanded_parents=expanded_parents,
                child_branch_candidates=child_candidates,
                child_branch_limits=child_branch_limits,
                session_task_limit=query.session_task_limit,
                child_limit=query.child_limit,
            )
            return result

    async def query_task_index(
        self,
        query: TaskIndexQuery,
        *,
        matches: TaskIndexPredicate | None = None,
        search: TaskSearchMatch | None = None,
    ) -> TaskIndexResult:
        from cayu.tasks._memory_index import query_index

        return await query_index(self, query, matches=matches, search=search)

    async def aggregate_operational_snapshot(
        self,
        filters: TaskAggregateFilter | None = None,
    ) -> TaskOperationalSnapshot:
        filters = copy_task_aggregate_filter(filters)
        task_query = task_query_from_aggregate_filter(filters)
        async with self._lock:
            as_of = self._clock()
            unsettled_task_ids: set[str] = set()
            unsettled_retry_series_ids: set[str] = set()
            for item_index, record in enumerate(
                self._local_execution_attempts.values(),
                start=1,
            ):
                if not record.retry_admissible:
                    unsettled_task_ids.add(record.authority.task_id)
                    if record.authority.retry_series_id is not None:
                        unsettled_retry_series_ids.add(record.authority.retry_series_id)
                if item_index % _IN_MEMORY_AGGREGATE_CANCELLATION_INTERVAL == 0:
                    await _cooperate_with_in_memory_aggregate_cancellation()
            counts = {status: 0 for status in TaskStatus}
            total_count = 0
            claimable_pending_count = 0
            scheduled_pending_count = 0
            for item_index, task in enumerate(self._tasks.values(), start=1):
                if _task_matches(task, task_query):
                    counts[task.status] += 1
                    total_count += 1
                    if task.status == TaskStatus.PENDING:
                        if task.available_at is not None and task.available_at > as_of:
                            scheduled_pending_count += 1
                        elif (
                            task.session_id is None
                            and task.id not in unsettled_task_ids
                            and (
                                task.retry_series is None
                                or task.retry_series.series_id not in unsettled_retry_series_ids
                            )
                        ):
                            claimable_pending_count += 1
                if item_index % _IN_MEMORY_AGGREGATE_CANCELLATION_INTERVAL == 0:
                    await _cooperate_with_in_memory_aggregate_cancellation()
            return TaskOperationalSnapshot(
                as_of=as_of,
                total_count=total_count,
                counts_by_status=TaskStatusCounts.model_validate(counts),
                claimable_pending_count=claimable_pending_count,
                scheduled_pending_count=scheduled_pending_count,
                accuracy=EXACT_AGGREGATE.model_copy(),
            )

    async def start_task(
        self,
        task_id: str,
        *,
        session_id: str | None = None,
        session_invocation: SessionInvocationBinding | None = None,
    ) -> Task:
        task_id = require_clean_nonblank(task_id, "task_id")
        if session_id is not None:
            session_id = require_clean_nonblank(session_id, "session_id")
        session_binding = _copy_optional_session_binding(session_invocation)
        async with self._lock:
            task = self._require_task(task_id)
            _ensure_retry_series_queue_attempt(task.retry_series)
            now = self._ownership_clock()
            _ensure_can_transition(task, TaskStatus.RUNNING)
            effective_session_id = _task_session_id_for_start(
                task_id=task.id,
                stored_session_id=task.session_id,
                requested_session_id=session_id,
            )
            self._ensure_contract_session_accepts_attachment(
                task.work_contract,
                effective_session_id,
                require_session=True,
            )
            _task_invocation_for_attachment(
                task.invocation,
                session_id=effective_session_id,
                session_binding=session_binding,
            )
            session_instance_id = _task_session_instance_for_attachment(
                stored_session_instance_id=task.session_instance_id,
                session_id=effective_session_id,
                session_binding=session_binding,
            )
            updated = task.model_copy(
                update={
                    "status": TaskStatus.RUNNING,
                    "session_id": effective_session_id,
                    "session_instance_id": session_instance_id,
                    "started_at": task.started_at or now,
                    "updated_at": now,
                }
            )
            self._store_task(updated)
            return updated.model_copy(deep=True)

    async def attach_task(
        self,
        task_id: str,
        *,
        session_id: str,
        session_invocation: SessionInvocationBinding,
        worker_id: str,
        lease_expires_at: datetime | None = None,
        claim_generation: int | None = None,
    ) -> Task:
        task_id = require_clean_nonblank(task_id, "task_id")
        session_id = require_clean_nonblank(session_id, "session_id")
        worker_id = require_clean_nonblank(worker_id, "worker_id")
        expected_lease = (
            None
            if lease_expires_at is None
            else normalize_utc_datetime(lease_expires_at, "lease_expires_at")
        )
        claim_generation = validate_claim_generation(claim_generation)
        session_binding = _copy_required_session_binding(session_invocation)
        async with self._lock:
            task = self._require_task(task_id)
            _ensure_retry_series_queue_attempt(task.retry_series)
            now = self._ownership_clock()
            if not _can_attach_claimed_task(task, worker_id=worker_id, now=now):
                _raise_task_claim_attach_error(task, worker_id, now=now)
            if expected_lease is None and claim_generation is None:
                raise TaskClaimLost("Task attachment requires its exact worker lease.")
            fenced_claim_lease(
                task,
                worker_id,
                lease_expires_at=expected_lease,
                claim_generation=claim_generation,
                now=now,
            )
            self._ensure_contract_session_accepts_attachment(
                task.work_contract,
                session_id,
            )
            _task_invocation_for_attachment(
                task.invocation,
                session_id=session_id,
                session_binding=session_binding,
            )
            session_instance_id = _task_session_instance_for_attachment(
                stored_session_instance_id=task.session_instance_id,
                session_id=session_id,
                session_binding=session_binding,
            )
            updated = task.model_copy(
                update={
                    "status": TaskStatus.RUNNING,
                    "session_id": session_id,
                    "session_instance_id": session_instance_id,
                    "started_at": task.started_at or now,
                    "updated_at": now,
                }
            )
            self._store_task(updated)
            return updated.model_copy(deep=True)

    async def complete_task(
        self,
        task_id: str,
        result: dict[str, Any],
        *,
        worker_id: str | None = None,
        lease_expires_at: datetime | None = None,
        handoff_id: str | None = None,
        claim_generation: int | None = None,
    ) -> Task:
        task_id = require_clean_nonblank(task_id, "task_id")
        result = copy_durable_json_object(result, "result")
        claim_generation = validate_claim_generation(claim_generation)
        if worker_id is not None and lease_expires_at is None and claim_generation is None:
            raise TaskClaimLost(
                "Worker-owned task terminalization requires its exact lease generation."
            )
        async with (
            managed_task_lease_mutation(
                task_id=task_id,
                worker_id=worker_id,
                handoff_id=handoff_id,
                presented_lease_expires_at=lease_expires_at,
                presented_claim_generation=claim_generation,
            ) as managed,
            self._lock,
        ):
            fenced_lease, fenced_handoff_id = (
                (managed.lease_expires_at, handoff_id)
                if worker_id is None or managed.claim_generation is None
                else self._fence_claim(task_id, worker_id, managed.claim_generation)
            )
            return self._finish_task(
                task_id,
                TaskStatus.COMPLETED,
                result=result,
                error=None,
                worker_id=worker_id,
                expected_lease_expires_at=fenced_lease,
                handoff_id=fenced_handoff_id,
            )

    async def fail_task(
        self,
        task_id: str,
        error: dict[str, Any],
        *,
        worker_id: str | None = None,
        lease_expires_at: datetime | None = None,
        handoff_id: str | None = None,
        claim_generation: int | None = None,
    ) -> Task:
        task_id = require_clean_nonblank(task_id, "task_id")
        error = copy_durable_json_object(error, "error")
        claim_generation = validate_claim_generation(claim_generation)
        if worker_id is not None and lease_expires_at is None and claim_generation is None:
            raise TaskClaimLost(
                "Worker-owned task terminalization requires its exact lease generation."
            )
        async with (
            managed_task_lease_mutation(
                task_id=task_id,
                worker_id=worker_id,
                handoff_id=handoff_id,
                presented_lease_expires_at=lease_expires_at,
                presented_claim_generation=claim_generation,
            ) as managed,
            self._lock,
        ):
            fenced_lease, fenced_handoff_id = (
                (managed.lease_expires_at, handoff_id)
                if worker_id is None or managed.claim_generation is None
                else self._fence_claim(task_id, worker_id, managed.claim_generation)
            )
            return self._finish_task(
                task_id,
                TaskStatus.FAILED,
                result=None,
                error=error,
                worker_id=worker_id,
                expected_lease_expires_at=fenced_lease,
                handoff_id=fenced_handoff_id,
            )

    async def terminalize_task(self, request: TaskTerminalizationRequest) -> Task:
        return await self._terminalize_task(request, deferred=False)

    async def _terminalize_task(
        self, request: TaskTerminalizationRequest, *, deferred: bool
    ) -> Task:
        request, request_sha256 = prepare_task_terminalization(request)
        receipt_key = (request.task_id, request.idempotency_key)
        async with self._lock:
            existing = self._terminalization_receipts.get(receipt_key)
            if existing is not None:
                return _replay_task_terminalization_receipt(
                    request=request,
                    request_sha256=request_sha256,
                    receipt=existing,
                    current_task=self._tasks.get(request.task_id),
                )

            task = self._require_task(request.task_id)
            if request.task_id in self._latest_admission_id_by_task:
                raise WorkAttemptExecutionClaimLost(
                    "Admitted work attempts cannot use ordinary terminalization."
                )
            if task.retry_series is not None:
                raise ValueError(
                    "Retry-series tasks require settle_task_retry_attempt for "
                    "completion or failure."
                )
            if task.status in {
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
            }:
                raise TaskTerminalizationConflict(
                    "Task is terminal without the matching terminalization receipt."
                )
            committed_at = self._ownership_clock()
            if deferred:
                recovery = deferred_recovery(
                    task,
                    request,
                    blocked=self._task_has_unsettled_local_execution_attempt(task.id),
                    now=committed_at,
                )
                if recovery is not None:
                    if recovery is not task:
                        self._store_task(recovery)
                    return recovery.model_copy(deep=True)
            _ensure_task_terminalization_lease_authority(
                task,
                request,
                now=committed_at,
            )
            fenced_lease, fenced_handoff_id = (
                (request.lease_expires_at, request.handoff_id)
                if request.claim_generation is None
                else (task.lease_expires_at, task.interrupted_handoff_id)
            )
            _ensure_task_handoff_authority(task, fenced_handoff_id)
            _validate_ordinary_task_terminalization_against_cancellation(task, request)
            status = TaskStatus(request.kind.value)
            terminal_task = self._finish_task(
                request.task_id,
                status,
                result=request.result,
                error=request.error,
                worker_id=request.worker_id,
                expected_lease_expires_at=fenced_lease,
                handoff_id=fenced_handoff_id,
                now=committed_at,
            )
            self._terminalization_receipts[receipt_key] = TaskTerminalizationReceipt(
                task_id=request.task_id,
                idempotency_key=request.idempotency_key,
                worker_id=request.worker_id,
                kind=request.kind,
                request_sha256=request_sha256,
                task=terminal_task,
                committed_at=committed_at,
            )
            return terminal_task.model_copy(deep=True)

    async def load_task_terminalization_receipt(
        self,
        task_id: str,
        idempotency_key: str,
    ) -> TaskTerminalizationReceipt | None:
        task_id, idempotency_key = prepare_task_terminalization_receipt_lookup(
            task_id,
            idempotency_key,
        )
        async with self._lock:
            receipt = self._terminalization_receipts.get((task_id, idempotency_key))
            if receipt is None:
                return None
            return TaskTerminalizationReceipt(
                task_id=receipt.task_id,
                idempotency_key=receipt.idempotency_key,
                worker_id=receipt.worker_id,
                kind=receipt.kind,
                request_sha256=receipt.request_sha256,
                task=receipt.task.model_copy(deep=True),
                committed_at=receipt.committed_at,
            )

    async def recover_attached_task_failure(
        self,
        request: TaskTerminalizationRequest,
        *,
        session_id: str,
        session_instance_id: str,
    ) -> Task:
        return await self._recover_attached_task(
            request,
            TaskTerminalKind.FAILED,
            session_id=session_id,
            session_instance_id=session_instance_id,
        )

    async def recover_attached_task_completion(
        self,
        request: TaskTerminalizationRequest,
        *,
        session_id: str,
        session_instance_id: str,
    ) -> Task:
        return await self._recover_attached_task(
            request,
            TaskTerminalKind.COMPLETED,
            session_id=session_id,
            session_instance_id=session_instance_id,
        )

    async def _recover_attached_task(
        self,
        request: TaskTerminalizationRequest,
        kind: TaskTerminalKind,
        *,
        session_id: str,
        session_instance_id: str,
    ) -> Task:
        request, request_sha256 = prepare_task_terminalization(request)
        if request.kind is not kind:
            raise ValueError(f"Attached-task recovery expected a {kind.value} request.")
        terminal_status = TaskStatus(kind.value)
        session_id = require_clean_nonblank(session_id, "session_id")
        session_instance_id = require_clean_nonblank(
            session_instance_id,
            "session_instance_id",
        )
        receipt_key = (request.task_id, request.idempotency_key)
        async with self._lock:
            existing = self._terminalization_receipts.get(receipt_key)
            if existing is not None:
                replayed = _replay_task_terminalization_receipt(
                    request=request,
                    request_sha256=request_sha256,
                    receipt=existing,
                    current_task=self._tasks.get(request.task_id),
                )
                _ensure_recovered_attached_task_session(
                    replayed,
                    session_id=session_id,
                    session_instance_id=session_instance_id,
                )
                return replayed

            task = self._require_task(request.task_id)
            if request.task_id in self._latest_admission_id_by_task:
                raise WorkAttemptExecutionClaimLost(
                    "Admitted work attempts cannot use attached-task recovery terminalization."
                )
            committed_at = self._ownership_clock()
            _ensure_recovered_attached_task_authority(
                task,
                request,
                session_id=session_id,
                session_instance_id=session_instance_id,
                now=committed_at,
            )
            terminal_task = self._finish_task(
                request.task_id,
                terminal_status,
                result=request.result,
                error=request.error,
                worker_id=None,
                now=committed_at,
                settled_execution=recovered_completion_execution(task, terminal_status),
            )
            self._terminalization_receipts[receipt_key] = TaskTerminalizationReceipt(
                task_id=request.task_id,
                idempotency_key=request.idempotency_key,
                worker_id=request.worker_id,
                kind=request.kind,
                request_sha256=request_sha256,
                task=terminal_task,
                committed_at=committed_at,
            )
            return terminal_task.model_copy(deep=True)

    async def release_interrupted_task_worker(
        self,
        request: TaskInterruptedHandoffRequest,
    ) -> TaskInterruptedHandoffReceipt:
        return await self._settle_interrupted_task_handoff(request, recover_expired=False)

    async def recover_interrupted_task_worker(
        self,
        request: TaskInterruptedHandoffRequest,
    ) -> TaskInterruptedHandoffReceipt:
        return await self._settle_interrupted_task_handoff(request, recover_expired=True)

    async def _settle_interrupted_task_handoff(
        self,
        request: TaskInterruptedHandoffRequest,
        *,
        recover_expired: bool,
    ) -> TaskInterruptedHandoffReceipt:
        request, request_sha256 = prepare_interrupted_task_handoff(request)
        receipt_key = (request.task_id, request.handoff_id)
        async with self._lock:
            existing = self._interrupted_handoff_receipts.get(receipt_key)
            if existing is not None:
                return _replay_interrupted_task_handoff_receipt(
                    request=request,
                    request_sha256=request_sha256,
                    receipt=existing,
                )
            task = self._require_task(request.task_id)
            if self._latest_admission_id_by_task.get(task.id) is not None:
                raise TaskInterruptedHandoffConflict(
                    "Admitted work attempts do not use interrupted-task handoff release."
                )
            committed_at = self._ownership_clock()
            _require_interrupted_task_handoff_authority(
                task,
                request,
                now=committed_at,
                recover_expired=recover_expired,
            )
            released = task.model_copy(
                update={
                    "worker_id": None,
                    "lease_expires_at": None,
                    "interrupted_handoff_id": request.handoff_id,
                    "claim_generation": task.claim_generation + 1,
                    "updated_at": committed_at,
                }
            )
            receipt = TaskInterruptedHandoffReceipt(
                request=request,
                request_sha256=request_sha256,
                task=released,
                committed_at=committed_at,
            )
            self._store_task(released)
            self._interrupted_handoff_receipts[receipt_key] = receipt
            return _copy_interrupted_task_handoff_receipt(receipt)

    async def load_interrupted_task_handoff_receipt(
        self,
        task_id: str,
        handoff_id: str,
    ) -> TaskInterruptedHandoffReceipt | None:
        task_id, handoff_id = prepare_interrupted_task_handoff_receipt_lookup(
            task_id,
            handoff_id,
        )
        async with self._lock:
            receipt = self._interrupted_handoff_receipts.get((task_id, handoff_id))
            if receipt is None:
                return None
            return _copy_interrupted_task_handoff_receipt(receipt)

    async def list_expired_interrupted_task_handoff_candidates(
        self,
        *,
        after: tuple[datetime, str] | None = None,
        limit: int = 100,
        query: TaskQuery | None = None,
    ) -> list[Task]:
        after, limit = prepare_interrupted_task_handoff_candidate_page(
            after=after,
            limit=limit,
        )
        query = copy_task_query(query)
        _ensure_claim_query_supported(query)
        async with self._lock:
            now = self._ownership_clock()
            candidates = sorted(
                (
                    task
                    for task in self._tasks.values()
                    if task.status is TaskStatus.RUNNING
                    and task.session_id is not None
                    and task.session_instance_id is not None
                    and task.worker_id is not None
                    and task.lease_expires_at is not None
                    and task.lease_expires_at <= now
                    and task.status_reason in {None, _TASK_CANCELLATION_REQUESTED_REASON}
                    and self._latest_admission_id_by_task.get(task.id) is None
                    and (after is None or (task.lease_expires_at, task.id) > after)
                    and _task_matches_claim_filter(task, query)
                ),
                key=lambda task: (task.lease_expires_at, task.id),
            )
            return [copy_task(task) for task in islice(candidates, limit)]

    async def load_expired_interrupted_task_handoff_candidate(
        self,
        task_id: str,
    ) -> Task | None:
        task_id = require_clean_nonblank(task_id, "task_id")
        async with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            now = self._ownership_clock()
            if not (
                task.status is TaskStatus.RUNNING
                and task.session_id is not None
                and task.session_instance_id is not None
                and task.worker_id is not None
                and task.lease_expires_at is not None
                and task.lease_expires_at <= now
                and task.status_reason is None
                and self._latest_admission_id_by_task.get(task.id) is None
            ):
                return None
            return copy_task(task)

    async def list_parked_interrupted_task_handoffs(
        self,
        *,
        after: str | None = None,
        limit: int = 100,
    ) -> list[TaskInterruptedHandoffReceipt]:
        after, limit = prepare_parked_handoff_page(after=after, limit=limit)
        async with self._lock:
            listed = [
                _copy_interrupted_task_handoff_receipt(receipt)
                for task in sorted(self._tasks.values(), key=lambda task: task.id)
                if (after is None or task.id > after)
                and task.status is TaskStatus.RUNNING
                and task.worker_id is None
                and task.lease_expires_at is None
                and task.interrupted_handoff_id is not None
                and (
                    receipt := self._interrupted_handoff_receipts.get(
                        (task.id, task.interrupted_handoff_id)
                    )
                )
                is not None
                and receipt.request.parked is not None
            ]
        return listed[:limit]

    def _handoff_is_parked(self, task: Task) -> bool:
        if task.interrupted_handoff_id is None:
            return False
        receipt = self._interrupted_handoff_receipts.get((task.id, task.interrupted_handoff_id))
        return receipt is not None and receipt.request.parked is not None

    async def claim_interrupted_task_continuation(
        self,
        worker_id: str,
        query: TaskQuery | None = None,
        *,
        handoff_id: str,
        task_id: str | None = None,
        expected: TaskContinuationExpectation | None = None,
        lease_seconds: int = 300,
        after: tuple[datetime, str] | None = None,
        scan_limit: int = _TASK_INTERRUPTED_HANDOFF_RECOVERY_MAX_PAGE_SIZE,
    ) -> InterruptedTaskContinuationClaimPage:
        worker_id = require_clean_nonblank(worker_id, "worker_id")
        handoff_id = require_clean_nonblank(handoff_id, "handoff_id")
        if task_id is not None:
            task_id = require_clean_nonblank(task_id, "task_id")
        handoff_id_sha256 = _interrupted_task_continuation_handoff_id_sha256(handoff_id)
        expected, expected_sha256 = prepare_continuation_expectation(expected, task_id=task_id)
        query = copy_task_query(query)
        _ensure_claim_query_supported(query)
        lease_seconds = _validate_positive_int(lease_seconds, "lease_seconds")
        after, scan_limit = prepare_interrupted_task_continuation_claim_page(
            after=after,
            limit=scan_limit,
        )
        async with self._lock:
            now = self._ownership_clock()
            prior_claim = self._interrupted_continuation_claims.get(handoff_id_sha256)
            if prior_claim is not None:
                existing = self._tasks.get(prior_claim[0])
                if (
                    existing is None
                    or prior_claim[1] != worker_id
                    or prior_claim[2] != expected_sha256
                    or existing.interrupted_handoff_id != handoff_id
                    or existing.worker_id != worker_id
                    or existing.status is not TaskStatus.RUNNING
                    or existing.session_id is None
                    or existing.session_instance_id is None
                    or existing.lease_expires_at is None
                    or existing.lease_expires_at <= now
                    or (task_id is not None and existing.id != task_id)
                    or not _task_matches_claim_filter(existing, query)
                ):
                    raise TaskClaimLost(
                        "Interrupted-task continuation claim generation is no longer live."
                    )
                return InterruptedTaskContinuationClaimPage(
                    task=existing,
                    next_after=(existing.created_at, existing.id),
                    scanned_candidates=0,
                    rejected_candidates=0,
                    replayed=True,
                    exhausted=False,
                )
            if handoff_id in self._task_id_by_interrupted_handoff_id:
                raise TaskClaimLost(
                    "Interrupted-task continuation claim generation is already in use."
                )
            if query.status is not None and query.status is not TaskStatus.RUNNING:
                return InterruptedTaskContinuationClaimPage(
                    scanned_candidates=0,
                    rejected_candidates=0,
                    exhausted=True,
                )
            candidates = [
                task
                for task in self._tasks.values()
                if task.interrupted_handoff_id is not None
                and (task_id is None or task.id == task_id)
                and task.status is TaskStatus.RUNNING
                and task.session_id is not None
                and task.session_instance_id is not None
                and task.status_reason is None
                and task.worker_id is None
                and task.lease_expires_at is None
                and (after is None or (task.created_at, task.id) > after)
                # A parked handoff is continued only by its own bound trigger.
                and (expected is not None or not self._handoff_is_parked(task))
            ]
            page = _sort_tasks(candidates, TaskOrder.CREATED_AT_ASC)[:scan_limit]
            active_keys = self._live_concurrency_keys(now)
            rejected = 0
            group_waiting: list[str] = []
            filtered = 0
            for index, task in enumerate(page):
                if not _task_matches_claim_filter(task, query):
                    filtered += 1
                    continue
                if self._latest_admission_id_by_task.get(task.id) is not None:
                    rejected += 1
                    continue
                if task.concurrency_key in active_keys:
                    filtered += 1
                    continue
                require_expected_continuation(task, expected)
                candidate_handoff_id = task.interrupted_handoff_id
                if candidate_handoff_id is None:
                    rejected += 1
                    continue
                receipt = self._interrupted_handoff_receipts.get((task.id, candidate_handoff_id))
                if type(receipt) is not TaskInterruptedHandoffReceipt or receipt.task != task:
                    rejected += 1
                    continue
                require_parked_continuation_trigger(
                    receipt, None if expected is None else expected.parked_wait
                )
                claimed = task.model_copy(
                    update={
                        "worker_id": worker_id,
                        "lease_expires_at": now + timedelta(seconds=lease_seconds),
                        "interrupted_handoff_id": handoff_id,
                        "claim_generation": task.claim_generation + 1,
                        "updated_at": now,
                    }
                )
                try:
                    self._store_task(claimed)
                except TaskGroupConflict:
                    # The group refuses this claim before any write; skip only
                    # this candidate so later continuations stay claimable.
                    group_waiting.append(task.id)
                    continue
                self._interrupted_continuation_claims[handoff_id_sha256] = (
                    claimed.id,
                    worker_id,
                    expected_sha256,
                )
                return InterruptedTaskContinuationClaimPage(
                    task=claimed,
                    next_after=(task.created_at, task.id),
                    scanned_candidates=index + 1,
                    rejected_candidates=rejected,
                    filtered_candidates=filtered,
                    group_waiting_task_ids=tuple(group_waiting),
                    exhausted=index == len(page) - 1 and len(page) < scan_limit,
                )
            return InterruptedTaskContinuationClaimPage(
                next_after=(page[-1].created_at, page[-1].id) if page else None,
                scanned_candidates=len(page),
                rejected_candidates=rejected,
                filtered_candidates=filtered,
                group_waiting_task_ids=tuple(group_waiting),
                exhausted=len(page) < scan_limit,
            )

    async def reconcile_task_cancellation(
        self,
        request: TaskCancellationReconciliationRequest,
    ) -> TaskCancellationReconciliationResult:
        return await self._reconcile_task_cancellation(request, observed=None)

    async def _reconcile_task_cancellation(
        self, request: TaskCancellationReconciliationRequest, *, observed: Task | None
    ) -> TaskCancellationReconciliationResult:
        request, request_sha256 = prepare_task_cancellation_reconciliation(request)
        receipt_key = (request.task_id, request.cancellation_idempotency_key)
        rejection_key = (request.task_id, request.reconciliation_idempotency_key)
        async with self._lock:
            now = self._ownership_clock()
            rejection = self._cancellation_reconciliation_rejections.get(rejection_key)
            if rejection is not None:
                raise _replay_task_cancellation_reconciliation_rejection(
                    request,
                    request_sha256=request_sha256,
                    record=rejection,
                )
            existing = self._terminalization_receipts.get(receipt_key)
            if existing is not None:
                return _replay_task_cancellation_reconciliation(
                    request=request,
                    request_sha256=request_sha256,
                    receipt=existing,
                    current_task=self._tasks.get(request.task_id),
                )
            task = self._tasks.get(request.task_id)
            if task is None:
                raise _task_cancellation_reconciliation_conflict(
                    request,
                    "Task cancellation reconciliation task was not found.",
                )
            if request.task_id in self._latest_admission_id_by_task:
                raise WorkAttemptExecutionClaimLost(
                    "Admitted work attempts cannot use ordinary cancellation reconciliation."
                )
            rejection = _task_cancellation_reconciliation_rejection_record(
                request,
                request_sha256=request_sha256,
                recorded_at=now,
            )
            if rejection is not None:
                _validated_task_cancellation(
                    task,
                    request,
                    now=now,
                    require_owner_lost=False,
                )
                self._cancellation_reconciliation_rejections[rejection_key] = rejection
                raise _rejected_task_cancellation_reconciliation(rejection)
            result = _reconciled_task_cancellation(
                task,
                request,
                request_sha256=request_sha256,
                observed=observed,
                blocked=observed is not None
                and self._task_has_unsettled_local_execution_attempt(task.id),
                committed_at=now,
            )
            self._store_task(
                result.task,
                settled_execution=claimed_execution(task),
            )
            self._terminalization_receipts[receipt_key] = result.terminalization_receipt
            return _copy_task_cancellation_reconciliation_result(result)

    async def settle_task_retry_attempt(
        self,
        request: TaskRetrySettlementRequest,
    ) -> TaskRetrySettlementResult:
        request, request_sha256 = prepare_task_retry_settlement(request)
        receipt_key = (request.task_id, request.idempotency_key)
        async with self._lock:
            existing = self._retry_settlements.get(receipt_key)
            if existing is not None:
                return _replay_task_retry_settlement(
                    request=request,
                    request_sha256=request_sha256,
                    receipt=existing,
                    current_task=self._tasks.get(request.task_id),
                )
            task = self._require_task(request.task_id)
            now = self._ownership_clock()
            if request.lease_expires_at is None and request.claim_generation is None:
                raise TaskClaimLost("Task retry settlement requires its exact worker lease.")
            fenced_claim_lease(
                task,
                request.worker_id,
                lease_expires_at=request.lease_expires_at,
                claim_generation=request.claim_generation,
                now=now,
            )
            if task.retry_series is None:
                raise ValueError("Task does not belong to a retry series.")
            series_now = self._clock()
            settled, successor = _settled_task_retry_attempt(
                task,
                request,
                now=now,
                series_now=series_now,
                event_refusal=task_event_retry_refusal(
                    self._task_retry_keys.get(task.invocation.event_retry_key or ""),
                    now=series_now,
                ),
            )
            if successor is not None and (
                successor.id in self._tasks
                or successor.id in self._task_graph_by_task
                or successor.id in self._task_group_retry_lineage
            ):
                raise TaskTerminalizationConflict(
                    "Task retry successor identity is already occupied."
                )
            receipt = TaskRetrySettlementResult(
                task_id=request.task_id,
                idempotency_key=request.idempotency_key,
                request_sha256=request_sha256,
                task=settled,
                successor=successor,
                events=_task_retry_events(settled, occurred_at=now),
                committed_at=now,
            )
            from cayu.tasks._memory_graphs import store_graph_task

            if not store_graph_task(
                self, settled, schedule_operation_id=None, retry_successor=successor
            ):
                writes = tuple(
                    self._prepare_task_write(item)
                    for item in (settled, successor)
                    if item is not None
                )
                for write in writes:
                    self._publish_prepared_task_write(write, event_now=series_now)
            self._retry_settlements[receipt_key] = receipt
            committed = receipt.model_copy(deep=True)
        if successor is not None:
            self._publish_task_admission_wakeup(successor, now=series_now)
        return committed

    async def enforce_task_retry_deadline(
        self,
        task_id: str,
        worker_id: str,
        *,
        lease_expires_at: datetime | None = None,
        claim_generation: int | None = None,
        token_count: int = 0,
        estimated_cost: Decimal = Decimal(0),
    ) -> TaskRetrySettlementResult | None:
        task_id = require_clean_nonblank(task_id, "task_id")
        worker_id = require_clean_nonblank(worker_id, "worker_id")
        expected_lease = (
            None
            if lease_expires_at is None
            else normalize_utc_datetime(lease_expires_at, "lease_expires_at")
        )
        claim_generation = validate_claim_generation(claim_generation)
        token_count, estimated_cost = _validated_task_retry_terminal_accounting(
            token_count=token_count,
            estimated_cost=estimated_cost,
        )
        async with self._lock:
            task = self._require_task(task_id)
            lease_now = self._ownership_clock()
            fenced_claim_lease(
                task,
                worker_id,
                lease_expires_at=expected_lease,
                claim_generation=claim_generation,
                now=lease_now,
            )
            series_now = self._clock()
            if not _claimed_task_retry_attempt_elapsed(task, series_now=series_now):
                return None
            receipt = _elapsed_claimed_task_retry_settlement(
                task,
                committed_at=lease_now,
                token_count=token_count,
                estimated_cost=estimated_cost,
            )
            self._store_task(receipt.task)
            self._retry_settlements[(receipt.task_id, receipt.idempotency_key)] = receipt
            return receipt.model_copy(deep=True)

    async def task_retry_deadline_elapsed(
        self,
        task_id: str,
        worker_id: str,
        *,
        lease_expires_at: datetime | None = None,
        claim_generation: int | None = None,
    ) -> bool:
        _, elapsed = await self._retry_deadline_snapshot(
            task_id, worker_id, lease_expires_at=lease_expires_at, claim_generation=claim_generation
        )
        return elapsed

    async def inspect_task_retry_dispatch(
        self,
        task_id: str,
        worker_id: str,
        *,
        claim_generation: int,
    ) -> tuple[Task, bool]:
        return await self._retry_deadline_snapshot(
            task_id, worker_id, claim_generation=claim_generation
        )

    async def _retry_deadline_snapshot(
        self,
        task_id: str,
        worker_id: str,
        *,
        lease_expires_at: datetime | None = None,
        claim_generation: int | None = None,
    ) -> tuple[Task, bool]:
        task_id = require_clean_nonblank(task_id, "task_id")
        worker_id = require_clean_nonblank(worker_id, "worker_id")
        expected_lease = (
            None
            if lease_expires_at is None
            else normalize_utc_datetime(lease_expires_at, "lease_expires_at")
        )
        claim_generation = validate_claim_generation(claim_generation)
        async with self._lock:
            task = self._require_task(task_id)
            fenced_claim_lease(
                task,
                worker_id,
                lease_expires_at=expected_lease,
                claim_generation=claim_generation,
                now=self._ownership_clock(),
            )
            return task.model_copy(deep=True), _claimed_task_retry_attempt_elapsed(
                task, series_now=self._clock()
            )

    async def load_task_retry_settlement(
        self,
        task_id: str,
        idempotency_key: str,
    ) -> TaskRetrySettlementResult | None:
        task_id, idempotency_key = prepare_task_terminalization_receipt_lookup(
            task_id,
            idempotency_key,
        )
        async with self._lock:
            receipt = self._retry_settlements.get((task_id, idempotency_key))
            return None if receipt is None else receipt.model_copy(deep=True)

    async def reconcile_task_retry_cancellation(
        self,
        request: TaskRetryCancellationReconciliationRequest,
    ) -> TaskRetrySettlementResult:
        request, request_sha256 = prepare_task_retry_cancellation_reconciliation(request)
        receipt_key = (request.task_id, request.cancellation_idempotency_key)
        rejection_key = (request.task_id, request.reconciliation_idempotency_key)
        async with self._lock:
            now = self._ownership_clock()
            rejection = self._retry_reconciliation_rejections.get(rejection_key)
            if rejection is not None:
                raise _replay_task_retry_cancellation_reconciliation_rejection(
                    request,
                    request_sha256=request_sha256,
                    record=rejection,
                )
            existing = self._retry_settlements.get(receipt_key)
            if existing is not None:
                return _replay_task_retry_cancellation_reconciliation(
                    request=request,
                    request_sha256=request_sha256,
                    receipt=existing,
                    current_task=self._tasks.get(request.task_id),
                )
            task = self._tasks.get(request.task_id)
            if task is None:
                raise _task_retry_cancellation_reconciliation_conflict(
                    request,
                    "Task retry cancellation reconciliation task was not found.",
                )
            rejection = _task_retry_cancellation_reconciliation_rejection_record(
                request,
                request_sha256=request_sha256,
                recorded_at=now,
            )
            if rejection is not None:
                _validated_task_retry_cancellation(
                    task,
                    request,
                    now=now,
                    require_owner_lost=False,
                )
                self._retry_reconciliation_rejections[rejection_key] = rejection
                raise _rejected_task_retry_cancellation_reconciliation(rejection)
            receipt = _reconciled_task_retry_cancellation(
                task,
                request,
                request_sha256=request_sha256,
                committed_at=now,
                event_refusal=(
                    task_event_retry_refusal(
                        self._task_retry_keys.get(task.invocation.event_retry_key or ""),
                        now=self._clock(),
                    )
                    if request.retry_lost_attempt
                    else None
                ),
            )
            successor = receipt.successor
            if successor is not None and successor.id in self._tasks:
                raise TaskTerminalizationConflict(
                    "Task retry successor identity is already occupied."
                )
            self._store_task(
                receipt.task,
                settled_execution=claimed_execution(task),
            )
            if successor is not None:
                self._store_task(successor)
            self._retry_settlements[receipt_key] = receipt
            committed = receipt.model_copy(deep=True)
        if successor is not None:
            self._publish_task_admission_wakeup(successor, now=now)
        return committed

    @runtime_task_mutation
    async def scrub_task_failure_text(
        self, task_id: str, scrub: TaskFailureScrub
    ) -> TaskFailureScrubResult:
        task_id = require_clean_nonblank(task_id, "task_id")
        async with self._lock:
            task = self._require_task(task_id)
            skipped = scrub_skip_reason(task)
            if skipped is not None:
                return TaskFailureScrubResult(task_id=task_id, skipped_reason=skipped)
            scrubbed, fields, masked = scrub_task_failure(task, scrub)
            terminalizations = {
                key: snapshot
                for key, receipt in self._terminalization_receipts.items()
                if key[0] == task_id
                and (snapshot := scrub_snapshot(receipt.task, scrub)) is not None
            }
            handoffs = {
                key: snapshot
                for key, receipt in self._interrupted_handoff_receipts.items()
                if key[0] == task_id
                and (snapshot := scrub_snapshot(receipt.task, scrub)) is not None
            }
            settlements = {
                key: snapshot
                for key, settled in self._retry_settlements.items()
                if key[0] == task_id
                and (snapshot := scrub_snapshot(settled.task, scrub)) is not None
            }
            receipts = len(terminalizations) + len(handoffs) + len(settlements)
            applied = not scrub.dry_run and bool(fields or receipts)
            if applied:
                self._tasks[task_id] = scrubbed
                for key, snapshot in terminalizations.items():
                    self._terminalization_receipts[key] = self._terminalization_receipts[
                        key
                    ].model_copy(update={"task": snapshot})
                for key, snapshot in handoffs.items():
                    self._interrupted_handoff_receipts[key] = self._interrupted_handoff_receipts[
                        key
                    ].model_copy(update={"task": snapshot})
                for key, snapshot in settlements.items():
                    self._retry_settlements[key] = self._retry_settlements[key].model_copy(
                        update={"task": snapshot}
                    )
            return TaskFailureScrubResult(
                task_id=task_id,
                fields=fields,
                masked_values=masked,
                receipts=receipts,
                applied=applied,
            )

    async def list_task_ids_with_failure_text(
        self, *, after_task_id: str | None = None, limit: int = 100
    ) -> list[str]:
        from cayu.resource_access import current_data_bounds
        from cayu.tasks.access import visible

        limit = _failure_scrub_page_limit(limit)
        bounds = await current_data_bounds("tasks")
        async with self._lock:
            return sorted(
                task.id
                for task in self._tasks.values()
                if (after_task_id is None or task.id > after_task_id)
                and (bounds is None or visible(task, bounds))
                and (
                    task.error is not None
                    or (
                        task.status_payload is not None
                        and isinstance(task.status_payload.get("error"), dict)
                    )
                )
            )[:limit]

    @runtime_task_mutation
    async def cancel_task(
        self,
        task_id: str,
        error: dict[str, Any] | None = None,
    ) -> Task:
        task_id = require_clean_nonblank(task_id, "task_id")
        copied_error = None if error is None else copy_durable_json_object(error, "error")
        async with self._lock:
            if self._require_task(task_id).schedule is not None:
                raise TaskScheduleConflict(
                    "Managed schedules require revision-fenced cancellation."
                )
            return self._finish_task(
                task_id,
                TaskStatus.CANCELLED,
                result=None,
                error=copied_error,
            )

    async def request_claimed_task_cancellation(
        self,
        task_id: str,
        worker_id: str,
        lease_expires_at: datetime | None = None,
        error: dict[str, Any] | None = None,
        *,
        claim_generation: int | None = None,
    ) -> Task:
        task_id = require_clean_nonblank(task_id, "task_id")
        worker_id = require_clean_nonblank(worker_id, "worker_id")
        claim_generation = validate_claim_generation(claim_generation)
        copied_error = None if error is None else copy_durable_json_object(error, "error")
        async with self._lock:
            current = self._require_task(task_id)
            if claim_generation is not None:
                ensure_claim_fence(
                    current,
                    TaskClaimFence(worker_id, claim_generation),
                    now=self._ownership_clock(),
                    require_live=False,
                )
                expected_lease = current.lease_expires_at
            else:
                if lease_expires_at is None:
                    raise TaskClaimLost("Claimed-task cancellation requires its claim generation.")
                expected_lease = normalize_utc_datetime(lease_expires_at, "lease_expires_at")
            if current.worker_id != worker_id or current.lease_expires_at != expected_lease:
                raise TaskClaimLost(
                    "Claimed-task cancellation no longer owns the expected worker lease."
                )
            if _task_cancellation_requested(current) or _task_retry_cancellation_requested(current):
                return current.model_copy(deep=True)
            if current.started_at is not None:
                requested = _expired_dispatched_task_cancellation(
                    current,
                    updated_at=self._ownership_clock(),
                    error=copied_error,
                )
                self._store_task(requested)
                return requested.model_copy(deep=True)
            return self._finish_task(
                task_id,
                TaskStatus.CANCELLED,
                result=None,
                error=copied_error,
                worker_id=worker_id,
                expected_lease_expires_at=expected_lease,
            )

    async def mark_claimed_task_execution_started(
        self,
        task_id: str,
        worker_id: str,
        lease_expires_at: datetime | None = None,
        *,
        claim_generation: int | None = None,
    ) -> Task:
        task_id = require_clean_nonblank(task_id, "task_id")
        worker_id = require_clean_nonblank(worker_id, "worker_id")
        claim_generation = validate_claim_generation(claim_generation)
        async with self._lock:
            now = self._ownership_clock()
            current = self._require_task(task_id)
            if claim_generation is not None:
                ensure_claim_fence(current, TaskClaimFence(worker_id, claim_generation), now=now)
            else:
                if lease_expires_at is None:
                    raise TaskClaimLost("Claimed-task execution requires its claim generation.")
                expected_lease = normalize_utc_datetime(lease_expires_at, "lease_expires_at")
                if current.worker_id != worker_id or current.lease_expires_at != expected_lease:
                    raise TaskClaimLost(
                        "Claimed-task execution no longer owns the expected worker lease."
                    )
                _ensure_owned_active_task_lease(current, worker_id, now=now)
            if (
                current.status is not TaskStatus.CLAIMED
                or current.session_id is not None
                or _task_cancellation_requested(current)
                or _task_retry_cancellation_requested(current)
            ):
                raise TaskTerminalizationConflict(
                    "Claimed task cannot begin ordinary worker execution."
                )
            if current.started_at is not None:
                return current.model_copy(deep=True)
            started = current.model_copy(update={"started_at": now, "updated_at": now})
            self._store_task(started)
            return self._require_task(task_id).model_copy(deep=True)

    @runtime_task_mutation
    async def pause_task(
        self,
        task_id: str,
        *,
        reason: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> Task:
        return await self._hold_task(
            task_id,
            TaskStatus.PAUSED,
            reason=reason,
            payload=payload,
        )

    @runtime_task_mutation
    async def block_task(
        self,
        task_id: str,
        *,
        reason: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> Task:
        return await self._hold_task(
            task_id,
            TaskStatus.BLOCKED,
            reason=reason,
            payload=payload,
        )

    @runtime_task_mutation
    async def mark_task_needs_attention(
        self,
        task_id: str,
        *,
        reason: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> Task:
        return await self._hold_task(
            task_id,
            TaskStatus.NEEDS_ATTENTION,
            reason=reason,
            payload=payload,
        )

    @runtime_task_mutation
    async def resume_task(self, task_id: str) -> Task:
        task_id = require_clean_nonblank(task_id, "task_id")
        async with self._lock:
            task = self._require_task(task_id)
            admission_id = self._latest_admission_id_by_task.get(task_id)
            if admission_id is not None:
                raise WorkAttemptExecutionClaimLost(
                    "Admitted work attempts cannot use ordinary task resumption."
                )
            _ensure_can_resume_task(task)
            now = self._ownership_clock()
            updated = task.model_copy(
                update={
                    "status": TaskStatus.PENDING,
                    "status_reason": None,
                    "status_payload": None,
                    "worker_id": None,
                    "lease_expires_at": None,
                    "updated_at": now,
                }
            )
            self._store_task(updated)
            return self._require_task(task_id).model_copy(deep=True)

    @staticmethod
    def _holds_live_key_lease(task: Task, now: datetime) -> bool:
        return (
            task.concurrency_key is not None
            and task.status in {TaskStatus.CLAIMED, TaskStatus.RUNNING}
            and task.worker_id is not None
            and task.lease_expires_at is not None
            and task.lease_expires_at > now
        )

    def _live_concurrency_keys(self, now: datetime) -> set[str]:
        return {
            task.concurrency_key
            for task in self._tasks.values()
            if task.concurrency_key is not None and self._holds_live_key_lease(task, now)
        }

    def _earliest_dispatches(self) -> dict[str | None, Task]:
        """The one dispatch of each session that may be claimed, by its key.

        One whose worker was lost after it started waits for a person, and holds up nothing.
        """

        unfinished = [
            task
            for task in self._tasks.values()
            if task.concurrency_key is not None
            and task.concurrency_key.startswith(DISPATCH_KEY_PREFIX)
            and task.status in {TaskStatus.PENDING, TaskStatus.CLAIMED}
            and not _task_cancellation_requested(task)
        ]
        earliest: dict[str | None, Task] = {}
        for task in _sort_tasks(unfinished, TaskOrder.CREATED_AT_ASC):
            earliest.setdefault(task.concurrency_key, task)
        return earliest

    def _concurrency_key_available(self, task: Task, now: datetime) -> bool:
        return task.concurrency_key is None or not any(
            other.id != task.id
            and other.concurrency_key == task.concurrency_key
            and self._holds_live_key_lease(other, now)
            for other in self._tasks.values()
        )

    async def claim_task(
        self,
        worker_id: str,
        query: TaskQuery | None = None,
        *,
        lease_seconds: int = 300,
    ) -> Task | None:
        worker_id = require_clean_nonblank(worker_id, "worker_id")
        retry_worker_id_is_bounded = _task_retry_reconciliation_identity_is_bounded(worker_id)
        query = copy_task_query(query)
        _ensure_claim_query_supported(query)
        lease_seconds = _validate_positive_int(lease_seconds, "lease_seconds")
        if query.status is not None and query.status is not TaskStatus.PENDING:
            return None
        async with self._lock:
            availability_now = self._clock()
            now = self._ownership_clock()
            # Pending retry authority expires before schedule expiry/misfire,
            # matching the persistent stores' admission order. Once terminal,
            # the task cannot be settled again by scheduling maintenance.
            for task in tuple(self._tasks.values()):
                if _task_retry_attempt_elapsed(
                    task, series_now=availability_now
                ) and not self._task_has_unsettled_local_execution_attempt(task.id):
                    receipt = _expired_task_retry_settlement(
                        task,
                        committed_at=now,
                        series_now=availability_now,
                    )
                    self._store_task(receipt.task)
                    self._retry_settlements[(receipt.task_id, receipt.idempotency_key)] = receipt
            for waiting in tuple(self._tasks.values()):
                # A prior expiry in this batch may have skipped this member.
                waiting = self._tasks[waiting.id]
                if (
                    waiting.schedule is None
                    or waiting.schedule.admitted_at is not None
                    or waiting.status not in _UNADMITTED_SCHEDULE_STATUSES
                    or waiting.session_id is not None
                    or not _task_matches_claim_filter(waiting, query)
                    or self._task_has_unsettled_local_execution_attempt(waiting.id)
                ):
                    continue
                assert waiting.available_at is not None
                eligibility = task_schedule_eligibility(
                    available_at=waiting.available_at,
                    policy=waiting.schedule.policy,
                    as_of=availability_now,
                )
                if eligibility in {
                    TaskScheduleEligibility.EXPIRED,
                    TaskScheduleEligibility.SKIPPED,
                }:
                    expired, retry_settlement = _scheduled_task_nonexecution(
                        waiting, eligibility=eligibility, now=now
                    )
                    self._store_task(expired)
                    if retry_settlement is not None:
                        self._retry_settlements[(expired.id, retry_settlement.idempotency_key)] = (
                            retry_settlement
                        )
            active_keys = self._live_concurrency_keys(now)
            earliest = self._earliest_dispatches()
            candidates = [
                task
                for task in self._tasks.values()
                if task.status is TaskStatus.PENDING
                and task.session_id is None
                and (task.available_at is None or task.available_at <= availability_now)
                and not _task_retry_attempt_elapsed(task, series_now=availability_now)
                and (task.retry_series is None or retry_worker_id_is_bounded)
                and not self._task_has_unsettled_local_execution_attempt(task.id)
                and _task_matches_claim_filter(task, query)
                and task.concurrency_key not in active_keys
                and earliest.get(task.concurrency_key, task) is task
            ]
            if not candidates:
                return None
            if query._claim_by_readiness:
                task = min(
                    candidates,
                    key=lambda item: (
                        item.available_at or item.created_at,
                        item.created_at,
                        item.id,
                    ),
                )
            else:
                task = _sort_tasks(candidates, TaskOrder.CREATED_AT_ASC)[0]
            if task.work_contract is not None:
                validate_work_completion_linked_id(worker_id, "worker_id")
            updated = task.model_copy(
                update={
                    "status": TaskStatus.CLAIMED,
                    "status_reason": None,
                    "schedule": admitted_schedule(task, now=availability_now),
                    "worker_id": worker_id,
                    "lease_expires_at": now + timedelta(seconds=lease_seconds),
                    "claim_generation": task.claim_generation + 1,
                    "updated_at": now,
                }
            )
            self._store_task(updated)
            return updated.model_copy(deep=True)

    async def heartbeat(
        self,
        task_id: str,
        worker_id: str,
        *,
        lease_expires_at: datetime | None = None,
        claim_generation: int | None = None,
        handoff_id: str | None = None,
        extend_seconds: int = 300,
    ) -> Task:
        task_id = require_clean_nonblank(task_id, "task_id")
        worker_id = require_clean_nonblank(worker_id, "worker_id")
        claim_generation = validate_claim_generation(claim_generation)
        extend_seconds = _validate_positive_int(extend_seconds, "extend_seconds")
        async with self._lock:
            now = self._ownership_clock()
            task = self._require_owned_leased_task(task_id, worker_id, now=now)
            if claim_generation is not None:
                ensure_claim_fence(task, TaskClaimFence(worker_id, claim_generation), now=now)
            else:
                if lease_expires_at is None:
                    raise TaskClaimLost("Task heartbeat requires its claim generation.")
                expected_lease = normalize_utc_datetime(lease_expires_at, "lease_expires_at")
                if task.lease_expires_at != expected_lease:
                    raise TaskClaimLost("Task heartbeat no longer owns the expected worker lease.")
                _ensure_task_handoff_authority(task, handoff_id)
            admission_id = self._latest_admission_id_by_task.get(task_id)
            if admission_id is not None:
                raise WorkAttemptExecutionClaimLost(
                    "Admitted work attempts require claim-fenced lease renewal."
                )
            updated = task.model_copy(
                update={
                    "lease_expires_at": now + timedelta(seconds=extend_seconds),
                    "updated_at": now,
                }
            )
            self._store_task(updated)
            return updated.model_copy(deep=True)

    async def restart_task(
        self,
        task_id: str,
        worker_id: str,
        *,
        lease_expires_at: datetime | None = None,
        claim_generation: int | None = None,
    ) -> Task:
        from cayu.tasks.restart import _restarted_task

        task_id = require_clean_nonblank(task_id, "task_id")
        worker_id = require_clean_nonblank(worker_id, "worker_id")
        expected_lease = (
            None
            if lease_expires_at is None
            else normalize_utc_datetime(lease_expires_at, "lease_expires_at")
        )
        claim_generation = validate_claim_generation(claim_generation)
        async with self._lock:
            task = self._require_task(task_id)
            if task_id in self._latest_admission_id_by_task:
                raise WorkAttemptExecutionClaimLost("Admitted work attempts cannot restart.")
            updated = _restarted_task(
                task,
                worker_id,
                expected_lease,
                claim_generation=claim_generation,
                now=self._ownership_clock(),
            )
            if task.session_id is not None:
                self._retired_task_sessions.add(task.session_id)
            self._store_task(updated)
            return updated.model_copy(deep=True)

    async def restart_abandoned_task(self, request: AbandonedTaskRestartRequest) -> Task:
        from cayu.tasks.restart import (
            _abandoned_restarted_task,
            copy_abandoned_task_restart_request,
        )

        request = copy_abandoned_task_restart_request(request)
        async with self._lock:
            task = self._require_task(request.task_id)
            if request.task_id in self._latest_admission_id_by_task:
                raise WorkAttemptExecutionClaimLost("Admitted work attempts cannot restart.")
            updated = _abandoned_restarted_task(
                task,
                request,
                blocked=self._task_has_unsettled_local_execution_attempt(task.id),
                now=self._ownership_clock(),
            )
            if updated is not task:
                self._store_task(updated)
            return updated.model_copy(deep=True)

    async def release_task(
        self,
        task_id: str,
        worker_id: str,
        *,
        lease_expires_at: datetime | None = None,
        claim_generation: int | None = None,
        defer_seconds: float | None = None,
        status_reason: str | None = None,
    ) -> Task:
        task_id = require_clean_nonblank(task_id, "task_id")
        worker_id = require_clean_nonblank(worker_id, "worker_id")
        status_reason = _copy_release_reason(status_reason)
        claim_generation = validate_claim_generation(claim_generation)
        async with self._lock:
            now = self._ownership_clock()
            task = self._require_task(task_id)
            if defer_seconds is not None and self._task_has_unsettled_local_execution_attempt(
                task_id
            ):
                refuse_fenced_deferral(
                    task,
                    worker_id,
                    claim_generation,
                    self._clock(),
                    self._task_retry_keys.get(task.invocation.event_retry_key or ""),
                )
            _ensure_owned_active_task_lease(task, worker_id, now=now)
            released_claim_lease(
                task,
                worker_id,
                lease_expires_at,
                claim_generation,
                now=now,
                message="Task release no longer owns the expected worker lease.",
            )
            admission_id = self._latest_admission_id_by_task.get(task_id)
            if admission_id is not None:
                raise WorkAttemptExecutionClaimLost(
                    "Admitted work attempts release ownership through proposal publication."
                )
            if task.session_id is not None:
                raise ValueError(
                    f"Task {task.id} is already attached to session {task.session_id}."
                )
            if task.status is not TaskStatus.CLAIMED:
                raise ValueError(f"Task {task.id} is not claimed.")
            if _task_retry_cancellation_requested(task) or _task_cancellation_requested(task):
                raise TaskTerminalizationConflict(
                    "Task cancellation is still draining under its current owner."
                )
            available_at = task.available_at
            event_now = None
            if defer_seconds is not None:
                event_now = self._clock()
                available_at = deferred_availability(
                    task,
                    claim_generation=claim_generation,
                    delay_seconds=defer_seconds,
                    now=event_now,
                    event=self._task_retry_keys.get(task.invocation.event_retry_key or ""),
                )
            updated = task.model_copy(
                update={
                    "status": TaskStatus.PENDING,
                    "status_reason": status_reason or task.status_reason,
                    "worker_id": None,
                    "lease_expires_at": None,
                    "claim_generation": task.claim_generation + 1,
                    "started_at": None,
                    # A plain release may undo a claim whose handler never ran.
                    "first_started_at": task.first_started_at
                    or (None if defer_seconds is None else task.started_at),
                    "available_at": available_at,
                    "updated_at": now,
                }
            )
            if event_now is None:
                self._store_task(updated)
            else:
                self._store_task(updated, event_now=event_now)
            return updated.model_copy(deep=True)

    async def release_attached_task_worker(
        self,
        task_id: str,
        worker_id: str,
        *,
        lease_expires_at: datetime | None = None,
        claim_generation: int | None = None,
    ) -> Task:
        task_id = require_clean_nonblank(task_id, "task_id")
        worker_id = require_clean_nonblank(worker_id, "worker_id")
        claim_generation = validate_claim_generation(claim_generation)
        async with self._lock:
            now = self._ownership_clock()
            task = self._require_owned_leased_task(task_id, worker_id, now=now)
            released_claim_lease(
                task,
                worker_id,
                lease_expires_at,
                claim_generation,
                now=now,
                message="Attached-task release no longer owns the expected worker lease.",
            )
            admission_id = self._latest_admission_id_by_task.get(task_id)
            if admission_id is not None:
                raise WorkAttemptExecutionClaimLost(
                    "Admitted work attempts release ownership through proposal publication."
                )
            if task.status is not TaskStatus.RUNNING:
                raise ValueError(f"Task {task.id} is not running.")
            if task.session_id is None:
                raise ValueError(f"Task {task.id} is not attached to a session.")
            if task.interrupted_handoff_id is not None:
                raise TaskInterruptedHandoffConflict(
                    "Recovery-owned attached tasks must publish an interrupted handoff."
                )
            if _task_cancellation_requested(task):
                raise TaskTerminalizationConflict(
                    "Task cancellation is still draining under its current owner."
                )
            updated = task.model_copy(
                update={
                    "worker_id": None,
                    "lease_expires_at": None,
                    "claim_generation": task.claim_generation + 1,
                    "updated_at": now,
                }
            )
            self._store_task(updated)
            return updated.model_copy(deep=True)

    async def reclaim_expired(
        self,
        *,
        query: TaskQuery | None = None,
        max_reclaims: int = 100,
    ) -> list[Task]:
        query = copy_task_query(query)
        _ensure_claim_query_supported(query)
        max_reclaims = _validate_positive_int(max_reclaims, "max_reclaims")
        if query.status is not None and query.status is not TaskStatus.CLAIMED:
            return []
        async with self._lock:
            now = self._ownership_clock()
            expired = [
                task
                for task in self._tasks.values()
                if task.status is TaskStatus.CLAIMED
                and task.session_id is None
                and not _task_retry_cancellation_requested(task)
                and not _task_cancellation_requested(task)
                and not self._task_has_unsettled_local_execution_attempt(task.id)
                and task.lease_expires_at is not None
                and task.lease_expires_at <= now
                and _task_matches_claim_filter(task, query)
            ]
            expired = _sort_tasks(expired, TaskOrder.UPDATED_AT_ASC)
            reclaimed: list[Task] = []
            for task in expired[:max_reclaims]:
                if task.started_at is not None:
                    self._store_task(_reclaim_dispatched_task(task, updated_at=now))
                    continue
                updated = task.model_copy(
                    update={
                        "status": TaskStatus.PENDING,
                        "worker_id": None,
                        "lease_expires_at": None,
                        "claim_generation": task.claim_generation + 1,
                        "updated_at": now,
                    }
                )
                self._store_task(updated)
                reclaimed.append(updated.model_copy(deep=True))
            return TaskReclaimResult(reclaimed, processed_count=min(len(expired), max_reclaims))

    def _task_has_unsettled_local_execution_attempt(self, task_id: str) -> bool:
        task = self._tasks.get(task_id)
        retry_series_id = (
            None if task is None or task.retry_series is None else task.retry_series.series_id
        )
        return any(
            not record.retry_admissible
            and (
                record.authority.task_id == task_id
                or (
                    retry_series_id is not None
                    and record.authority.retry_series_id == retry_series_id
                )
            )
            for record in self._local_execution_attempts.values()
        )

    async def prepare_local_execution_attempt(
        self,
        authority: LocalExecutionAttemptAuthority,
    ) -> LocalExecutionAttemptRecord:
        authority = _copy_local_execution_attempt_authority(authority)
        async with self._lock:
            existing = self._local_execution_attempts.get(authority.attempt_id)
            lease_now = self._ownership_clock()
            task = (
                None
                if existing is not None
                else self._require_owned_leased_task(
                    authority.task_id,
                    authority.worker_id,
                    now=lease_now,
                )
            )
            lineage_key = local_execution_effect_scope(authority)
            prior_id = self._local_execution_attempt_by_lineage.get(lineage_key)
            evidence_now = self._clock()
            record = prepare_local_execution_attempt_record(
                authority=authority,
                task=task,
                existing=existing,
                prior=(None if prior_id is None else self._local_execution_attempts[prior_id]),
                evidence_now=evidence_now,
                lease_now=lease_now,
            )
            if existing is not None:
                return record
            self._local_execution_attempts[authority.attempt_id] = record
            self._local_execution_attempt_by_lineage[lineage_key] = authority.attempt_id
            return record.model_copy(deep=True)

    async def start_local_execution_attempt(
        self,
        start: LocalExecutionAttemptStart,
    ) -> LocalExecutionAttemptRecord:
        start = _copy_local_execution_attempt_start(start)
        async with self._lock:
            record = self._local_execution_attempts.get(start.attempt_id)
            if record is None:
                raise LocalExecutionAttemptConflict(
                    "Local execution start has no prepared attempt."
                )
            evidence_now = self._clock()
            lease_now = self._ownership_clock()
            if record.start is None:
                require_local_execution_task_authority(
                    self._require_task(record.authority.task_id),
                    record.authority,
                    now=lease_now,
                )
            updated = advance_local_execution_attempt_start(
                record,
                start,
                evidence_now=evidence_now,
                lease_now=lease_now,
            )
            self._local_execution_attempts[start.attempt_id] = updated
            return updated.model_copy(deep=True)

    async def settle_local_execution_attempt(
        self,
        settlement: LocalExecutionAttemptSettlement,
    ) -> LocalExecutionAttemptRecord:
        settlement = _copy_authenticated_local_execution_attempt_settlement(settlement)
        async with self._lock:
            record = self._local_execution_attempts.get(settlement.attempt_id)
            if record is None:
                raise LocalExecutionAttemptConflict(
                    "Local execution settlement has no prepared attempt."
                )
            updated = settle_local_execution_attempt_record(
                record,
                settlement,
                evidence_now=self._clock(),
                lease_now=self._ownership_clock(),
            )
            self._local_execution_attempts[settlement.attempt_id] = updated
            return updated.model_copy(deep=True)

    async def load_local_execution_attempt(
        self,
        attempt_id: str,
    ) -> LocalExecutionAttemptRecord | None:
        attempt_id = require_clean_nonblank(attempt_id, "attempt_id")
        async with self._lock:
            record = self._local_execution_attempts.get(attempt_id)
            return None if record is None else record.model_copy(deep=True)

    async def _local_execution_blocked_task_ids(self, task_ids: Sequence[str]) -> frozenset[str]:
        wanted = frozenset(task_ids)
        async with self._lock:
            return frozenset(
                record.authority.task_id
                for record in self._local_execution_attempts.values()
                if record.authority.task_id in wanted and not record.retry_admissible
            )

    async def list_unsettled_local_execution_attempts(
        self,
        *,
        limit: int = 100,
        after: LocalExecutionAttemptListCursor | None = None,
    ) -> tuple[LocalExecutionAttemptRecord, ...]:
        limit = _validate_positive_int(limit, "limit")
        after = _copy_local_execution_attempt_list_cursor(after)
        async with self._lock:
            after_key = None if after is None else (after.created_at, after.attempt_id)
            records = sorted(
                (
                    record
                    for record in self._local_execution_attempts.values()
                    if not record.containment_settled
                    and (
                        after_key is None
                        or (
                            record.created_at,
                            record.authority.attempt_id,
                        )
                        > after_key
                    )
                ),
                key=lambda item: (
                    item.created_at,
                    item.authority.attempt_id,
                ),
            )
            return tuple(record.model_copy(deep=True) for record in records[:limit])

    async def claim_local_execution_attempt_recovery(
        self,
        claim: LocalExecutionAttemptRecoveryClaim,
    ) -> LocalExecutionAttemptRecord:
        claim = _copy_local_execution_attempt_recovery_claim(claim)
        async with self._lock:
            record = self._local_execution_attempts.get(claim.attempt_id)
            if record is None:
                raise LocalExecutionAttemptConflict(
                    "Local execution recovery authority conflicted."
                )
            task = self._require_task(record.authority.task_id)
            evidence_now = self._clock()
            lease_now = self._ownership_clock()
            require_local_execution_recovery_eligible(
                task,
                record,
                now=lease_now,
            )
            updated = claim_local_execution_attempt_recovery_record(
                record,
                claim,
                evidence_now=evidence_now,
                lease_now=lease_now,
            )
            self._local_execution_attempts[claim.attempt_id] = updated
            return updated.model_copy(deep=True)

    def _require_task(self, task_id: str) -> Task:
        task = self._tasks.get(task_id)
        from cayu.tasks.access import require_mutation

        require_mutation(task)
        if task is None:
            raise KeyError(f"Task not found: {task_id}")
        return task

    @staticmethod
    def _copy_work_attempt_admission(
        admission: WorkAttemptAdmission,
    ) -> WorkAttemptAdmission:
        return WorkAttemptAdmission.model_validate(
            admission.model_dump(mode="python", warnings=False)
        )

    def _require_work_attempt_admission(
        self,
        admission_id: str,
    ) -> WorkAttemptAdmission:
        admission = self._work_attempt_admissions.get(admission_id)
        if admission is None:
            raise KeyError(f"Work-attempt admission not found: {admission_id}")
        return admission

    @staticmethod
    def _ensure_live_work_attempt_claim(
        admission: WorkAttemptAdmission,
        *,
        now: datetime,
    ) -> None:
        if admission.claim.lease_expires_at <= now:
            raise WorkAttemptExecutionClaimLost("Work-attempt execution claim has expired.")

    def _work_attempt_continuation_context(
        self,
        task: Task,
        contract: WorkContract,
        request: WorkAttemptAdmissionPrepare,
    ) -> WorkAttemptContinuationContext | None:
        attempt_ids = self._attempt_ids_by_task.get(task.id, [])
        if not attempt_ids:
            return None
        prior_attempt_id = attempt_ids[-1]
        prior_admission_id = self._admission_id_by_attempt.get(prior_attempt_id)
        prior_admission = (
            None
            if prior_admission_id is None
            else self._work_attempt_admissions.get(prior_admission_id)
        )
        if (
            prior_admission is None
            or prior_admission.state is not WorkAttemptAdmissionState.RELEASED
            or prior_admission.task_id != task.id
            or prior_admission.session_id != task.session_id
        ):
            raise WorkAttemptAdmissionConflict(
                "The latest work attempt has no exact released admission authority."
            )
        prior_proposal_id = self._proposal_id_by_attempt.get(prior_attempt_id)
        if prior_admission.run_semantics != request.run_semantics:
            raise WorkAttemptAdmissionConflict(
                "Continuation admission cannot change the source run settings."
            )
        if prior_proposal_id is None:
            raise WorkAttemptAdmissionConflict(
                "The latest work attempt has no durable completion proposal."
            )
        prior_decision_id = self._decision_id_by_proposal.get(prior_proposal_id)
        if prior_decision_id is None:
            raise WorkAttemptAdmissionConflict(
                "The latest work attempt has no durable completion decision."
            )
        decision = self._completion_decisions.get(prior_decision_id)
        if decision is None:
            raise WorkAttemptAdmissionConflict(
                "The latest work-attempt decision index is incomplete."
            )
        receipt_key = self._decision_application_key_by_decision.get(prior_decision_id)
        if receipt_key is None or receipt_key not in self._decision_application_receipts:
            raise WorkAttemptAdmissionConflict(
                "The latest completion decision has not been applied durably."
            )
        receipt = self._decision_application_receipts[receipt_key]
        if (
            receipt.decision_id != decision.decision_id
            or receipt.task_id != task.id
            or receipt.task != task
        ):
            raise WorkAttemptAdmissionConflict(
                "The latest decision application conflicts with continuation authority."
            )
        if (
            decision.verdict is not CompletionVerdict.REJECTED
            or contract.continuation_policy.rejection_action
            is not CompletionRejectionAction.CONTINUE
        ):
            raise WorkAttemptAdmissionConflict(
                "The latest completion decision does not authorize continuation."
            )
        return WorkAttemptContinuationContext(
            prior_admission_id=prior_admission.admission_id,
            prior_attempt_id=prior_attempt_id,
            proposal_id=prior_proposal_id,
            decision=decision,
            application_idempotency_key=receipt_key[1],
            gap_fingerprint=decision.gap_fingerprint,
        )

    def _require_work_contract(self, reference: WorkContractRef) -> WorkContract:
        contract = self._work_contracts.get((reference.contract_id, reference.version))
        if contract is None:
            raise WorkContractConflict("Referenced work contract has not been published.")
        if contract.fingerprint != reference.fingerprint:
            raise WorkContractConflict(
                "Work-contract reference conflicts with the published fingerprint."
            )
        return contract

    def _ensure_task_contract_matches(
        self,
        task: Task,
        reference: WorkContractRef,
    ) -> WorkContract:
        contract = self._require_work_contract(reference)
        if task.work_contract is None:
            raise WorkCompletionConflict("Task is not bound to a work contract.")
        if task.work_contract != reference:
            raise WorkCompletionConflict(
                "Work operation conflicts with the task's frozen contract binding."
            )
        return contract

    def _require_work_attempt(self, attempt_id: str) -> WorkAttempt:
        attempt = self._work_attempts.get(attempt_id)
        if attempt is None:
            raise KeyError(f"Work attempt not found: {attempt_id}")
        return attempt

    def _require_completion_proposal(self, proposal_id: str) -> CompletionProposal:
        proposal = self._completion_proposals.get(proposal_id)
        if proposal is None:
            raise KeyError(f"Completion proposal not found: {proposal_id}")
        return proposal

    def _ensure_attempt_worker_matches(self, task: Task, worker_id: str | None) -> None:
        if task.worker_id != worker_id:
            raise TaskClaimLost("Work attempt does not carry the task's current worker authority.")
        if worker_id is not None:
            # Task ownership uses the store-owned clock. ``self._clock`` is the
            # independently injectable availability/verifier lifecycle clock.
            _ensure_active_task_lease(task, worker_id, now=self._ownership_clock())

    def _ensure_attempt_is_current(self, task: Task, attempt: WorkAttempt) -> None:
        self._ensure_attempt_state_is_current(task, attempt)
        self._ensure_attempt_worker_matches(task, attempt.worker_id)

    def _ensure_decision_attempt_is_current(self, task: Task, attempt: WorkAttempt) -> None:
        self._ensure_attempt_state_is_current(task, attempt)
        if task.worker_id not in {None, attempt.worker_id}:
            raise TaskClaimLost(
                "Completion decision conflicts with replacement task-worker authority."
            )

    def _ensure_attempt_state_is_current(self, task: Task, attempt: WorkAttempt) -> None:
        self._ensure_task_contract_matches(task, attempt.contract)
        attempt_ids = self._attempt_ids_by_task.get(task.id, [])
        if not attempt_ids or attempt_ids[-1] != attempt.attempt_id:
            raise WorkCompletionConflict(
                "Work operation does not reference the latest task attempt."
            )
        if task.status is not TaskStatus.RUNNING or task.session_id != attempt.session_id:
            raise WorkCompletionConflict("Work attempt no longer owns the live task session.")

    def _ensure_completion_proposal_is_current(self, proposal: CompletionProposal) -> None:
        attempt = self._require_work_attempt(proposal.attempt_id)
        if attempt.task_id != proposal.task_id or attempt.contract != proposal.contract:
            raise WorkCompletionConflict(
                "Completion proposal conflicts with its durable work attempt."
            )
        task = self._require_task(proposal.task_id)
        self._ensure_attempt_state_is_current(task, attempt)

    def _active_work_contract_task_for_session(self, session_id: str) -> Task | None:
        task_ids = self._contracted_task_ids_by_session.get(session_id)
        if not task_ids:
            return None
        task_id = next(iter(task_ids))
        task = self._tasks.get(task_id)
        if task is None or task.session_id != session_id or task.work_contract is None:
            raise TaskTopologyInconsistent(
                "The in-memory contracted-session authority index is inconsistent."
            )
        return task

    def _ensure_contract_session_accepts_attachment(
        self,
        contract: WorkContractRef | None,
        session_id: str | None,
        *,
        require_session: bool = False,
    ) -> None:
        if contract is None:
            return
        if session_id is None:
            if require_session:
                raise WorkCompletionConflict(
                    "Contracted tasks require a session binding before starting."
                )
            return
        validate_work_completion_linked_id(session_id, "session_id")
        if session_id in self._ordinary_execution_session_ids:
            raise WorkCompletionConflict(
                "Work-contract attachment conflicts with prior ordinary session execution."
            )

    def _task_parent_for_create(
        self,
        request: TaskCreate,
        *,
        task_id: str,
    ) -> TaskInvocationSnapshot | None:
        parent_task_id = request.parent_task_id
        if parent_task_id is None:
            return None
        if parent_task_id == task_id:
            raise ValueError("Task cannot be its own parent.")
        parent = self._tasks.get(parent_task_id)
        if parent is None:
            raise ValueError(f"Parent task not found: {parent_task_id}")
        return TaskInvocationSnapshot(
            id=parent.id,
            session_id=parent.session_id,
            session_instance_id=parent.session_instance_id,
            invocation=parent.invocation,
        )

    def _fence_claim(
        self,
        task_id: str,
        worker_id: str,
        claim_generation: int,
    ) -> tuple[datetime, str | None]:
        """Check one claim generation and return the lease and handoff it holds."""

        task = self._require_task(task_id)
        return fenced_claim_lease(
            task,
            worker_id,
            lease_expires_at=None,
            claim_generation=claim_generation,
            now=self._ownership_clock(),
        )

    def _require_owned_leased_task(
        self,
        task_id: str,
        worker_id: str,
        *,
        now: datetime,
    ) -> Task:
        task = self._require_task(task_id)
        _ensure_owned_active_task_lease(task, worker_id, now=now)
        return task

    def _finish_task(
        self,
        task_id: str,
        status: TaskStatus,
        *,
        result: dict[str, Any] | None,
        error: dict[str, Any] | None,
        worker_id: str | None = None,
        expected_lease_expires_at: datetime | None = None,
        handoff_id: str | None = None,
        accepted_decision_id: str | None = None,
        now: datetime | None = None,
        settled_execution: Task | None = None,
    ) -> Task:
        updated, retry_settlement = self._prepare_finished_task(
            task_id,
            status,
            result=result,
            error=error,
            worker_id=worker_id,
            expected_lease_expires_at=expected_lease_expires_at,
            handoff_id=handoff_id,
            accepted_decision_id=accepted_decision_id,
            now=self._ownership_clock() if now is None else now,
        )
        self._store_task(updated, settled_execution=settled_execution)
        if retry_settlement is not None:
            self._retry_settlements[(updated.id, retry_settlement.idempotency_key)] = (
                retry_settlement
            )
        return updated.model_copy(deep=True)

    def _prepare_finished_task(
        self,
        task_id: str,
        status: TaskStatus,
        *,
        result: dict[str, Any] | None,
        error: dict[str, Any] | None,
        worker_id: str | None,
        expected_lease_expires_at: datetime | None,
        handoff_id: str | None = None,
        accepted_decision_id: str | None,
        now: datetime,
    ) -> tuple[Task, TaskRetrySettlementResult | None]:
        """Prepare state and optional retry evidence without publishing either."""
        task = self._require_task(task_id)
        if worker_id is not None:
            if expected_lease_expires_at is None:
                _ensure_owned_active_task_lease(task, worker_id, now=now)
            else:
                _ensure_exact_owned_active_task_lease(
                    task,
                    worker_id,
                    expected_lease_expires_at,
                    now=now,
                )
            _ensure_task_handoff_authority(task, handoff_id)
        admission_id = self._latest_admission_id_by_task.get(task_id)
        if admission_id is not None and accepted_decision_id is None:
            raise WorkAttemptExecutionClaimLost(
                "Admitted work attempts cannot use ordinary terminalization."
            )
        if (
            status is TaskStatus.COMPLETED
            and task.work_contract is not None
            and accepted_decision_id is None
        ):
            raise TaskCompletionDecisionRequired(
                "Contracted task completion requires an accepted durable verifier decision."
            )
        _ensure_can_transition(task, status)
        if task.retry_series is not None:
            if status is not TaskStatus.CANCELLED:
                raise ValueError(
                    "Retry-series tasks require settle_task_retry_attempt for "
                    "completion or failure."
                )
            if task.status in {TaskStatus.CLAIMED, TaskStatus.RUNNING}:
                cancellation_requested = _task_retry_cancellation_requested_task(
                    task,
                    error=error,
                    updated_at=now,
                )
                return cancellation_requested, None
            cancellation = _cancelled_task_retry_settlement(
                task,
                error=error,
                committed_at=now,
            )
            return cancellation.task, cancellation
        if (
            task.status in {TaskStatus.CLAIMED, TaskStatus.RUNNING}
            and status is TaskStatus.CANCELLED
            and task.worker_id is not None
            and task.lease_expires_at is not None
            and _accepts_cancellation_request(task, by_worker=worker_id is not None)
        ):
            cancellation_requested = _task_cancellation_requested_task(
                task,
                error=error,
                updated_at=now,
            )
            return cancellation_requested, None
        if _task_cancellation_requested(task) and not (
            status is TaskStatus.CANCELLED and worker_id is not None
        ):
            raise TaskTerminalizationConflict(
                "Task cancellation is still draining under its current owner."
            )
        updated = task.model_copy(
            update={
                "status": status,
                "status_reason": None,
                "status_payload": None,
                "result": deepcopy(result),
                "error": deepcopy(error),
                "worker_id": None,
                "lease_expires_at": None,
                "interrupted_handoff_id": None,
                "started_at": (
                    task.started_at if status is TaskStatus.CANCELLED else (task.started_at or now)
                ),
                "completed_at": now,
                "updated_at": now,
                "retry_series": None,
            }
        )
        return updated, None

    def _matching_completion_gap_count(self, decision: CompletionDecision) -> int:
        matching_gap_count = 0
        for attempt_id in self._attempt_ids_by_task.get(decision.task_id, []):
            proposal_id = self._proposal_id_by_attempt.get(attempt_id)
            decision_id = (
                None if proposal_id is None else self._decision_id_by_proposal.get(proposal_id)
            )
            candidate = None if decision_id is None else self._completion_decisions.get(decision_id)
            if (
                candidate is not None
                and candidate.verdict is CompletionVerdict.REJECTED
                and candidate.gap_fingerprint == decision.gap_fingerprint
            ):
                matching_gap_count += 1
        return matching_gap_count

    async def _hold_task(
        self,
        task_id: str,
        status: TaskStatus,
        *,
        reason: str | None,
        payload: dict[str, Any] | None,
    ) -> Task:
        task_id = require_clean_nonblank(task_id, "task_id")
        reason = _copy_optional_status_reason(reason)
        payload = _copy_optional_status_payload(payload)
        async with self._lock:
            task = self._require_task(task_id)
            admission_id = self._latest_admission_id_by_task.get(task_id)
            if admission_id is not None:
                raise WorkAttemptExecutionClaimLost(
                    "Admitted work attempts cannot use ordinary task holds."
                )
            _ensure_can_hold_task(task, status)
            now = self._ownership_clock()
            updated = task.model_copy(
                update={
                    "status": status,
                    "status_reason": reason,
                    "status_payload": deepcopy(payload),
                    "worker_id": None,
                    "lease_expires_at": None,
                    "updated_at": now,
                }
            )
            self._store_task(updated)
            return updated.model_copy(deep=True)

    def _task_topology_candidates(
        self,
        keys: Sequence[tuple[datetime, str]],
        *,
        cursor: str | None,
        scope_kind: Literal["session", "parent_task"],
        scope_id: str,
        limit: int,
    ) -> list[Task]:
        start_index = 0
        if cursor is not None:
            cursor_created_at, cursor_id = decode_task_topology_cursor(
                cursor,
                scope_kind=scope_kind,
                scope_id=scope_id,
            )
            start_index = bisect_right(keys, (cursor_created_at, cursor_id))
        candidates: list[Task] = []
        for _, task_id in keys[start_index : start_index + limit + 1]:
            task = self._tasks.get(task_id)
            if task is None:
                raise TaskTopologyInconsistent(
                    "The in-memory task topology index references a missing task."
                )
            if (scope_kind == "session" and task.session_id != scope_id) or (
                scope_kind == "parent_task" and task.parent_task_id != scope_id
            ):
                raise TaskTopologyInconsistent(
                    "The in-memory task topology index contains a contradictory link."
                )
            candidates.append(task)
        return candidates

    def _store_task(
        self,
        task: Task,
        *,
        schedule_operation_id: str | None = None,
        settled_execution: Task | None = None,
        event_now: datetime | None = None,
    ) -> None:
        from cayu.tasks._memory_graphs import store_graph_task

        if store_graph_task(
            self,
            task,
            schedule_operation_id=schedule_operation_id,
            settled_execution=settled_execution,
        ):
            return
        self._store_task_without_graph(
            task, schedule_operation_id=schedule_operation_id, event_now=event_now
        )

    def _store_task_without_graph(
        self,
        task: Task,
        *,
        schedule_operation_id: str | None = None,
        event_now: datetime | None = None,
    ) -> None:
        self._publish_prepared_task_write(
            self._prepare_task_write(task, schedule_operation_id=schedule_operation_id),
            event_now=event_now,
        )

    def _prepare_task_write(
        self, task: Task, *, schedule_operation_id: str | None = None
    ) -> _PreparedMemoryTaskWrite:
        prior = self._tasks.get(task.id)
        if prior is None and task.id in self._creation_operation_receipts:
            from cayu.tasks.operations import TaskCreationConflict

            raise TaskCreationConflict("Task creation identity is retained.")
        for session_id in (task.session_id, None if prior is None else prior.session_id):
            if session_id is not None and session_id in self._session_closure_claims:
                raise ValueError("Task session is owned by closure.")
        # ``model_copy(update=...)`` intentionally skips Pydantic validation.
        # Revalidate every contracted lifecycle snapshot at the final in-memory
        # publication boundary so no transition can outgrow the bounded task
        # representation that decision receipts rely on.
        if task.work_contract is not None:
            task = copy_task(task)
        events = schedule_transition_events(
            prior,
            task,
            first_sequence=len(self._schedule_events.get(task.id, ())) + 1,
            operation_id=schedule_operation_id,
        )
        next_handoff_id = task.interrupted_handoff_id
        if next_handoff_id is not None:
            indexed_task_id = self._task_id_by_interrupted_handoff_id.get(next_handoff_id)
            if indexed_task_id is not None and indexed_task_id != task.id:
                raise TaskClaimLost("Interrupted-task handoff generation is already in use.")
        if prior is not None:
            for index, scope_id in (
                (self._task_keys_by_session, prior.session_id),
                (self._task_keys_by_parent, prior.parent_task_id),
            ):
                if scope_id is None:
                    continue
                keys = index.get(scope_id, ())
                key = (prior.created_at, prior.id)
                position = bisect_left(keys, key)
                if position >= len(keys) or keys[position] != key:
                    raise TaskTopologyInconsistent(
                        "The in-memory task topology index is incomplete."
                    )
            if (
                prior.session_id is not None
                and prior.work_contract is not None
                and not self._task_contract_binding_is_retired(prior.id)
                and prior.id not in self._contracted_task_ids_by_session.get(prior.session_id, {})
            ):
                raise TaskTopologyInconsistent(
                    "The in-memory contracted-session index is incomplete."
                )
        return _PreparedMemoryTaskWrite(task, prior, tuple(events))

    def _publish_prepared_task_write(
        self, prepared: _PreparedMemoryTaskWrite, *, event_now: datetime | None = None
    ) -> None:
        """Publish prevalidated state, then queue a series' next occurrence it ended."""
        self._publish_prepared_task_write_once(prepared, event_now=event_now)
        task, prior, _ = prepared
        finished = finished_occurrence(prior, task)
        state = None if finished is None else self._task_series.get(finished.series_id)
        if finished is None or state is None:
            return
        next_task = None if state.next_task_id is None else self._tasks.get(state.next_task_id)
        if advances_after(state, task, next_task):
            self._advance_task_series(state, after=finished.at, ran_at=finished.ran_at)

    def _advance_task_series(
        self,
        state: TaskSeriesState,
        *,
        after: datetime | None,
        ran_at: datetime | None = None,
    ) -> TaskSeriesState:
        now = self._clock()
        state, created = advance_series(
            state, after=after, now=now, load=self._tasks.get, ran_at=ran_at
        )
        if created is not None:
            self._publish_prepared_task_write(self._prepare_task_write(created), event_now=now)
        self._task_series[state.series.series_id] = state
        return state

    def _settle_task_series(
        self, state: TaskSeriesState, *, after: datetime | None
    ) -> TaskSeriesState:
        self._task_series[state.series.series_id] = state
        next_task = None if state.next_task_id is None else self._tasks.get(state.next_task_id)
        if needs_occurrence(state, next_task):
            state = self._advance_task_series(state, after=after)
        return state.model_copy(deep=True)

    def _requeue_task_series(
        self,
        existing: TaskSeriesState,
        state: TaskSeriesState,
        queued: Task,
        now: datetime,
        *,
        withdrawn: list[str] | None = None,
    ) -> TaskSeriesState:
        """Move a saved series' queued occurrence, one nothing started, to its definition."""
        if queued.available_at is not None and queued.available_at > now:
            planned, following = advance_series(state, after=now, now=now, load=self._tasks.get)
            if keeps_queued(state, planned, following, queued, now=now):
                if state.series == existing.series:
                    return existing
                self._task_series[state.series.series_id] = state
                return state
        created = None
        if not state.paused:
            state, created = advance_series(
                state,
                after=now,
                now=now,
                load=lambda task_id: (
                    as_withdrawn(queued) if task_id == queued.id else self._tasks.get(task_id)
                ),
            )
        if created is not None:
            self._publish_prepared_task_write(self._prepare_task_write(created), event_now=now)
        # Stored first, so the cancellation finds the series already past ``queued``.
        self._task_series[state.series.series_id] = state
        request, error = withdrawal(queued)
        self._cancel_scheduled_task(request, error=error)
        if withdrawn is not None:
            withdrawn.append(queued.id)
        return state

    def _save_task_series_requeued(
        self,
        series: TaskSeries,
        now: datetime,
        *,
        withdraw_due: bool = False,
        withdrawn: list[str] | None = None,
    ) -> TaskSeriesState:
        existing = self._task_series.get(series.series_id)
        state = saved_series_state(existing, series, now=now)
        if existing is None:
            planned, created = advance_series(state, after=None, now=now, load=self._tasks.get)
            found = self._tasks.get(planned.next_task_id or "")
            if found is not None and leftover_occurrence(state, created, found, now=now):
                return self._requeue_task_series(state, state, found, now, withdrawn=withdrawn)
            return self._settle_task_series(state, after=None)
        queued = self._tasks.get(existing.next_task_id or "")
        if queued is not None and withdrawable(
            queued, now=now, withdraw_due=withdraw_due, series=state.series
        ):
            return self._requeue_task_series(existing, state, queued, now, withdrawn=withdrawn)
        if state.series == existing.series and not needs_occurrence(existing, queued):
            return existing
        return self._settle_task_series(state, after=now)

    async def save_task_series(
        self, series: TaskSeries, *, requeue: bool = False, withdraw_due: bool = False
    ) -> TaskSeriesState:
        if withdraw_due and not requeue:
            raise ValueError("withdraw_due requires requeue=True.")
        async with self._lock:
            if requeue:
                state = self._save_task_series_requeued(
                    series, self._clock(), withdraw_due=withdraw_due
                )
                return state.model_copy(deep=True)
            existing = self._task_series.get(series.series_id)
            state = saved_series_state(existing, series, now=self._clock())
            return self._settle_task_series(
                state, after=None if existing is None else self._clock()
            )

    async def load_task_series(self, series_id: str) -> TaskSeriesState | None:
        async with self._lock:
            state = self._task_series.get(series_id)
            return None if state is None else state.model_copy(deep=True)

    async def set_task_series_paused(self, series_id: str, paused: bool) -> TaskSeriesState:
        async with self._lock:
            existing = self._task_series.get(series_id)
            if existing is None:
                raise KeyError(f"No task series {series_id!r}.")
            state = paused_series_state(existing, paused=paused, now=self._clock())
            return self._settle_task_series(state, after=self._clock())

    def _delete_task_series(
        self,
        series_id: str,
        *,
        withdraw_queued: bool,
        withdraw_due: bool = False,
        now: datetime | None = None,
        withdrawn: list[str] | None = None,
    ) -> bool:
        state = self._task_series.pop(series_id, None)
        if state is None:
            return False
        queued = self._tasks.get(state.next_task_id or "") if withdraw_queued else None
        if queued is not None and withdrawable(
            queued, now=self._clock() if now is None else now, withdraw_due=withdraw_due
        ):
            request, error = withdrawal(queued)
            self._cancel_scheduled_task(request, error=error)
            if withdrawn is not None:
                withdrawn.append(queued.id)
        return True

    async def delete_task_series(self, series_id: str, *, withdraw_queued: bool = False) -> bool:
        async with self._lock:
            return self._delete_task_series(series_id, withdraw_queued=withdraw_queued)

    async def reconcile_task_series(
        self, wanted: tuple[TaskSeries, ...], *, prefix: str, withdraw_due: bool = False
    ) -> TaskSeriesReconciliation:
        async with self._lock:
            now = self._clock()
            withdrawn: list[str] = []
            states = tuple(
                self._save_task_series_requeued(
                    series, now, withdraw_due=withdraw_due, withdrawn=withdrawn
                ).model_copy(deep=True)
                for series in wanted
            )
            kept = {series.series_id for series in wanted}
            retired = tuple(
                sorted(
                    key for key in self._task_series if key.startswith(prefix) and key not in kept
                )
            )
            for series_id in retired:
                self._delete_task_series(
                    series_id,
                    withdraw_queued=True,
                    withdraw_due=withdraw_due,
                    now=now,
                    withdrawn=withdrawn,
                )
            return TaskSeriesReconciliation(
                series=states, retired=retired, withdrawn=tuple(sorted(withdrawn))
            )

    async def list_task_series(self, *, limit: int = 100, offset: int = 0) -> list[TaskSeriesState]:
        limit, offset = series_page(limit, offset)
        async with self._lock:
            ids = sorted(self._task_series)[offset : offset + limit]
            return [self._task_series[series_id].model_copy(deep=True) for series_id in ids]

    async def save_single_worker_declaration(self, declaration: SingleWorkerDeclaration) -> None:
        async with self._lock:
            self._single_workers[declaration.scope.key] = declaration

    async def delete_single_worker_declaration(self, scope_key: str) -> bool:
        async with self._lock:
            return self._single_workers.pop(scope_key, None) is not None

    async def list_single_worker_declarations(self) -> list[SingleWorkerDeclaration]:
        async with self._lock:
            return [self._single_workers[key] for key in sorted(self._single_workers)]

    async def save_task_worker_stop(self, stop: TaskWorkerStop) -> None:
        async with self._lock:
            self._task_worker_stops[stop.task_id] = stop

    async def delete_task_worker_stop(self, task_id: str) -> None:
        async with self._lock:
            self._task_worker_stops.pop(task_id, None)

    async def load_task_worker_stops(self, task_ids: Sequence[str]) -> list[TaskWorkerStop]:
        async with self._lock:
            return [
                self._task_worker_stops[task_id]
                for task_id in dict.fromkeys(task_ids)
                if task_id in self._task_worker_stops
            ]

    def _publish_prepared_task_write_once(
        self, prepared: _PreparedMemoryTaskWrite, *, event_now: datetime | None = None
    ) -> None:
        """Publish prevalidated state while retaining the preparation lock."""
        task, prior, events = prepared
        event_key = task.invocation.event_retry_key
        if event_key is not None and event_key in self._task_retry_keys:
            self._task_retry_keys[event_key] = observe_task_retry_key_transition(
                self._task_retry_keys[event_key],
                prior,
                task,
                now=self._clock() if event_now is None else event_now,
            )
        prior_handoff_id = None if prior is None else prior.interrupted_handoff_id
        next_handoff_id = task.interrupted_handoff_id
        if prior_handoff_id != next_handoff_id:
            if prior_handoff_id is not None:
                self._task_id_by_interrupted_handoff_id.pop(prior_handoff_id, None)
            if next_handoff_id is not None:
                self._task_id_by_interrupted_handoff_id[next_handoff_id] = task.id
        if prior is not None and (
            prior.created_at,
            prior.session_id,
            prior.parent_task_id,
            prior.work_contract is None,
        ) == (
            task.created_at,
            task.session_id,
            task.parent_task_id,
            task.work_contract is None,
        ):
            # Lifecycle/status updates are the hot path. They do not change
            # either topology index, so avoid an O(n) list removal/reinsert.
            self._tasks[task.id] = task
            if events:
                self._schedule_events.setdefault(task.id, []).extend(events)
            return
        if prior is not None:
            self._remove_task_index_entry(self._task_keys_by_session, prior.session_id, prior)
            self._remove_task_index_entry(self._task_keys_by_parent, prior.parent_task_id, prior)
            self._remove_contracted_session_index_entry(prior)
        self._tasks[task.id] = task
        self._add_task_index_entry(self._task_keys_by_session, task.session_id, task)
        self._add_task_index_entry(self._task_keys_by_parent, task.parent_task_id, task)
        self._add_contracted_session_index_entry(task)
        if events:
            self._schedule_events.setdefault(task.id, []).extend(events)

    def _add_contracted_session_index_entry(self, task: Task) -> None:
        if task.session_id is None or task.work_contract is None:
            return
        if self._task_contract_binding_is_retired(task.id):
            return
        self._contracted_task_ids_by_session.setdefault(task.session_id, {}).setdefault(
            task.id,
            None,
        )

    def _remove_contracted_session_index_entry(self, task: Task) -> None:
        if task.session_id is None or task.work_contract is None:
            return
        if self._task_contract_binding_is_retired(task.id):
            return
        task_ids = self._contracted_task_ids_by_session.get(task.session_id)
        if task_ids is None or task.id not in task_ids:
            raise TaskTopologyInconsistent(
                "The in-memory contracted-session authority index is incomplete."
            )
        del task_ids[task.id]
        if not task_ids:
            del self._contracted_task_ids_by_session[task.session_id]

    def _task_contract_binding_is_retired(self, task_id: str) -> bool:
        admission_id = self._latest_admission_id_by_task.get(task_id)
        receipt = self._work_attempt_lifecycle_receipts.get(admission_id or "")
        return receipt is not None and receipt.retired_contract_binding

    @staticmethod
    def _add_task_index_entry(
        index: dict[str, list[tuple[datetime, str]]],
        scope_id: str | None,
        task: Task,
    ) -> None:
        if scope_id is None:
            return
        insort(index.setdefault(scope_id, []), (task.created_at, task.id))

    @staticmethod
    def _remove_task_index_entry(
        index: dict[str, list[tuple[datetime, str]]],
        scope_id: str | None,
        task: Task,
    ) -> None:
        if scope_id is None:
            return
        keys = index.get(scope_id)
        if keys is None:
            raise TaskTopologyInconsistent("The in-memory task topology index is incomplete.")
        key = (task.created_at, task.id)
        position = bisect_left(keys, key)
        if position >= len(keys) or keys[position] != key:
            raise TaskTopologyInconsistent("The in-memory task topology index is incomplete.")
        keys.pop(position)
        if not keys:
            del index[scope_id]
