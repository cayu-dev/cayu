"""Backend-independent task store contract and worker polling coordination."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from decimal import Decimal
from threading import Lock
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from cayu.tasks._failure_scrub import TaskFailureScrub, TaskFailureScrubResult
    from cayu.tasks._group_maintenance import TaskGroupMaintenance
    from cayu.tasks.continuation_claims import TaskContinuationExpectation
    from cayu.tasks.graphs import (
        TaskGraphCreate,
        TaskGraphCreationReceipt,
        TaskGraphEvent,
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
    from cayu.tasks.series import TaskSeries, TaskSeriesReconciliation, TaskSeriesState
    from cayu.tasks.single_worker import SingleWorkerDeclaration
    from cayu.tasks.worker_stops import TaskWorkerStop
from cayu._clock import normalize_utc_datetime
from cayu.runtime._durable_worker_loop import (
    DurableWorkerDemandPolicy,
    DurableWorkerPoller,
    DurableWorkerPollerGroup,
)
from cayu.runtime._task_admission_wakeup import TaskAdmissionWakeup, TaskAdmissionWakeupBroker
from cayu.runtime.local_execution_attempts import (
    LocalExecutionAttemptAuthority,
    LocalExecutionAttemptListCursor,
    LocalExecutionAttemptRecord,
    LocalExecutionAttemptRecoveryClaim,
    LocalExecutionAttemptSettlement,
    LocalExecutionAttemptStart,
)
from cayu.runtime.service_manifest import RuntimeStoreDurability
from cayu.runtime.work_attempt_lifecycle import (
    WorkAttemptLifecycleSettlement,
    WorkAttemptPreparationHold,
)
from cayu.sessions.invocation import SessionInvocationBinding
from cayu.tasks._lifecycle import _require_direct_attached_task_resume
from cayu.tasks.admission import (
    AdmittedCompletionProposalRequest,
    WorkAttemptAdmission,
    WorkAttemptAdmissionActivate,
    WorkAttemptAdmissionPrepare,
    WorkAttemptExecutionClaim,
    WorkAttemptExecutionClaimRequest,
    WorkAttemptExecutionEntryRequest,
    WorkAttemptExecutionEntryResult,
    WorkAttemptExecutionStopRequest,
    WorkAttemptRecoveryActivate,
)
from cayu.tasks.cancellation import (
    TaskCancellationReconciliationRequest,
    TaskCancellationReconciliationResult,
    TaskRetryCancellationReconciliationRequest,
)
from cayu.tasks.completion_evaluations import (
    CompletionEvaluationRun,
    CompletionEvaluationRunRequest,
    CompletionEvaluationSettlementRequest,
)
from cayu.tasks.completion_verifier_dispatches import (
    CompletionVerifierDispatch,
    CompletionVerifierDispatchRequest,
    CompletionVerifierDispatchSettlementRequest,
)
from cayu.tasks.completion_verifier_profiles import (
    CompletionVerifierProfilePreparationRequest,
    CompletionVerifierProfileRecord,
)
from cayu.tasks.contracts import (
    CompletionDecision,
    CompletionDecisionApplicationRequest,
    CompletionDecisionCreate,
    CompletionProposal,
    CompletionProposalCreate,
    CompletionVerificationClaim,
    CompletionVerificationClaimRequest,
    WorkAttempt,
    WorkAttemptCreate,
    WorkContract,
    WorkContractRef,
)
from cayu.tasks.creation import TaskCreate, TaskInvocationSnapshot
from cayu.tasks.handoff import (
    _TASK_INTERRUPTED_HANDOFF_RECOVERY_MAX_PAGE_SIZE,
    InterruptedTaskContinuationClaimPage,
    TaskInterruptedHandoffReceipt,
    TaskInterruptedHandoffRequest,
)
from cayu.tasks.index import (
    TaskCountsCheck,
    TaskIndexPredicate,
    TaskIndexQuery,
    TaskIndexResult,
    TaskSearchMatch,
    require_task_identities,
)
from cayu.tasks.queries import (
    TaskAggregateFilter,
    TaskOperationalSnapshot,
    TaskQuery,
    _ensure_claim_query_supported,
    _task_matches_claim_filter,
    copy_task_query,
    task_query_types,
)
from cayu.tasks.records import (
    Task,
    TaskClaimLost,
    TaskSessionClosureClaim,
    TaskStatus,
)
from cayu.tasks.retry import TaskRetrySettlementRequest, TaskRetrySettlementResult
from cayu.tasks.retry_budgets import TaskRetryKeyState
from cayu.tasks.scheduling import (
    TaskRescheduleRequest,
    TaskScheduleCancelRequest,
    TaskScheduleEvent,
    TaskScheduleReceipt,
    TaskScheduleWakeup,
)
from cayu.tasks.terminalization import TaskTerminalizationReceipt, TaskTerminalizationRequest
from cayu.tasks.topology import (
    TaskTopologyQuery,
    TaskTopologyStoreResult,
)
from cayu.tasks.work_receipts import (
    CompletionDecisionApplicationReceipt,
    WorkAttemptLifecycleReceipt,
    WorkAttemptPreparationHoldReceipt,
)

_DURABLE_WORKER_POLLER_REGISTRY_LOCK = Lock()


class TaskReclaimResult(list[Task]):
    """Released tasks, with the bounded pass's total progress including new fences.

    List contents retain ``reclaim_expired``'s pending-only behavior. The
    ``processed_count`` also counts started claims fenced instead of released,
    so a short list does not incorrectly imply an exhausted maintenance pass.
    """

    def __init__(self, tasks: Iterable[Task], *, processed_count: int) -> None:
        super().__init__(tasks)
        self.processed_count = processed_count


class TaskStore(ABC):
    """Persistent store for durable work items.

    Worker-lease and recovery-owner transitions use store-authoritative time.
    Implementations sample, compare, and stamp that time inside the atomic
    ownership mutation; worker-provided timestamps or cutoffs are not lease
    authority. Concurrency-keyed tasks require atomic same-key exclusion for
    every new worker lease, including continuation and verified-work recovery.
    Only live CLAIMED/RUNNING leases block another task; lease renewal must
    reject expired ownership. Implementations must preserve keys across retries
    and forbid unleased direct starts of keyed tasks.
    """

    _task_group_maintenance: TaskGroupMaintenance

    async def create_task_operation(
        self, request: TaskCreate, operation: TaskCreationOperation
    ) -> Task:
        """Atomically create/replay declared work and retain its exact creation receipt.

        The receipt survives task deletion. Resolve an existing exact receipt
        before reading the replay source; new source validation and insertion
        share the transaction. Unsupported stores must not fall back to create.
        """
        raise NotImplementedError("This TaskStore does not support exact task creation.")

    async def task_replay_sources_for_session(
        self,
        session_id: str,
        session_instance_id: str,
        root_invocation_id: str,
    ) -> list[Task]:
        """Return at most two positively bound tasks from one native read snapshot.

        Zero means unavailable, one permits selection, two proves ambiguity.
        Filter before limiting; never derive uniqueness from a capped task page.
        """
        raise NotImplementedError("This TaskStore cannot resolve exact task replay sources.")

    async def scrub_task_failure_text(
        self, task_id: str, scrub: TaskFailureScrub
    ) -> TaskFailureScrubResult:
        """Re-redact one task's stored failure text and every receipt copy of the task.

        Applies ``cayu.tasks._failure_scrub.scrub_task_failure`` to the task row and,
        in the same transaction, to each terminalization, interrupted-handoff and
        retry-settlement receipt that keeps a copy of it, so receipt replay still
        matches the row. Leaves unchanged a task a worker holds the lease of
        (``skipped_reason="leased"``) or whose error another record binds exactly
        (``"session_failure"``, ``"cancellation_reconciliation"``; see
        ``cayu.tasks._failure_scrub.scrub_skip_reason``), and writes nothing on
        ``scrub.dry_run``. Raises
        ``KeyError`` for an unknown task.
        """
        raise NotImplementedError("This TaskStore does not support scrubbing failure text.")

    async def list_task_ids_with_failure_text(
        self, *, after_task_id: str | None = None, limit: int = 100
    ) -> list[str]:
        """Ids of tasks that keep failure text (an ``error``, or one in ``status_payload``),
        ascending after ``after_task_id``, at most ``limit``, within the caller's bounds."""
        raise NotImplementedError("This TaskStore does not support scrubbing failure text.")

    supports_task_creation_operations: ClassVar[bool] = False

    supports_delayed_availability: ClassVar[bool] = False
    supports_task_graphs: ClassVar[bool] = False
    #: Each task of a declared creation or graph gets its operation id in its metadata
    #: (``cayu_operation_id``), as the preparation the built-in stores share does.
    records_task_operation_ids: ClassVar[bool] = False
    supports_task_groups: ClassVar[bool] = False
    supports_task_group_quiescence: ClassVar[bool] = False

    async def list_task_group_reconciliation_candidates(
        self,
        *,
        after_group_id: str | None = None,
        limit: int = 100,
    ) -> list[str]:
        """Read an ordered bounded page of draining groups, without changing them."""
        raise NotImplementedError("This TaskStore does not support group quiescence.")

    async def reconcile_task_group(self, group_id: str) -> TaskGroupSnapshot:
        raise NotImplementedError("This TaskStore does not support group quiescence.")

    async def _settle_task_group_execution(self, task: Task) -> None:
        """Internal execution-owner boundary; terminal task status is not this proof."""
        if self.supports_task_group_quiescence:
            raise NotImplementedError("Group-capable stores must settle execution ownership.")

    async def _task_group_cancellation_requested(self, task_id: str) -> bool:
        """Internal store-owned stop observation, including exact retry descendants."""
        if self.supports_task_group_quiescence:
            raise NotImplementedError("Group-capable stores must expose cancellation intent.")
        return False

    async def _task_group_retains_execution(self, task_id: str) -> bool:
        """Resolve selected membership or exact retry lineage from store authority."""
        if self.supports_task_group_quiescence:
            raise NotImplementedError("Group-capable stores must resolve execution ownership.")
        return False

    async def _observe_task_group_invocation(
        self, invocation: TaskGroupInvocationObligation
    ) -> None:
        """Internal runtime binding/release, never a public quiescence assertion."""
        if self.supports_task_group_quiescence:
            raise NotImplementedError(
                "Group-capable stores must observe exact invocation ownership."
            )

    async def _observe_task_group_result_resolution(
        self, task_id: str, decision_id: str, owner_id: str, *, settled: bool
    ) -> None:
        """Internal retained resolver dispatch/settlement; not caller proof."""
        if self.supports_task_group_quiescence:
            raise NotImplementedError("Group-capable stores must own result resolution.")

    async def resolve_task_group_quiescence(
        self,
        request: TaskGroupQuiescenceResolution,
    ) -> TaskGroupSnapshot:
        raise NotImplementedError("This TaskStore does not support group quiescence.")

    async def create_task_group(self, request: TaskGroupCreate) -> TaskGroupCreationReceipt:
        """Atomically admit a new graph and immutable group, or replay its receipt."""
        raise NotImplementedError("This TaskStore does not support task groups.")

    async def load_task_group(self, group_id: str) -> TaskGroupSnapshot | None:
        """Read the group decision and current selected-member states consistently."""
        raise NotImplementedError("This TaskStore does not support task groups.")

    async def list_task_group_events(
        self, group_id: str, *, after_sequence: int = 0, limit: int = 100
    ) -> list[TaskGroupEvent]:
        """Read bounded, ordered, task-store-owned group evidence."""
        raise NotImplementedError("This TaskStore does not support task groups.")

    async def list_task_groups(
        self,
        *,
        quiescence_statuses: Sequence[TaskGroupQuiescenceStatus] | None = None,
        after_group_id: str | None = None,
        limit: int = 100,
    ) -> list[TaskGroupSnapshot]:
        """Read an ordered bounded page of task group snapshots."""
        raise NotImplementedError("This TaskStore does not support listing task groups.")

    async def find_task_group_id(self, task_id: str) -> str | None:
        """Return the task group ID containing ``task_id``, if any."""
        if not self.supports_task_groups:
            return None
        raise NotImplementedError("This TaskStore does not support task group lookup.")

    async def create_task_graph(self, request: TaskGraphCreate) -> TaskGraphCreationReceipt:
        """Atomically admit a bounded graph, or replay its exact creation receipt.

        Preserve runtime-prepared invocation authority when copying requests.
        Expected external parents must match inside the admission transaction;
        receipts bind both the submitted request and resolved admission digests.
        """
        raise NotImplementedError("This TaskStore does not support task graphs.")

    async def load_task_graph(self, graph_id: str) -> TaskGraphSnapshot | None:
        """Read current graph members and retained terminal evidence atomically."""
        raise NotImplementedError("This TaskStore does not support task graphs.")

    async def list_task_graph_events(
        self, graph_id: str, *, after_sequence: int = 0, limit: int = 100
    ) -> list[TaskGraphEvent]:
        """Read one bounded page of durable, task-store-owned graph events."""
        raise NotImplementedError("This TaskStore does not support task graphs.")

    # ``release_task`` keeps its ``status_reason``, and ``claim_task`` clears it.
    supports_release_reasons: ClassVar[bool] = False
    supports_task_scheduling: ClassVar[bool] = False
    # True when lease_clock reads the clock this store decides lease expiry by.
    supports_lease_clock: ClassVar[bool] = False
    supports_task_topology: ClassVar[bool] = False
    supports_idempotent_terminalization: ClassVar[bool] = False
    supports_attached_task_recovery_terminalization: ClassVar[bool] = False
    supports_interrupted_task_handoffs: ClassVar[bool] = False
    supports_exact_interrupted_task_handoffs: ClassVar[bool] = False
    supports_bound_interrupted_task_handoffs: ClassVar[bool] = False
    # Parked handoffs: continuation scans leave out a handoff whose receipt names a
    # wait, and only a bound claim presenting that exact wait may claim it.
    supports_parked_interrupted_task_handoffs: ClassVar[bool] = False
    supports_task_cancellation_reconciliation: ClassVar[bool] = False
    supports_task_retry_series: ClassVar[bool] = False
    # True only when create_task admits ``TaskCreate.retry_key`` atomically with
    # the insert and load_task_retry_key reads the result.
    supports_task_retry_keys: ClassVar[bool] = False
    # True when save_task_series and the methods after it keep series durably and
    # every transition that ends an occurrence queues the next one atomically.
    supports_task_series: ClassVar[bool] = False
    #: The store keeps what a declared single worker says of itself (``cayu.tasks.single_worker``).
    supports_single_worker_declarations: ClassVar[bool] = False
    #: The store keeps which held tasks' workers were asked to stop (``cayu.tasks.worker_stops``).
    supports_task_worker_stops: ClassVar[bool] = False
    # Requires automatic event association before invocation fingerprinting,
    # atomic admission of roots and native successors, terminal transition
    # accounting, store-clock maintenance/remaining time, and for restartable
    # event roots, the atomic check_claimed_task_event dispatch decision.
    supports_task_event_execution: ClassVar[bool] = False
    supports_verified_work_contracts: ClassVar[bool] = False
    supports_completion_verifier_dispatches: ClassVar[bool] = False
    supports_completion_evaluations: ClassVar[bool] = False
    supports_work_attempt_admission: ClassVar[bool] = False
    supports_verified_task_worker: ClassVar[bool] = False
    supports_local_execution_attempts: ClassVar[bool] = False
    supports_session_closure_deletion: ClassVar[bool] = False
    #: ``query_task_index`` applies every filter itself when called without ``matches``.
    supports_native_task_index: ClassVar[bool] = False
    supports_session_closure_claims: ClassVar[bool] = False
    # Retention-purpose closure claims and both monotonic epoch methods.
    # Deletion-only closure support does not imply this capability.
    supports_session_retention_epochs: ClassVar[bool] = False
    # ``advance_session_retention_epoch`` accepts ``release_plan_id``. Without it, a
    # failed abandonment releases its claim by fencing the session's epoch instead.
    supports_session_retention_plan_release: ClassVar[bool] = False
    verified_work_mutations_are_cancellation_quiescent: ClassVar[bool] = False
    service_durability: RuntimeStoreDurability = RuntimeStoreDurability.UNVERIFIED

    # ``supports_verified_work_contracts`` alone is not settlement authority.
    # A class may set this flag to exactly ``True`` only when each verified-work
    # mutation implementation it owns has stopped mutating before its awaitable
    # returns or raises, including after caller cancellation. Every concrete
    # subclass must redeclare the proof even when the public mutation is
    # inherited, because subclass helpers and wrappers can change its behavior.

    def _enable_task_admission_wakeups(self) -> None:
        """Enable the built-in process-local, content-free wakeup optimization."""

        self._task_admission_wakeup_broker = TaskAdmissionWakeupBroker()

    def _durable_worker_poller(
        self,
        queries: Iterable[TaskQuery | None],
        policy: DurableWorkerDemandPolicy,
        *,
        clock: Callable[[], float],
        application: object | None = None,
    ) -> DurableWorkerPoller:
        """Join the fair active-poller group for one exact claim-filter cohort.

        A cohort shares its claims out among its workers, so each of them must be able to
        run what another one would. Workers that differ by ``application`` don't share.
        """

        copied_queries = tuple(copy_task_query(query) for query in queries)
        if not copied_queries:
            raise ValueError("Durable worker pollers require at least one claim query.")
        for query in copied_queries:
            _ensure_claim_query_supported(query)
        cohort_key = (
            application,
            policy,
            tuple(
                sorted(
                    {
                        (
                            "" if query.status is None else query.status.value,
                            ",".join(sorted(task_query_types(query) or ())),
                            "" if query.parent_task_id is None else query.parent_task_id,
                            (
                                "all"
                                if query.has_work_contract is None
                                else "contracted"
                                if query.has_work_contract
                                else "ordinary"
                            ),
                            (
                                ""
                                if query.assigned_agent_name is None
                                else query.assigned_agent_name
                            ),
                        )
                        for query in copied_queries
                    }
                )
            ),
        )
        with _DURABLE_WORKER_POLLER_REGISTRY_LOCK:
            groups = getattr(self, "_durable_worker_poller_groups", None)
            if groups is None:
                groups = {}
                self._durable_worker_poller_groups = groups
            if type(groups) is not dict:
                raise RuntimeError("TaskStore durable worker poller state is invalid.")
            group = groups.get(cohort_key)
            if group is None:

                def remove_empty_group(empty_group: DurableWorkerPollerGroup) -> None:
                    with _DURABLE_WORKER_POLLER_REGISTRY_LOCK:
                        if (
                            groups.get(cohort_key) is empty_group
                            and empty_group.subscriber_count == 0
                        ):
                            del groups[cohort_key]

                group = DurableWorkerPollerGroup(on_empty=remove_empty_group)
                groups[cohort_key] = group
            if not isinstance(group, DurableWorkerPollerGroup):
                raise RuntimeError("TaskStore durable worker poller cohort is invalid.")
        return group.subscribe(policy, clock=clock)

    async def _task_admission_wakeup(
        self,
        queries: Iterable[TaskQuery | None],
    ) -> TaskAdmissionWakeup | None:
        """Subscribe one worker to a conservative union of claim filters.

        Custom stores inherit a polling-only fallback unless they explicitly
        enable the built-in broker. The returned edge is never claim authority.
        """

        broker = getattr(self, "_task_admission_wakeup_broker", None)
        if not isinstance(broker, TaskAdmissionWakeupBroker):
            return None
        copied_queries = tuple(copy_task_query(query) for query in queries)
        if not copied_queries:
            raise ValueError("Task admission wakeups require at least one claim query.")
        for query in copied_queries:
            _ensure_claim_query_supported(query)

        def matches(admitted: object) -> bool:
            if type(admitted) is not Task:
                return False
            task = admitted
            if task.status is not TaskStatus.PENDING or task.session_id is not None:
                return False
            return any(
                (query.status is None or query.status is TaskStatus.PENDING)
                and _task_matches_claim_filter(task, query)
                for query in copied_queries
            )

        return broker.subscribe(matches)

    def _publish_task_admission_wakeup(
        self,
        task: Task,
        *,
        now: datetime,
    ) -> None:
        """Publish an edge after one immediately claimable task is committed."""

        if type(task) is not Task:
            return
        try:
            now = normalize_utc_datetime(now, "now")
        except (TypeError, ValueError):
            return
        if (
            task.status is not TaskStatus.PENDING
            or task.session_id is not None
            or (task.available_at is not None and task.available_at > now)
        ):
            return
        broker = getattr(self, "_task_admission_wakeup_broker", None)
        if isinstance(broker, TaskAdmissionWakeupBroker):
            try:
                broker.publish(task)
            except Exception:
                # A process-local optimization cannot turn a committed task
                # creation into an apparent publication failure.
                return

    def _publish_task_admission_broadcast(self) -> None:
        """Publish one content-free conservative edge from a backend notifier."""

        broker = getattr(self, "_task_admission_wakeup_broker", None)
        if isinstance(broker, TaskAdmissionWakeupBroker):
            try:
                broker.publish()
            except Exception:
                return

    async def publish_work_contract(self, contract: WorkContract) -> WorkContract:
        """Publish one immutable version or replay its exact canonical content."""
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def load_work_contract(self, reference: WorkContractRef) -> WorkContract | None:
        """Load the exact contract named by ``reference`` or reject a fingerprint conflict."""
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def load_active_work_contract_task_for_session(
        self,
        session_id: str,
    ) -> Task | None:
        """Load a contracted task whose binding retains authority over a session.

        A terminal task does not implicitly release pending session work into the
        ordinary runtime. Only work-attempt lifecycle settlement retires a binding
        (``retired_contract_binding`` on its receipt): when the task completes
        through an accepted decision or is cancelled by group cancellation. Until
        then the durable session binding remains authoritative and callers must
        start a new ordinary session.
        """
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def admit_ordinary_session_execution(self, session_id: str) -> None:
        """Atomically admit a session to the ordinary, non-verifier runtime.

        Supporting stores must reject sessions retired by restart_task and
        sessions still owned by a contracted task binding. Admission must durably
        prevent later contract attachment. Task terminalization alone is not a
        release; only the lifecycle settlement that retires the contract binding
        is. Repeated admission of the same session is idempotent.
        """
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def require_unretired_task_session(self, session_id: str) -> None:
        """Read-only retirement fence before a detached session continuation.

        Stores implementing restart_task must reject its retired sessions here.
        The default is for stores whose restart_task remains unsupported.
        """
        if type(self).restart_task is not TaskStore.restart_task:
            raise NotImplementedError("Restartable stores require a retired-session fence.")

    async def admit_ordinary_session_cleanup(self, session_id: str) -> None:
        """Admit cleanup without permitting provider or tool execution.

        Supporting stores may clean retired sessions while retaining the same
        contracted-session authority fence as ordinary execution. The default
        delegates to execution admission, so custom stores remain fail-closed.
        """
        await self.admit_ordinary_session_execution(session_id)

    async def hold_claimed_work_contract_task(
        self,
        task_id: str,
        *,
        worker_id: str,
        lease_expires_at: datetime | None = None,
        claim_generation: int | None = None,
        contract: WorkContractRef,
    ) -> Task:
        """Claim-fence an unsupported contracted task into operator attention."""
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def begin_work_attempt(self, request: WorkAttemptCreate) -> WorkAttempt:
        """Create or replay one bounded execution attempt under a task's frozen contract."""
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def enter_work_attempt_execution(
        self, request: WorkAttemptExecutionEntryRequest
    ) -> WorkAttemptExecutionEntryResult:
        """Elect one dispatch; an existing entry permits reconciliation only."""
        raise NotImplementedError("This TaskStore does not support verified task workers.")

    async def hold_work_attempt_preparation(
        self, request: WorkAttemptPreparationHold
    ) -> WorkAttemptPreparationHoldReceipt:
        """Atomically park an exact unattached claim and publish its failure receipt."""
        raise NotImplementedError("This TaskStore does not support verified task workers.")

    async def record_work_attempt_execution_stop(
        self, request: WorkAttemptExecutionStopRequest
    ) -> WorkAttemptAdmission:
        """Record immutable stop intent; exact replay never authorizes dispatch."""
        raise NotImplementedError("This TaskStore does not support verified task workers.")

    async def load_work_attempt_preparation_hold_receipt(
        self, hold_id: str
    ) -> WorkAttemptPreparationHoldReceipt | None:
        """Read an advisory original result; exact replay must compare the request."""
        raise NotImplementedError("This TaskStore does not support verified task workers.")

    async def prepare_work_attempt_admission(
        self,
        request: WorkAttemptAdmissionPrepare,
    ) -> WorkAttemptAdmission:
        """Reserve one exact initial or continuation attempt before session mutation."""
        raise NotImplementedError("This TaskStore does not support work-attempt admission.")

    async def activate_work_attempt_admission(
        self,
        request: WorkAttemptAdmissionActivate,
    ) -> WorkAttemptAdmission:
        """Publish a prepared attempt after exact session admission evidence exists."""
        raise NotImplementedError("This TaskStore does not support work-attempt admission.")

    async def load_work_attempt_admission(
        self,
        admission_id: str,
    ) -> WorkAttemptAdmission | None:
        """Load one durable admission intent or receipt by stable identity."""
        raise NotImplementedError("This TaskStore does not support work-attempt admission.")

    async def load_work_attempt_execution_claim(
        self,
        claim_id: str,
    ) -> WorkAttemptExecutionClaim | None:
        """Load one immutable execution-claim generation by stable identity."""
        raise NotImplementedError("This TaskStore does not support work-attempt admission.")

    async def load_latest_work_attempt_admission(
        self,
        task_id: str,
    ) -> WorkAttemptAdmission | None:
        """Read the admission with no successor, including pre-dispatch preparation.

        This is discovery, not acquisition of execution authority. The caller
        must still use exact admission/claim operations before dispatch.
        """
        raise NotImplementedError("This TaskStore does not support verified-task discovery.")

    async def settle_work_attempt_lifecycle(
        self, request: WorkAttemptLifecycleSettlement
    ) -> WorkAttemptLifecycleReceipt:
        """Atomically publish or exactly replay final task and release evidence."""
        raise NotImplementedError("This TaskStore does not support verified-task settlement.")

    async def list_unsettled_work_attempt_admissions(
        self,
        *,
        task_filter: TaskAggregateFilter | None = None,
        limit: int = 100,
        after: str | None = None,
    ) -> list[WorkAttemptAdmission]:
        """Discover latest unfinished admissions in admission-ID keyset order.

        Includes final decision application awaiting lifecycle retirement, even
        when the task is already completed. Results never acquire authority.
        """
        raise NotImplementedError("This TaskStore does not support verified-task discovery.")

    async def load_work_attempt_lifecycle_receipt(
        self, admission_id: str
    ) -> WorkAttemptLifecycleReceipt | None:
        """Read the original final outcome, including after acknowledgement loss."""
        raise NotImplementedError("This TaskStore does not support verified-task settlement.")

    async def prepare_local_execution_attempt(
        self,
        authority: LocalExecutionAttemptAuthority,
    ) -> LocalExecutionAttemptRecord:
        """Prepare or exactly replay one task-claim-bound local execution attempt."""

        raise NotImplementedError("This TaskStore does not support local execution attempts.")

    async def start_local_execution_attempt(
        self,
        start: LocalExecutionAttemptStart,
    ) -> LocalExecutionAttemptRecord:
        """Publish exact supervisor or root launch authority before further work."""

        raise NotImplementedError("This TaskStore does not support local execution attempts.")

    async def settle_local_execution_attempt(
        self,
        settlement: LocalExecutionAttemptSettlement,
    ) -> LocalExecutionAttemptRecord:
        """Commit or replay one exact terminal/quiescence receipt."""

        raise NotImplementedError("This TaskStore does not support local execution attempts.")

    async def load_local_execution_attempt(
        self,
        attempt_id: str,
    ) -> LocalExecutionAttemptRecord | None:
        """Load one local execution attempt by immutable identity."""

        raise NotImplementedError("This TaskStore does not support local execution attempts.")

    async def _local_execution_blocked_task_ids(
        self, task_ids: Sequence[str]
    ) -> frozenset[str] | None:
        """Which listed tasks have a retry fence, or None if the store cannot tell.

        This read is advisory. Automatic recovery checks again at the write.
        """
        return None if self.supports_local_execution_attempts else frozenset()

    async def list_unsettled_local_execution_attempts(
        self,
        *,
        limit: int = 100,
        after: LocalExecutionAttemptListCursor | None = None,
    ) -> tuple[LocalExecutionAttemptRecord, ...]:
        """List one keyset page that still lacks positive containment settlement."""

        raise NotImplementedError("This TaskStore does not support local execution attempts.")

    async def claim_local_execution_attempt_recovery(
        self,
        claim: LocalExecutionAttemptRecoveryClaim,
    ) -> LocalExecutionAttemptRecord:
        """Claim one exact recovery generation without releasing task ownership."""

        raise NotImplementedError("This TaskStore does not support local execution attempts.")

    async def renew_work_attempt_execution_claim(
        self,
        request: WorkAttemptExecutionClaimRequest,
    ) -> WorkAttemptAdmission:
        """Renew an exact live preparing, active, or recovering claim in place."""
        raise NotImplementedError("This TaskStore does not support work-attempt admission.")

    async def claim_work_attempt_recovery(
        self,
        request: WorkAttemptExecutionClaimRequest,
    ) -> WorkAttemptAdmission:
        """Claim recovery after the prior execution generation has expired."""
        raise NotImplementedError("This TaskStore does not support work-attempt admission.")

    async def activate_work_attempt_recovery(
        self,
        request: WorkAttemptRecoveryActivate,
    ) -> WorkAttemptAdmission:
        """Activate a replacement only after positive session-settlement evidence."""
        raise NotImplementedError("This TaskStore does not support work-attempt admission.")

    async def submit_admitted_completion_proposal(
        self,
        request: AdmittedCompletionProposalRequest,
    ) -> CompletionProposal:
        """Publish one proposal under the exact current execution claim."""
        raise NotImplementedError("This TaskStore does not support work-attempt admission.")

    async def load_work_attempt(self, attempt_id: str) -> WorkAttempt | None:
        """Load one work attempt by stable identity."""
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def submit_completion_proposal(
        self,
        request: CompletionProposalCreate,
    ) -> CompletionProposal:
        """Persist a worker proposal without granting completion authority."""
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def load_completion_proposal(self, proposal_id: str) -> CompletionProposal | None:
        """Load one completion proposal by stable identity."""
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def load_completion_proposal_for_attempt(
        self, attempt_id: str
    ) -> CompletionProposal | None:
        """Load the unique published proposal for an attempt, without guessing its ID."""
        raise NotImplementedError("This TaskStore does not support verified task workers.")

    async def prepare_completion_verifier_profile(
        self,
        request: CompletionVerifierProfilePreparationRequest,
    ) -> CompletionVerifierProfileRecord:
        """Insert or exactly replay immutable verifier-profile authority.

        Implementations must atomically bind an adoption idempotency key to at
        most one proposal within its task. A later proposal cannot reuse that
        task-scoped transition identity.
        """
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def load_completion_verifier_profile(
        self,
        proposal_id: str,
    ) -> CompletionVerifierProfileRecord | None:
        """Load the immutable verifier profile prepared for one proposal."""
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def load_prior_completion_verifier_profile(
        self,
        proposal_id: str,
    ) -> CompletionVerifierProfileRecord | None:
        """Load the immediately preceding task attempt's verifier profile."""
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def claim_completion_verification(
        self,
        request: CompletionVerificationClaimRequest,
    ) -> CompletionVerificationClaim:
        """Claim bounded exclusive authority to verify one undecided proposal."""
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def load_completion_verification_claim(
        self,
        proposal_id: str,
    ) -> CompletionVerificationClaim | None:
        """Load the latest verification claim, including an expired claim for recovery."""
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def renew_completion_verification_claim(
        self,
        request: CompletionVerificationClaimRequest,
    ) -> CompletionVerificationClaim:
        """Extend one exact live verification claim without changing its owner."""
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def record_completion_decision(
        self,
        request: CompletionDecisionCreate,
    ) -> CompletionDecision:
        """Persist the one authoritative verifier decision for a proposal."""
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def load_completion_decision(self, decision_id: str) -> CompletionDecision | None:
        """Load one completion decision by stable identity."""
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def load_completion_decision_for_proposal(
        self,
        proposal_id: str,
    ) -> CompletionDecision | None:
        """Load the one authoritative decision published for a proposal."""
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def apply_completion_decision(
        self,
        request: CompletionDecisionApplicationRequest,
    ) -> Task:
        """Apply or exactly replay a decision-bound task transition."""
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def load_completion_decision_application_receipt(
        self,
        task_id: str,
        idempotency_key: str,
    ) -> CompletionDecisionApplicationReceipt | None:
        """Load exact durable evidence for decision application reconciliation."""
        raise NotImplementedError("This TaskStore does not support verified work contracts.")

    async def record_completion_verifier_dispatch(
        self,
        request: CompletionVerifierDispatchRequest,
    ) -> CompletionVerifierDispatch:
        """Persist one provider-verifier attempt intent before the provider is entered.

        Implementations must atomically read the current verification claim,
        prepared verifier profile, decision index and prior dispatches for the
        proposal, call ``require_completion_verifier_dispatch_admission`` and
        insert the record, or exactly replay an identical intent.
        """
        raise NotImplementedError("This TaskStore does not support provider verifier dispatches.")

    async def settle_completion_verifier_dispatch(
        self,
        request: CompletionVerifierDispatchSettlementRequest,
    ) -> CompletionVerifierDispatch:
        """Write the one terminal settlement for a recorded provider attempt."""
        raise NotImplementedError("This TaskStore does not support provider verifier dispatches.")

    async def list_completion_verifier_dispatches(
        self,
        proposal_id: str,
    ) -> tuple[CompletionVerifierDispatch, ...]:
        """List one proposal's provider attempts in their durable order."""
        raise NotImplementedError("This TaskStore does not support provider verifier dispatches.")

    async def record_completion_evaluation_run(
        self,
        request: CompletionEvaluationRunRequest,
    ) -> CompletionEvaluationRun:
        """Persist one evaluator-run intent before its external effect.

        Implementations must atomically read the current verification claim,
        contract evaluation policy, decision index and prior runs for the
        proposal, call ``require_completion_evaluation_admission`` and insert the
        record, or exactly replay an identical intent.
        """
        raise NotImplementedError("This TaskStore does not support completion evaluations.")

    async def settle_completion_evaluation_run(
        self,
        request: CompletionEvaluationSettlementRequest,
    ) -> CompletionEvaluationRun:
        """Write the one terminal settlement for a recorded evaluator run."""
        raise NotImplementedError("This TaskStore does not support completion evaluations.")

    async def list_completion_evaluation_runs(
        self,
        proposal_id: str,
    ) -> tuple[CompletionEvaluationRun, ...]:
        """List one proposal's evaluator runs in their durable order."""
        raise NotImplementedError("This TaskStore does not support completion evaluations.")

    @abstractmethod
    async def create_task(self, request: TaskCreate) -> Task:
        """Create a task and its immutable invocation provenance atomically.

        Resubmitting an event can raise ``TaskRetryBudgetExhausted`` when its
        shared budget runs out or ``TaskEventAlreadyCompleted`` after success.
        Handle both in reconciliation loops. Root tasks infer event identity from
        a nonblank ``input["event_id"]`` unless ``event_id`` or ``retry_key`` is set.
        Choose ``retry_budget`` on the first submission; use
        ``TaskRetryBudget.unlimited()`` for intentionally unlimited attempts.

        Implementations must mint the final task ID, load any requested parent,
        and call ``task_invocation_for_create`` inside the same create boundary.
        """

    async def reschedule_task(self, request: TaskRescheduleRequest) -> TaskScheduleReceipt:
        """Atomically replace an exact unadmitted schedule, or replay its receipt."""
        raise NotImplementedError("This TaskStore does not support task scheduling.")

    async def cancel_scheduled_task(
        self, request: TaskScheduleCancelRequest
    ) -> TaskScheduleReceipt:
        """Cancel an exact schedule without releasing live execution ownership."""
        raise NotImplementedError("This TaskStore does not support task scheduling.")

    async def list_task_schedule_events(
        self, task_id: str, *, after_sequence: int = 0, limit: int = 100
    ) -> list[TaskScheduleEvent]:
        """Read bounded task-owned scheduling evidence in durable sequence order."""
        raise NotImplementedError("This TaskStore does not support task scheduling.")

    async def next_task_schedule_wakeup(self, query: TaskQuery | None = None) -> TaskScheduleWakeup:
        """Observe the next matching deadline; the result grants no claim authority."""
        raise NotImplementedError("This TaskStore does not support task scheduling.")

    async def lease_clock(self) -> datetime:
        """The current time on the clock this store decides lease expiry by.

        Stores that implement it set ``supports_lease_clock``.
        """
        raise NotImplementedError("This TaskStore does not report its lease clock.")

    @abstractmethod
    async def create_running_task(
        self,
        request: TaskCreate,
        *,
        session_invocation: SessionInvocationBinding,
    ) -> Task:
        """Atomically create a running task already attached to its session.

        ``request.session_id`` is required. This avoids leaving an attached,
        unclaimable pending task if a process stops between separate create and
        start operations. ``session_invocation`` must describe that exact
        session so the atomic insert cannot create a contradictory structural
        attachment and invocation record.
        """

    @abstractmethod
    async def load_task(self, task_id: str, *, _access_bounds=None) -> Task | None:
        """Load a task by id."""

    async def load_task_stop_request(self, task_id: str) -> TaskStopRequest | None:
        """Whether a task was asked to stop, or ``None``.

        A worker's handler asks this before every model call, so a store that can
        read a task's status without its input should override it. The answer must
        include every request that was committed before this was called. A task the
        store doesn't have was not asked to stop.
        """

        from cayu.tasks.restart import _task_stop_request

        task = await self.load_task(task_id)
        return (
            None
            if task is None
            else _task_stop_request(
                task.status, task.status_reason, task.status_payload, task.error
            )
        )

    async def load_active_attached_task_worker(
        self,
        task_id: str,
        worker_id: str,
        *,
        session_id: str,
        session_instance_id: str,
    ) -> Task:
        """Load exact active attached-worker authority using store time.

        Stores that support worker-owned session resume must override this
        projection. A stale or mismatched owner raises ``TaskClaimLost`` before
        the session can admit provider or tool work.
        """

        raise NotImplementedError(
            "This TaskStore does not support active attached-worker authority reads."
        )

    async def load_direct_attached_task_resume(
        self,
        task_id: str,
        *,
        session_id: str,
        session_instance_id: str,
    ) -> Task:
        """Load a direct workerless attachment with no recovery authority.

        A committed interrupted-handoff generation is reserved for an elected
        recovery owner and must reject an ordinary ownerless resume.
        """

        if self.supports_interrupted_task_handoffs:
            raise NotImplementedError(
                "Recovery-capable TaskStores must implement an atomic direct "
                "attached-task resume read."
            )
        task = await self.load_task(task_id)
        if task is None:
            raise KeyError(task_id)
        _require_direct_attached_task_resume(
            task,
            session_id=session_id,
            session_instance_id=session_instance_id,
        )
        return task

    @abstractmethod
    async def load_invocation_snapshot(
        self,
        task_id: str,
    ) -> TaskInvocationSnapshot | None:
        """Load bounded immutable provenance without task payloads or metadata."""

    @abstractmethod
    async def list_tasks(
        self, query: TaskQuery | None = None, *, _access_bounds=None
    ) -> list[Task]:
        """List tasks for dashboards, queues, and orchestration."""

    async def latest_tasks(
        self, query: TaskQuery | None = None, *, by: str | None = None, _access_bounds=None
    ) -> list[Task]:
        """The newest finished tasks matching ``query``, by completion time.

        Only tasks with a ``completed_at`` count (completed, failed, cancelled or skipped);
        pass ``status=TaskStatus.COMPLETED`` for completed ones. With ``by`` (a field of
        the input, such as ``"input.repository"``), one task per distinct string value of
        that field: the newest for each, newest first. Tasks whose field is missing or
        not a string are left out. ``query.limit`` and ``query.offset`` page the result
        (the keys, with ``by``); ``query.order_by`` doesn't apply. Built-in stores answer
        with one native read.
        """

        raise NotImplementedError("This TaskStore does not support latest-task reads.")

    async def latest_task(self, query: TaskQuery | None = None) -> Task | None:
        """The newest finished task matching ``query``, or ``None``; see ``latest_tasks``.

        ``latest_task(TaskQuery(type="digest", status=TaskStatus.COMPLETED))`` is the last
        completed digest.
        """

        page = copy_task_query(query).model_copy(update={"limit": 1, "offset": 0})
        tasks = await self.latest_tasks(page)
        return tasks[0] if tasks else None

    async def load_session_retention_epoch(self, session_id: str) -> tuple[str, int] | None:
        """Read the current incarnation before verifying its replacement in the session store."""
        raise NotImplementedError("Task store does not support retention epoch fencing.")

    async def advance_session_retention_epoch(
        self,
        session_id: str,
        *,
        session_instance_id: str,
        run_epoch: int,
        expected_session_instance_id: str | None = None,
        release_plan_id: str | None = None,
    ) -> None:
        """Fence older provisional retention claims and release their task admission.

        Call only after durable session admission, or after a failed abandonment
        whose atomic checkpoint still lacks its terminal abandonment record.
        For the latter, a store declaring supports_session_retention_plan_release
        receives release_plan_id, which also releases that plan's claim at the
        requested epoch without fencing retries at the same epoch.
        The monotonic floor must reject delayed claims from older invocations.
        Replacing an incarnation compares against expected_session_instance_id,
        which must be read before checking the session store's current identity.
        A new session incarnation retires earlier incarnations of its public ID;
        their claims and later epoch advances must never regain authority.
        Permanent deletion and unowned retention claims remain unchanged.
        """
        raise NotImplementedError("Task store does not support retention epoch fencing.")

    async def load_session_closure_claim(self, session_id: str) -> TaskSessionClosureClaim | None:
        """Read the retained task-set authority without reopening admission."""
        raise NotImplementedError("Task store does not support session closure claims.")

    async def claim_session_closure(
        self, claim: TaskSessionClosureClaim
    ) -> TaskSessionClosureClaim:
        """Reserve an exact, complete quiescent terminal task set.

        Retain the claim after deletion so future creation/attachment cannot
        revive the retired session's task namespace. Exact retries are read-only.
        Deletion claims require terminal graphs. Retention claims preserve task
        evidence and allow other sessions' graph members to remain active;
        subsequent deletion still checks the complete graph independently.
        """
        raise NotImplementedError("This TaskStore does not support session closure claims.")

    async def delete_session_tasks(
        self,
        session_id: str,
        *,
        task_ids: tuple[str, ...],
        policy: Any,
    ) -> None:
        """Delete a quiescent session task set owned by this store."""

        raise NotImplementedError("This TaskStore does not support session task closure deletion.")

    async def delete_task(
        self, task_id: str, *, allow_repeat: bool = False, check_only: bool = False
    ) -> tuple[str, ...]:
        """Delete a finished task with its records; return the ids deleted, () if there is none.

        Call ``CayuApp.delete_task``, which also clears the app's step and progress stores
        and says what is refused. Every attempt of the task's ``retry_policy`` goes with it.
        Its id makes no other task and its retry key gives up; ``allow_repeat`` drops both
        records instead. ``check_only`` makes the same checks and deletes nothing.
        """

        raise NotImplementedError("This TaskStore does not delete tasks.")

    async def query_task_index(
        self,
        query: TaskIndexQuery,
        *,
        matches: TaskIndexPredicate | None = None,
        search: TaskSearchMatch | None = None,
    ) -> TaskIndexResult:
        """Page and count authorized tasks in one read snapshot.

        Trusted operator read; model execution remains outside this surface.
        With ``matches``, visit all eligible records and apply the caller's
        public search predicate before counts and pagination; the type, session,
        parent and agent filters are then left to that predicate. Without it (a
        store that sets ``supports_native_task_index``), every filter applies to
        stored values, ``filters.q`` matches stored search text ignoring case, and
        ``search``, when given, decides each task whose stored text could match.
        Preserve resource access bounds. A partial or failed traversal must never
        return successful counts.
        """
        raise NotImplementedError("Task index snapshots are unavailable.")

    async def check_task_counts(self) -> TaskCountsCheck:
        """Compare the stored task counts with a recount of every task.

        Stores that keep counts for ``query_task_index`` override this; it reads
        every task, so callers with resource access bounds are refused.
        """
        raise NotImplementedError("This TaskStore keeps no task counts.")

    async def load_tasks(self, task_ids: Sequence[str]) -> list[Task]:
        """The tasks among ``task_ids`` this caller can read, in that order, each once.

        Missing and hidden tasks are left out. Stores may override this with one read.
        """
        from cayu._resource_access_errors import ResourceAccessDenied

        tasks: list[Task] = []
        for task_id in dict.fromkeys(require_task_identities(task_ids)):
            try:
                task = await self.load_task(task_id)
            except ResourceAccessDenied:
                continue
            if task is not None:
                tasks.append(task)
        return tasks

    async def aggregate_operational_snapshot(
        self,
        filters: TaskAggregateFilter | None = None,
    ) -> TaskOperationalSnapshot:
        """Count current task states in one store-local read snapshot.

        Default raises ``NotImplementedError`` so existing out-of-tree stores
        remain instantiable when they do not expose this control-plane read model.
        """
        raise NotImplementedError(
            "This TaskStore does not support operational aggregate snapshots."
        )

    async def query_task_topology(
        self,
        query: TaskTopologyQuery,
    ) -> TaskTopologyStoreResult:
        """Read bounded task/session and direct-child branches.

        Default raises ``NotImplementedError`` so existing out-of-tree stores
        remain instantiable while advertising the operation as unsupported.
        """
        raise NotImplementedError("This TaskStore does not support topology queries.")

    @abstractmethod
    async def start_task(
        self,
        task_id: str,
        *,
        session_id: str | None = None,
        session_invocation: SessionInvocationBinding | None = None,
    ) -> Task:
        """Mark a pending task as running, optionally attached to a session.

        A session provenance binding is required for attachment. Stores must
        validate it before changing lifecycle state.
        """

    @abstractmethod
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
        """Attach a live worker-claimed task to a session and mark it running.

        Raise ``TaskClaimLost`` unless the worker still holds a live claim with
        that ``claim_generation`` (or, deprecated, that exact lease expiry).
        """

    @abstractmethod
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
        """Mark a pending or running task as completed.

        If ``worker_id`` is given, ``claim_generation`` must identify the live
        claim; a claim generation keeps its identity across lease renewals.
        Presenting only the exact ``lease_expires_at`` is deprecated. The update also requires the exact continuation
        generation, so a stale worker cannot clobber a task after renewal or
        reclaim.
        """

    @abstractmethod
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
        """Mark a pending or running task as failed.

        If ``worker_id`` is given, ``claim_generation`` must identify the live
        claim. Presenting only the exact ``lease_expires_at`` is deprecated. The update also requires the exact continuation
        generation.
        """

    async def terminalize_task(self, request: TaskTerminalizationRequest) -> Task:
        """Atomically terminalize one live claim or replay its exact receipt.

        Custom stores opt into this operation by overriding it. The default keeps
        existing out-of-tree ``TaskStore`` implementations instantiable without
        claiming acknowledgement-loss safety they do not provide.
        """
        raise NotImplementedError(
            "This TaskStore does not support idempotent task terminalization."
        )

    async def _terminalize_task(
        self, request: TaskTerminalizationRequest, *, deferred: bool
    ) -> Task:
        """Built-in stores check deferred execution evidence in the terminal write."""
        return await self.terminalize_task(request)

    async def load_task_terminalization_receipt(
        self,
        task_id: str,
        idempotency_key: str,
    ) -> TaskTerminalizationReceipt | None:
        """Load exact durable commit evidence for receipt reconciliation."""
        raise NotImplementedError("This TaskStore does not support task terminalization receipts.")

    async def recover_attached_task_failure(
        self,
        request: TaskTerminalizationRequest,
        *,
        session_id: str,
        session_instance_id: str,
    ) -> Task:
        """Fail one exact expired task owner after its attached session is fenced.

        Custom stores opt into this operation explicitly. Implementations must
        atomically validate the task's session incarnation, worker, lease, and
        handoff generation before bypassing the ordinary active-lease rule.
        """

        raise NotImplementedError(
            "This TaskStore does not support attached-task recovery terminalization."
        )

    async def recover_attached_task_completion(
        self,
        request: TaskTerminalizationRequest,
        *,
        session_id: str,
        session_instance_id: str,
    ) -> Task:
        """Complete one exact expired task owner whose attached session committed completion.

        The same atomic authority as :meth:`recover_attached_task_failure`
        applies; stores declaring ``supports_attached_task_recovery_terminalization``
        implement both.
        """

        raise NotImplementedError(
            "This TaskStore does not support attached-task recovery terminalization."
        )

    async def release_interrupted_task_worker(
        self,
        request: TaskInterruptedHandoffRequest,
    ) -> TaskInterruptedHandoffReceipt:
        """Release a live exact owner and atomically publish replay evidence."""

        raise NotImplementedError(
            "This TaskStore does not support idempotent interrupted-task handoffs."
        )

    async def recover_interrupted_task_worker(
        self,
        request: TaskInterruptedHandoffRequest,
    ) -> TaskInterruptedHandoffReceipt:
        """Release the exact expired owner from reconstructed interruption authority."""

        raise NotImplementedError(
            "This TaskStore does not support interrupted-task handoff recovery."
        )

    async def load_interrupted_task_handoff_receipt(
        self,
        task_id: str,
        handoff_id: str,
    ) -> TaskInterruptedHandoffReceipt | None:
        """Load immutable commit evidence for one exact handoff operation."""

        raise NotImplementedError(
            "This TaskStore does not support interrupted-task handoff receipts."
        )

    async def list_expired_interrupted_task_handoff_candidates(
        self,
        *,
        after: tuple[datetime, str] | None = None,
        limit: int = 100,
        query: TaskQuery | None = None,
    ) -> list[Task]:
        """List one stable page of expired attached owners using store-authoritative time.

        A task with no status reason or with a pending (non-retry) cancellation is
        listed; recovery hands off the first and settles the second as cancelled.
        ``query`` keeps the tasks a worker claiming with it takes; without it every
        such task is listed. Apply it before ``limit``, so that tasks outside it never
        fill the page. Its ``status`` is ignored: every listed task is running.
        """

        raise NotImplementedError(
            "This TaskStore does not support interrupted-task handoff recovery."
        )

    async def load_expired_interrupted_task_handoff_candidate(
        self,
        task_id: str,
    ) -> Task | None:
        """Load one exact expired attached owner using store-authoritative time."""

        raise NotImplementedError(
            "This TaskStore does not support exact interrupted-task handoff recovery."
        )

    async def list_parked_interrupted_task_handoffs(
        self,
        *,
        after: str | None = None,
        limit: int = 100,
    ) -> list[TaskInterruptedHandoffReceipt]:
        """List one page of current parked handoffs, ordered by task id.

        A page shorter than ``limit`` is the last one: a stored receipt that can't be
        read is left out, and the page filled from the ones after it.

        Each receipt is the one a running, workerless task currently names. Stores
        that declare ``supports_parked_interrupted_task_handoffs`` implement it, so
        reconciliation can release a parked handoff whose wait has gone away.
        """

        raise NotImplementedError("This TaskStore does not support parked handoff listings.")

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
        """Scan one bounded page and lease its first authentic continuation.

        ``handoff_id`` is a caller-generated, one-use claim generation. ``task_id``
        is an optional exact selector available only from stores that advertise
        ``supports_exact_interrupted_task_handoffs``. Supporting
        stores must first replay an exact still-live claim with the same worker and
        generation, making commit-before-ack loss recoverable without transferring
        authority. Otherwise they select only running attached tasks whose current
        one-use handoff generation names a fully validated committed receipt and
        that have no live worker lease. Generation consumption and lease publication
        are one atomic mutation so competing recovery owners cannot invoke the same
        continuation concurrently. Stores advertising
        ``supports_bound_interrupted_task_handoffs`` also accept ``expected``:
        they atomically match its task/session/incarnation/prior generation before
        claiming and persist its complete digest with the claim. Every replay must
        provide the identical expectation, including its selected-operation digest.
        This binding does not replace runtime pause admission.
        ``after`` and ``scan_limit`` bound a stable
        creation-order scan. The result advances past rejected authority without
        allowing one malformed candidate to block later independent work.
        """

        raise NotImplementedError(
            "This TaskStore does not support interrupted-task continuation claims."
        )

    async def reconcile_task_cancellation(
        self,
        request: TaskCancellationReconciliationRequest,
    ) -> TaskCancellationReconciliationResult:
        """Settle an owner-lost ordinary cancellation from positive evidence.

        Lease expiry establishes only that the original owner is lost. The
        application must supply positive quiescence or external-effect evidence.
        Supporting stores commit that evidence with the ordinary cancellation
        terminalization receipt in one atomic transition.
        """

        raise NotImplementedError(
            "This TaskStore does not support ordinary task cancellation reconciliation."
        )

    async def _reconcile_task_cancellation(
        self, request: TaskCancellationReconciliationRequest, *, observed: Task | None
    ) -> TaskCancellationReconciliationResult:
        """Built-in stores check automatic drain evidence in the reconciliation write."""
        return await self.reconcile_task_cancellation(request)

    async def settle_task_retry_attempt(
        self,
        request: TaskRetrySettlementRequest,
    ) -> TaskRetrySettlementResult:
        """Atomically record one attempt and optionally create its delayed successor."""

        raise NotImplementedError("This TaskStore does not support task retry series.")

    async def load_task_retry_settlement(
        self,
        task_id: str,
        idempotency_key: str,
    ) -> TaskRetrySettlementResult | None:
        """Load an exact retry-attempt settlement receipt for acknowledgement recovery."""

        raise NotImplementedError("This TaskStore does not support task retry series.")

    async def task_event_remaining_seconds(self, retry_key: str) -> float | None:
        """Return the event's remaining wall time from the store's clock."""
        raise NotImplementedError("This TaskStore does not enforce event execution budgets.")

    async def check_claimed_task_event(self, opened: Task) -> tuple[Task, TaskRetryKeyState]:
        """Check one opened restartable root and refresh its event atomically.

        Event-capable stores serving these tasks must return detached snapshots
        from one decision after all lock waits. Require the same worker, generation,
        start marker and event. Only a live lease may return an active event
        without a cancellation request. Persist event expiry before returning.
        This host-only check neither opens execution nor renews the lease.
        """
        raise NotImplementedError("This TaskStore cannot check a claimed task and event together.")

    async def refresh_task_retry_key(self, retry_key: str) -> TaskRetryKeyState | None:
        """Persist deadline exhaustion using authoritative store time, without a submission."""
        raise NotImplementedError("This TaskStore does not enforce event execution budgets.")

    async def expired_task_event_ids(self, *, limit: int = 100) -> list[str]:
        """Select nonterminal tasks whose event is closed or past its deadline.

        This is a host-only maintenance query. Exclude tasks with a durable
        cancellation request so draining owners cannot starve later events.
        The limit batches reconciliation; it does not cap accepted events.
        """
        raise NotImplementedError("This TaskStore does not enforce event execution budgets.")

    async def load_task_retry_key(self, retry_key: str) -> TaskRetryKeyState | None:
        """Load one retry key's durable budget state, or ``None`` if it was never used.

        A store that sets ``supports_task_retry_keys`` must, inside the
        transaction that inserts a task with ``TaskCreate.retry_key``, rule out a
        duplicate task ID, call ``admit_task_retry_key`` with store time, persist
        the returned state, and raise ``TaskRetryBudgetExhausted`` (or
        ``TaskEventAlreadyCompleted`` for success) after committing a refusal. The state survives deletion of the key's tasks.
        """

        raise NotImplementedError("This TaskStore does not support task retry keys.")

    async def load_active_task(self, key: str) -> Task | None:
        """The queued or running task ``create_task_unless_active`` made for ``key``, or ``None``.

        One read; it says nothing about a task created without the key. A store that
        implements it must also, in the transaction that inserts a task whose request
        carries the key, raise ``TaskKeyActive`` when another task holds it, and point the
        key at the new task otherwise.
        """

        raise NotImplementedError("This TaskStore does not support keys for active tasks.")

    async def load_blocking_task(self, task: Task, *, _access_bounds=None) -> Task | None:
        """The task that a ``pending`` one waits for because of its ``concurrency_key``.

        That is the one a worker holds the key for. Without one, for a queued dispatch, it
        is the earliest unfinished dispatch of the same session, in any queue: that one is
        claimed first. ``None`` when nothing holds ``task`` up, and also from a store that
        doesn't implement this.
        """

        return None

    async def save_task_series(
        self, series: TaskSeries, *, requeue: bool = False, withdraw_due: bool = False
    ) -> TaskSeriesState:
        """Store ``series`` (replacing its definition if it exists) and queue its next occurrence.

        A new series queues its first occurrence from ``start_at``; an existing one
        keeps its paused state and the occurrence already queued. In the same
        transaction, an active series with nothing queued gets its next occurrence. From
        then on, every transition that ends the series' queued occurrence (completed,
        failed or cancelled) queues the next one in its own transaction, until the series
        is paused or deleted. Occurrences are ordinary managed scheduled tasks, as
        :func:`cayu.tasks.publish_next_occurrence` makes them.

        ``requeue=True`` also moves the series to its new definition now: in the same
        transaction, a queued occurrence that isn't due yet and isn't what the
        definition would queue from now is cancelled (``error["code"]``
        ``task_series_occurrence_withdrawn``), and an active series gets the
        definition's first occurrence after now. By default, one that is due, claimed,
        running or on hold is kept, and the series follows the new definition when it
        ends. With ``withdraw_due=True`` (which requires ``requeue=True`` and raises
        ``ValueError`` without it), a due occurrence no worker ever claimed is also
        withdrawn when its time isn't on the new timetable; one whose time the new
        timetable still has stays even when only the task template changed, and one
        that was claimed, given back by a worker or put on hold stays as it is. The
        new occurrence never reuses a cancelled one's task id. Nothing is written when
        neither the definition nor the queued occurrence would change.
        """

        raise NotImplementedError("This TaskStore does not support task series.")

    async def load_task_series(self, series_id: str) -> TaskSeriesState | None:
        """The stored series, or ``None``."""

        raise NotImplementedError("This TaskStore does not support task series.")

    async def set_task_series_paused(self, series_id: str, paused: bool) -> TaskSeriesState:
        """Pause or resume a stored series; raise ``KeyError`` if there is none.

        A paused series queues nothing more when an occurrence ends; the occurrence
        already queued stays queued, and ``series_task_handler`` completes it without
        running the handler. Resuming queues the next occurrence after now if nothing
        is queued, stepping over future occurrences that were cancelled.
        """

        raise NotImplementedError("This TaskStore does not support task series.")

    async def delete_task_series(self, series_id: str, *, withdraw_queued: bool = False) -> bool:
        """Delete a stored series; its tasks stay. Return whether it existed.

        ``withdraw_queued=True`` also cancels its queued occurrence in the same
        transaction, unless it is due, claimed, running or on hold.
        """

        raise NotImplementedError("This TaskStore does not support task series.")

    async def reconcile_task_series(
        self, wanted: tuple[TaskSeries, ...], *, prefix: str, withdraw_due: bool = False
    ) -> TaskSeriesReconciliation:
        """Store ``wanted`` and retire every other series whose id starts with ``prefix``.

        Call :func:`cayu.tasks.reconcile_task_series`, which checks the arguments. One
        transaction saves each wanted series as
        ``save_task_series(requeue=True, withdraw_due=withdraw_due)`` does and deletes
        the others as ``delete_task_series(withdraw_queued=True)`` does, also
        withdrawing a retired series' due unclaimed occurrence when
        ``withdraw_due=True``. ``withdrawn`` lists every occurrence task id this call
        cancelled. Calls for one prefix must run one after the other.
        """

        raise NotImplementedError("This TaskStore does not reconcile task series.")

    async def list_task_series(self, *, limit: int = 100, offset: int = 0) -> list[TaskSeriesState]:
        """Stored series in ``series_id`` order, ``limit`` (1 to 1000) from ``offset``."""

        raise NotImplementedError("This TaskStore does not support task series.")

    async def save_single_worker_declaration(self, declaration: SingleWorkerDeclaration) -> None:
        """Keep the latest declaration of its scope (``SingleWorkerDeclaration.scope``)."""

        raise NotImplementedError("This TaskStore does not keep single-worker declarations.")

    async def delete_single_worker_declaration(self, scope_key: str) -> bool:
        """Remove a scope's declaration; whether there was one."""

        raise NotImplementedError("This TaskStore does not keep single-worker declarations.")

    async def list_single_worker_declarations(self) -> list[SingleWorkerDeclaration]:
        """Every kept declaration, one per scope."""

        raise NotImplementedError("This TaskStore does not keep single-worker declarations.")

    async def save_task_worker_stop(self, stop: TaskWorkerStop) -> None:
        """Keep that the worker holding a task was asked to stop; the latest per task."""

        raise NotImplementedError("This TaskStore does not keep task worker stops.")

    async def delete_task_worker_stop(self, task_id: str) -> None:
        """Remove a task's stop, if it has one."""

        raise NotImplementedError("This TaskStore does not keep task worker stops.")

    async def load_task_worker_stops(self, task_ids: Sequence[str]) -> list[TaskWorkerStop]:
        """The kept stops of these tasks."""

        raise NotImplementedError("This TaskStore does not keep task worker stops.")

    async def reconcile_task_retry_cancellation(
        self,
        request: TaskRetryCancellationReconciliationRequest,
    ) -> TaskRetrySettlementResult:
        """Settle an exact owner-lost cancellation from positive application evidence.

        Lease expiry establishes only that the original owner is lost. The request's
        typed evidence remains the application's positive quiescence/effect proof.
        Custom retry-capable stores must implement the transition atomically with the
        ordinary retry settlement receipt.
        """

        raise NotImplementedError(
            "This TaskStore does not support task retry cancellation reconciliation."
        )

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
        """Atomically terminalize an owned attempt only when store time exhausted it.

        Returning ``None`` is positive store evidence that the cumulative deadline
        had not elapsed at this check. Retry-capable custom stores must override
        this operation so workers never substitute their own wall clock.
        """

        raise NotImplementedError("This TaskStore does not support task retry deadlines.")

    async def task_retry_deadline_elapsed(
        self,
        task_id: str,
        worker_id: str,
        *,
        lease_expires_at: datetime | None = None,
        claim_generation: int | None = None,
    ) -> bool:
        """Return store-authoritative elapsed evidence without releasing ownership."""

        raise NotImplementedError("This TaskStore does not support task retry deadlines.")

    async def inspect_task_retry_dispatch(
        self,
        task_id: str,
        worker_id: str,
        *,
        claim_generation: int,
    ) -> tuple[Task, bool]:
        """Return the current claim and whether the retry deadline elapsed.

        Native stores inspect both under one lock. Stores that implement only the
        deadline read must also refresh cancellation before execution entry.
        """
        elapsed = await self.task_retry_deadline_elapsed(
            task_id, worker_id, claim_generation=claim_generation
        )
        task = await self.load_task(task_id)
        if (
            task is None
            or task.worker_id != worker_id
            or task.claim_generation != claim_generation
            or task.lease_expires_at is None
        ):
            raise TaskClaimLost("The retry attempt lost its claim during dispatch inspection.")
        return task, elapsed

    @abstractmethod
    async def cancel_task(
        self,
        task_id: str,
        error: dict[str, Any] | None = None,
    ) -> Task:
        """Cancel idle work or durably request cancellation from its live owner.

        Tasks with a live worker remain fenced until that worker proves its
        dispatched work quiescent and commits the cancellation receipt. On a
        task fenced after its worker was lost, the request replaces the fence's
        worker-loss error, so the task is settled as cancelled and never restarted.
        """

    async def request_claimed_task_cancellation(
        self,
        task_id: str,
        worker_id: str,
        lease_expires_at: datetime | None = None,
        error: dict[str, Any] | None = None,
        *,
        claim_generation: int | None = None,
    ) -> Task:
        """Request cancellation only for the claim ``claim_generation`` names.

        A delayed stale owner must not place a cancellation marker on a claim
        acquired by a replacement worker.
        """

        raise NotImplementedError(
            "This TaskStore does not support exact claimed-task cancellation."
        )

    async def mark_claimed_task_execution_started(
        self,
        task_id: str,
        worker_id: str,
        lease_expires_at: datetime | None = None,
        *,
        claim_generation: int | None = None,
    ) -> Task:
        """Fence an exact claim before its worker can dispatch opaque work.

        Supporting stores persist ``started_at`` while the exact worker lease is
        still live.  Exact replay is idempotent.  Once this marker exists, expiry
        reclamation must enter cancellation reconciliation instead of making the
        task claimable while the original effect may still be running.
        """

        raise NotImplementedError(
            "This TaskStore does not support exact claimed-task execution starts."
        )

    @abstractmethod
    async def pause_task(
        self,
        task_id: str,
        *,
        reason: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> Task:
        """Pause a pending or unattached running task until app code resumes it."""

    @abstractmethod
    async def block_task(
        self,
        task_id: str,
        *,
        reason: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> Task:
        """Mark a pending or unattached running task as blocked on an external dependency."""

    @abstractmethod
    async def mark_task_needs_attention(
        self,
        task_id: str,
        *,
        reason: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> Task:
        """Mark a pending or unattached running task as waiting for human/operator input."""

    @abstractmethod
    async def resume_task(self, task_id: str) -> Task:
        """Return a paused, blocked, or attention-needed task to the pending queue."""

    @abstractmethod
    async def claim_task(
        self,
        worker_id: str,
        query: TaskQuery | None = None,
        *,
        lease_seconds: int = 300,
    ) -> Task | None:
        """Atomically claim the next pending task matching ``query``."""

    @abstractmethod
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
        """Extend the live claim ``claim_generation`` names; keep its generation.

        Raise ``TaskClaimLost`` if the worker and generation no longer identify
        the live claim. Identifying it by its exact lease expiry instead is
        deprecated: every renewal changes the expiry.
        """

    async def restart_task(
        self,
        task_id: str,
        worker_id: str,
        *,
        lease_expires_at: datetime | None = None,
        claim_generation: int | None = None,
    ) -> Task:
        """Atomically requeue an opted-in task after its handler is quiescent.

        The caller must stop and join its handler before invoking this method.
        Require an exact live worker lease; reject pending cancellation and
        special task lifecycles. Clear the previous session attachment and
        increment ``restart_count`` while preserving task identity and input.
        """
        raise NotImplementedError("This task store does not support restartable jobs.")

    async def restart_abandoned_task(self, request: AbandonedTaskRestartRequest) -> Task:
        """Atomically requeue a restartable task fenced after its worker was lost.

        Require the exact fenced claim the request names, an expired lease by
        the store's clock (unless the worker holding that exact claim supplies
        its ``claim_generation``, which must then match the stored claim), an
        ordinary task without a session, created with ``restartable=True``, a
        fence that worker loss left rather than an explicit cancellation
        request, and fewer restarts after worker loss than its cap (the task's
        ``max_restarts``, else the request's). Past the cap, raise
        ``TaskRestartLimitReached`` and change nothing. When ``restart_history``
        already holds this request's evidence for the same claim, return the
        task unchanged. Otherwise return the task to ``pending`` with
        ``restart_count`` one higher and a restart record appended to
        ``restart_history``, preserving identity and input.
        """
        raise NotImplementedError(
            "This task store does not support restarting tasks after worker loss."
        )

    @abstractmethod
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
        """Release the live claim ``claim_generation`` names back to pending.

        ``status_reason`` says why the task waits, for whoever looks at it. The next claim
        clears it. A store that keeps it sets ``supports_release_reasons``.

        With a positive finite ``defer_seconds``, require the generation and
        an ordinary unattached restartable task without a managed schedule.
        Check the event and execution fences under the same lock and set
        ``available_at`` from the store's availability clock. This keeps the
        existing attempt and releases any concurrency key.

        Raise ``TaskClaimLost`` if the worker and generation (or, deprecated,
        the exact lease expiry) no longer identify the live claim.
        """

    @abstractmethod
    async def release_attached_task_worker(
        self,
        task_id: str,
        worker_id: str,
        *,
        lease_expires_at: datetime | None = None,
        claim_generation: int | None = None,
    ) -> Task:
        """Release a live claim while preserving a running task's session link.

        Raise ``TaskClaimLost`` if the worker and generation (or, deprecated,
        the exact lease expiry) no longer identify the live claim.
        """

    @abstractmethod
    async def reclaim_expired(
        self,
        *,
        query: TaskQuery | None = None,
        max_reclaims: int = 100,
    ) -> list[Task]:
        """Release unstarted expired claims and fence started claims.

        ``max_reclaims`` bounds both kinds of transition. Return only tasks
        released to pending, using ``TaskReclaimResult`` to report the total
        processed count when started claims can consume slots in the batch.
        """
